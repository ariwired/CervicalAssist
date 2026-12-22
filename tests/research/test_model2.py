"""Testes do modelo 2: partições, amostragem, perda e escolha de limiar."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

from cervicalassist.research.model2.data import (
    LABEL_OF,
    check_splits,
    cric_cells,
    image_strata,
    map_cric_label,
    resolve,
    split_cric_by_image,
)
from cervicalassist.research.model2.sampling import FocalLoss, effective_class_mass, focal_alpha, sample_weights
from cervicalassist.research.model2.selection import (
    HSIL,
    LSIL,
    NILM,
    hsil_threshold_for_sensitivity,
    macro_auprc,
    predict_with_threshold,
)


def _manifest(n_images: int = 40, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for image_id in range(n_images):
        kinds = ["NILM"] * 5
        if image_id % 4 == 0:
            kinds += ["HSIL", "SCC", "ASC-H"]
        elif image_id % 4 == 1:
            kinds += ["LSIL", "ASC-US"]
        for cell, b in enumerate(kinds):
            rows.append(
                {
                    "cell_key": f"cric:{image_id}:{cell}",
                    "image_id": image_id,
                    "bethesda": b,
                    "crop_path": f"crops/140/{image_id}_{cell}.png",
                    "x": rng.integers(0, 100),
                }
            )
    return pd.DataFrame(rows)


def test_cric_mapping_excludes_uncertain_and_maps_scc_to_hsil() -> None:
    assert map_cric_label("SCC") == "HSIL"
    assert map_cric_label("ASC-US") is None
    assert map_cric_label("ASC-H") is None
    with pytest.raises(KeyError):
        map_cric_label("AGC")
    cells = cric_cells(_manifest())
    assert set(cells["native_class"]) == {"NILM", "HSIL", "SCC", "LSIL"}
    assert (cells["label"] == cells["target_class"].map(LABEL_OF)).all()
    assert cells["path"].str.startswith("repo:outputs/cric/crops/140/").all()


def test_cric_split_is_by_image_and_stratified() -> None:
    cells = cric_cells(_manifest(n_images=100))
    assignment = split_cric_by_image(cells, (0.6, 0.2, 0.2), seed=1)
    assert set(assignment) == set(cells["image_id"])
    assert sorted(set(assignment.values())) == ["test", "train", "val"]
    strata = image_strata(cells)
    for split in ("train", "val", "test"):
        worst = {strata[i] for i, s in assignment.items() if s == split}
        assert worst == {"HSIL", "LSIL", "NILM"}
    assert split_cric_by_image(cells, (0.6, 0.2, 0.2), seed=1) == assignment


def _frame(rows: list[tuple[str, str, str, str]]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["cell_id", "target_class", "group", "split"])
    df["label"] = df["target_class"].map(LABEL_OF)
    return df


def test_check_splits_rejects_group_leakage_and_duplicates() -> None:
    ok = _frame([("a", "NILM", "cric:1", "train"), ("b", "HSIL", "cric:2", "test")])
    check_splits(ok)
    with pytest.raises(ValueError, match="grupos"):
        check_splits(_frame([("a", "NILM", "cric:1", "train"), ("b", "HSIL", "cric:1", "test")]))
    with pytest.raises(ValueError, match="repetida"):
        check_splits(_frame([("a", "NILM", "cric:1", "train"), ("a", "NILM", "cric:1", "train")]))
    one_herlev = _frame([("a", "NILM", "herlev:x", "train"), ("b", "HSIL", "herlev:x", "test")])
    check_splits(one_herlev)
    two_herlev = pd.concat([one_herlev, _frame([("c", "NILM", "herlev:y", "val"), ("d", "LSIL", "herlev:y", "test")])])
    with pytest.raises(ValueError, match="Herlev"):
        check_splits(two_herlev)


def test_resolve_uses_roots() -> None:
    assert resolve("datasets:Herlev/a.bmp", Path("/d"), Path("/r")) == Path("/d/Herlev/a.bmp")
    assert resolve("repo:outputs/cric/x.png", Path("/d"), Path("/r")) == Path("/r/outputs/cric/x.png")
    with pytest.raises(ValueError):
        resolve("Herlev/a.bmp", Path("/d"), Path("/r"))


def test_sample_weights_balance_classes_within_each_source() -> None:
    origins = pd.Series(["sipakmed"] * 30 + ["herlev"] * 10 + ["cric"] * 60)
    labels = pd.Series([1] * 10 + [2] * 20 + [0] * 7 + [1] * 1 + [2] * 2 + [0] * 10 + [1] * 10 + [2] * 40)
    w = sample_weights(origins, labels)
    assert w.sum() == pytest.approx(1.0)
    df = pd.DataFrame({"o": origins, "y": labels, "w": w})
    by_source = df.groupby("o")["w"].sum()
    assert by_source["sipakmed"] == pytest.approx(0.30)
    assert by_source["herlev"] == pytest.approx(0.10)
    assert by_source["cric"] == pytest.approx(0.60)
    for source, mass in by_source.items():
        per_class = df[df["o"] == source].groupby("y")["w"].sum() / mass
        assert np.allclose(per_class, 1.0 / len(per_class))
    mass = effective_class_mass(labels, w, 3)
    assert mass == pytest.approx([(0.10 + 0.60) / 3, 0.15 + (0.10 + 0.60) / 3, 0.15 + (0.10 + 0.60) / 3])
    alpha = focal_alpha(mass)
    assert alpha.mean() == pytest.approx(1.0)
    assert alpha[0] > alpha[1] == pytest.approx(alpha[2])


def test_focal_loss_reduces_to_cross_entropy_and_downweights_easy_cells() -> None:
    torch.manual_seed(0)
    logits = torch.randn(16, 3)
    y = torch.randint(0, 3, (16,))
    assert FocalLoss(gamma=0.0)(logits, y).item() == pytest.approx(F.cross_entropy(logits, y).item(), rel=1e-5)
    weights = torch.tensor([2.0, 1.0, 0.5])
    expected = (F.cross_entropy(logits, y, reduction="none") * weights[y]).mean().item()
    assert FocalLoss(gamma=0.0, alpha=weights)(logits, y).item() == pytest.approx(expected, rel=1e-5)
    easy = torch.tensor([[6.0, 0.0, 0.0]])
    hard = torch.tensor([[0.2, 0.0, 0.0]])
    target = torch.tensor([0])
    ratio_easy = FocalLoss(gamma=2.0)(easy, target) / F.cross_entropy(easy, target)
    ratio_hard = FocalLoss(gamma=2.0)(hard, target) / F.cross_entropy(hard, target)
    assert ratio_easy < ratio_hard < 1.0
    with pytest.raises(ValueError):
        FocalLoss(gamma=-1.0)


def test_threshold_reaches_target_sensitivity_and_rule_is_applied() -> None:
    y = np.array([HSIL] * 10 + [NILM] * 10)
    p = np.linspace(0.05, 0.95, 20)[::-1].copy()
    t = hsil_threshold_for_sensitivity(y, p, 0.9)
    assert ((p >= t) & (y == HSIL)).sum() / 10 >= 0.9
    assert ((p >= np.nextafter(t, 1.0)) & (y == HSIL)).sum() / 10 < 0.9
    probs = np.array([[0.3, 0.6, 0.1], [0.1, 0.2, 0.7], [0.5, 0.1, 0.4]])
    assert predict_with_threshold(probs, 0.25).tolist() == [HSIL, NILM, HSIL]
    assert predict_with_threshold(probs, 0.6).tolist() == [LSIL, NILM, NILM]
    with pytest.raises(ValueError):
        hsil_threshold_for_sensitivity(np.array([NILM]), np.array([0.1]), 0.9)


def test_macro_auprc_ignores_absent_classes() -> None:
    y = np.array([NILM, NILM, LSIL, LSIL])
    probs = np.array([[0, 0.1, 0.9], [0, 0.2, 0.8], [0, 0.9, 0.1], [0, 0.8, 0.2]], dtype=float)
    assert macro_auprc(y, probs) == pytest.approx(1.0)
