"""Testes da análise completa, do registro em JSON e das partições."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from cervicalassist.evaluation import ledger as ledger_module
from cervicalassist.evaluation.analysis import evaluate_all
from cervicalassist.evaluation.cells import CLASSIFIERS, PredictionSet, load_recorded_split
from cervicalassist.evaluation.ledger import Entry, Ledger, find_entry, read_all, read_ledger
from cervicalassist.evaluation.resampling import BootstrapResult, percentile_interval
from cervicalassist.evaluation.splits import SPLIT_NAMES, load_split, shared_groups
from cervicalassist.services.settings import Settings
from cervicalassist.triage.policy import TriagePolicy


def synthetic_set(seed: int = 0, n: int = 300) -> PredictionSet:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)
    probs = {}
    for k, clf in enumerate(CLASSIFIERS):
        logits = rng.normal(size=(n, 3))
        logits[np.arange(n), y] += 1.0 + 0.3 * k
        probs[clf] = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    groups = tuple(f"g{v}" for v in rng.integers(0, 50, n))
    origins = tuple("a" if int(g[1:]) % 2 else "b" for g in groups)
    return PredictionSet("sint", tuple(f"c{i}" for i in range(n)), y, origins, groups, probs)


def test_evaluate_all_writes_every_family(tmp_path):
    ledger = Ledger("sintetico")
    policy = TriagePolicy(0.4, 0.6, "t", "0" * 64)
    temperatures = dict.fromkeys(CLASSIFIERS, 1.2)
    evaluate_all(
        ledger, synthetic_set(), "sint", seed=3, n_boot=200, policy=policy, temperatures=temperatures, second_seed=4
    )
    metrics = {e.metric for e in ledger.entries}
    expected = {
        "sensitivity_HSIL",
        "kappa_quadratic",
        "auroc_macro",
        "auprc_HSIL",
        "ece_classwise",
        "ece_equal_width_temperature_scaled",
        "kappa_between_classifiers",
        "fleiss_kappa",
        "diff_sensitivity_HSIL",
        "mcnemar_clustered_hsil_p_holm",
        "discordant_ratio_accuracy",
        "aurc_entropy",
        "accuracy_unanimous",
        "triage_hsil_recall_in_priority",
        "sensitivity_HSIL_ci_shift_between_seeds",
    }
    assert expected <= metrics
    for e in ledger.entries:
        if e.ci_low is not None and e.value is not None and e.ci_method and "bootstrap" in e.ci_method:
            assert e.n_boot == 200
    assert ledger.tables["sint|triage|priority_by_class"]
    path = ledger.write(tmp_path)
    data = read_ledger(path)
    assert data["analysis"] == "sintetico"
    assert find_entry(data, "sint", "stacking", "sensitivity_HSIL")["value"] is not None
    with pytest.raises(KeyError):
        find_entry(data, "sint", "stacking", "inexistente")
    assert "sintetico" in read_all(tmp_path)


def test_ledger_entries_and_serialization(tmp_path):
    ledger = Ledger("x")
    reps = np.linspace(0, 1, 101)
    result = BootstrapResult(0.5, reps, percentile_interval(0.5, reps), percentile_interval(0.5, reps))
    entry = ledger.add_bootstrap("d", "c", "m", result, seed=1, n_cells=10, n_groups=5, nota="a")
    assert entry.extra["bca_low"] == pytest.approx(result.bca.low)
    assert entry.key == "d|c|m"
    with pytest.raises(ValueError):
        ledger.add(Entry("d", "c", "m", 1.0))
    ledger.add_value("d", "c", "nan", float("nan"))
    ledger.tables["array"] = np.arange(3)
    source = tmp_path / "insumo.txt"
    source.write_text("abc", encoding="utf-8")
    ledger.add_input(source)
    data = json.loads(ledger.write(tmp_path).read_text(encoding="utf-8"))
    assert data["tables"]["array"] == [0, 1, 2]
    assert next(e for e in data["entries"] if e["metric"] == "nan")["value"] is None
    assert data["inputs"]["insumo.txt"] == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert {"python", "numpy", "torch"} <= set(data["environment"])


def test_git_helpers_degrade_gracefully(tmp_path):
    outside = tmp_path / "fora"
    outside.mkdir()
    assert ledger_module.git_commit(outside / "inexistente") == "unknown"
    assert ledger_module.git_dirty(outside / "inexistente") is True
    assert len(ledger_module.git_commit()) == 40


def test_canonical_splits_have_expected_sizes_and_no_val_test_overlap():
    splits = {name: load_split(name) for name in SPLIT_NAMES}
    assert [len(splits[n]) for n in SPLIT_NAMES] == [3169, 705, 1092]
    assert shared_groups(splits["val"], splits["test"], "herlev") == set()
    assert shared_groups(splits["train"], splits["val"], "sipakmed") == set()
    recorded = load_recorded_split("test")
    assert [r.cell_id for r in splits["test"]] == list(recorded.cell_ids)


def test_settings_from_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("CERVICALASSIST_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("CERVICALASSIST_CORS_ORIGINS", "http://a.test, http://b.test")
    monkeypatch.setenv("CERVICALASSIST_STORE_UPLOADS", "nao")
    monkeypatch.setenv("CERVICALASSIST_MANIFEST", str(tmp_path / "m.json"))
    monkeypatch.setenv("CERVICALASSIST_POLICY", str(tmp_path / "p.yaml"))
    settings = Settings.from_env()
    assert settings.data_dir == tmp_path
    assert settings.cors_origins == ("http://a.test", "http://b.test")
    assert settings.store_uploads is False
    assert settings.manifest_path == tmp_path / "m.json"
    assert settings.resolved_database_url.endswith("cervicalassist.sqlite3")


def test_batch_predictor_matches_engine(synthetic_manifest_path, synthetic_engine, tmp_path):
    from cervicalassist.evaluation.batch_inference import BatchPredictor, set_deterministic

    set_deterministic(1)
    rng = np.random.default_rng(0)
    paths = []
    for i in range(3):
        path = tmp_path / f"c{i}.png"
        Image.fromarray(rng.integers(0, 255, (80, 100, 3), dtype=np.uint8)).save(path)
        paths.append(path)
    predictor = BatchPredictor("cpu", synthetic_manifest_path)
    probs = predictor.predict(paths, ["external"] * 3, batch_size=2)
    assert set(probs) == {"resnet50", "efficientnet", "vit"}
    expected = synthetic_engine.predict(paths[0].read_bytes(), generate_xai=False)["base_models"]["resnet50"]
    assert probs["resnet50"][0].tolist() == pytest.approx(
        [expected["probabilities"][c] for c in ("HSIL", "LSIL", "NILM")], abs=1e-5
    )
