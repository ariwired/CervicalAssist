import numpy as np
import pandas as pd
import pytest

from cervicalassist.config import SPLITS_DIR
from cervicalassist.evaluation import (
    bootstrap_table,
    classification_metrics,
    descriptive_metrics,
    disagreement_summary,
    grouped_bootstrap_ci,
    holm,
    mcnemar,
    pairwise_mcnemar,
)

CLASSES = ["HSIL", "LSIL", "NILM"]


def test_holm_matches_hand_computation():
    adjusted = holm([0.0019, 0.0472, 0.1410])
    assert adjusted == pytest.approx([0.0057, 0.0944, 0.1410])


def test_holm_is_monotone_and_capped():
    adjusted = holm([0.04, 0.01, 0.03, 0.9])
    assert adjusted == pytest.approx([0.09, 0.04, 0.09, 0.9])
    assert max(holm([0.6, 0.7])) <= 1.0


def test_mcnemar_reproduces_ic_value():
    correct_a = np.array([True] * 32 + [False] * 46 + [True] * 100)
    correct_b = np.array([False] * 32 + [True] * 46 + [True] * 100)
    res = mcnemar(correct_a, correct_b)
    assert (res["n01"], res["n10"]) == (32, 46)
    assert res["p_chi2_cc"] == pytest.approx(0.14103164052071215)


def test_mcnemar_without_discordance():
    assert mcnemar([True, False], [True, False])["p_exact"] == 1.0


def test_grouped_bootstrap_resamples_whole_groups():
    groups = np.repeat(np.arange(10), 5)
    values = np.repeat(np.arange(10, dtype=float), 5)
    seen = []

    def stat(idx):
        sampled = values[idx]
        seen.append(len(idx))
        return float(sampled.mean())

    low, high, n_valid = grouped_bootstrap_ci(stat, groups, n_iterations=200, seed=1)
    assert n_valid == 200
    assert all(n == 50 for n in seen)
    assert low < 4.5 < high


def test_grouped_bootstrap_is_deterministic():
    groups = np.arange(30) // 3

    def stat(idx):
        return float(np.mean(idx))

    assert grouped_bootstrap_ci(stat, groups, 100, seed=7) == grouped_bootstrap_ci(stat, groups, 100, seed=7)


def test_classification_metrics_counts_hsil_as_nilm():
    m = classification_metrics(["HSIL", "HSIL", "NILM", "LSIL"], ["NILM", "HSIL", "NILM", "LSIL"], CLASSES)
    assert m["hsil_as_nilm"] == 1
    assert m["accuracy"] == pytest.approx(0.75)
    assert m["per_class"]["HSIL"]["recall"] == pytest.approx(0.5)


@pytest.fixture
def toy_predictions():
    rng = np.random.default_rng(0)
    y = rng.choice(CLASSES, size=120)
    df = pd.DataFrame({"y_true": y, "group": np.arange(120) // 4, "origin": np.where(np.arange(120) < 60, "a", "b")})
    for name, noise in (("m1", 0.1), ("m2", 0.3), ("ens", 0.2)):
        flip = rng.random(120) < noise
        df[f"pred_{name}"] = np.where(flip, rng.choice(CLASSES, size=120), y)
    return df


def test_bootstrap_table_point_estimates(toy_predictions):
    table = bootstrap_table(toy_predictions, CLASSES, n_iterations=50, seed=0)
    acc = table[(table.classifier == "m1") & (table.metric == "accuracy")].iloc[0]
    expected = (toy_predictions["pred_m1"] == toy_predictions["y_true"]).mean()
    assert acc.estimate == pytest.approx(expected)
    assert acc.ci_low <= acc.estimate <= acc.ci_high


def test_pairwise_mcnemar_has_all_pairs(toy_predictions):
    out = pairwise_mcnemar(toy_predictions)
    assert len(out) == 3
    assert (out["p_holm"] >= out["p_chi2_cc"]).all()


def test_descriptive_and_disagreement(toy_predictions):
    metrics = descriptive_metrics(toy_predictions, CLASSES, by="origin")
    assert set(metrics) == {"all", "a", "b"}
    summary = disagreement_summary(toy_predictions, ["m1", "m2"], "ens")
    assert summary["unanimous"]["n"] + summary["divergent"]["n"] == 120


@pytest.mark.skipif(not (SPLITS_DIR / "test_split_clahe.csv").is_file(), reason="split canônico ausente")
def test_internal_table_reproduces_historical_numbers(manifest):
    from cervicalassist.evaluation.internal import build_test_table

    df, _ = build_test_table(manifest)
    assert len(df) == 1092
    acc = {c: (df[f"pred_{c}"] == df["y_true"]).mean() for c in ("resnet50", "efficientnet", "vit", "stacking")}
    assert acc == pytest.approx({"resnet50": 0.8736, "efficientnet": 0.8864, "vit": 0.9020, "stacking": 0.8938}, abs=1e-4)
    hsil = df[df.y_true == "HSIL"]
    assert len(hsil) == 147 and (hsil.origin == "herlev").all()
    assert int((hsil.pred_stacking == "NILM").sum()) == 31
