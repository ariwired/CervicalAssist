"""Testes das análises da avaliação externa em dados sintéticos."""

from __future__ import annotations

import importlib.util
import sys

import numpy as np
import pandas as pd
import pytest

from cervicalassist.config.paths import REPO_ROOT
from cervicalassist.evaluation.analysis import EvaluationContext
from cervicalassist.evaluation.cells import CLASSIFIERS
from cervicalassist.evaluation.ledger import Ledger
from cervicalassist.evaluation.metrics import CLASS_NAMES


@pytest.fixture(scope="module")
def script():
    path = REPO_ROOT / "scripts" / "evaluate_external.py"
    spec = importlib.util.spec_from_file_location("evaluate_external", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["evaluate_external"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 600
    classes = ["NILM", "LSIL", "HSIL", "ASC-US", "ASC-H", "SCC"]
    bethesda = rng.choice(classes, n, p=[0.4, 0.15, 0.2, 0.1, 0.1, 0.05])
    data = {
        "cell_key": [f"cric:{i}" for i in range(n)],
        "image_id": rng.integers(0, 40, n),
        "cell_id": np.arange(n),
        "bethesda": bethesda,
        "uses_reflection": rng.integers(0, 2, n),
    }
    for classifier in CLASSIFIERS:
        logits = rng.normal(size=(n, 3))
        for k, label in enumerate(CLASS_NAMES):
            logits[bethesda == label, k] += 1.5
        probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        for k, label in enumerate(CLASS_NAMES):
            data[f"{classifier}_{label}"] = probs[:, k]
    return pd.DataFrame(data)


def test_primary_set_keeps_only_three_classes(script, frame):
    ps = script.primary_set(frame, "cric")
    assert ps.n == int(frame["bethesda"].isin(CLASS_NAMES).sum())
    assert set(ps.probs) == set(CLASSIFIERS)
    assert all(g.startswith("cric:") for g in ps.groups)


def test_h1_entries_are_consistent(script, frame):
    ps = script.primary_set(frame, "cric")
    ledger = Ledger("tmp")
    ctx = EvaluationContext.create(ledger, ps, "cric", seed=1, n_boot=300)
    script.decide_h1(ledger, ctx, "resnet50", 0.05, "cric")
    entries = {e.metric: e for e in ledger.entries}
    diff = entries["h1_diff_sensitivity_HSIL"]
    lower = entries["h1_one_sided_lower_bound_95"].value
    assert diff.ci_level == 0.90
    assert lower == pytest.approx(diff.ci_low)
    assert entries["h1_non_inferior"].value == float(lower > -0.05)
    assert entries["h1_superior"].value == float(lower > 0)


def test_secondary_and_image_level_run(script, frame):
    ledger = Ledger("tmp")
    script.secondary_classes(ledger, frame, seed=1, n_boot=200)
    script.image_level(ledger, frame, threshold=0.4, seed=1, n_boot=200)
    metrics = {(e.dataset, e.metric) for e in ledger.entries}
    assert ("cric:ASC-US", "fraction_predicted_LSIL") in metrics
    assert ("cric:SCC", "fraction_predicted_HSIL") in metrics
    assert ("cric:image:any_abnormal", "n_images_positive") in metrics
    for e in ledger.entries:
        if e.metric.startswith("fraction_"):
            assert 0.0 <= e.value <= 1.0


def test_sensitivity_variant_and_statistic_bootstrap(script, frame):
    ledger = Ledger("tmp")
    ps = script.primary_set(frame[frame["uses_reflection"] == 0], "no_reflection")
    script.sensitivity_variant(ledger, ps, "cric:no_reflection", "resnet50", 0.05, seed=1, n_boot=200)
    assert any(e.metric == "h1_non_inferior" for e in ledger.entries)
    result = script.statistic_bootstrap(ps, "stacking", "f1_macro", seed=1, n_boot=200)
    assert result.percentile.low <= result.estimate <= result.percentile.high


def test_h2_differences_have_expected_sign_fields(script, frame):
    ledger = Ledger("tmp")
    protocol = {
        "statistics": {"seed": 1, "internal_seed_for_h2": 2},
        "hypotheses": {"h2": {"metrics": ["sensitivity_HSIL", "f1_macro", "balanced_accuracy"]}},
    }
    script.decide_h2(ledger, script.primary_set(frame, "cric"), protocol, 200)
    by_key = {e.key: e for e in ledger.entries}
    diff = by_key["test:herlev-minus-cric|stacking|h2_diff_sensitivity_HSIL"]
    assert diff.value == pytest.approx(diff.extra["internal_value"] - diff.extra["external_value"])
    confirmed = by_key["test:herlev-minus-cric|stacking|h2_confirmed_sensitivity_HSIL"]
    assert confirmed.value == float(diff.ci_low > 0)
    assert "test-minus-cric|vit|h2_diff_accuracy" in by_key
    assert "test-minus-cric|vit|h2_confirmed_accuracy" not in by_key
