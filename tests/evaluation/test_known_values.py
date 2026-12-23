"""Confere as métricas contra valores calculados à mão ou publicados."""

from __future__ import annotations

import numpy as np
import pytest

from cervicalassist.evaluation import agreement, calibration, hypothesis, metrics, selective
from cervicalassist.evaluation.resampling import ClusterDesign


def test_confusion_matrix_counts():
    y_true = [0, 0, 0, 1, 1, 2, 2, 2, 2]
    y_pred = [0, 0, 2, 1, 0, 2, 2, 1, 2]
    cm = metrics.confusion_matrix(y_true, y_pred)
    assert cm.tolist() == [[2, 0, 1], [1, 1, 0], [0, 1, 3]]
    assert cm.sum() == 9


def test_per_class_metrics_by_hand():
    cm = np.array([[2, 0, 1], [1, 1, 0], [0, 1, 3]])
    pc = metrics.per_class_metrics(cm)
    assert pc["sensitivity"].tolist() == pytest.approx([2 / 3, 1 / 2, 3 / 4])
    assert pc["specificity"].tolist() == pytest.approx([5 / 6, 6 / 7, 4 / 5])
    assert pc["ppv"].tolist() == pytest.approx([2 / 3, 1 / 2, 3 / 4])
    assert pc["npv"].tolist() == pytest.approx([5 / 6, 6 / 7, 4 / 5])
    assert float(metrics.accuracy(cm)) == pytest.approx(6 / 9)
    assert float(metrics.balanced_accuracy(cm)) == pytest.approx((2 / 3 + 1 / 2 + 3 / 4) / 3)
    assert float(metrics.critical_error_rate(cm)) == pytest.approx(1 / 3)
    assert float(metrics.binary_sensitivity(cm)) == pytest.approx(4 / 5)
    assert float(metrics.binary_specificity(cm)) == pytest.approx(3 / 4)


def test_macro_f1_ignores_unsupported_class():
    cm = np.array([[0, 0, 0], [1, 8, 1], [0, 2, 8]])
    f1_lsil = 2 * 8 / (2 * 8 + 2 + 2)
    f1_nilm = 2 * 8 / (2 * 8 + 1 + 2)
    assert float(metrics.f1_macro(cm)) == pytest.approx((f1_lsil + f1_nilm) / 2)


def test_auroc_and_average_precision_textbook_example():
    positive = np.array([0, 0, 1, 1], dtype=bool)
    score = np.array([0.1, 0.4, 0.35, 0.8])
    assert metrics.auroc_binary(positive, score) == pytest.approx(0.75)
    assert metrics.auprc_binary(positive, score) == pytest.approx(0.8333333333)


def test_cohen_kappa_two_by_two_reference():
    cm = np.array([[20, 5], [10, 15]])
    assert float(agreement.kappa_from_matrix(cm)) == pytest.approx(0.4)


def test_quadratic_kappa_by_hand():
    cm = np.array([[10, 0, 0], [0, 10, 0], [5, 0, 5]], dtype=float)
    n = cm.sum()
    w = np.array([[0, 1, 4], [1, 0, 1], [4, 1, 0]], dtype=float)
    expected_table = np.outer(cm.sum(axis=1), cm.sum(axis=0)) / n
    expected = 1 - (w * cm).sum() / (w * expected_table).sum()
    assert float(agreement.kappa_from_matrix(cm, "quadratic")) == pytest.approx(expected)
    assert float(agreement.kappa_from_matrix(cm, "quadratic")) == pytest.approx(1 - 20 / 40)


def test_fleiss_kappa_published_example():
    table = np.array(
        [
            [0, 0, 0, 0, 14],
            [0, 2, 6, 4, 2],
            [0, 0, 3, 5, 6],
            [0, 3, 9, 2, 0],
            [2, 2, 8, 1, 1],
            [7, 7, 0, 0, 0],
            [3, 2, 6, 3, 0],
            [2, 5, 3, 2, 2],
            [6, 5, 2, 1, 0],
            [0, 2, 2, 3, 7],
        ]
    )
    ratings = np.array([np.repeat(np.arange(5), row) for row in table])
    sums = agreement.fleiss_features(ratings, 5).sum(axis=0)
    assert float(agreement.fleiss_from_sums(sums)) == pytest.approx(0.20993, abs=1e-5)


def test_pabak_and_indices():
    cm = np.array([[30, 5, 5], [5, 30, 5], [4, 6, 10]])
    table = metrics.binary_table(cm)
    assert (table["tp"], table["fn"], table["fp"], table["tn"]) == (70, 10, 10, 10)
    assert float(agreement.pabak(cm)) == pytest.approx(2 * 0.8 - 1)
    assert float(agreement.prevalence_index(cm)) == pytest.approx(0.6)
    assert float(agreement.bias_index(cm)) == pytest.approx(0.0)


def test_brier_by_hand():
    probs = np.array([[1.0, 0.0, 0.0], [0.5, 0.5, 0.0]])
    assert calibration.brier_score([0, 0], probs) == pytest.approx(0.25)


def test_ece_by_hand():
    confidence = np.array([0.9, 0.9, 0.6, 0.6])
    hit = np.array([1.0, 0.0, 1.0, 1.0])
    sums = calibration.bin_features(confidence, hit, calibration.equal_width_edges()).sum(axis=0)
    assert float(calibration.ece_from_sums(sums)) == pytest.approx(0.4)


def test_temperature_identity_and_recovery():
    rng = np.random.default_rng(3)
    logits = rng.normal(size=(4000, 3)) * 2.0
    true_probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    y = np.array([rng.choice(3, p=p) for p in true_probs])
    sharpened = calibration.apply_temperature(true_probs, 0.5)
    assert calibration.apply_temperature(true_probs, 1.0) == pytest.approx(true_probs)
    assert calibration.fit_temperature(y, sharpened) == pytest.approx(2.0, rel=0.1)


def test_mcnemar_exact_by_hand():
    assert hypothesis.mcnemar_exact(1, 9) == pytest.approx(2 * 11 / 1024)
    assert hypothesis.mcnemar_exact(0, 0) == 1.0
    assert hypothesis.mcnemar_exact(5, 5) == pytest.approx(1.0)


def test_mcnemar_clustered_by_hand():
    groups = ["a", "a", "b", "b", "c", "c", "c", "c"]
    correct_a = np.array([1, 1, 1, 0, 0, 1, 1, 1], dtype=bool)
    correct_b = np.array([0, 1, 0, 0, 1, 1, 1, 1], dtype=bool)
    result = hypothesis.mcnemar_clustered(correct_a, correct_b, ClusterDesign.from_labels(groups))
    assert result.statistic == pytest.approx(1.0)
    assert result.p_value == pytest.approx(0.317310507863)
    assert result.n_clusters == 3


def test_mcnemar_clustered_reduces_to_classic_with_singletons():
    rng = np.random.default_rng(0)
    a = rng.random(300) < 0.8
    b = rng.random(300) < 0.7
    design = ClusterDesign.from_labels([str(i) for i in range(300)])
    counts = hypothesis.paired_counts(a, b)
    classic = (counts.only_a - counts.only_b) ** 2 / (counts.only_a + counts.only_b)
    assert hypothesis.mcnemar_clustered(a, b, design).statistic == pytest.approx(classic)


def test_holm_by_hand():
    assert hypothesis.holm([0.01, 0.04, 0.03]).tolist() == pytest.approx([0.03, 0.06, 0.06])


def test_wilson_reference_values():
    low, high = hypothesis.wilson_interval(5, 10)
    assert (low, high) == pytest.approx((0.2366, 0.7634), abs=1e-4)
    low, high = hypothesis.wilson_interval(0, 10)
    assert (low, high) == pytest.approx((0.0, 0.2775), abs=1e-4)


def test_clopper_pearson_reference_values():
    low, high = hypothesis.clopper_pearson(0, 10)
    assert low == 0.0
    assert high == pytest.approx(1 - 0.025 ** (1 / 10))


def test_discordant_ratio():
    result = hypothesis.discordant_ratio(9, 3)
    assert result.ratio == pytest.approx(3.0)
    assert result.low < 3.0 < result.high


def test_normalized_entropy_limits():
    probs = np.array([[1.0, 0.0, 0.0], [1 / 3, 1 / 3, 1 / 3]])
    assert selective.normalized_entropy(probs).tolist() == pytest.approx([0.0, 1.0], abs=1e-9)


def test_agreement_level():
    votes = np.array([[0, 0, 0], [0, 0, 2], [0, 1, 2]])
    assert selective.agreement_level(votes).tolist() == [3, 2, 1]


def test_risk_coverage_by_hand():
    uncertainty = np.array([0.1, 0.2, 0.3, 0.4])
    error = np.array([0, 0, 1, 1])
    curve = selective.risk_coverage(uncertainty, error)
    assert curve.risk.tolist() == pytest.approx([0.0, 0.0, 1 / 3, 0.5])
    assert curve.aurc == pytest.approx((0 + 0 + 1 / 3 + 0.5) / 4)


def test_landis_koch_labels():
    assert agreement.landis_koch(0.85) == "quase perfeita"
    assert agreement.landis_koch(0.5) == "moderada"
