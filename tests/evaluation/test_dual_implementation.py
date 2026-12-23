"""Compara as métricas principais com a segunda implementação em dados sintéticos."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from cervicalassist.evaluation import agreement, calibration, hypothesis, metrics, reference, resampling, selective
from cervicalassist.evaluation.resampling import ClusterDesign

TIGHT = 1e-12


def synthetic(seed: int = 0, n: int = 400, n_groups: int = 60):
    rng = np.random.default_rng(seed)
    y_true = rng.integers(0, 3, n)
    logits = rng.normal(size=(n, 3))
    logits[np.arange(n), y_true] += 1.2
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    groups = [f"g{v}" for v in rng.integers(0, n_groups, n)]
    strata = ["s0" if int(g[1:]) % 2 == 0 else "s1" for g in groups]
    return y_true, probs, groups, strata


def test_confusion_and_class_metrics_match_sklearn():
    y_true, probs, _, _ = synthetic()
    y_pred = metrics.predicted_labels(probs)
    cm = metrics.confusion_matrix(y_true, y_pred)
    assert (cm == reference.confusion_matrix(y_true, y_pred)).all()
    ours = metrics.per_class_metrics(cm)
    theirs = reference.per_class(y_true, y_pred)
    for name in ours:
        assert np.allclose(ours[name], theirs[name], atol=TIGHT, rtol=0)
    assert float(metrics.accuracy(cm)) == pytest.approx(reference.accuracy(y_true, y_pred), abs=TIGHT)
    assert float(metrics.balanced_accuracy(cm)) == pytest.approx(reference.balanced_accuracy(y_true, y_pred), abs=TIGHT)
    assert float(metrics.f1_macro(cm)) == pytest.approx(reference.f1_macro(y_true, y_pred), abs=TIGHT)
    assert float(metrics.f1_weighted(cm)) == pytest.approx(reference.f1_weighted(y_true, y_pred), abs=TIGHT)
    assert float(metrics.mcc(cm)) == pytest.approx(reference.mcc(y_true, y_pred), abs=TIGHT)


def test_auroc_and_auprc_match_own_integration():
    y_true, probs, _, _ = synthetic(1)
    rounded = np.round(probs, 2)
    for p in (probs, rounded):
        for k in range(3):
            assert metrics.auroc_binary(y_true == k, p[:, k]) == pytest.approx(
                reference.auroc_trapezoid(y_true == k, p[:, k]), abs=1e-9
            )
            assert metrics.auprc_binary(y_true == k, p[:, k]) == pytest.approx(
                reference.average_precision_steps(y_true == k, p[:, k]), abs=1e-9
            )


def test_kappas_match_between_implementations():
    y_true, probs, _, _ = synthetic(2)
    y_pred = metrics.predicted_labels(probs)
    cm = metrics.confusion_matrix(y_true, y_pred)
    for kind, quadratic in (("unweighted", False), ("quadratic", True)):
        ours = float(agreement.kappa_from_matrix(cm, kind))
        assert ours == pytest.approx(agreement.cohen_kappa(y_true, y_pred, kind), abs=TIGHT)
        assert ours == pytest.approx(reference.kappa_formula(y_true, y_pred, quadratic), abs=TIGHT)


def test_fleiss_matches_statsmodels_and_formula():
    rng = np.random.default_rng(4)
    base = rng.integers(0, 3, 300)
    ratings = np.stack([np.where(rng.random(300) < 0.8, base, rng.integers(0, 3, 300)) for _ in range(3)], axis=1)
    ours = float(agreement.fleiss_from_sums(agreement.fleiss_features(ratings).sum(axis=0)))
    assert ours == pytest.approx(agreement.fleiss_kappa(ratings), abs=TIGHT)
    assert ours == pytest.approx(reference.fleiss_formula(ratings), abs=TIGHT)


@given(st.integers(0, 60), st.integers(0, 60))
def test_mcnemar_exact_matches_binomial(only_a: int, only_b: int):
    assert hypothesis.mcnemar_exact(only_a, only_b) == pytest.approx(
        reference.mcnemar_binomial(only_a, only_b), abs=TIGHT
    )


def test_mcnemar_clustered_matches_loop():
    y_true, probs, groups, _ = synthetic(5)
    rng = np.random.default_rng(5)
    a = metrics.predicted_labels(probs) == y_true
    b = np.where(rng.random(y_true.shape[0]) < 0.25, ~a, a)
    ours = hypothesis.mcnemar_clustered(a, b, ClusterDesign.from_labels(groups))
    stat, p = reference.mcnemar_clustered_loop(a, b, groups)
    assert ours.statistic == pytest.approx(stat, abs=1e-9)
    assert ours.p_value == pytest.approx(p, abs=1e-9)


@given(st.lists(st.floats(0.0, 1.0), min_size=1, max_size=12))
def test_holm_matches_manual(p_values: list[float]):
    assert np.allclose(hypothesis.holm(p_values), reference.holm_manual(p_values), atol=TIGHT, rtol=0)


@given(st.integers(1, 500).flatmap(lambda n: st.tuples(st.integers(0, n), st.just(n))))
def test_wilson_matches_formula(pair: tuple[int, int]):
    successes, n = pair
    ours = hypothesis.wilson_interval(successes, n)
    theirs = reference.wilson_formula(successes, n)
    assert ours == pytest.approx(theirs, abs=TIGHT)


def test_brier_and_ece_match_loops():
    y_true, probs, _, _ = synthetic(6)
    assert calibration.brier_score(y_true, probs) == pytest.approx(reference.brier_loop(y_true, probs), abs=TIGHT)
    conf, hit = calibration.top_label(y_true, probs)
    for edges in (calibration.equal_width_edges(), calibration.equal_frequency_edges(conf)):
        ours = float(calibration.ece_from_sums(calibration.bin_features(conf, hit, edges).sum(axis=0)))
        assert ours == pytest.approx(reference.ece_loop(conf, hit, edges), abs=TIGHT)


def test_aurc_matches_loop():
    y_true, probs, _, _ = synthetic(7)
    error = (metrics.predicted_labels(probs) != y_true).astype(float)
    for uncertainty in (selective.normalized_entropy(probs), np.round(selective.normalized_entropy(probs), 1)):
        assert selective.risk_coverage(uncertainty, error).aurc == pytest.approx(
            reference.aurc_loop(uncertainty, error), abs=TIGHT
        )


def test_bootstrap_vectorized_matches_loop_for_confusion_statistics():
    y_true, probs, groups, strata = synthetic(8)
    y_pred = metrics.predicted_labels(probs)
    design = ClusterDesign.from_labels(groups, strata)
    indices = resampling.draw_group_indices(design, 200, seed=11)
    counts = resampling.counts_from_indices(design, indices)
    features = resampling.aggregate_by_group(metrics.pair_features(y_true, y_pred), design)

    cases = {
        "recall_hsil": (
            lambda s: metrics.recall_of(0)(metrics.as_matrix(s)),
            lambda idx: float(reference.per_class(y_true[idx], y_pred[idx])["sensitivity"][0]),
        ),
        "f1_macro": (
            lambda s: metrics.f1_macro(metrics.as_matrix(s)),
            lambda idx: reference.f1_macro(y_true[idx], y_pred[idx]),
        ),
        "kappa_quadratic": (
            lambda s: agreement.kappa_from_matrix(metrics.as_matrix(s), "quadratic"),
            lambda idx: reference.kappa_formula(y_true[idx], y_pred[idx], True),
        ),
    }
    for vectorized, loop in cases.values():
        result = resampling.bootstrap_statistic(vectorized, features, counts)
        expected = reference.bootstrap_loop(loop, design, indices)
        assert np.allclose(result.replicates, expected, atol=TIGHT, rtol=0, equal_nan=True)


def test_bootstrap_ranked_matches_loop():
    y_true, probs, groups, strata = synthetic(9, n=250, n_groups=40)
    design = ClusterDesign.from_labels(groups, strata)
    indices = resampling.draw_group_indices(design, 120, seed=5)
    counts = resampling.counts_from_indices(design, indices)
    positive = y_true == 0
    score = np.round(probs[:, 0], 2)
    ranked = resampling.ranked_levels(score, np.column_stack([positive, ~positive]), design)

    auroc = resampling.bootstrap_ranked(resampling.auroc_from_levels, ranked, counts)
    expected = reference.bootstrap_loop(
        lambda idx: reference.auroc_trapezoid(positive[idx], score[idx]), design, indices
    )
    assert np.allclose(auroc.replicates, expected, atol=1e-9, rtol=0, equal_nan=True)
    assert auroc.estimate == pytest.approx(metrics.auroc_binary(positive, score), abs=1e-9)

    ap = resampling.bootstrap_ranked(resampling.average_precision_from_levels, ranked, counts)
    expected = reference.bootstrap_loop(
        lambda idx: reference.average_precision_steps(positive[idx], score[idx]), design, indices
    )
    assert np.allclose(ap.replicates, expected, atol=1e-9, rtol=0, equal_nan=True)
    assert ap.estimate == pytest.approx(metrics.auprc_binary(positive, score), abs=1e-9)

    error = (metrics.predicted_labels(probs) != y_true).astype(float)
    uncertainty = np.round(selective.normalized_entropy(probs), 2)
    ranked_u = resampling.ranked_levels(uncertainty, np.column_stack([np.ones_like(error), error]), design)
    aurc = resampling.bootstrap_ranked(resampling.aurc_from_levels, ranked_u, counts)
    expected = reference.bootstrap_loop(lambda idx: reference.aurc_loop(uncertainty[idx], error[idx]), design, indices)
    assert np.allclose(aurc.replicates, expected, atol=1e-9, rtol=0, equal_nan=True)


def test_paired_difference_uses_same_resamples():
    y_true, probs, groups, strata = synthetic(10)
    rng = np.random.default_rng(1)
    pred_a = metrics.predicted_labels(probs)
    pred_b = np.where(rng.random(y_true.shape[0]) < 0.2, rng.integers(0, 3, y_true.shape[0]), pred_a)
    design = ClusterDesign.from_labels(groups, strata)
    indices = resampling.draw_group_indices(design, 150, seed=2)
    counts = resampling.counts_from_indices(design, indices)

    def stat(s):
        return metrics.recall_of(0)(metrics.as_matrix(s))

    fa = resampling.aggregate_by_group(metrics.pair_features(y_true, pred_a), design)
    fb = resampling.aggregate_by_group(metrics.pair_features(y_true, pred_b), design)
    diff = resampling.paired_difference(stat, fa, stat, fb, counts)
    expected = reference.bootstrap_loop(
        lambda idx: float(
            reference.per_class(y_true[idx], pred_a[idx])["sensitivity"][0]
            - reference.per_class(y_true[idx], pred_b[idx])["sensitivity"][0]
        ),
        design,
        indices,
    )
    assert np.allclose(diff.replicates, expected, atol=TIGHT, rtol=0, equal_nan=True)


@settings(max_examples=50, deadline=None)
@given(st.integers(0, 10_000))
def test_kappa_bounds_and_permutation_invariance(seed: int):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(5, 80))
    a = rng.integers(0, 3, n)
    b = rng.integers(0, 3, n)
    cm = metrics.confusion_matrix(a, b)
    assert cm.sum() == n
    perm = rng.permutation(n)
    assert (metrics.confusion_matrix(a[perm], b[perm]) == cm).all()
    for kind in ("unweighted", "quadratic"):
        k = float(agreement.kappa_from_matrix(cm, kind))
        assert np.isnan(k) or -1.0 - 1e-12 <= k <= 1.0 + 1e-12
