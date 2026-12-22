"""Testes do bootstrap por grupo e da decisão de não inferioridade."""

from __future__ import annotations

import numpy as np
import pytest

from cervicalassist.evaluation import hypothesis, metrics, resampling
from cervicalassist.evaluation.resampling import ClusterDesign


def test_design_rejects_group_in_two_strata():
    with pytest.raises(ValueError):
        ClusterDesign.from_labels(["a", "a"], ["x", "y"])


def test_stratified_draw_keeps_stratum_sizes():
    groups = ["a", "a", "b", "c", "c", "d", "e"]
    strata = ["x", "x", "x", "y", "y", "y", "y"]
    design = ClusterDesign.from_labels(groups, strata)
    counts = resampling.group_counts(design, 500, seed=1)
    in_x = design.stratum_of_group == design.stratum_labels.index("x")
    assert (counts[:, in_x].sum(axis=1) == in_x.sum()).all()
    assert (counts[:, ~in_x].sum(axis=1) == (~in_x).sum()).all()


def test_same_seed_same_replicates():
    design = ClusterDesign.from_labels([f"g{i % 7}" for i in range(50)])
    assert (resampling.group_counts(design, 100, 3) == resampling.group_counts(design, 100, 3)).all()
    assert not (resampling.group_counts(design, 100, 3) == resampling.group_counts(design, 100, 4)).all()


def test_single_class_resample_is_undefined_not_error():
    y_true = np.array([2, 2, 2, 2, 0])
    y_pred = np.array([2, 2, 2, 2, 0])
    design = ClusterDesign.from_labels(["a", "b", "c", "d", "e"])
    counts = resampling.group_counts(design, 400, seed=0)
    features = resampling.aggregate_by_group(metrics.pair_features(y_true, y_pred), design)
    result = resampling.bootstrap_statistic(lambda s: metrics.recall_of(0)(metrics.as_matrix(s)), features, counts)
    assert result.percentile.n_undefined > 0
    assert result.percentile.unstable
    assert result.estimate == 1.0


def test_percentile_interval_covers_known_mean():
    rng = np.random.default_rng(0)
    values = rng.normal(10.0, 2.0, 400)
    design = ClusterDesign.from_labels([str(i) for i in range(400)])
    counts = resampling.group_counts(design, 2000, seed=5)
    features = resampling.aggregate_by_group(np.column_stack([np.ones(400), values]), design)
    result = resampling.bootstrap_statistic(lambda s: s[..., 1] / s[..., 0], features, counts)
    standard_error = values.std(ddof=1) / np.sqrt(400)
    assert result.percentile.low == pytest.approx(values.mean() - 1.96 * standard_error, abs=0.03)
    assert result.percentile.high == pytest.approx(values.mean() + 1.96 * standard_error, abs=0.03)
    assert result.bca.low == pytest.approx(result.percentile.low, abs=0.03)


def test_clustering_widens_interval():
    rng = np.random.default_rng(1)
    group_effect = np.repeat(rng.normal(0, 1, 40), 10)
    values = group_effect + rng.normal(0, 0.2, 400)
    features = np.column_stack([np.ones(400), values])

    def width(design: ClusterDesign) -> float:
        counts = resampling.group_counts(design, 2000, seed=2)
        r = resampling.bootstrap_statistic(
            lambda s: s[..., 1] / s[..., 0], resampling.aggregate_by_group(features, design), counts
        )
        return r.percentile.high - r.percentile.low

    by_cell = width(ClusterDesign.from_labels([str(i) for i in range(400)]))
    by_group = width(ClusterDesign.from_labels([str(i // 10) for i in range(400)]))
    assert by_group > 2 * by_cell


def test_non_inferiority_decision():
    reps = np.linspace(-0.04, 0.06, 1001)
    result = resampling.BootstrapResult(
        0.01,
        reps,
        resampling.percentile_interval(0.01, reps),
        resampling.percentile_interval(0.01, reps),
    )
    decision = hypothesis.non_inferiority(result, margin=0.05)
    assert decision.lower_bound == pytest.approx(-0.035)
    assert decision.non_inferior and not decision.superior
    assert not hypothesis.non_inferiority(result, margin=0.03).non_inferior


def test_independent_difference():
    a = np.full(100, 0.9)
    b = np.full(100, 0.7)
    ra = resampling.BootstrapResult(
        0.9, a, resampling.percentile_interval(0.9, a), resampling.percentile_interval(0.9, a)
    )
    rb = resampling.BootstrapResult(
        0.7, b, resampling.percentile_interval(0.7, b), resampling.percentile_interval(0.7, b)
    )
    diff = resampling.independent_difference(ra, rb)
    assert diff.estimate == pytest.approx(0.2)
    assert diff.percentile.low == pytest.approx(0.2)


def test_subset_design_keeps_strata():
    design = ClusterDesign.from_labels(["a", "a", "b", "c"], ["x", "x", "x", "y"])
    sub = design.subset([True, False, False, True])
    assert sub.n_groups == 2 and sub.n_cells == 2
    assert set(sub.stratum_labels) == {"x", "y"}
