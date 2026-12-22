"""Testes da política de fila e da escolha do limiar de HSIL."""

from __future__ import annotations

import numpy as np
import pytest

from cervicalassist.triage.policy import (
    INCONCLUSIVE,
    PRIORITY,
    PRIORITY_ORDER,
    ROUTINE,
    RULE_BASE_HSIL_DISAGREEMENT,
    RULE_HIGH_ENTROPY,
    RULE_HSIL_THRESHOLD,
    RULE_NO_AGREEMENT,
    RULE_NONE,
    TriagePolicy,
    select_hsil_threshold,
)

POLICY = TriagePolicy(hsil_threshold=0.30, entropy_threshold=0.80, version="test")


@pytest.mark.parametrize(
    ("probs", "votes", "priority", "rule"),
    [
        ([0.50, 0.30, 0.20], [0, 0, 0], PRIORITY, RULE_HSIL_THRESHOLD),
        ([0.30, 0.10, 0.60], [2, 2, 2], PRIORITY, RULE_HSIL_THRESHOLD),
        ([0.10, 0.10, 0.80], [0, 2, 2], PRIORITY, RULE_BASE_HSIL_DISAGREEMENT),
        ([0.10, 0.45, 0.45], [1, 1, 2], INCONCLUSIVE, RULE_HIGH_ENTROPY),
        ([0.02, 0.08, 0.90], [1, 1, 2], ROUTINE, RULE_NONE),
        ([0.02, 0.08, 0.90], [2, 2, 2], ROUTINE, RULE_NONE),
        ([0.20, 0.10, 0.70], [0, 1, 2], PRIORITY, RULE_BASE_HSIL_DISAGREEMENT),
    ],
)
def test_decision_table(probs, votes, priority, rule):
    decision = POLICY.decide(probs, votes)
    assert decision.priority == priority
    assert decision.rule == rule


def test_unanimous_hsil_below_threshold_does_not_trigger_disagreement_rule():
    decision = POLICY.decide([0.29, 0.01, 0.70], [0, 0, 0])
    assert decision.rule != RULE_BASE_HSIL_DISAGREEMENT


def test_three_distinct_votes_without_hsil_signal_would_be_inconclusive():
    policy = TriagePolicy(hsil_threshold=0.99, entropy_threshold=0.99, version="test")
    majority = policy.decide([0.0, 0.5, 0.5], [1, 2, 1])
    assert majority.priority == ROUTINE
    scattered = policy.decide([0.0, 0.5, 0.5], [0, 1, 2])
    assert scattered.priority == PRIORITY
    assert scattered.rule != RULE_NO_AGREEMENT


def test_batch_matches_single():
    rng = np.random.default_rng(0)
    probs = rng.dirichlet([1, 1, 1], 200)
    votes = rng.integers(0, 3, (200, 3))
    priority, _ = POLICY.classify(probs, votes)
    for i in range(200):
        assert POLICY.decide(probs[i], votes[i]).priority == PRIORITY_ORDER[priority[i]]


def test_select_threshold_keeps_target_recall():
    scores = np.arange(1, 101) / 100
    tau = select_hsil_threshold(scores, 0.95)
    assert tau == pytest.approx(0.06)
    assert (scores >= tau).mean() == pytest.approx(0.95)
    assert (scores > tau).mean() < 0.95


def test_select_threshold_with_81_cells_allows_four_misses():
    scores = np.arange(1, 82) / 100
    tau = select_hsil_threshold(scores, 0.95)
    assert (scores >= tau).sum() == 77
