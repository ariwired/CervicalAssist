"""Sinais de incerteza e curva de cobertura e risco."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .metrics import N_CLASSES, FloatArray, IntArray


def normalized_entropy(probs: Any) -> FloatArray:
    """Entropia das probabilidades dividida pelo seu máximo."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    return np.asarray(-(p * np.log(p)).sum(axis=1) / np.log(p.shape[1]), dtype=np.float64)


def agreement_level(base_predictions: Any) -> IntArray:
    """Número de modelos-base que votam na classe mais votada, por célula.

    Com três modelos e três classes os valores possíveis são 3 (unanimidade),
    2 (maioria) e 1 (cada modelo em uma classe).
    """
    r = np.asarray(base_predictions, dtype=np.int64)
    counts = np.stack([(r == k).sum(axis=1) for k in range(N_CLASSES)], axis=1)
    return np.asarray(counts.max(axis=1), dtype=np.int64)


def disagreement_score(base_predictions: Any) -> FloatArray:
    """Número de redes que não votam na classe mais votada."""
    return np.asarray(base_predictions.shape[1] - agreement_level(base_predictions), dtype=np.float64)


@dataclass(frozen=True)
class RiskCoverage:
    """Curva de cobertura e risco e a área sob ela."""

    coverage: FloatArray
    risk: FloatArray
    aurc: float


def risk_coverage(uncertainty: Any, error: Any) -> RiskCoverage:
    """Taxa de erro ao aceitar as células da menos à mais incerta."""
    u = np.asarray(uncertainty, dtype=np.float64)
    e = np.asarray(error, dtype=np.float64)
    levels, inverse = np.unique(u, return_inverse=True)
    weight = np.bincount(inverse, minlength=levels.shape[0]).astype(np.float64)
    errors = np.bincount(inverse, weights=e, minlength=levels.shape[0])
    cum_weight = np.cumsum(weight)
    risk = np.cumsum(errors) / cum_weight
    return RiskCoverage(cum_weight / cum_weight[-1], risk, float((weight * risk).sum() / weight.sum()))


def margin_top2(probs: Any) -> FloatArray:
    """Diferença entre as duas maiores probabilidades."""
    p = np.sort(np.asarray(probs, dtype=np.float64), axis=1)
    return np.asarray(p[:, -1] - p[:, -2], dtype=np.float64)
