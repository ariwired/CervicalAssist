"""Critérios do modelo 2 calculados na validação: AUPRC macro e limiar de HSIL."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score

HSIL, LSIL, NILM = 0, 1, 2


def macro_auprc(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Média das AUPRC uma contra as demais das classes presentes."""
    values = [
        average_precision_score(y_true == k, probs[:, k])
        for k in range(probs.shape[1])
        if (y_true == k).any() and (y_true != k).any()
    ]
    return float(np.mean(values)) if values else float("nan")


def hsil_threshold_for_sensitivity(y_true: np.ndarray, p_hsil: np.ndarray, target: float) -> float:
    """Maior limiar t com sensibilidade para HSIL >= target quando HSIL é previsto se P(HSIL) >= t."""
    scores = np.sort(p_hsil[y_true == HSIL])[::-1]
    if scores.size == 0:
        raise ValueError("nenhuma célula HSIL para escolher o limiar")
    k = int(np.ceil(target * scores.size))
    return float(scores[k - 1])


def predict_with_threshold(probs: np.ndarray, threshold: float) -> np.ndarray:
    """HSIL se P(HSIL) >= limiar; senão a mais provável entre LSIL e NILM."""
    rest = np.where(probs[:, LSIL] >= probs[:, NILM], LSIL, NILM)
    return np.where(probs[:, HSIL] >= threshold, HSIL, rest)
