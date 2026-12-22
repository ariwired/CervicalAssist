"""Calibração das probabilidades: Brier, ECE, curvas de confiabilidade e temperatura."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar

from .metrics import N_CLASSES, FloatArray, IntArray, safe_divide

N_BINS = 15


def equal_width_edges(n_bins: int = N_BINS) -> FloatArray:
    """Limites de faixas de confiança com a mesma largura."""
    return np.linspace(0.0, 1.0, n_bins + 1)


def equal_frequency_edges(values: Any, n_bins: int = N_BINS) -> FloatArray:
    """Limites de faixas com o mesmo número de células; limites repetidos são unidos."""
    v = np.asarray(values, dtype=np.float64)
    edges = np.quantile(v, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0] = 0.0
    edges[-1] = 1.0
    return np.asarray(np.unique(edges), dtype=np.float64)


def assign_bins(values: Any, edges: FloatArray) -> IntArray:
    """Faixa de cada valor; o limite superior pertence à faixa."""
    v = np.asarray(values, dtype=np.float64)
    return np.asarray(np.digitize(v, edges[1:-1], right=True), dtype=np.int64)


def one_hot(y_true: Any, n_classes: int = N_CLASSES) -> FloatArray:
    """Rótulos como vetores com 1 na classe verdadeira."""
    t = np.asarray(y_true, dtype=np.int64)
    out = np.zeros((t.shape[0], n_classes), dtype=np.float64)
    out[np.arange(t.shape[0]), t] = 1.0
    return out


def brier_per_cell(y_true: Any, probs: Any) -> FloatArray:
    """Escore de Brier multiclasse de cada célula."""
    p = np.asarray(probs, dtype=np.float64)
    return np.asarray(((p - one_hot(y_true, p.shape[1])) ** 2).sum(axis=1), dtype=np.float64)


def brier_score(y_true: Any, probs: Any) -> float:
    """Média do escore de Brier."""
    return float(brier_per_cell(y_true, probs).mean())


def bin_features(confidence: Any, hit: Any, edges: FloatArray) -> FloatArray:
    """Atributos por célula cuja soma dá os totais por faixa de confiança.

    Para cada faixa há três colunas: contagem, soma da confiança e soma de
    acertos. O ECE é função dessas somas, de modo que somas ponderadas por
    grupo reproduzem o ECE de qualquer réplica do bootstrap.
    """
    c = np.asarray(confidence, dtype=np.float64)
    h = np.asarray(hit, dtype=np.float64)
    n_bins = edges.shape[0] - 1
    b = assign_bins(c, edges)
    out = np.zeros((c.shape[0], n_bins, 3), dtype=np.float64)
    rows = np.arange(c.shape[0])
    out[rows, b, 0] = 1.0
    out[rows, b, 1] = c
    out[rows, b, 2] = h
    return out.reshape(c.shape[0], n_bins * 3)


def ece_from_sums(sums: Any) -> FloatArray:
    """ECE a partir das somas das colunas de bin_features."""
    s = np.asarray(sums, dtype=np.float64)
    s = s.reshape(*s.shape[:-1], -1, 3)
    count = s[..., 0]
    gap = np.abs(s[..., 2] - s[..., 1])
    return safe_divide(gap.sum(axis=-1), count.sum(axis=-1))


def top_label(y_true: Any, probs: Any) -> tuple[FloatArray, FloatArray]:
    """Confiança da classe mais provável e acerto de cada célula."""
    p = np.asarray(probs, dtype=np.float64)
    t = np.asarray(y_true, dtype=np.int64)
    pred = p.argmax(axis=1)
    return p.max(axis=1), (pred == t).astype(np.float64)


def ece_top_label(y_true: Any, probs: Any, edges: FloatArray | None = None) -> float:
    """ECE da classe mais provável."""
    conf, hit = top_label(y_true, probs)
    e = equal_width_edges() if edges is None else edges
    return float(ece_from_sums(bin_features(conf, hit, e).sum(axis=0)))


def ece_classwise(y_true: Any, probs: Any, edges: FloatArray | None = None) -> float:
    """Média do ECE calculado para cada classe."""
    p = np.asarray(probs, dtype=np.float64)
    y = one_hot(y_true, p.shape[1])
    e = equal_width_edges() if edges is None else edges
    per_class = [float(ece_from_sums(bin_features(p[:, k], y[:, k], e).sum(axis=0))) for k in range(p.shape[1])]
    return float(np.mean(per_class))


@dataclass(frozen=True)
class ReliabilityCurve:
    """Contagem, confiança média e acurácia por faixa."""

    edges: FloatArray
    count: FloatArray
    mean_confidence: FloatArray
    accuracy: FloatArray


def reliability_curve(y_true: Any, probs: Any, edges: FloatArray | None = None) -> ReliabilityCurve:
    """Curva de confiabilidade da classe mais provável."""
    conf, hit = top_label(y_true, probs)
    e = equal_width_edges() if edges is None else edges
    s = bin_features(conf, hit, e).sum(axis=0).reshape(-1, 3)
    return ReliabilityCurve(e, s[:, 0], safe_divide(s[:, 1], s[:, 0]), safe_divide(s[:, 2], s[:, 0]))


def apply_temperature(probs: Any, temperature: float) -> FloatArray:
    """Reescala as probabilidades pela temperatura."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    z = np.log(p) / temperature
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return np.asarray(e / e.sum(axis=1, keepdims=True), dtype=np.float64)


def negative_log_likelihood(y_true: Any, probs: Any) -> float:
    """Média do negativo da log-verossimilhança."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    t = np.asarray(y_true, dtype=np.int64)
    return float(-np.log(p[np.arange(t.shape[0]), t]).mean())


def fit_temperature(y_true: Any, probs: Any, bounds: tuple[float, float] = (0.05, 20.0)) -> float:
    """Temperatura que minimiza a log-verossimilhança negativa.

    Trabalha sobre o logaritmo das probabilidades, que difere dos logits por
    uma constante por célula e portanto produz o mesmo reescalonamento.
    """
    result = minimize_scalar(
        lambda t: negative_log_likelihood(y_true, apply_temperature(probs, float(t))),
        bounds=bounds,
        method="bounded",
        options={"xatol": 1e-6},
    )
    return float(result.x)
