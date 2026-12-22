"""Concordância entre classificadores e com a referência: kappas, PABAK e índices de viés e prevalência."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import cohen_kappa_score
from statsmodels.stats.inter_rater import fleiss_kappa as _sm_fleiss_kappa

from .metrics import N_CLASSES, FloatArray, binary_table, safe_divide


def disagreement_weights(n_classes: int = N_CLASSES, kind: str = "unweighted") -> FloatArray:
    """Pesos de discordância entre classes: 0 ou 1, ou o quadrado da distância entre os índices."""
    idx = np.arange(n_classes, dtype=np.float64)
    diff = np.abs(idx[:, None] - idx[None, :])
    if kind == "unweighted":
        return (diff > 0).astype(np.float64)
    if kind == "quadratic":
        return np.asarray(diff**2, dtype=np.float64)
    raise ValueError(f"unknown weighting: {kind}")


def kappa_from_matrix(cm: Any, kind: str = "unweighted") -> FloatArray:
    """Kappa de Cohen a partir de matrizes de contingência no último par de eixos.

    Usa pesos de discordância; com kind quadratic a distância é o quadrado da
    diferença de índice. A ordem HSIL, LSIL, NILM é monótona, então a distância
    coincide com a da ordem clínica NILM, LSIL, HSIL.
    """
    m = np.asarray(cm, dtype=np.float64)
    w = disagreement_weights(m.shape[-1], kind)
    total = m.sum(axis=(-2, -1))
    rows = m.sum(axis=-1)
    cols = m.sum(axis=-2)
    observed = (m * w).sum(axis=(-2, -1))
    expected = (rows[..., :, None] * cols[..., None, :] * w).sum(axis=(-2, -1))
    return 1.0 - safe_divide(observed * total, expected)


def cohen_kappa(a: Any, b: Any, kind: str = "unweighted") -> float:
    """Kappa de Cohen pelo scikit-learn, usado para conferir a versão vetorizada."""
    weights = None if kind == "unweighted" else kind
    labels = list(range(N_CLASSES))
    return float(cohen_kappa_score(np.asarray(a), np.asarray(b), labels=labels, weights=weights))


def observed_agreement(cm: Any) -> FloatArray:
    """Proporção de concordância na diagonal."""
    m = np.asarray(cm, dtype=np.float64)
    return safe_divide(np.trace(m, axis1=-2, axis2=-1), m.sum(axis=(-2, -1)))


def rating_counts(ratings: Any, n_categories: int = N_CLASSES) -> FloatArray:
    """Número de avaliadores que escolheram cada categoria, por célula."""
    r = np.asarray(ratings, dtype=np.int64)
    out = np.zeros((r.shape[0], n_categories), dtype=np.float64)
    for j in range(r.shape[1]):
        out[np.arange(r.shape[0]), r[:, j]] += 1.0
    return out


def fleiss_features(ratings: Any, n_categories: int = N_CLASSES) -> FloatArray:
    """Atributos por célula cuja soma basta para o kappa de Fleiss."""
    counts = rating_counts(ratings, n_categories)
    m = counts.sum(axis=1)
    agree = ((counts**2).sum(axis=1) - m) / (m * (m - 1))
    return np.column_stack([np.ones(counts.shape[0]), agree, counts / m[:, None]])


def fleiss_from_sums(sums: Any) -> FloatArray:
    """Kappa de Fleiss a partir das somas das colunas de fleiss_features.

    As colunas são: contagem de sujeitos, concordância por sujeito e proporção
    de avaliações por categoria. Somas ponderadas dessas colunas bastam para o
    kappa, o que permite calcular todas as réplicas do bootstrap de uma vez.
    """
    s = np.asarray(sums, dtype=np.float64)
    n = s[..., 0]
    p_bar = safe_divide(s[..., 1], n)
    p_cat = safe_divide(s[..., 2:], n[..., None])
    p_e = (p_cat**2).sum(axis=-1)
    return safe_divide(p_bar - p_e, 1.0 - p_e)


def fleiss_kappa(ratings: Any, n_categories: int = N_CLASSES) -> float:
    """Kappa de Fleiss pelo statsmodels, usado para conferir a versão vetorizada."""
    return float(_sm_fleiss_kappa(rating_counts(ratings, n_categories), method="fleiss"))


def pabak(cm: Any) -> FloatArray:
    """Kappa ajustado para prevalência e viés, na tabela anormal contra NILM."""
    b = binary_table(cm)
    n = b["tp"] + b["fn"] + b["fp"] + b["tn"]
    return 2.0 * safe_divide(b["tp"] + b["tn"], n) - 1.0


def prevalence_index(cm: Any) -> FloatArray:
    """Diferença entre as proporções de anormais e de normais concordantes."""
    b = binary_table(cm)
    n = b["tp"] + b["fn"] + b["fp"] + b["tn"]
    return safe_divide(b["tp"] - b["tn"], n)


def bias_index(cm: Any) -> FloatArray:
    """Diferença entre as proporções de falsos positivos e de falsos negativos."""
    b = binary_table(cm)
    n = b["tp"] + b["fn"] + b["fp"] + b["tn"]
    return safe_divide(b["fp"] - b["fn"], n)


def landis_koch(kappa: float) -> str:
    """Rótulo da escala de Landis e Koch para um kappa."""
    if np.isnan(kappa):
        return "indefinido"
    if kappa < 0:
        return "pobre"
    for limit, label in ((0.20, "leve"), (0.40, "razoável"), (0.60, "moderada"), (0.80, "substancial")):
        if kappa <= limit:
            return label
    return "quase perfeita"
