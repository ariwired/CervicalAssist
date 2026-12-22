"""Segunda implementação das métricas, usada nos testes e em verify_results.py.

As contas são feitas em laços ou pelo scikit-learn; dos outros módulos de avaliação
só vêm tipos e constantes.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.stats import binomtest, chi2, norm
from sklearn import metrics as skm

from .metrics import N_CLASSES, FloatArray, IntArray
from .resampling import ClusterDesign


def confusion_matrix(y_true: Any, y_pred: Any) -> IntArray:
    """Matriz de confusão pelo scikit-learn."""
    return np.asarray(skm.confusion_matrix(y_true, y_pred, labels=list(range(N_CLASSES))), dtype=np.int64)


def per_class(y_true: Any, y_pred: Any) -> dict[str, FloatArray]:
    """Métricas por classe a partir das matrizes binárias do scikit-learn."""
    labels = list(range(N_CLASSES))
    mcm = skm.multilabel_confusion_matrix(y_true, y_pred, labels=labels)
    out: dict[str, list[float]] = {"sensitivity": [], "specificity": [], "ppv": [], "npv": [], "f1": []}
    for k in labels:
        tn, fp, fn, tp = (float(v) for v in mcm[k].ravel())
        out["sensitivity"].append(tp / (tp + fn) if tp + fn else math.nan)
        out["specificity"].append(tn / (tn + fp) if tn + fp else math.nan)
        out["ppv"].append(tp / (tp + fp) if tp + fp else math.nan)
        out["npv"].append(tn / (tn + fn) if tn + fn else math.nan)
        out["f1"].append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else math.nan)
    return {k: np.asarray(v, dtype=np.float64) for k, v in out.items()}


def present_labels(y_true: Any) -> list[int]:
    """Classes com ao menos uma célula verdadeira."""
    return sorted(int(v) for v in np.unique(np.asarray(y_true)))


def accuracy(y_true: Any, y_pred: Any) -> float:
    """Acurácia pelo scikit-learn."""
    return float(skm.accuracy_score(y_true, y_pred))


def balanced_accuracy(y_true: Any, y_pred: Any) -> float:
    """Média da sensibilidade das classes presentes."""
    recalls = skm.recall_score(y_true, y_pred, labels=present_labels(y_true), average=None, zero_division=0)
    return float(np.mean(recalls))


def f1_macro(y_true: Any, y_pred: Any) -> float:
    """F1 macro das classes presentes."""
    return float(skm.f1_score(y_true, y_pred, labels=present_labels(y_true), average="macro", zero_division=0))


def f1_weighted(y_true: Any, y_pred: Any) -> float:
    """F1 ponderado das classes presentes."""
    return float(skm.f1_score(y_true, y_pred, labels=present_labels(y_true), average="weighted", zero_division=0))


def mcc(y_true: Any, y_pred: Any) -> float:
    """Correlação de Matthews pelo scikit-learn."""
    return float(skm.matthews_corrcoef(y_true, y_pred))


def auroc_trapezoid(positive: Any, score: Any) -> float:
    """AUROC pela regra do trapézio, limiar a limiar."""
    pos = np.asarray(positive, dtype=bool)
    s = np.asarray(score, dtype=np.float64)
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return math.nan
    thresholds = np.unique(s)[::-1]
    tpr = [0.0]
    fpr = [0.0]
    for th in thresholds:
        sel = s >= th
        tpr.append(float((sel & pos).sum()) / n_pos)
        fpr.append(float((sel & ~pos).sum()) / n_neg)
    area = 0.0
    for i in range(1, len(tpr)):
        area += (fpr[i] - fpr[i - 1]) * (tpr[i] + tpr[i - 1]) / 2.0
    return area


def average_precision_steps(positive: Any, score: Any) -> float:
    """Precisão média, limiar a limiar."""
    pos = np.asarray(positive, dtype=bool)
    s = np.asarray(score, dtype=np.float64)
    n_pos = int(pos.sum())
    if n_pos == 0:
        return math.nan
    total = 0.0
    previous_recall = 0.0
    for th in np.unique(s)[::-1]:
        sel = s >= th
        tp = float((sel & pos).sum())
        recall = tp / n_pos
        total += (recall - previous_recall) * tp / float(sel.sum())
        previous_recall = recall
    return total


def kappa_formula(y_true: Any, y_pred: Any, quadratic: bool = False) -> float:
    """Kappa de Cohen pela definição, simples ou quadrático."""
    cm = confusion_matrix(y_true, y_pred).astype(np.float64)
    n = cm.sum()
    observed = 0.0
    expected = 0.0
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            w = float((i - j) ** 2) if quadratic else float(i != j)
            observed += w * cm[i, j] / n
            expected += w * cm[i, :].sum() * cm[:, j].sum() / (n * n)
    return 1.0 - observed / expected if expected else math.nan


def fleiss_formula(ratings: Any) -> float:
    """Kappa de Fleiss pela definição."""
    r = np.asarray(ratings, dtype=np.int64)
    n_subjects, n_raters = r.shape
    category_totals = [0.0] * N_CLASSES
    agreement = 0.0
    for i in range(n_subjects):
        counts = [int((r[i] == k).sum()) for k in range(N_CLASSES)]
        agreement += (sum(c * c for c in counts) - n_raters) / (n_raters * (n_raters - 1))
        for k in range(N_CLASSES):
            category_totals[k] += counts[k]
    p_bar = agreement / n_subjects
    p_e = sum((t / (n_subjects * n_raters)) ** 2 for t in category_totals)
    return (p_bar - p_e) / (1 - p_e) if p_e != 1 else math.nan


def mcnemar_binomial(only_a: int, only_b: int) -> float:
    """McNemar exato pelo teste binomial."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    return float(binomtest(min(only_a, only_b), n, 0.5, alternative="two-sided").pvalue)


def mcnemar_clustered_loop(correct_a: Any, correct_b: Any, groups: Any) -> tuple[float, float]:
    """McNemar agrupado, grupo a grupo."""
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    g = np.asarray(groups, dtype=object)
    total = 0.0
    total_sq = 0.0
    for label in sorted(set(g.tolist())):
        sel = g == label
        n_k = int(sel.sum())
        b_k = int((a[sel] & ~b[sel]).sum())
        c_k = int((~a[sel] & b[sel]).sum())
        d = (b_k - c_k) / n_k
        total += d
        total_sq += d * d
    if total_sq == 0.0:
        return math.nan, 1.0
    stat = total * total / total_sq
    return stat, float(chi2.sf(stat, 1))


def holm_manual(p_values: Any) -> FloatArray:
    """Ajuste de Holm pela definição."""
    p = [float(v) for v in np.asarray(p_values, dtype=np.float64)]
    m = len(p)
    order = sorted(range(m), key=lambda i: p[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running
    return np.asarray(adjusted, dtype=np.float64)


def wilson_formula(successes: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Intervalo de Wilson pela fórmula."""
    if n == 0:
        return math.nan, math.nan
    z = float(norm.ppf(1 - (1 - level) / 2))
    p = successes / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return center - half, center + half


def brier_loop(y_true: Any, probs: Any) -> float:
    """Escore de Brier, célula a célula."""
    t = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    total = 0.0
    for i in range(t.shape[0]):
        for k in range(p.shape[1]):
            target = 1.0 if t[i] == k else 0.0
            total += (p[i, k] - target) ** 2
    return total / t.shape[0]


def ece_loop(confidence: Any, hit: Any, edges: Any) -> float:
    """ECE, faixa a faixa."""
    c = np.asarray(confidence, dtype=np.float64)
    h = np.asarray(hit, dtype=np.float64)
    e = np.asarray(edges, dtype=np.float64)
    n = c.shape[0]
    total = 0.0
    for b in range(e.shape[0] - 1):
        lo, hi = e[b], e[b + 1]
        last = b == e.shape[0] - 2
        members = [i for i in range(n) if (c[i] > lo or b == 0) and (c[i] <= hi or last)]
        if not members:
            continue
        conf_sum = sum(float(c[i]) for i in members)
        hit_sum = sum(float(h[i]) for i in members)
        total += abs(hit_sum - conf_sum)
    return total / n


def aurc_loop(uncertainty: Any, error: Any) -> float:
    """Área sob a curva de cobertura e risco, célula a célula."""
    u = np.asarray(uncertainty, dtype=np.float64)
    e = np.asarray(error, dtype=np.float64)
    n = u.shape[0]
    total = 0.0
    for i in range(n):
        sel = u <= u[i]
        total += float(e[sel].sum()) / float(sel.sum())
    return total / n


def bootstrap_loop(
    metric: Callable[[IntArray], float],
    design: ClusterDesign,
    indices: list[IntArray],
) -> FloatArray:
    """Bootstrap agrupado em laço explícito, usado para conferir o vetorizado.

    Recebe os mesmos índices de grupo sorteados pela implementação principal,
    monta para cada réplica a lista de células (com repetição) e chama a
    métrica sobre esses índices de célula.
    """
    cells_of_group = [np.flatnonzero(design.group_index == g) for g in range(design.n_groups)]
    n_boot = indices[0].shape[0]
    out = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        picked = [cells_of_group[g] for idx in indices for g in idx[b]]
        out[b] = metric(np.concatenate(picked).astype(np.int64))
    return out
