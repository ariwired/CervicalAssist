"""Métricas de classificação, bootstrap agrupado, McNemar e correção de Holm.

Todas as funções são puras: recebem arrays e devolvem números ou
dicionários, sem ler nem gravar arquivos.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
from scipy.stats import binom, chi2
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support


def classification_metrics(y_true: Sequence[str], y_pred: Sequence[str], classes: Sequence[str]) -> dict:
    """Métricas descritivas de um classificador.

    Args:
        y_true: Rótulos de referência.
        y_pred: Rótulos previstos.
        classes: Ordem das classes nas saídas.

    Returns:
        Dicionário com ``n``, ``accuracy``, ``macro_f1``, ``per_class``
        (precisão, sensibilidade, F1 e suporte por classe),
        ``confusion_matrix`` (linhas = referência, colunas = previsto) e,
        quando ``HSIL`` e ``NILM`` existem, ``hsil_as_nilm``.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = list(classes)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    out = {
        "n": int(len(y_true)),
        "accuracy": float(np.mean(y_true == y_pred)) if len(y_true) else float("nan"),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "per_class": {
            c: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, c in enumerate(labels)
        },
        "confusion_matrix": cm.tolist(),
    }
    if "HSIL" in labels and "NILM" in labels:
        out["hsil_as_nilm"] = int(cm[labels.index("HSIL"), labels.index("NILM")])
    return out


def class_recall(y_true: np.ndarray, y_pred: np.ndarray, cls: str) -> float | None:
    """Sensibilidade para ``cls``; ``None`` se não houver amostras da classe."""
    mask = y_true == cls
    if not mask.any():
        return None
    return float(np.mean(y_pred[mask] == cls))


def grouped_bootstrap_ci(
    statistic: Callable[[np.ndarray], float | None],
    groups: Sequence,
    n_iterations: int = 2000,
    seed: int = 42,
    level: float = 0.95,
) -> tuple[float, float, int]:
    """Intervalo de confiança por bootstrap percentil reamostrando grupos.

    Amostras do mesmo grupo (por exemplo, células de uma mesma imagem) não
    são independentes. Reamostrar grupos inteiros, com reposição, preserva a
    correlação intra-grupo; reamostrar células isoladas tende a produzir
    intervalos estreitos demais.

    Args:
        statistic: Função que recebe índices de amostras (com repetição) e
            devolve a estatística, ou ``None`` para descartar a réplica (por
            exemplo, réplica sem nenhuma amostra da classe de interesse).
        groups: Identificador de grupo de cada amostra.
        n_iterations: Número de réplicas.
        seed: Semente do gerador.
        level: Nível de confiança.

    Returns:
        ``(limite inferior, limite superior, réplicas válidas)``. Os limites
        são ``nan`` se nenhuma réplica for válida.
    """
    groups = np.asarray(groups)
    unique, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(len(unique))]
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_iterations):
        chosen = rng.integers(0, len(unique), size=len(unique))
        idx = np.concatenate([members[g] for g in chosen])
        value = statistic(idx)
        if value is not None and np.isfinite(value):
            values.append(value)
    if not values:
        return float("nan"), float("nan"), 0
    alpha = (1 - level) / 2
    low, high = np.percentile(values, [100 * alpha, 100 * (1 - alpha)])
    return float(low), float(high), len(values)


def mcnemar(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> dict:
    """Teste de McNemar para dois classificadores avaliados nas mesmas amostras.

    Reporta duas variantes: qui-quadrado com correção de continuidade (a
    usada na IC, mantida para comparabilidade) e o teste exato binomial,
    preferível quando ``n01 + n10`` é pequeno.

    Args:
        correct_a: Acerto do classificador A em cada amostra.
        correct_b: Acerto do classificador B em cada amostra.

    Returns:
        ``n01`` (só A acerta), ``n10`` (só B acerta), ``statistic``,
        ``p_chi2_cc`` e ``p_exact``.
    """
    a, b = np.asarray(correct_a, dtype=bool), np.asarray(correct_b, dtype=bool)
    n01 = int(np.sum(a & ~b))
    n10 = int(np.sum(~a & b))
    discordant = n01 + n10
    if discordant == 0:
        return {"n01": 0, "n10": 0, "statistic": 0.0, "p_chi2_cc": 1.0, "p_exact": 1.0}
    statistic = (abs(n01 - n10) - 1) ** 2 / discordant
    p_exact = min(1.0, 2 * binom.cdf(min(n01, n10), discordant, 0.5))
    return {
        "n01": n01,
        "n10": n10,
        "statistic": float(statistic),
        "p_chi2_cc": float(chi2.sf(statistic, df=1)),
        "p_exact": float(p_exact),
    }


def holm(pvalues: Sequence[float]) -> list[float]:
    """Correção de Holm-Bonferroni para comparações múltiplas.

    Args:
        pvalues: p-valores brutos, em qualquer ordem.

    Returns:
        p-valores ajustados, na mesma ordem da entrada, monotônicos e
        limitados a 1.
    """
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist()
