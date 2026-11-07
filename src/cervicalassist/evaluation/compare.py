"""Comparação pareada de classificadores avaliados nas mesmas amostras.

A entrada é uma tabela com uma linha por amostra e as colunas ``y_true``,
``group`` e ``pred_<classificador>``. A mesma rotina serve ao teste interno
e à base externa, o que garante que os dois relatórios usem exatamente as
mesmas definições de métrica.
"""

from __future__ import annotations

from itertools import combinations
from typing import Sequence

import numpy as np
import pandas as pd

from .stats import classification_metrics, grouped_bootstrap_ci, holm, mcnemar

PRED_PREFIX = "pred_"


def classifier_columns(df: pd.DataFrame) -> list[str]:
    """Nomes dos classificadores presentes, na ordem das colunas."""
    return [c[len(PRED_PREFIX):] for c in df.columns if c.startswith(PRED_PREFIX)]


def _codes(values: np.ndarray, classes: Sequence[str]) -> np.ndarray:
    lookup = {c: i for i, c in enumerate(classes)}
    return np.array([lookup.get(v, -1) for v in values])


def _fast_scores(t: np.ndarray, p: np.ndarray, k: int) -> dict:
    cm = np.zeros((k, k), dtype=np.int64)
    valid = (t >= 0) & (p >= 0)
    np.add.at(cm, (t[valid], p[valid]), 1)
    support, predicted, tp = cm.sum(1), cm.sum(0), np.diag(cm)
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = np.where(support > 0, tp / support, np.nan)
        precision = np.where(predicted > 0, tp / predicted, 0.0)
        f1 = np.where(precision + np.nan_to_num(recall) > 0,
                      2 * precision * np.nan_to_num(recall) / (precision + np.nan_to_num(recall)), 0.0)
    return {"accuracy": float(tp.sum() / max(len(t), 1)), "macro_f1": float(f1.mean()), "recall": recall}


def bootstrap_table(
    df: pd.DataFrame,
    classes: Sequence[str],
    n_iterations: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    """Estimativas pontuais e IC95% agrupados para cada classificador.

    Métricas: acurácia, F1 macro e sensibilidade por classe. Todas as
    réplicas usam a mesma sequência de grupos sorteados (mesma semente) para
    todos os classificadores, mantendo o pareamento.

    Args:
        df: Tabela de predições.
        classes: Ordem canônica das classes.
        n_iterations: Réplicas de bootstrap.
        seed: Semente.

    Returns:
        Uma linha por classificador × métrica, com ``estimate``,
        ``ci_low``, ``ci_high`` e ``n_valid_replicates``.
    """
    k = len(classes)
    t = _codes(df["y_true"].to_numpy(), classes)
    rows = []
    for clf in classifier_columns(df):
        p = _codes(df[PRED_PREFIX + clf].to_numpy(), classes)
        full = _fast_scores(t, p, k)
        metrics = {"accuracy": lambda s: s["accuracy"], "macro_f1": lambda s: s["macro_f1"]}
        for i, c in enumerate(classes):
            metrics[f"recall_{c}"] = lambda s, i=i: None if np.isnan(s["recall"][i]) else float(s["recall"][i])
        for name, getter in metrics.items():
            low, high, n_valid = grouped_bootstrap_ci(
                lambda idx: getter(_fast_scores(t[idx], p[idx], k)),
                df["group"].to_numpy(),
                n_iterations=n_iterations,
                seed=seed,
            )
            rows.append({
                "classifier": clf,
                "metric": name,
                "estimate": getter(full),
                "ci_low": low,
                "ci_high": high,
                "n_valid_replicates": n_valid,
            })
    return pd.DataFrame(rows)


def descriptive_metrics(df: pd.DataFrame, classes: Sequence[str], by: str | None = None) -> dict:
    """Métricas completas por classificador, opcionalmente estratificadas.

    Args:
        df: Tabela de predições.
        classes: Ordem canônica das classes.
        by: Coluna de estratificação (por exemplo ``origin``); ``None``
            calcula apenas o agregado.

    Returns:
        ``{estrato: {classificador: métricas}}``, com o estrato ``"all"``
        sempre presente.
    """
    strata = {"all": df}
    if by is not None:
        strata.update({str(k): g for k, g in df.groupby(by)})
    return {
        name: {
            clf: classification_metrics(sub["y_true"], sub[PRED_PREFIX + clf], classes)
            for clf in classifier_columns(df)
        }
        for name, sub in strata.items()
    }


def pairwise_mcnemar(df: pd.DataFrame, p_column: str = "p_chi2_cc") -> pd.DataFrame:
    """McNemar para todos os pares de classificadores, com correção de Holm.

    Args:
        df: Tabela de predições.
        p_column: Variante corrigida por Holm (``p_chi2_cc`` ou ``p_exact``).

    Returns:
        Uma linha por par com ``n01``, ``n10``, os p-valores brutos das duas
        variantes e ``p_holm``.
    """
    y = df["y_true"].to_numpy()
    rows = []
    for a, b in combinations(classifier_columns(df), 2):
        res = mcnemar(df[PRED_PREFIX + a].to_numpy() == y, df[PRED_PREFIX + b].to_numpy() == y)
        rows.append({"classifier_a": a, "classifier_b": b, **res})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_holm"] = holm(out[p_column].tolist())
        out["holm_applied_to"] = p_column
    return out


def disagreement_summary(df: pd.DataFrame, base: Sequence[str], ensemble: str) -> dict:
    """Desempenho do ensemble quando os modelos-base concordam ou divergem.

    Args:
        df: Tabela de predições.
        base: Nomes dos modelos-base.
        ensemble: Nome do classificador combinado.

    Returns:
        Contagem e acurácia do ensemble nos subconjuntos unânime e divergente.
    """
    preds = df[[PRED_PREFIX + b for b in base]].to_numpy()
    divergent = (preds != preds[:, [0]]).any(axis=1)
    correct = df[PRED_PREFIX + ensemble].to_numpy() == df["y_true"].to_numpy()
    summary = {}
    for name, mask in (("unanimous", ~divergent), ("divergent", divergent)):
        summary[name] = {
            "n": int(mask.sum()),
            "fraction": float(mask.mean()),
            "ensemble_accuracy": float(correct[mask].mean()) if mask.any() else None,
        }
    return summary
