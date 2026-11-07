"""Métricas por base de origem (Herlev e SIPaKMeD)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report


def metricas_por_dominio(y_true, y_pred, dataset_origem, class_names) -> pd.DataFrame:
    """Precisão, sensibilidade e F1 por classe, separadamente para cada base.

    Args:
        y_true: Rótulos de referência.
        y_pred: Rótulos previstos.
        dataset_origem: Base de origem de cada amostra.
        class_names: Classes a reportar, inclusive as ausentes em uma base.

    Returns:
        Uma linha por base × classe com ``n_amostras``, ``precision``,
        ``recall`` e ``f1``.

    Raises:
        ValueError: Se os três vetores tiverem tamanhos diferentes.
    """
    y_true, y_pred, dataset_origem = np.asarray(y_true), np.asarray(y_pred), np.asarray(dataset_origem)
    if not (len(y_true) == len(y_pred) == len(dataset_origem)):
        raise ValueError(
            f"Tamanhos inconsistentes: y_true={len(y_true)}, y_pred={len(y_pred)}, dataset_origem={len(dataset_origem)}"
        )
    linhas = []
    for origem in sorted(set(dataset_origem)):
        mask = dataset_origem == origem
        rel = classification_report(y_true[mask], y_pred[mask], labels=class_names, target_names=class_names,
                                    output_dict=True, zero_division=0)
        for classe in class_names:
            linhas.append({
                'dataset_origem': origem,
                'classe': classe,
                'n_amostras': int((y_true[mask] == classe).sum()),
                'precision': rel[classe]['precision'],
                'recall': rel[classe]['recall'],
                'f1': rel[classe]['f1-score'],
            })
    return pd.DataFrame(linhas)
