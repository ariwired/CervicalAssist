"""Aplicação do meta-modelo canônico às predições das três redes."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..config import load_manifest, resolve_repo_path
from ..stacking import load_meta_model
from .cells import STACKING, PredictionSet, check_prediction_set, load_recorded_split
from .metrics import CLASS_NAMES, FloatArray


def canonical_meta_estimator() -> Any:
    """Carrega o meta-modelo do manifesto e confere a ordem das classes."""
    manifest = load_manifest()
    if tuple(manifest["class_order"]) != CLASS_NAMES:
        raise ValueError("manifest class order differs from HSIL, LSIL, NILM")
    meta = load_meta_model(resolve_repo_path(manifest["stacking"]["artifact_path"]), manifest)
    if [str(c) for c in meta.estimator.classes_] != list(CLASS_NAMES):
        raise ValueError("meta-model class order differs from HSIL, LSIL, NILM")
    return meta.estimator


def stacking_probabilities(estimator: Any, features: FloatArray) -> FloatArray:
    """Probabilidades do meta-modelo para uma matriz de entradas."""
    return np.asarray(estimator.predict_proba(features), dtype=np.float64)


def with_stacking(ps: PredictionSet, estimator: Any | None = None) -> PredictionSet:
    """Acrescenta o stacking ao conjunto, com o meta-modelo canônico por padrão."""
    est = estimator if estimator is not None else canonical_meta_estimator()
    out = ps.with_probs(STACKING, stacking_probabilities(est, ps.stacking_features()))
    check_prediction_set(out)
    return out


def load_canonical(split: str) -> PredictionSet:
    """Predições registradas de uma partição, já com o stacking."""
    return with_stacking(load_recorded_split(split))


def linear_contributions(estimator: Any, features: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Contribuição de cada entrada do stacking para o logit de cada classe.

    Devolve um arranjo células por classes por entradas com coeficiente vezes
    valor da entrada, e o vetor de interceptos. A soma das contribuições de
    uma classe mais o intercepto é o logit dessa classe.
    """
    coef = np.asarray(estimator.coef_, dtype=np.float64)
    x = np.asarray(features, dtype=np.float64)
    return coef[None, :, :] * x[:, None, :], np.asarray(estimator.intercept_, dtype=np.float64)
