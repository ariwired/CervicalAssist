"""Stacking: montagem de features, meta-modelo e sua reconstrução a partir dos OOF."""

from .features import assemble_features
from .meta_model import MetaModel, load_meta_model
from .rebuild import load_prediction_matrix, rebuild_meta_model, verify_against_recorded

__all__ = [
    "MetaModel",
    "assemble_features",
    "load_meta_model",
    "load_prediction_matrix",
    "rebuild_meta_model",
    "verify_against_recorded",
]
