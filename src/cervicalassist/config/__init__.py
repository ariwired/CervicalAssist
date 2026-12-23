"""Caminhos do repositório, manifesto do modelo e verificação de integridade dos artefatos."""

from .manifest import DEFAULT_MANIFEST_PATH, expected_feature_order, load_manifest
from .paths import (
    EXPERIMENT_CONFIGS_DIR,
    MODELS_DIR,
    PREDICTIONS_DIR,
    REPO_ROOT,
    SPLITS_DIR,
    resolve_repo_path,
)

__all__ = [
    "DEFAULT_MANIFEST_PATH",
    "EXPERIMENT_CONFIGS_DIR",
    "MODELS_DIR",
    "PREDICTIONS_DIR",
    "REPO_ROOT",
    "SPLITS_DIR",
    "expected_feature_order",
    "load_manifest",
    "resolve_repo_path",
]
