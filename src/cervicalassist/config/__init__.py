"""Configuração: caminhos do repositório, manifest e integridade de artefatos."""

from .integrity import git_revision, sha256_file, verify_sha256
from .manifest import DEFAULT_MANIFEST_PATH, expected_feature_order, load_manifest
from .paths import (
    EVALUATION_DIR,
    EXPERIMENT_CONFIGS_DIR,
    MODELS_DIR,
    PREDICTIONS_DIR,
    PROTOCOLS_DIR,
    REPO_ROOT,
    SAMPLES_DIR,
    SPLITS_DIR,
    display_path,
    resolve_repo_path,
)

__all__ = [
    "DEFAULT_MANIFEST_PATH",
    "EVALUATION_DIR",
    "EXPERIMENT_CONFIGS_DIR",
    "MODELS_DIR",
    "PREDICTIONS_DIR",
    "PROTOCOLS_DIR",
    "REPO_ROOT",
    "SAMPLES_DIR",
    "SPLITS_DIR",
    "display_path",
    "expected_feature_order",
    "git_revision",
    "load_manifest",
    "resolve_repo_path",
    "sha256_file",
    "verify_sha256",
]
