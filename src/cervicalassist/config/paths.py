"""Caminhos do repositório; a raiz pode ser trocada por CERVICALASSIST_REPO_ROOT."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(os.environ.get("CERVICALASSIST_REPO_ROOT") or Path(__file__).resolve().parents[3])
MODELS_DIR = REPO_ROOT / "models"
PREDICTIONS_DIR = REPO_ROOT / "results" / "predictions"
SPLITS_DIR = REPO_ROOT / "data" / "splits"
EXPERIMENT_CONFIGS_DIR = REPO_ROOT / "experiments" / "configs"


def resolve_repo_path(p: str | Path) -> Path:
    """Interpreta um caminho relativo a partir da raiz do repositório."""
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p
