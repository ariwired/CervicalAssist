"""Leitura e validação do manifesto que descreve os modelos-base, o pré-processamento e o meta-modelo."""

from __future__ import annotations

import json
import os
from pathlib import Path

from ..errors import ManifestError
from .paths import MODELS_DIR

DEFAULT_MANIFEST_PATH = MODELS_DIR / "model_manifest.json"

REQUIRED_MODEL_FIELDS = ("arch_key", "feature_prefix", "checkpoint_candidates", "display_name")
REQUIRED_PREPROCESSING_FIELDS = ("image_size", "normalize_mean", "normalize_std", "profiles")


def expected_feature_order(manifest: dict) -> list[str]:
    """Deriva a ordem das entradas do meta-modelo: cada rede, na ordem do manifesto, com as suas classes."""
    classes = manifest["class_order"]
    return [f"{cfg['feature_prefix']}_{c}" for cfg in manifest["base_models"].values() for c in classes]


def _read_json(path: Path) -> dict:
    if not path.is_file():
        raise ManifestError(f"Manifest não encontrado: {path}")
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        raise ManifestError(f"Manifest ilegível ({path}): {exc}") from exc


def _validate_structure(manifest: dict) -> list[str]:
    try:
        classes = manifest["class_order"]
        assert isinstance(classes, list) and len(classes) >= 2
        assert manifest["base_models"], "base_models vazio"
        for key, cfg in manifest["base_models"].items():
            for field in REQUIRED_MODEL_FIELDS:
                assert field in cfg, f"base_models.{key}.{field} ausente"
        pp = manifest["preprocessing"]
        for field in REQUIRED_PREPROCESSING_FIELDS:
            assert field in pp, f"preprocessing.{field} ausente"
        return manifest["stacking"]["feature_order"]
    except (KeyError, AssertionError) as exc:
        raise ManifestError(f"Manifest inválido: {exc}") from exc


def load_manifest(path: str | Path | None = None) -> dict:
    """Carrega o manifesto do caminho dado, de CERVICALASSIST_MANIFEST ou do padrão, nessa ordem.

    Levanta ManifestError se faltar um campo ou se a ordem declarada das entradas do
    meta-modelo não for a derivada das redes e das classes.
    """
    path = Path(path or os.environ.get("CERVICALASSIST_MANIFEST") or DEFAULT_MANIFEST_PATH)
    manifest = _read_json(path)
    declared = _validate_structure(manifest)
    expected = expected_feature_order(manifest)
    if declared != expected:
        raise ManifestError(
            "stacking.feature_order diverge da ordem derivada de base_models/class_order.\n"
            f"declarado: {declared}\nesperado:  {expected}"
        )
    return manifest
