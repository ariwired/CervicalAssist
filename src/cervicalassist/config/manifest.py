"""Carga e validação do ``model_manifest.json``.

O manifest é a fonte única de verdade sobre ordem de classes, arquiteturas,
checkpoints, perfis de pré-processamento e ordem das features do stacking.
A validação aqui é deliberadamente estrita: uma divergência na ordem das
features invalidaria todas as predições do meta-modelo sem gerar erro.
"""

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
    """Deriva a ordem das features do stacking a partir do manifest.

    A ordem é ``<prefixo do modelo>_<classe>``, percorrendo os modelos na
    ordem de ``base_models`` e as classes na ordem de ``class_order``.

    Args:
        manifest: Manifest já carregado.

    Returns:
        Lista com os nomes das features na ordem esperada pelo meta-modelo.
    """
    classes = manifest["class_order"]
    return [
        f"{cfg['feature_prefix']}_{c}"
        for cfg in manifest["base_models"].values()
        for c in classes
    ]


def _read_json(path: Path) -> dict:
    if not path.is_file():
        raise ManifestError(f"Manifest não encontrado: {path}")
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        raise ManifestError(f"Manifest ilegível ({path}): {exc}") from exc


def _validate_structure(manifest: dict) -> list[str]:
    try:
        classes = manifest["class_order"]
        if not isinstance(classes, list) or len(classes) < 2:
            raise ManifestError("class_order deve ser uma lista com ao menos duas classes.")
        if not manifest["base_models"]:
            raise ManifestError("base_models vazio.")
        for key, cfg in manifest["base_models"].items():
            for field in REQUIRED_MODEL_FIELDS:
                if field not in cfg:
                    raise ManifestError(f"base_models.{key}.{field} ausente.")
        pp = manifest["preprocessing"]
        for field in REQUIRED_PREPROCESSING_FIELDS:
            if field not in pp:
                raise ManifestError(f"preprocessing.{field} ausente.")
        return manifest["stacking"]["feature_order"]
    except KeyError as exc:
        raise ManifestError(f"Manifest inválido: chave ausente {exc}") from exc


def load_manifest(path: str | Path | None = None) -> dict:
    """Carrega e valida o manifest.

    A busca segue a precedência: argumento ``path``, variável de ambiente
    ``CERVICALASSIST_MANIFEST`` e, por fim, ``models/model_manifest.json``.

    Args:
        path: Caminho explícito para o manifest.

    Returns:
        O manifest como dicionário.

    Raises:
        ManifestError: Se o arquivo não existir, não for JSON válido, faltar
            algum campo obrigatório ou ``stacking.feature_order`` divergir da
            ordem derivada de ``base_models`` e ``class_order``.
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
