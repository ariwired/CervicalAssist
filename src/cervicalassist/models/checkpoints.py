"""Leitura segura de checkpoints PyTorch."""

from __future__ import annotations

from pathlib import Path

import torch

from ..errors import IncompatibleCheckpointError

WRAPPER_PREFIXES = ("_orig_mod.", "module.")


def strip_prefixes(key: str) -> str:
    """Remove prefixos adicionados por ``torch.compile`` e ``DataParallel``.

    Args:
        key: Nome de um parâmetro no ``state_dict``.

    Returns:
        O nome sem os prefixos ``_orig_mod.`` e ``module.``, em qualquer
        combinação ou repetição.
    """
    changed = True
    while changed:
        changed = False
        for prefix in WRAPPER_PREFIXES:
            if key.startswith(prefix):
                key = key[len(prefix):]
                changed = True
    return key


def load_state_dict(path: Path) -> dict:
    """Carrega um ``state_dict`` com ``weights_only=True``.

    ``weights_only=True`` impede a execução de código arbitrário embutido no
    arquivo. Checkpoints no formato ``{"state_dict": ...}`` também são aceitos.

    Args:
        path: Arquivo ``.pth``.

    Returns:
        ``state_dict`` com os nomes de parâmetros normalizados.

    Raises:
        IncompatibleCheckpointError: Se o arquivo não puder ser lido ou não
            contiver um ``state_dict`` não vazio.
    """
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise IncompatibleCheckpointError(
            f"Falha ao ler {path}: {exc}",
            user_message=f"Checkpoint ilegível: {path.name}. Verifique se é um state_dict PyTorch íntegro.",
        ) from exc
    if isinstance(obj, dict) and isinstance(obj.get("state_dict"), dict):
        obj = obj["state_dict"]
    if not isinstance(obj, dict) or not obj:
        raise IncompatibleCheckpointError(
            f"{path} não contém um state_dict.",
            user_message=f"O arquivo {path.name} não parece ser um state_dict de modelo.",
        )
    return {strip_prefixes(k): v for k, v in obj.items()}
