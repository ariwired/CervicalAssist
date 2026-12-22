"""Leitura dos arquivos de pesos das redes."""

from __future__ import annotations

from pathlib import Path

import torch

from ..errors import IncompatibleCheckpointError

WRAPPER_PREFIXES = ("_orig_mod.", "module.")


def strip_prefixes(key: str) -> str:
    """Remove do nome do parâmetro os prefixos deixados por torch.compile e DataParallel."""
    changed = True
    while changed:
        changed = False
        for prefix in WRAPPER_PREFIXES:
            if key.startswith(prefix):
                key = key[len(prefix) :]
                changed = True
    return key


def load_state_dict(path: Path) -> dict:
    """Lê o state_dict na CPU, sem executar código do arquivo (weights_only).

    Levanta IncompatibleCheckpointError se o arquivo for ilegível ou não tiver um state_dict.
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
