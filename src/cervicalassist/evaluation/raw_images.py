"""Localização das imagens originais a partir dos nomes processados da IC.

O pipeline da IC gravou cada imagem pós-CLAHE com o caminho original
achatado no nome (``/home/ari/datasets/Herlev/...`` vira
``home_ari_datasets_Herlev_...``). A inferência precisa da imagem
**original**, então a correspondência é refeita aplicando a mesma regra aos
arquivos brutos.
"""

from __future__ import annotations

import os
from pathlib import Path

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def flatten_path(path: str | Path) -> str:
    """Aplica a regra de nomeação de ``aplicar_pipeline_clahe`` da IC."""
    return str(path).replace(os.sep, "_").replace("/", "_").lstrip("_")


def index_raw_images(roots: list[str | Path]) -> dict[str, Path]:
    """Indexa as imagens brutas pelo nome achatado.

    Args:
        roots: Diretórios raiz do SIPaKMeD e do Herlev, com o mesmo caminho
            absoluto usado na IC (o nome achatado depende dele).

    Returns:
        ``{nome achatado: caminho da imagem original}``.
    """
    index = {}
    for root in roots:
        for dirpath, _, files in os.walk(root):
            for name in files:
                if name.lower().endswith(IMAGE_SUFFIXES):
                    full = Path(dirpath) / name
                    index[flatten_path(full)] = full
    return index


def resolve_original(processed_path: str, index: dict[str, Path]) -> Path | None:
    """Imagem original correspondente a um caminho de ``data/processed_clahe``."""
    return index.get(Path(processed_path).name)
