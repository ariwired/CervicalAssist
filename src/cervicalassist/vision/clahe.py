"""Equalização adaptativa de histograma (CLAHE) no canal de luminância."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

CLIP_LIMIT_HERLEV = 1.0
CLIP_LIMIT_DEFAULT = 2.0
TILE_GRID_SIZE = (8, 8)


def obter_clip_limit(caminho_imagem: str) -> float:
    """Regra histórica da IC para escolher o ``clipLimit`` pelo caminho do arquivo.

    Usada apenas pelo pipeline de pesquisa, que aplicava o CLAHE offline. A
    inferência recebe a origem explicitamente e não depende do nome do
    arquivo.

    Args:
        caminho_imagem: Caminho da imagem bruta.

    Returns:
        ``1.0`` se o caminho contiver ``herlev`` (sem distinção de caixa);
        ``2.0`` caso contrário.
    """
    return CLIP_LIMIT_HERLEV if "herlev" in caminho_imagem.lower() else CLIP_LIMIT_DEFAULT


def apply_clahe(image: Image.Image, clip_limit: float = CLIP_LIMIT_DEFAULT) -> Image.Image:
    """Aplica CLAHE ao canal L do espaço LAB, preservando a cromaticidade.

    Args:
        image: Imagem RGB.
        clip_limit: Limite de contraste do CLAHE.

    Returns:
        Nova imagem RGB equalizada.
    """
    img_np = np.array(image)
    lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=TILE_GRID_SIZE)
    merged = cv2.merge((clahe.apply(l_channel), a_channel, b_channel))
    return Image.fromarray(cv2.cvtColor(merged, cv2.COLOR_LAB2RGB))
