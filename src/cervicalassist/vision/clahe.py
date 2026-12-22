"""Realce de contraste local (CLAHE) aplicado ao canal de luminosidade."""

import cv2
import numpy as np
from PIL import Image

CLIP_LIMIT_HERLEV = 1.0
CLIP_LIMIT_DEFAULT = 2.0
TILE_GRID_SIZE = (8, 8)


def obter_clip_limit(caminho_imagem: str) -> float:
    """Limite de contraste do treino original: 1,0 para o Herlev e 2,0 para as demais bases."""
    return CLIP_LIMIT_HERLEV if "herlev" in caminho_imagem.lower() else CLIP_LIMIT_DEFAULT


def apply_clahe(image: Image.Image, clip_limit: float = CLIP_LIMIT_DEFAULT) -> Image.Image:
    """Aplica o CLAHE ao canal L do espaço Lab e devolve a imagem em RGB."""
    img_np = np.array(image)
    lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
    lightness, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=TILE_GRID_SIZE)
    cl = clahe.apply(lightness)
    merged = cv2.merge((cl, a, b))
    return Image.fromarray(cv2.cvtColor(merged, cv2.COLOR_LAB2RGB))
