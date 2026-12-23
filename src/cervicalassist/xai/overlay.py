"""Sobreposição do mapa à imagem, com escala de cores perceptualmente uniforme."""

import cv2
import numpy as np
from matplotlib import colormaps

COLORMAP = "viridis"


def overlay_heatmap(img_uint8: np.ndarray, heatmap: np.ndarray) -> np.ndarray:
    """Colore o mapa e o mistura à imagem em partes iguais."""
    colored = (colormaps[COLORMAP](heatmap)[:, :, :3] * 255).astype(np.uint8)
    colored = cv2.resize(colored, (img_uint8.shape[1], img_uint8.shape[0]))
    return cv2.addWeighted(img_uint8, 0.5, colored, 0.5, 0)
