"""Sobreposição de mapas de calor sobre a imagem de entrada."""

import cv2
import numpy as np
from matplotlib import colormaps


def overlay_jet(img_uint8: np.ndarray, heatmap: np.ndarray) -> np.ndarray:
    """Colore ``heatmap`` com o mapa *jet* e o mistura à imagem em 50/50.

    Args:
        img_uint8: Imagem RGB ``uint8`` ``(H, W, 3)``.
        heatmap: Mapa em ``[0, 1]`` de qualquer resolução; é interpolado para
            ``(H, W)``.

    Returns:
        Sobreposição RGB ``uint8`` ``(H, W, 3)``.
    """
    colored = (colormaps["jet"](heatmap)[:, :, :3] * 255).astype(np.uint8)
    colored = cv2.resize(colored, (img_uint8.shape[1], img_uint8.shape[0]))
    return cv2.addWeighted(img_uint8, 0.5, colored, 0.5, 0)
