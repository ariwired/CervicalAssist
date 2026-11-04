import cv2
import numpy as np
from matplotlib import colormaps


def overlay_jet(img_uint8: np.ndarray, heatmap: np.ndarray) -> np.ndarray:
    colored = (colormaps["jet"](heatmap)[:, :, :3] * 255).astype(np.uint8)
    colored = cv2.resize(colored, (img_uint8.shape[1], img_uint8.shape[0]))
    return cv2.addWeighted(img_uint8, 0.5, colored, 0.5, 0)
