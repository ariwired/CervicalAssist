"""Recorte das células do CRIC a partir da coordenada do núcleo."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

UInt8Array = NDArray[np.uint8]


@dataclass(frozen=True)
class CropWindow:
    """Posição da janela e margens que saem da imagem."""

    left: int
    top: int
    side: int
    pad_left: int
    pad_top: int
    pad_right: int
    pad_bottom: int

    @property
    def uses_reflection(self) -> bool:
        """Verdadeiro se alguma margem precisa ser completada."""
        return bool(self.pad_left or self.pad_top or self.pad_right or self.pad_bottom)


def window_for(x: int, y: int, side: int, width: int, height: int) -> CropWindow:
    """Janela quadrada centrada no núcleo, com coordenadas publicadas em base 1.

    O centro vai para o pixel de índice side // 2 da janela. As margens que
    saem da imagem são registradas para serem completadas por reflexão.
    """
    if side <= 0:
        raise ValueError("side must be positive")
    cx, cy = x - 1, y - 1
    if not (0 <= cx < width and 0 <= cy < height):
        raise ValueError(f"nucleus ({x}, {y}) outside image {width}x{height}")
    left = cx - side // 2
    top = cy - side // 2
    return CropWindow(
        left,
        top,
        side,
        max(0, -left),
        max(0, -top),
        max(0, left + side - width),
        max(0, top + side - height),
    )


def crop_cell(image: UInt8Array, x: int, y: int, side: int) -> tuple[UInt8Array, CropWindow]:
    """Recorta a janela da célula e completa por reflexão o que sair da imagem.

    A reflexão não repete a borda, igual ao preenchimento usado antes do
    redimensionamento no pipeline dos modelos.
    """
    height, width = image.shape[:2]
    window = window_for(x, y, side, width, height)
    if max(window.pad_left, window.pad_right) >= width or max(window.pad_top, window.pad_bottom) >= height:
        raise ValueError("window too large for reflection padding")
    inner = image[
        max(0, window.top) : min(height, window.top + side),
        max(0, window.left) : min(width, window.left + side),
    ]
    if window.uses_reflection:
        inner = np.pad(
            inner,
            ((window.pad_top, window.pad_bottom), (window.pad_left, window.pad_right), (0, 0)),
            mode="reflect",
        )
    return np.ascontiguousarray(inner), window


def windows_overlap(a: CropWindow, b: CropWindow) -> bool:
    """Informa se duas janelas se sobrepõem."""
    return abs(a.left - b.left) < max(a.side, b.side) and abs(a.top - b.top) < max(a.side, b.side)


def polygon_area(points: NDArray[np.float64]) -> float:
    """Área de um polígono pela fórmula do cadarço."""
    x, y = points[:, 0], points[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def equivalent_diameter(area: float) -> float:
    """Diâmetro do círculo com a mesma área."""
    return float(2.0 * np.sqrt(area / np.pi))


def nucleus_diameter_by_threshold(patch: UInt8Array) -> float:
    """Diâmetro equivalente do núcleo no centro de um recorte, por limiarização.

    Usa o limiar de Otsu sobre a intensidade em cinza do recorte e mede a
    componente conexa escura que contém o pixel central. Devolve NaN quando o
    centro não cai em região escura ou a componente toca a borda do recorte.
    """
    import cv2

    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    _, dark = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    center = labels[gray.shape[0] // 2, gray.shape[1] // 2]
    if n_labels < 2 or center == 0:
        return float("nan")
    left, top, width, height, area = (int(v) for v in stats[center])
    if left == 0 or top == 0 or left + width == gray.shape[1] or top + height == gray.shape[0]:
        return float("nan")
    return equivalent_diameter(float(area))
