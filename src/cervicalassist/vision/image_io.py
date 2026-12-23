"""Decodificação e validação de tamanho das imagens de entrada."""

from __future__ import annotations

import io
from typing import Any

from PIL import Image

from ..errors import InvalidImageError

MIN_SIDE_PX = 16
MAX_SIDE_PX = 8000


def _open(source: Any) -> Image.Image:
    if isinstance(source, Image.Image):
        img = source
    elif isinstance(source, (bytes, bytearray)):
        img = Image.open(io.BytesIO(bytes(source)))
    else:
        img = Image.open(source)
    img.load()
    return img.convert("RGB")


def _validate_size(img: Image.Image) -> None:
    w, h = img.size
    if min(w, h) < MIN_SIDE_PX:
        raise InvalidImageError(
            f"Imagem muito pequena: {w}x{h}",
            user_message=f"Imagem muito pequena ({w}×{h}px). Lado mínimo: {MIN_SIDE_PX}px.",
        )
    if max(w, h) > MAX_SIDE_PX:
        raise InvalidImageError(
            f"Imagem muito grande: {w}x{h}",
            user_message=f"Imagem muito grande ({w}×{h}px). Lado máximo: {MAX_SIDE_PX}px.",
        )


def load_image(source: Any) -> Image.Image:
    """Lê caminho, bytes, arquivo aberto ou imagem PIL e devolve a imagem em RGB.

    Levanta InvalidImageError se o conteúdo não for decodificável ou se algum lado
    estiver fora do intervalo de MIN_SIDE_PX a MAX_SIDE_PX.
    """
    try:
        img = _open(source)
    except Exception as exc:
        raise InvalidImageError(
            f"Não foi possível decodificar a imagem: {exc}",
            user_message="O arquivo enviado não pôde ser lido como imagem (use PNG, JPG, BMP ou TIFF).",
        ) from exc
    _validate_size(img)
    return img
