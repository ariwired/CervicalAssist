"""Validação dos arquivos enviados."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass

from PIL import Image, UnidentifiedImageError

from ..errors import InvalidImageError
from .settings import MAX_SIDE_PX, MIN_SIDE_PX

ALLOWED_FORMATS = frozenset({"PNG", "JPEG", "BMP", "TIFF"})
Image.MAX_IMAGE_PIXELS = MAX_SIDE_PX * MAX_SIDE_PX


@dataclass(frozen=True)
class ValidatedUpload:
    """Arquivo aceito, com hash, dimensões e formato."""

    content: bytes
    sha256: str
    width: int
    height: int
    image_format: str


def validate_upload(content: bytes, max_bytes: int) -> ValidatedUpload:
    """Valida um arquivo enviado pelo conteúdo, não pela extensão.

    Recusa arquivo vazio ou acima do limite, formato fora da lista aceita e
    dimensões fora da faixa suportada. O formato vem do decodificador.
    """
    if not content:
        raise InvalidImageError("empty upload", user_message="O arquivo enviado está vazio.")
    if len(content) > max_bytes:
        limit_mb = max_bytes / (1024 * 1024)
        raise InvalidImageError(
            "upload too large", user_message=f"O arquivo excede o limite de {limit_mb:.0f} MB por imagem."
        )
    try:
        with Image.open(io.BytesIO(content)) as img:
            image_format = (img.format or "").upper()
            width, height = img.size
            img.verify()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise InvalidImageError(
            f"undecodable upload: {exc}",
            user_message="O arquivo não pôde ser lido como imagem (use PNG, JPG, BMP ou TIFF).",
        ) from exc
    if image_format not in ALLOWED_FORMATS:
        raise InvalidImageError(
            f"unsupported format {image_format}",
            user_message="Formato de imagem não aceito (use PNG, JPG, BMP ou TIFF).",
        )
    if min(width, height) < MIN_SIDE_PX:
        raise InvalidImageError(
            f"image too small: {width}x{height}",
            user_message=f"Imagem muito pequena ({width}×{height} px). Lado mínimo: {MIN_SIDE_PX} px.",
        )
    if max(width, height) > MAX_SIDE_PX:
        raise InvalidImageError(
            f"image too large: {width}x{height}",
            user_message=f"Imagem muito grande ({width}×{height} px). Lado máximo: {MAX_SIDE_PX} px.",
        )
    return ValidatedUpload(content, hashlib.sha256(content).hexdigest(), width, height, image_format)
