"""Decodificação de imagens e verificação de compatibilidade com recortes de célula."""

from __future__ import annotations

import io
from typing import Any

from PIL import Image

from ..errors import InvalidImageError

MIN_SIDE_PX = 16
MAX_SIDE_PX = 8000

TYPICAL_MAX_SIDE_PX = 1000
TYPICAL_MAX_ASPECT_RATIO = 3.0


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
    """Decodifica uma imagem e a converte para RGB.

    Args:
        source: ``PIL.Image``, bytes do arquivo ou caminho/objeto de arquivo.

    Returns:
        Imagem RGB já carregada em memória.

    Raises:
        InvalidImageError: Se o conteúdo não for uma imagem decodificável ou
            se algum lado estiver fora de ``[MIN_SIDE_PX, MAX_SIDE_PX]``.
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


def crop_warnings(img: Image.Image) -> list[str]:
    """Sinaliza imagens que não se parecem com os recortes usados no treino.

    Os limites foram escolhidos acima do observado nos 4.966 recortes do
    SIPaKMeD e do Herlev (lado máximo 768 px; proporção de 2,28 no percentil
    99). O aviso não bloqueia a análise: o sistema não detecta entradas fora
    de distribuição e classifica qualquer imagem em uma das três classes.

    Args:
        img: Imagem já decodificada.

    Returns:
        Lista de avisos em português; vazia se nada chamar atenção.
    """
    w, h = img.size
    warnings = []
    if max(w, h) > TYPICAL_MAX_SIDE_PX:
        warnings.append(
            f"A imagem tem {w}×{h}px, maior que os recortes de célula usados no treino "
            f"(até ~{TYPICAL_MAX_SIDE_PX}px). Ela pode ser um campo ou uma lâmina, e não uma célula isolada."
        )
    if max(w, h) / min(w, h) > TYPICAL_MAX_ASPECT_RATIO:
        warnings.append(
            f"A proporção da imagem ({max(w, h) / min(w, h):.1f}:1) é atípica para um recorte de célula; "
            "o preenchimento por reflexão até o formato quadrado pode distorcer a entrada."
        )
    return warnings
