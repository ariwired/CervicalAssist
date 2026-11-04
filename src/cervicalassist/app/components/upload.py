from __future__ import annotations

from dataclasses import dataclass

import streamlit as st
from PIL import Image

from ...errors import CervicalAssistError
from ...vision import load_image
from ..constants import ORIGINS, SUPPORTED_UPLOAD_TYPES


@dataclass
class UserInput:
    upload: object | None
    origin: str | None
    image: Image.Image | None
    image_error: str | None

    @property
    def ready(self) -> bool:
        return self.image is not None and self.origin is not None

    @property
    def signature(self) -> tuple | None:
        if self.upload is None:
            return None
        return (self.upload.name, self.upload.size, self.origin)


def _read_image(upload) -> tuple[Image.Image | None, str | None]:
    if upload is None:
        return None, None
    try:
        return load_image(upload.getvalue()), None
    except CervicalAssistError as exc:
        return None, exc.user_message


def render_input() -> UserInput:
    col_in, col_prev = st.columns([1, 1], gap="large")
    with col_in:
        upload = st.file_uploader("Upload de imagem", type=SUPPORTED_UPLOAD_TYPES)
        origin = st.radio(
            "Origem da imagem",
            options=list(ORIGINS),
            index=None,
            horizontal=True,
            format_func=lambda k: ORIGINS[k],
            help="Define o perfil de pré-processamento (CLAHE clipLimit: SIPaKMeD 2.0 x Herlev 1.0).",
        )
        st.caption("Use a imagem ORIGINAL (recorte de célula)")

    image, image_error = _read_image(upload)
    with col_prev:
        if image_error:
            st.error(image_error)
        elif image is not None:
            st.image(image, caption=f"{upload.name} · {image.size[0]}×{image.size[1]}px", width=320)

    if upload is not None and origin is None and image_error is None:
        st.caption("Selecione a origem da imagem para habilitar a análise.")
    return UserInput(upload=upload, origin=origin, image=image, image_error=image_error)
