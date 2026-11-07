"""Entrada da análise: envio de arquivo ou escolha de exemplo, e origem da imagem."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import streamlit as st
from PIL import Image

from ...errors import CervicalAssistError
from ...vision import crop_warnings, load_image
from ..constants import ORIGINS, SUPPORTED_UPLOAD_TYPES
from ..samples import Sample, load_samples

SOURCE_UPLOAD = "Enviar imagem"
SOURCE_SAMPLE = "Exemplo do teste interno"


@dataclass
class UserInput:
    """Entrada coletada na página.

    Attributes:
        data: Bytes da imagem, ou ``None`` se nada foi escolhido.
        name: Nome do arquivo, para exibição.
        origin: Perfil de pré-processamento escolhido.
        image: Imagem decodificada, se válida.
        image_error: Mensagem de erro de decodificação, se houver.
        sample: Exemplo escolhido, quando a entrada vem do catálogo.
    """

    data: bytes | None
    name: str | None
    origin: str | None
    image: Image.Image | None
    image_error: str | None
    sample: Sample | None = None

    @property
    def ready(self) -> bool:
        """``True`` quando há imagem válida e origem definida."""
        return self.image is not None and self.origin is not None

    @property
    def signature(self) -> tuple | None:
        """Identifica a combinação imagem + origem que gerou um resultado.

        Usa o SHA-256 do conteúdo, para que dois arquivos diferentes com o
        mesmo nome e tamanho não sejam confundidos.
        """
        if self.data is None:
            return None
        return (hashlib.sha256(self.data).hexdigest(), self.origin)

    @property
    def ground_truth(self) -> dict | None:
        """Rótulo de referência do exemplo, se a entrada veio do catálogo."""
        if self.sample is None:
            return None
        return {"true_label": self.sample.true_label, "native_class": self.sample.native_class}


def _decode(data: bytes | None) -> tuple[Image.Image | None, str | None]:
    if data is None:
        return None, None
    try:
        return load_image(data), None
    except CervicalAssistError as exc:
        return None, exc.user_message


def _choose_sample(samples: list[Sample]) -> Sample | None:
    return st.selectbox(
        "Exemplo",
        options=samples,
        index=None,
        format_func=lambda s: f"{s.title} ({ORIGINS.get(s.origin, s.origin)})",
        placeholder="Escolha um exemplo",
    )


def render_input() -> UserInput:
    """Desenha a área de entrada e devolve o que o usuário escolheu.

    Com exemplos disponíveis, a página oferece as duas fontes. A origem de um
    exemplo é preenchida automaticamente, pois é conhecida.
    """
    samples = load_samples()
    col_in, col_prev = st.columns([1, 1], gap="large")
    sample = None
    with col_in:
        source = SOURCE_UPLOAD
        if samples:
            source = st.radio("Fonte da imagem", [SOURCE_SAMPLE, SOURCE_UPLOAD], horizontal=True)
        if source == SOURCE_SAMPLE:
            sample = _choose_sample(samples)
            data = sample.path.read_bytes() if sample else None
            name = sample.path.name if sample else None
            origin = sample.origin if sample else None
            if sample:
                st.caption(sample.note)
        else:
            upload = st.file_uploader("Upload de imagem", type=SUPPORTED_UPLOAD_TYPES)
            data = upload.getvalue() if upload else None
            name = upload.name if upload else None
            origin = st.radio(
                "Origem da imagem",
                options=list(ORIGINS),
                index=None,
                horizontal=True,
                format_func=lambda k: ORIGINS[k],
                help="Define o perfil de pré-processamento (CLAHE clipLimit: SIPaKMeD 2,0 · Herlev 1,0).",
            )
            st.caption("Use a imagem ORIGINAL do recorte de célula; o CLAHE é aplicado internamente.")

    image, image_error = _decode(data)
    with col_prev:
        if image_error:
            st.error(image_error)
        elif image is not None:
            st.image(image, caption=f"{name} · {image.size[0]}×{image.size[1]}px", width=320)
            for warning in crop_warnings(image):
                st.warning(warning)

    if data is not None and origin is None and image_error is None:
        st.caption("Selecione a origem da imagem para habilitar a análise.")
    return UserInput(data=data, name=name, origin=origin, image=image, image_error=image_error, sample=sample)
