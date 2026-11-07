"""Barra lateral: ambiente de execução e situação dos artefatos."""

from __future__ import annotations

import streamlit as st

from ...config import display_path
from ...errors import CervicalAssistError
from ...inference import InferenceEngine


def _status_icon(row: dict) -> str:
    if not row["ok"]:
        return "❌"
    if row["sha256"]:
        return "✅"
    return "⬜"


def render_sidebar(engine: InferenceEngine | None) -> None:
    """Mostra dispositivo, versão e, para cada artefato, presença e integridade.

    ✅ indica arquivo presente e SHA-256 conferido no carregamento; ⬜
    indica arquivo presente ainda não carregado; ❌ indica arquivo ausente.
    """
    with st.sidebar:
        st.subheader("Ambiente")
        if engine:
            st.write(f"**Device:** {'CPU' if engine.device.type == 'cpu' else 'NVIDIA GPU'}")
            st.caption(f"Modelos: {engine.manifest.get('model_version', '')}")
            st.caption(f"Meta-modelo: {engine.meta.type_name}")
        st.subheader("Artefatos")
        try:
            probe = engine or InferenceEngine(load=False)
            for row in probe.artifact_report():
                st.write(f"{_status_icon(row)} {row['name']}")
                detail = display_path(row["path"])
                if row["sha256"]:
                    detail += f" · sha256 {row['sha256'][:12]}…"
                elif row["ok"] and not row["sha256_registered"]:
                    detail += " · sem SHA-256 registrado"
                st.caption(detail)
        except CervicalAssistError as exc:
            st.error(exc.user_message)
