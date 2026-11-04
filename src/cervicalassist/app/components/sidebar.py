import streamlit as st

from ...errors import CervicalAssistError
from ...inference import InferenceEngine


def render_sidebar(engine: InferenceEngine | None) -> None:
    with st.sidebar:
        st.subheader("Ambiente")
        if engine:
            device = engine.device.type.upper() if engine.device.type == "cpu" else "NVIDIA GPU"
            st.write(f"**Device:** {device}")
            st.caption(engine.manifest.get("model_version", ""))
            st.caption(f"Meta-modelo: {engine.meta.type_name}")
        st.subheader("Artefatos")
        try:
            probe = engine or InferenceEngine(load=False)
            for row in probe.artifact_report():
                st.write(("✅ " if row["ok"] else "❌ ") + row["name"])
                st.caption(row["path"])
        except CervicalAssistError as exc:
            st.error(exc.user_message)
