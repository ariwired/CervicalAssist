"""Probabilidades e Grad-CAM de cada modelo-base."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ..formatting import pct


def render_base_models_table(result: dict) -> None:
    """Tabela com as probabilidades e a predição de cada modelo-base."""
    classes = result["metadata"]["class_order"]
    st.subheader("Modelos-base")
    rows = [
        {
            "Modelo": info["display_name"],
            **{c: pct(info["probabilities"][c]) for c in classes},
            "Predição": info["predicted_class"],
        }
        for info in result["base_models"].values()
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def render_explainability(result: dict) -> None:
    """Imagem original, entrada do modelo e os três mapas Grad-CAM lado a lado.

    Os mapas ficam na mesma linha para permitir comparação direta. A legenda
    de cada um registra o método e as camadas, porque o mapa do ViT é
    suavizado e não é comparável pixel a pixel aos das CNNs.
    """
    st.subheader("Explicação espacial dos modelos-base")
    st.caption(
        "Grad-CAM calculado para cada modelo-base, sobre a classe prevista por ele. "
        "É um instrumento de inspeção, não evidência de raciocínio clínico, e não explica "
        "a decisão do stacking (ver seção seguinte)."
    )
    c1, c2, _ = st.columns(3)
    c1.image(result["images"]["original_square"], caption="Original (padding + resize)", width="stretch")
    c2.image(result["images"]["model_input"], caption="Entrada do modelo (CLAHE + padding + resize)", width="stretch")

    columns = st.columns(len(result["base_models"]))
    for col, (key, info) in zip(columns, result["base_models"].items()):
        with col:
            _render_model_map(result["xai"].get(key), info)


def _render_model_map(explanation: dict | None, info: dict) -> None:
    st.markdown(f"**{info['display_name']}** · {info['predicted_class']} ({pct(info['confidence'])})")
    if not explanation or explanation.get("error"):
        st.warning((explanation or {}).get("error", "Grad-CAM não gerado."))
        return
    st.image(explanation["overlay"], width="stretch")
    note = explanation.get("visualization_note")
    st.caption(
        f"{explanation['method']} · {', '.join(explanation['target_layers'])}" + (f" · {note}" if note else "")
    )
