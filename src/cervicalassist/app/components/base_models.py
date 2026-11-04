import pandas as pd
import streamlit as st

from ..formatting import pct


def render_base_models_table(result: dict) -> None:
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
    st.subheader("Explicação espacial dos modelos-base")
    st.caption(
        "Grad-CAM é calculado para cada modelo-base, sobre a classe prevista por ele. "
        "Não explica diretamente a decisão do stacking (meta-modelo sobre probabilidades)."
    )
    names = [info["display_name"] for info in result["base_models"].values()]
    for tab, (key, info) in zip(st.tabs(names), result["base_models"].items()):
        with tab:
            _render_model_tab(result, key, info)


def _render_model_tab(result: dict, key: str, info: dict) -> None:
    explanation = result["xai"].get(key)
    st.markdown(f"**Predição do modelo:** {info['predicted_class']} — {pct(info['confidence'])}")
    if not explanation or explanation.get("error"):
        st.warning((explanation or {}).get("error", "Grad-CAM não gerado."))
        return
    c1, c2, c3 = st.columns(3)
    c1.image(result["images"]["original_square"], caption="Original (padding + resize)", width="stretch")
    c2.image(result["images"]["model_input"], caption="Entrada do modelo (CLAHE + padding + resize)", width="stretch")
    c3.image(explanation["overlay"], caption=f"Grad-CAM — classe {explanation['target_class']}", width="stretch")
    st.caption(f"Método: {explanation['method']} · camada(s): {', '.join(explanation['target_layers'])}")
