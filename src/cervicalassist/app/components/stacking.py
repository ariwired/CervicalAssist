"""Explicação da decisão do meta-modelo de stacking."""

from __future__ import annotations

import pandas as pd
import streamlit as st


def _render_linear(explanation: dict) -> None:
    df = (
        pd.DataFrame(explanation["items"])
        .assign(abs_=lambda d: d["contribution"].abs())
        .sort_values("abs_", ascending=False)
    )
    st.caption(
        f"Contribuição local para a classe {explanation['target_class']}: coeficiente × valor da feature "
        f"(intercepto {explanation['intercept']:+.3f}). A soma das contribuições com o intercepto dá o logit "
        "da classe. Não é Grad-CAM do ensemble."
    )
    st.bar_chart(df.set_index("feature")[["contribution"]], horizontal=True)


def _render_importance(explanation: dict, meta_model: str) -> None:
    df = pd.DataFrame(explanation["items"]).sort_values("importance", ascending=False)
    st.caption(
        f"O meta-modelo é {meta_model} (não linear): exibida a importância GLOBAL "
        "de cada feature, que NÃO é a contribuição local para esta imagem. Não é Grad-CAM do ensemble."
    )
    st.bar_chart(df.set_index("feature")[["importance"]], horizontal=True)


def render_stacking_explanation(result: dict) -> None:
    """Gráfico de contribuição (linear) ou importância global (árvores)."""
    explanation = result.get("stacking_explanation")
    if not explanation:
        return
    st.subheader("Contribuição das probabilidades no stacking")
    if explanation["kind"] == "linear_local":
        _render_linear(explanation)
    else:
        _render_importance(explanation, result["metadata"]["meta_model"])
