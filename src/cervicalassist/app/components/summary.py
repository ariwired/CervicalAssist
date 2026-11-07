"""Cartão com a predição final do stacking e as probabilidades do ensemble."""

from __future__ import annotations

import streamlit as st

from ..constants import CLASS_COLORS, DISCLAIMER, DIVERGENCE_WARNING
from ..formatting import pct


def _truth_line(predicted: str, ground_truth: dict | None) -> str:
    if not ground_truth:
        return ""
    truth = ground_truth["true_label"]
    verdict = "acerto" if truth == predicted else "erro"
    return (
        f'<div class="truth">Rótulo de referência: <b>{truth}</b> '
        f'({ground_truth["native_class"]}) · {verdict}</div>'
    )


def render_summary(result: dict, ground_truth: dict | None = None) -> None:
    """Desenha a predição final, as probabilidades e o alerta de divergência.

    Args:
        result: Saída de ``InferenceEngine.predict``.
        ground_truth: Rótulo de referência, quando a imagem é um exemplo do
            teste interno.
    """
    classes = result["metadata"]["class_order"]
    predicted = result["predicted_class"]
    color = CLASS_COLORS.get(predicted, "inherit")
    st.divider()
    st.header("Resultado")
    left, right = st.columns([1, 1], gap="large")
    with left:
        st.markdown(
            f"""<div class="result-card"><div class="lbl">Predição final (stacking)</div>
            <div class="cls" style="color:{color}">{predicted}</div>
            <div class="conf">Probabilidade estimada pelo ensemble: {pct(result['ensemble']['confidence'])}</div>
            {_truth_line(predicted, ground_truth)}</div>""",
            unsafe_allow_html=True,
        )
    with right:
        st.subheader("Probabilidades do ensemble")
        for c in classes:
            p = result["ensemble"]["probabilities"][c]
            st.progress(min(max(p, 0.0), 1.0), text=f"{c} — {pct(p)}")
        st.caption("Probabilidades não calibradas: indicam a preferência do modelo, não a chance real de acerto.")

    agreement = result.get("agreement")
    if agreement and not agreement["unanimous"]:
        votes = ", ".join(f"{c}: {n}" for c, n in sorted(agreement["votes"].items()))
        st.warning(f"{DIVERGENCE_WARNING} Votos dos modelos-base: {votes}.")
    st.warning(DISCLAIMER)
