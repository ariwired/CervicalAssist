import streamlit as st

from ..constants import DISCLAIMER
from ..formatting import pct


def render_summary(result: dict) -> None:
    classes = result["metadata"]["class_order"]
    st.divider()
    st.header("Resultado")
    left, right = st.columns([1, 1], gap="large")
    with left:
        st.markdown(
            f"""<div class="result-card"><div class="lbl">Predição final (stacking)</div>
            <div class="cls">{result['predicted_class']}</div>
            <div class="conf">Confiança do ensemble: {pct(result['ensemble']['confidence'])}</div></div>""",
            unsafe_allow_html=True,
        )
    with right:
        st.subheader("Probabilidades do ensemble")
        for c in classes:
            p = result["ensemble"]["probabilities"][c]
            st.progress(min(max(p, 0.0), 1.0), text=f"{c} — {pct(p)}")
    st.warning(DISCLAIMER)
