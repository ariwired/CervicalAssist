import streamlit as st

CSS = """
<style>
.block-container {max-width: 1100px; padding-top: 2rem;}
.result-card {border: 1px solid rgba(128,128,128,.35); border-radius: 12px; padding: 1.2rem 1rem;
              text-align: center; background: rgba(128,128,128,.06);}
.result-card .lbl {font-size: .85rem; opacity: .7; letter-spacing: .04em; text-transform: uppercase;}
.result-card .cls {font-size: 2.8rem; font-weight: 700; line-height: 1.2;}
.result-card .conf {font-size: 1.05rem; opacity: .85;}
</style>
"""


def inject() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
