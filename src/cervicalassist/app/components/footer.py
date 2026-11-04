import streamlit as st

from ..constants import DISCLAIMER, NO_VALIDATION


def render_disclaimer_footer(include_no_validation: bool = False) -> None:
    st.divider()
    st.caption(DISCLAIMER)
    if include_no_validation:
        st.caption(NO_VALIDATION)
