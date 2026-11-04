from __future__ import annotations

import logging

import streamlit as st

from ..errors import CervicalAssistError
from .components.base_models import render_base_models_table, render_explainability
from .components.details import render_details
from .components.footer import render_disclaimer_footer
from .components.sidebar import render_sidebar
from .components.stacking import render_stacking_explanation
from .components.summary import render_summary
from .components.upload import UserInput, render_input
from .constants import DISCLAIMER, PAGE_ICON, PAGE_TITLE
from .session import clear_analysis, get_analysis, init_engine, store_analysis
from .styles import inject

logger = logging.getLogger("cervicalassist.app")


def _configure_page() -> None:
    st.set_page_config(page_title=PAGE_TITLE, page_icon=PAGE_ICON, layout="wide")
    inject()
    st.title(PAGE_TITLE)
    st.caption("Protótipo experimental de apoio à análise citológica")
    st.info(DISCLAIMER)


def _analyze(engine, user_input: UserInput) -> None:
    try:
        with st.spinner("Executando pré-processamento, modelos, stacking e Grad-CAM..."):
            result = engine.predict(user_input.upload.getvalue(), dataset_profile=user_input.origin, generate_xai=True)
        store_analysis(user_input.signature, result)
    except CervicalAssistError as exc:
        logger.exception("Falha na análise")
        clear_analysis()
        st.error(exc.user_message)
    except Exception:
        logger.exception("Falha inesperada na análise")
        clear_analysis()
        st.error("Falha inesperada durante a análise. Detalhes foram registrados no terminal.")


def run() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    _configure_page()

    engine, engine_error = init_engine()
    render_sidebar(engine)
    if engine_error is not None:
        st.error("Não foi possível iniciar o pipeline de inferência.")
        st.code(engine_error.user_message)
        st.stop()

    user_input = render_input()
    clicked = st.button("Analisar imagem", type="primary", disabled=not user_input.ready)
    if clicked and user_input.ready:
        _analyze(engine, user_input)

    analysis = get_analysis()
    if not analysis or analysis["sig"] != user_input.signature:
        render_disclaimer_footer()
        st.stop()

    result = analysis["result"]
    render_summary(result)
    render_base_models_table(result)
    render_explainability(result)
    render_stacking_explanation(result)
    render_details(result)
    render_disclaimer_footer(include_no_validation=True)
