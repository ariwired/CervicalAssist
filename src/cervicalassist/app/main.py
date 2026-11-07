"""Página principal do CervicalAssist (Streamlit)."""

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
from .constants import DISCLAIMER, ORIGINS, PAGE_ICON, PAGE_TITLE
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
            result = engine.predict(user_input.data, dataset_profile=user_input.origin, generate_xai=True)
        store_analysis(user_input.signature, result, user_input.ground_truth)
    except CervicalAssistError as exc:
        logger.exception("Falha na análise")
        clear_analysis()
        st.error(exc.user_message)
    except Exception:
        logger.exception("Falha inesperada na análise")
        clear_analysis()
        st.error("Falha inesperada durante a análise. Detalhes foram registrados no terminal.")


def _notify_stale(analysis: dict | None, user_input: UserInput) -> None:
    if not analysis or user_input.data is None:
        return
    previous_sha, previous_origin = analysis["sig"]
    current_sha, current_origin = user_input.signature
    if previous_sha == current_sha and previous_origin != current_origin:
        st.info(
            f"A origem mudou ({ORIGINS.get(previous_origin)} → {ORIGINS.get(current_origin, 'não definida')}). "
            "Clique em Analisar imagem para refazer a análise com o novo perfil de CLAHE."
        )


def run() -> None:
    """Ponto de entrada chamado por ``demo/app.py``."""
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
        _notify_stale(analysis, user_input)
        render_disclaimer_footer()
        st.stop()

    result = analysis["result"]
    render_summary(result, analysis.get("ground_truth"))
    render_base_models_table(result)
    render_explainability(result)
    render_stacking_explanation(result)
    render_details(result, user_input.signature[0], user_input.name, analysis.get("ground_truth"))
    render_disclaimer_footer(include_no_validation=True)
