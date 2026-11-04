from __future__ import annotations

import logging

import streamlit as st

from ..errors import CervicalAssistError, MissingArtifactError
from ..inference import InferenceEngine

logger = logging.getLogger("cervicalassist.app")

ANALYSIS_KEY = "analysis"


@st.cache_resource(show_spinner="Carregando modelos (uma única vez)...")
def load_engine() -> InferenceEngine:
    return InferenceEngine()


def init_engine() -> tuple[InferenceEngine | None, CervicalAssistError | None]:
    try:
        return load_engine(), None
    except MissingArtifactError as exc:
        return None, exc
    except CervicalAssistError as exc:
        logger.exception("Falha ao inicializar o engine")
        return None, exc
    except Exception:
        logger.exception("Falha inesperada ao inicializar o engine")
        return None, CervicalAssistError("Falha inesperada ao carregar os modelos. Veja o log do terminal.")


def get_analysis() -> dict | None:
    return st.session_state.get(ANALYSIS_KEY)


def store_analysis(signature: tuple, result: dict) -> None:
    st.session_state[ANALYSIS_KEY] = {"sig": signature, "result": result}


def clear_analysis() -> None:
    st.session_state.pop(ANALYSIS_KEY, None)
