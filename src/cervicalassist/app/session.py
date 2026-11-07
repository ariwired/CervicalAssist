"""Estado da sessão Streamlit e ciclo de vida do engine."""

from __future__ import annotations

import logging

import streamlit as st

from ..errors import CervicalAssistError
from ..inference import InferenceEngine

logger = logging.getLogger("cervicalassist.app")

ANALYSIS_KEY = "analysis"


@st.cache_resource(show_spinner="Carregando e aquecendo os modelos (uma única vez)...")
def load_engine() -> InferenceEngine:
    """Carrega o engine uma vez por processo e executa o aquecimento.

    O aquecimento é tolerante a falhas: se ele falhar, o engine continua
    utilizável e a primeira análise apenas será mais lenta.
    """
    engine = InferenceEngine()
    try:
        engine.warmup()
    except Exception:
        logger.exception("Aquecimento falhou (ignorado).")
    return engine


def init_engine() -> tuple[InferenceEngine | None, CervicalAssistError | None]:
    """Obtém o engine compartilhado sem propagar exceções para a página.

    Returns:
        ``(engine, None)`` em sucesso ou ``(None, erro)`` em falha, com
        mensagem própria para a interface.
    """
    try:
        return load_engine(), None
    except CervicalAssistError as exc:
        logger.exception("Falha ao inicializar o engine")
        return None, exc
    except Exception:
        logger.exception("Falha inesperada ao inicializar o engine")
        return None, CervicalAssistError("Falha inesperada ao carregar os modelos. Veja o log do terminal.")


def get_analysis() -> dict | None:
    """Última análise armazenada na sessão, se houver."""
    return st.session_state.get(ANALYSIS_KEY)


def store_analysis(signature: tuple, result: dict, ground_truth: dict | None = None) -> None:
    """Armazena o resultado associado à assinatura da entrada que o gerou."""
    st.session_state[ANALYSIS_KEY] = {"sig": signature, "result": result, "ground_truth": ground_truth}


def clear_analysis() -> None:
    """Descarta a análise armazenada."""
    st.session_state.pop(ANALYSIS_KEY, None)
