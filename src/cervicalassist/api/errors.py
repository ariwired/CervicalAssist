"""Conversão das exceções em respostas HTTP com código e mensagem em português."""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from ..errors import (
    CervicalAssistError,
    IntegrityError,
    InvalidImageError,
    MissingArtifactError,
    PreprocessingError,
)
from ..services.case_service import CaseLimitError, NotFoundError
from ..services.review_service import InvalidReviewError

logger = logging.getLogger("cervicalassist.api")


class ServiceUnavailableError(CervicalAssistError):
    """Serviço de análise sem os modelos carregados."""

    default_user_message = "O serviço de análise está indisponível."


ERROR_MAP: tuple[tuple[type[CervicalAssistError], int, str], ...] = (
    (NotFoundError, 404, "nao_encontrado"),
    (InvalidImageError, 422, "imagem_invalida"),
    (CaseLimitError, 413, "limite_do_caso"),
    (InvalidReviewError, 422, "revisao_invalida"),
    (PreprocessingError, 422, "perfil_invalido"),
    (ServiceUnavailableError, 503, "servico_indisponivel"),
    (IntegrityError, 503, "artefato_divergente"),
    (MissingArtifactError, 503, "artefato_ausente"),
)


def error_response(status: int, code: str, message: str) -> JSONResponse:
    """Monta a resposta de erro no formato comum da API."""
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


def install_error_handlers(app: FastAPI) -> None:
    """Registra os tratadores; erros inesperados vão para o log e não expõem detalhes."""

    @app.exception_handler(CervicalAssistError)
    async def _domain(_: Request, exc: CervicalAssistError) -> JSONResponse:
        for kind, status, code in ERROR_MAP:
            if isinstance(exc, kind):
                return error_response(status, code, exc.user_message)
        logger.error("domain error: %s", exc)
        return error_response(500, "erro_interno", exc.default_user_message)

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        return error_response(422, "requisicao_invalida", "Os dados enviados são inválidos ou estão incompletos.")

    @app.exception_handler(StarletteHTTPException)
    async def _http(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        messages = {404: "Recurso não encontrado.", 405: "Método não permitido."}
        return error_response(
            exc.status_code, f"http_{exc.status_code}", messages.get(exc.status_code, "Requisição não atendida.")
        )

    @app.exception_handler(Exception)
    async def _unexpected(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("unexpected error", exc_info=exc)
        return error_response(500, "erro_interno", "Erro interno. A ocorrência foi registrada.")
