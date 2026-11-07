"""Hierarquia única de exceções do CervicalAssist.

Toda exceção carrega duas mensagens: a técnica (``str(exc)``), destinada ao
log, e ``user_message``, segura para exibição na interface, sem caminhos
internos nem *stack trace*.
"""

from __future__ import annotations


class CervicalAssistError(Exception):
    """Exceção base do pacote.

    Args:
        message: Descrição técnica do erro, registrada em log.
        user_message: Texto exibido ao usuário. Quando omitido, usa
            ``message`` ou, na falta dele, ``default_user_message``.
    """

    default_user_message = "Erro inesperado no pipeline de inferência."

    def __init__(self, message: str | None = None, *, user_message: str | None = None):
        super().__init__(message or user_message or self.default_user_message)
        self.user_message = user_message or message or self.default_user_message


class ManifestError(CervicalAssistError):
    """O ``model_manifest.json`` está ausente, ilegível ou inconsistente."""

    default_user_message = "O model_manifest.json está ausente ou inválido."


class InvalidImageError(CervicalAssistError):
    """O arquivo recebido não pôde ser decodificado ou viola os limites de tamanho."""

    default_user_message = "O arquivo enviado não é uma imagem válida."


class PreprocessingError(CervicalAssistError):
    """Falha ao aplicar CLAHE, padding, redimensionamento ou normalização."""

    default_user_message = "Falha no pré-processamento da imagem."


class MissingArtifactError(CervicalAssistError):
    """Um ou mais artefatos obrigatórios (checkpoints, meta-modelo) não existem.

    Args:
        artifacts: Descrição de cada artefato ausente, uma por item.
    """

    default_user_message = "Há artefatos necessários ausentes."

    def __init__(self, artifacts: list[str]):
        self.artifacts = list(artifacts)
        msg = "\n".join(f"MISSING ARTIFACT: {a}" for a in self.artifacts)
        super().__init__(msg, user_message=msg)


class IncompatibleCheckpointError(CervicalAssistError):
    """O checkpoint é ilegível ou não corresponde à arquitetura declarada."""

    default_user_message = "Checkpoint ilegível ou incompatível com a arquitetura esperada."


class IntegrityError(CervicalAssistError):
    """O SHA-256 de um artefato difere do valor registrado no manifest."""

    default_user_message = "Um artefato não corresponde à soma de verificação registrada."


class MetaModelError(CervicalAssistError):
    """Falha ao montar features, carregar ou executar o meta-modelo de stacking."""

    default_user_message = "Falha no meta-modelo de stacking."


class InferenceError(CervicalAssistError):
    """Um modelo-base produziu saída com forma ou valores inválidos."""

    default_user_message = "Falha na inferência dos modelos."


class XAIError(CervicalAssistError):
    """Falha ao gerar o mapa Grad-CAM de um modelo-base."""

    default_user_message = "Falha ao gerar o Grad-CAM."
