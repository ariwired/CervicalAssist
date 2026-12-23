"""Exceções do pacote, cada uma com uma mensagem técnica e outra para exibir na interface."""

from __future__ import annotations


class CervicalAssistError(Exception):
    """Base das exceções do pacote.

    O texto da exceção vai para o log; user_message é o que a API devolve ao usuário.
    """

    default_user_message = "Erro inesperado no pipeline de inferência."

    def __init__(self, message: str | None = None, *, user_message: str | None = None):
        super().__init__(message or user_message or self.default_user_message)
        self.user_message = user_message or message or self.default_user_message


class ManifestError(CervicalAssistError):
    """Manifesto do modelo ausente, ilegível ou incoerente."""

    default_user_message = "O model_manifest.json está ausente ou inválido."


class InvalidImageError(CervicalAssistError):
    """Arquivo que não pode ser lido como imagem ou que tem dimensões fora do limite."""

    default_user_message = "O arquivo enviado não é uma imagem válida."


class PreprocessingError(CervicalAssistError):
    """Perfil inválido ou falha ao preparar a imagem para as redes."""

    default_user_message = "Falha no pré-processamento da imagem."


class MissingArtifactError(CervicalAssistError):
    """Pesos, meta-modelo ou arquivos de predição que não foram encontrados."""

    default_user_message = "Há artefatos necessários ausentes."

    def __init__(self, artifacts: list[str]):
        self.artifacts = list(artifacts)
        msg = "\n".join(f"MISSING ARTIFACT: {a}" for a in self.artifacts)
        super().__init__(msg, user_message=msg)


class IncompatibleCheckpointError(CervicalAssistError):
    """Checkpoint ilegível ou com pesos que não encaixam na arquitetura."""

    default_user_message = "Checkpoint ilegível ou incompatível com a arquitetura esperada."


class IntegrityError(CervicalAssistError):
    """Artefato cujo SHA-256 difere do registrado no manifesto."""

    default_user_message = "Um artefato do modelo não corresponde ao hash registrado."


class MetaModelError(CervicalAssistError):
    """Meta-modelo ilegível ou incompatível com as entradas esperadas."""

    default_user_message = "Falha no meta-modelo de stacking."


class InferenceError(CervicalAssistError):
    """Saída inválida de um modelo-base."""

    default_user_message = "Falha na inferência dos modelos."


class XAIError(CervicalAssistError):
    """Falha ao gerar o mapa de um modelo; não interrompe a análise."""

    default_user_message = "Falha ao gerar o Grad-CAM."
