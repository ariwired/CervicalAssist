from __future__ import annotations


class CervicalAssistError(Exception):
    default_user_message = "Erro inesperado no pipeline de inferência."

    def __init__(self, message: str | None = None, *, user_message: str | None = None):
        super().__init__(message or user_message or self.default_user_message)
        self.user_message = user_message or message or self.default_user_message


class ManifestError(CervicalAssistError):
    default_user_message = "O model_manifest.json está ausente ou inválido."


class InvalidImageError(CervicalAssistError):
    default_user_message = "O arquivo enviado não é uma imagem válida."


class PreprocessingError(CervicalAssistError):
    default_user_message = "Falha no pré-processamento da imagem."


class MissingArtifactError(CervicalAssistError):
    default_user_message = "Há artefatos necessários ausentes."

    def __init__(self, artifacts: list[str]):
        self.artifacts = list(artifacts)
        msg = "\n".join(f"MISSING ARTIFACT: {a}" for a in self.artifacts)
        super().__init__(msg, user_message=msg)


class IncompatibleCheckpointError(CervicalAssistError):
    default_user_message = "Checkpoint ilegível ou incompatível com a arquitetura esperada."


class IntegrityError(CervicalAssistError):
    default_user_message = "Um artefato do modelo não corresponde ao hash registrado."


class MetaModelError(CervicalAssistError):
    default_user_message = "Falha no meta-modelo de stacking."


class InferenceError(CervicalAssistError):
    default_user_message = "Falha na inferência dos modelos."


class XAIError(CervicalAssistError):
    default_user_message = "Falha ao gerar o Grad-CAM."
