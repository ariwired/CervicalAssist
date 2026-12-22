"""Criação, processamento e resumo dos casos."""

from __future__ import annotations

from dataclasses import dataclass

from ..errors import CervicalAssistError, InvalidImageError
from ..persistence.database import Database
from ..persistence.models import AnalysisRow, CaseRow
from ..persistence.repository import STATUS_DONE, STATUS_PENDING, Repository
from ..triage.policy import INCONCLUSIVE, PRIORITY, PRIORITY_ORDER, ROUTINE
from .analysis_service import AnalysisService
from .storage import ArtifactStorage
from .uploads import ValidatedUpload, validate_upload

EVENT_CASE_CREATED = "caso_criado"
EVENT_REPORT_GENERATED = "relatorio_gerado"

REVIEW_PENDING = "pendente"
REVIEW_IN_PROGRESS = "em_revisao"
REVIEW_DONE = "concluida"


class CaseLimitError(CervicalAssistError):
    """Caso com mais imagens do que o permitido."""

    default_user_message = "O caso excede o número máximo de imagens."


class NotFoundError(CervicalAssistError):
    """Caso, análise ou imagem que não existe."""

    default_user_message = "Registro não encontrado."


@dataclass(frozen=True)
class RejectedUpload:
    """Arquivo recusado, com o motivo para exibir ao usuário."""

    filename: str
    reason: str


@dataclass(frozen=True)
class CaseSummary:
    """Situação do caso para a fila: prioridade, risco, contagens e estado da revisão."""

    priority: str
    risk: float | None
    n_cells: int
    n_processed: int
    n_failed: int
    n_priority: int
    n_inconclusive: int
    n_reviewed: int
    review_status: str
    processing: bool


def summarize_case(case: CaseRow) -> CaseSummary:
    """Resumo do caso para a fila de trabalho.

    A prioridade do caso é a mais alta entre as células concluídas e o risco é
    o maior P(HSIL). O estado de revisão considera só as células concluídas.
    """
    done = [a for a in case.analyses if a.status == STATUS_DONE]
    pending = [a for a in case.analyses if a.status == STATUS_PENDING]
    priorities = [a.priority for a in done if a.priority]
    priority = next((p for p in PRIORITY_ORDER if p in priorities), ROUTINE)
    risks = [a.hsil_probability for a in done if a.hsil_probability is not None]
    reviewed = sum(1 for a in done if a.reviews)
    if reviewed == 0:
        review_status = REVIEW_PENDING
    elif reviewed < len(done):
        review_status = REVIEW_IN_PROGRESS
    else:
        review_status = REVIEW_DONE
    return CaseSummary(
        priority,
        max(risks) if risks else None,
        len(case.analyses),
        len(done),
        sum(1 for a in case.analyses if a.status not in (STATUS_DONE, STATUS_PENDING)),
        sum(1 for p in priorities if p == PRIORITY),
        sum(1 for p in priorities if p == INCONCLUSIVE),
        reviewed,
        review_status,
        bool(pending),
    )


def analysis_sort_key(row: AnalysisRow) -> tuple[int, float, int]:
    """Ordena as células pela prioridade, depois pelo maior P(HSIL) e pela posição no envio."""
    rank = PRIORITY_ORDER.index(row.priority) if row.priority in PRIORITY_ORDER else len(PRIORITY_ORDER)
    return rank, -(row.hsil_probability or 0.0), row.position


class CaseService:
    """Operações sobre casos, com os limites de tamanho e de quantidade de imagens."""

    def __init__(
        self,
        database: Database,
        storage: ArtifactStorage,
        analysis_service: AnalysisService,
        max_upload_bytes: int,
        max_images: int,
    ):
        self.database = database
        self.storage = storage
        self.analysis_service = analysis_service
        self.max_upload_bytes = max_upload_bytes
        self.max_images = max_images

    def create_case(self, files: list[tuple[str, bytes]], profile: str) -> tuple[str, list[str], list[RejectedUpload]]:
        """Valida os arquivos, cria o caso e deixa as análises pendentes.

        Arquivos inválidos são devolvidos com o motivo e não impedem a criação
        do caso com os demais. Sem nenhum arquivo válido o caso não é criado.
        """
        self.analysis_service.engine.preprocessor.get_profile(profile)
        if len(files) > self.max_images:
            raise CaseLimitError(user_message=f"Um caso aceita no máximo {self.max_images} imagens.")
        accepted: list[ValidatedUpload] = []
        rejected: list[RejectedUpload] = []
        for filename, content in files:
            try:
                accepted.append(validate_upload(content, self.max_upload_bytes))
            except InvalidImageError as exc:
                rejected.append(RejectedUpload(filename, exc.user_message))
        if not accepted:
            reason = rejected[0].reason if rejected else "Nenhuma imagem enviada."
            raise InvalidImageError("no valid uploads", user_message=reason)
        with self.database.session() as session:
            repo = Repository(session)
            case = repo.create_case(profile.strip().lower(), len(accepted))
            ids = []
            for position, upload in enumerate(accepted):
                self.storage.save_upload(upload.sha256, upload.content)
                row = repo.create_pending_analysis(
                    case, position, upload.sha256, upload.width, upload.height, upload.image_format
                )
                ids.append(row.id)
            repo.add_audit(EVENT_CASE_CREATED, "caso", case.id, f"Caso criado com {len(accepted)} imagem(ns)")
            case_id = case.id
        return case_id, ids, rejected

    def process_case(self, analysis_ids: list[str]) -> None:
        """Processa em sequência as análises do caso."""
        for analysis_id in analysis_ids:
            self.analysis_service.process(analysis_id)

    def register_report(self, case_id: str) -> None:
        """Registra na auditoria que o relatório do caso foi gerado."""
        with self.database.session() as session:
            repo = Repository(session)
            if repo.get_case(case_id) is None:
                raise NotFoundError(user_message="Caso não encontrado.")
            repo.add_audit(EVENT_REPORT_GENERATED, "caso", case_id, "Relatório do caso gerado")
