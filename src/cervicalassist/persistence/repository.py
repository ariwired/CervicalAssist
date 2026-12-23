"""Consultas e gravações sobre as tabelas, dentro de uma sessão aberta pelo chamador."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from .models import AnalysisRow, AuditEventRow, CaseRow, ReviewRow

STATUS_PENDING = "pendente"
STATUS_DONE = "concluida"
STATUS_FAILED = "falhou"


def now() -> datetime:
    """Instante atual em UTC."""
    return datetime.now(UTC)


def new_id() -> str:
    """Identificador aleatório de 12 caracteres hexadecimais."""
    return uuid.uuid4().hex[:12]


class Repository:
    """Operações de leitura e escrita; quem abriu a sessão confirma a transação."""

    def __init__(self, session: Session):
        self.session = session

    def add_audit(self, event_type: str, entity_type: str, entity_id: str, summary: str) -> AuditEventRow:
        """Acrescenta um evento à trilha de auditoria."""
        row = AuditEventRow(
            created_at=now(), event_type=event_type, entity_type=entity_type, entity_id=entity_id, summary=summary
        )
        self.session.add(row)
        return row

    def create_case(self, profile: str, total_images: int) -> CaseRow:
        """Cria um caso."""
        row = CaseRow(id=new_id(), created_at=now(), profile=profile, total_images=total_images)
        self.session.add(row)
        return row

    def create_pending_analysis(
        self, case: CaseRow, position: int, image_sha256: str, width: int, height: int, image_format: str
    ) -> AnalysisRow:
        """Cria uma análise pendente para uma imagem do caso."""
        row = AnalysisRow(
            id=new_id(),
            case_id=case.id,
            position=position,
            created_at=now(),
            status=STATUS_PENDING,
            image_sha256=image_sha256,
            image_width=width,
            image_height=height,
            image_format=image_format,
            profile=case.profile,
        )
        self.session.add(row)
        return row

    def get_case(self, case_id: str) -> CaseRow | None:
        """Busca o caso com as análises e as revisões carregadas."""
        statement = (
            select(CaseRow)
            .where(CaseRow.id == case_id)
            .options(selectinload(CaseRow.analyses).selectinload(AnalysisRow.reviews))
        )
        return self.session.scalars(statement).first()

    def list_cases(self) -> list[CaseRow]:
        """Lista todos os casos com as análises e as revisões carregadas."""
        statement = select(CaseRow).options(selectinload(CaseRow.analyses).selectinload(AnalysisRow.reviews))
        return list(self.session.scalars(statement).all())

    def get_analysis(self, analysis_id: str) -> AnalysisRow | None:
        """Busca a análise com as revisões carregadas."""
        statement = select(AnalysisRow).where(AnalysisRow.id == analysis_id).options(selectinload(AnalysisRow.reviews))
        return self.session.scalars(statement).first()

    def pending_analyses(self, case_id: str) -> list[AnalysisRow]:
        """Análises pendentes do caso, na ordem do envio."""
        statement = (
            select(AnalysisRow)
            .where(AnalysisRow.case_id == case_id, AnalysisRow.status == STATUS_PENDING)
            .order_by(AnalysisRow.position)
        )
        return list(self.session.scalars(statement).all())

    def has_other_pending(self, row: AnalysisRow) -> bool:
        """Informa se outra análise pendente usa a mesma imagem."""
        statement = select(func.count()).where(
            AnalysisRow.image_sha256 == row.image_sha256,
            AnalysisRow.status == STATUS_PENDING,
            AnalysisRow.id != row.id,
        )
        return bool(self.session.scalar(statement))

    def complete_analysis(self, row: AnalysisRow, fields: dict[str, Any]) -> None:
        """Preenche os campos do resultado e marca a análise como concluída."""
        for key, value in fields.items():
            setattr(row, key, value)
        row.status = STATUS_DONE

    def fail_analysis(self, row: AnalysisRow, error: str) -> None:
        """Marca a análise como falha, com a mensagem para o usuário."""
        row.status = STATUS_FAILED
        row.error = error

    def add_review(self, analysis: AnalysisRow, agrees: bool, final_class: str, justification: str | None) -> ReviewRow:
        """Acrescenta uma revisão com a classe sugerida e a final."""
        row = ReviewRow(
            analysis_id=analysis.id,
            created_at=now(),
            agrees=agrees,
            suggested_class=analysis.predicted_class or "",
            final_class=final_class,
            justification=justification,
        )
        self.session.add(row)
        return row

    def list_audit(
        self, offset: int, limit: int, event_type: str | None = None, entity_id: str | None = None
    ) -> tuple[list[AuditEventRow], int]:
        """Página de eventos, do mais recente ao mais antigo, e o total com os mesmos filtros."""
        statement = select(AuditEventRow)
        count = select(func.count()).select_from(AuditEventRow)
        if event_type:
            statement = statement.where(AuditEventRow.event_type == event_type)
            count = count.where(AuditEventRow.event_type == event_type)
        if entity_id:
            statement = statement.where(AuditEventRow.entity_id == entity_id)
            count = count.where(AuditEventRow.entity_id == entity_id)
        rows = self.session.scalars(statement.order_by(AuditEventRow.id.desc()).offset(offset).limit(limit)).all()
        return list(rows), int(self.session.scalar(count) or 0)
