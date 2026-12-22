"""Tabelas do banco: casos, análises, revisões e eventos de auditoria."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Base declarativa das tabelas."""

    pass


class CaseRow(Base):
    """Conjunto de imagens enviado de uma vez, sem dados de paciente."""

    __tablename__ = "cases"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    profile: Mapped[str] = mapped_column(String(32))
    total_images: Mapped[int] = mapped_column(Integer, default=0)

    analyses: Mapped[list[AnalysisRow]] = relationship(
        back_populates="case", order_by="AnalysisRow.position", cascade="all, delete-orphan"
    )


class AnalysisRow(Base):
    """Análise de uma célula: imagem, sugestão, prioridade e versões usadas."""

    __tablename__ = "analyses"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    case_id: Mapped[str] = mapped_column(ForeignKey("cases.id"), index=True)
    position: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    status: Mapped[str] = mapped_column(String(16), index=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)

    image_sha256: Mapped[str] = mapped_column(String(64), index=True)
    image_width: Mapped[int] = mapped_column(Integer)
    image_height: Mapped[int] = mapped_column(Integer)
    image_format: Mapped[str] = mapped_column(String(16))
    profile: Mapped[str] = mapped_column(String(32))

    predicted_class: Mapped[str | None] = mapped_column(String(8), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    hsil_probability: Mapped[float | None] = mapped_column(Float, nullable=True, index=True)
    priority: Mapped[str | None] = mapped_column(String(16), nullable=True, index=True)
    triage_rule: Mapped[str | None] = mapped_column(String(32), nullable=True)
    result: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)

    model_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    artifact_hashes: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    code_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    policy_version: Mapped[str | None] = mapped_column(String(16), nullable=True)
    policy_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)

    case: Mapped[CaseRow] = relationship(back_populates="analyses")
    reviews: Mapped[list[ReviewRow]] = relationship(
        back_populates="analysis", order_by="ReviewRow.created_at", cascade="all, delete-orphan"
    )


class ReviewRow(Base):
    """Decisão do profissional sobre uma análise; a tabela só aceita inserção."""

    __tablename__ = "reviews"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[str] = mapped_column(ForeignKey("analyses.id"), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    agrees: Mapped[bool] = mapped_column(Boolean)
    suggested_class: Mapped[str] = mapped_column(String(8))
    final_class: Mapped[str] = mapped_column(String(8))
    justification: Mapped[str | None] = mapped_column(Text, nullable=True)

    analysis: Mapped[AnalysisRow] = relationship(back_populates="reviews")


class AuditEventRow(Base):
    """Evento da trilha de auditoria; a tabela só aceita inserção."""

    __tablename__ = "audit_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    event_type: Mapped[str] = mapped_column(String(32), index=True)
    entity_type: Mapped[str] = mapped_column(String(16))
    entity_id: Mapped[str] = mapped_column(String(32), index=True)
    summary: Mapped[str] = mapped_column(Text)
