"""Esquemas de entrada e de saída da API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

ClassName = Literal["HSIL", "LSIL", "NILM"]


class ErrorBody(BaseModel):
    """Código e mensagem de um erro."""

    code: str
    message: str


class ArtifactStatus(BaseModel):
    """Artefato carregado e o seu hash."""

    name: str
    ok: bool
    sha256: str | None = None


class HealthOut(BaseModel):
    """Situação do serviço."""

    status: Literal["ok", "indisponivel"]
    reason: str | None = None
    device: str | None = None
    device_name: str | None = None
    model_version: str | None = None
    code_version: str | None = None
    artifacts: list[ArtifactStatus] = Field(default_factory=list)


class ProfileOut(BaseModel):
    """Perfil de pré-processamento oferecido na criação do caso."""

    name: str
    label: str
    clahe_clip_limit: float
    research_only: bool


class ReferenceMetric(BaseModel):
    """Métrica registrada de um classificador num conjunto, com intervalo de confiança."""

    dataset: str
    classifier: str
    metric: str
    value: float | None
    ci_low: float | None = None
    ci_high: float | None = None
    n_cells: int | None = None


class ModelsOut(BaseModel):
    """Descrição do modelo em uso."""

    model_version: str
    description: str | None
    class_order: list[str]
    canonical_generation: dict[str, Any] | None
    base_models: list[dict[str, Any]]
    meta_model: dict[str, Any]
    profiles: list[ProfileOut]
    default_profile: str
    triage_policy: dict[str, Any]
    artifact_hashes: dict[str, str]
    reference_metrics: list[ReferenceMetric]
    external_evaluation_available: bool


class ReviewIn(BaseModel):
    """Decisão do profissional sobre uma análise."""

    agrees: bool
    final_class: ClassName | None = None
    justification: str | None = Field(default=None, max_length=2000)


class ReviewOut(BaseModel):
    """Revisão gravada."""

    id: int
    created_at: datetime
    agrees: bool
    suggested_class: str
    final_class: str
    justification: str | None


class AnalysisOut(BaseModel):
    """Análise de uma célula."""

    id: str
    case_id: str
    position: int
    created_at: datetime
    status: str
    error: str | None
    image: dict[str, Any]
    profile: str
    predicted_class: str | None
    confidence: float | None
    hsil_probability: float | None
    priority: str | None
    triage_rule: str | None
    result: dict[str, Any] | None
    model_version: str | None
    artifact_hashes: dict[str, Any] | None
    code_version: str | None
    policy_version: str | None
    policy_sha256: str | None
    reviews: list[ReviewOut]
    images: dict[str, str]
    maps: dict[str, str]


class CaseSummaryOut(BaseModel):
    """Resumo do caso exibido na fila."""

    id: str
    created_at: datetime
    profile: str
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


class RejectedOut(BaseModel):
    """Arquivo recusado no envio."""

    filename: str
    reason: str


class CaseOut(CaseSummaryOut):
    """Caso com as análises."""

    analyses: list[AnalysisOut]


class CaseCreatedOut(BaseModel):
    """Caso criado e arquivos recusados."""

    case: CaseOut
    rejected: list[RejectedOut]


class CaseListOut(BaseModel):
    """Casos da fila."""

    items: list[CaseSummaryOut]
    total: int


class ReportOut(BaseModel):
    """Relatório do caso com os avisos de uso."""

    generated_at: datetime
    case: CaseOut
    model_version: str
    code_version: str
    warnings: list[str]


class AuditEventOut(BaseModel):
    """Evento da trilha de auditoria."""

    id: int
    created_at: datetime
    event_type: str
    entity_type: str
    entity_id: str
    summary: str


class AuditListOut(BaseModel):
    """Página da trilha de auditoria."""

    items: list[AuditEventOut]
    total: int
    offset: int
    limit: int
