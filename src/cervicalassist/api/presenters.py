"""Conversão das linhas do banco nos esquemas de resposta da API."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..persistence.models import AnalysisRow, CaseRow, ReviewRow
from ..persistence.repository import STATUS_DONE
from ..services.case_service import analysis_sort_key, summarize_case
from ..services.storage import ArtifactStorage
from .schemas import AnalysisOut, CaseOut, CaseSummaryOut, ReferenceMetric, ReviewOut

REFERENCE_METRICS = ("sensitivity_HSIL", "accuracy", "f1_macro", "kappa_quadratic", "hsil_to_nilm_rate")
REFERENCE_SOURCES = (
    ("internal_test", ("test", "test:herlev", "test:sipakmed")),
    ("external_cric", ("cric",)),
)


def review_out(row: ReviewRow) -> ReviewOut:
    """Revisão no formato da API."""
    return ReviewOut(
        id=row.id,
        created_at=row.created_at,
        agrees=row.agrees,
        suggested_class=row.suggested_class,
        final_class=row.final_class,
        justification=row.justification,
    )


def analysis_out(row: AnalysisRow, storage: ArtifactStorage) -> AnalysisOut:
    """Análise no formato da API, com os endereços das imagens e dos mapas gravados."""
    images: dict[str, str] = {}
    maps: dict[str, str] = {}
    if row.status == STATUS_DONE:
        for name in ("original", "model_input"):
            if storage.image_file(row.id, name):
                images[name] = f"/analyses/{row.id}/images/{name}"
        for model in (row.result or {}).get("maps", {}):
            if storage.has_heatmap(row.id, model):
                maps[model] = f"/analyses/{row.id}/maps/{model}"
    return AnalysisOut(
        id=row.id,
        case_id=row.case_id,
        position=row.position,
        created_at=row.created_at,
        status=row.status,
        error=row.error,
        image={
            "sha256": row.image_sha256,
            "width": row.image_width,
            "height": row.image_height,
            "format": row.image_format,
        },
        profile=row.profile,
        predicted_class=row.predicted_class,
        confidence=row.confidence,
        hsil_probability=row.hsil_probability,
        priority=row.priority,
        triage_rule=row.triage_rule,
        result=row.result,
        model_version=row.model_version,
        artifact_hashes=row.artifact_hashes,
        code_version=row.code_version,
        policy_version=row.policy_version,
        policy_sha256=row.policy_sha256,
        reviews=[review_out(r) for r in row.reviews],
        images=images,
        maps=maps,
    )


def case_summary_out(case: CaseRow) -> CaseSummaryOut:
    """Resumo do caso no formato da API."""
    s = summarize_case(case)
    return CaseSummaryOut(
        id=case.id,
        created_at=case.created_at,
        profile=case.profile,
        priority=s.priority,
        risk=s.risk,
        n_cells=s.n_cells,
        n_processed=s.n_processed,
        n_failed=s.n_failed,
        n_priority=s.n_priority,
        n_inconclusive=s.n_inconclusive,
        n_reviewed=s.n_reviewed,
        review_status=s.review_status,
        processing=s.processing,
    )


def case_out(case: CaseRow, storage: ArtifactStorage) -> CaseOut:
    """Caso completo, com as análises na ordem de revisão."""
    ordered = sorted(case.analyses, key=analysis_sort_key)
    return CaseOut(**case_summary_out(case).model_dump(), analyses=[analysis_out(a, storage) for a in ordered])


def reference_metrics(metrics_dir: Path) -> list[ReferenceMetric]:
    """Lê do ledger as métricas de referência mostradas na página do modelo."""
    out: list[ReferenceMetric] = []
    for name, datasets in REFERENCE_SOURCES:
        path = metrics_dir / f"{name}.json"
        if not path.is_file():
            continue
        ledger: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        for e in ledger["entries"]:
            if e["dataset"] in datasets and e["metric"] in REFERENCE_METRICS and "-vs-" not in e["classifier"]:
                out.append(
                    ReferenceMetric(
                        dataset=e["dataset"],
                        classifier=e["classifier"],
                        metric=e["metric"],
                        value=e["value"],
                        ci_low=e.get("ci_low"),
                        ci_high=e.get("ci_high"),
                        n_cells=e.get("n_cells"),
                    )
                )
    return out
