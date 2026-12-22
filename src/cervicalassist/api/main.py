"""Rotas da API. Cada rota traduz HTTP para os serviços e não contém regra de triagem."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Annotated, Any

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

from ..persistence.repository import Repository
from ..services.case_service import NotFoundError
from ..services.settings import Settings
from ..triage.policy import PRIORITY_ORDER, TriagePolicy
from .errors import ServiceUnavailableError, install_error_handlers
from .presenters import analysis_out, case_out, case_summary_out, reference_metrics
from .schemas import (
    AnalysisOut,
    ArtifactStatus,
    AuditEventOut,
    AuditListOut,
    CaseCreatedOut,
    CaseListOut,
    CaseOut,
    HealthOut,
    ModelsOut,
    ProfileOut,
    RejectedOut,
    ReportOut,
    ReviewIn,
    ReviewOut,
)
from .state import AppState, build_state

REPORT_WARNINGS = [
    "Protótipo de pesquisa.",
    "Sem validação clínica.",
    "Não substitui o laudo citopatológico nem a avaliação do profissional.",
]
READ_CHUNK = 1024 * 1024


def get_state(request: Request) -> AppState:
    """Estado da aplicação criado na inicialização."""
    state: AppState = request.app.state.app_state
    return state


def get_ready_state(state: Annotated[AppState, Depends(get_state)]) -> AppState:
    """Estado da aplicação, ou erro 503 se os modelos não foram carregados."""
    if not state.ready:
        raise ServiceUnavailableError(user_message=state.failure or "O serviço de análise está indisponível.")
    return state


State = Annotated[AppState, Depends(get_state)]
ReadyState = Annotated[AppState, Depends(get_ready_state)]


async def read_limited(upload: UploadFile, limit: int) -> bytes:
    """Lê o envio em blocos e para no primeiro que ultrapassa o limite.

    O conteúdo devolvido passa então do limite, e a validação o recusa.
    """
    chunks: list[bytes] = []
    size = 0
    while chunk := await upload.read(READ_CHUNK):
        size += len(chunk)
        if size > limit:
            return b"".join(chunks) + chunk
        chunks.append(chunk)
    return b"".join(chunks)


def create_app(
    settings: Settings | None = None, engine: Any | None = None, policy: TriagePolicy | None = None
) -> FastAPI:
    """Cria a aplicação; os testes passam um motor e uma política próprios."""
    config = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Monta o estado na inicialização e fecha o banco no encerramento."""
        app.state.app_state = build_state(config, engine, policy)
        yield
        app.state.app_state.database.dispose()

    app = FastAPI(
        title="CervicalAssist",
        version="1.0.0",
        description="Apoio à triagem citológica cervical. Protótipo de pesquisa, sem validação clínica.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(config.cors_origins),
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )
    install_error_handlers(app)

    @app.get("/health", response_model=HealthOut, tags=["serviço"])
    def health(state: State) -> Response | HealthOut:
        """Situação do serviço e dos artefatos; responde 503 com o motivo se os modelos não carregaram."""
        if not state.ready or state.runtime is None or state.engine is None:
            body = HealthOut(status="indisponivel", reason=state.failure)
            return JSONResponse(status_code=503, content=body.model_dump())
        artifacts = [ArtifactStatus(name=k, ok=True, sha256=v) for k, v in state.runtime.artifact_hashes.items()]
        return HealthOut(
            status="ok",
            device=state.runtime.device,
            device_name=state.runtime.device_name,
            model_version=state.runtime.model_version,
            code_version=state.runtime.code_version,
            artifacts=artifacts,
        )

    @app.get("/models", response_model=ModelsOut, tags=["serviço"])
    def models(state: ReadyState) -> ModelsOut:
        """Versão do modelo, perfis, política de fila e desempenho de referência."""
        assert state.engine is not None and state.policy is not None and state.runtime is not None
        manifest = state.engine.manifest
        profiles = [
            ProfileOut(
                name=p.name,
                label=p.label,
                clahe_clip_limit=p.clahe_clip_limit,
                research_only=bool(manifest["preprocessing"]["profiles"][p.name].get("research_only", False)),
            )
            for p in state.engine.preprocessor.profiles.values()
        ]
        metrics = reference_metrics(state.settings.metrics_dir)
        return ModelsOut(
            model_version=state.runtime.model_version,
            description=manifest.get("description"),
            class_order=list(manifest["class_order"]),
            canonical_generation=manifest.get("canonical_generation"),
            base_models=[
                {
                    "key": key,
                    "display_name": cfg["display_name"],
                    "architecture": cfg.get("architecture"),
                    "explanation_method": cfg.get("gradcam", {}).get("method"),
                }
                for key, cfg in manifest["base_models"].items()
            ],
            meta_model={"type": state.engine.meta.type_name if state.engine.meta else None},
            profiles=profiles,
            default_profile=str(manifest["preprocessing"].get("default_profile", "external")),
            triage_policy={
                "version": state.policy.version,
                "sha256": state.policy.sha256,
                "hsil_threshold": state.policy.hsil_threshold,
                "entropy_threshold": state.policy.entropy_threshold,
            },
            artifact_hashes=state.runtime.artifact_hashes,
            reference_metrics=metrics,
            external_evaluation_available=any(m.dataset == "cric" for m in metrics),
        )

    async def _create_case(
        state: AppState, background: BackgroundTasks, files: list[UploadFile], profile: str
    ) -> CaseCreatedOut:
        assert state.cases is not None
        limit = state.settings.max_upload_bytes
        payload = [(f.filename or "arquivo", await read_limited(f, limit)) for f in files]
        case_id, analysis_ids, rejected = state.cases.create_case(payload, profile)
        background.add_task(state.cases.process_case, analysis_ids)
        with state.database.session() as session:
            case = Repository(session).get_case(case_id)
            assert case is not None
            body = case_out(case, state.storage)
        return CaseCreatedOut(case=body, rejected=[RejectedOut(filename=r.filename, reason=r.reason) for r in rejected])

    @app.post("/cases", response_model=CaseCreatedOut, status_code=201, tags=["casos"])
    async def create_case(
        state: ReadyState,
        background: BackgroundTasks,
        files: Annotated[list[UploadFile], File()],
        profile: Annotated[str, Form()] = "external",
    ) -> CaseCreatedOut:
        """Cria um caso com várias imagens e processa as análises em segundo plano."""
        return await _create_case(state, background, files, profile)

    @app.post("/analyses", response_model=AnalysisOut, status_code=201, tags=["análises"])
    async def create_analysis(
        state: ReadyState,
        file: Annotated[UploadFile, File()],
        profile: Annotated[str, Form()] = "external",
    ) -> AnalysisOut:
        """Analisa uma única imagem e responde com o resultado pronto."""
        assert state.cases is not None
        content = await read_limited(file, state.settings.max_upload_bytes)
        _, analysis_ids, _ = state.cases.create_case([(file.filename or "arquivo", content)], profile)
        state.cases.process_case(analysis_ids)
        with state.database.session() as session:
            row = Repository(session).get_analysis(analysis_ids[0])
            assert row is not None
            return analysis_out(row, state.storage)

    @app.get("/cases", response_model=CaseListOut, tags=["casos"])
    def list_cases(
        state: State,
        priority: Annotated[str | None, Query()] = None,
        review_status: Annotated[str | None, Query()] = None,
        search: Annotated[str | None, Query(max_length=32)] = None,
    ) -> CaseListOut:
        """Fila de trabalho, por prioridade, risco e data, com filtros opcionais."""
        with state.database.session() as session:
            items = [case_summary_out(c) for c in Repository(session).list_cases()]
        if priority:
            items = [i for i in items if i.priority == priority]
        if review_status:
            items = [i for i in items if i.review_status == review_status]
        if search:
            items = [i for i in items if search.strip().lower() in i.id.lower()]
        items.sort(key=lambda i: (PRIORITY_ORDER.index(i.priority), -(i.risk or 0.0), -i.created_at.timestamp()))
        return CaseListOut(items=items, total=len(items))

    @app.get("/cases/{case_id}", response_model=CaseOut, tags=["casos"])
    def get_case(case_id: str, state: State) -> CaseOut:
        """Caso com todas as suas análises."""
        with state.database.session() as session:
            case = Repository(session).get_case(case_id)
            if case is None:
                raise NotFoundError(user_message="Caso não encontrado.")
            return case_out(case, state.storage)

    @app.get("/cases/{case_id}/report", response_model=ReportOut, tags=["casos"])
    def case_report(case_id: str, state: ReadyState) -> ReportOut:
        """Dados do relatório do caso; a geração fica registrada na auditoria."""
        assert state.cases is not None and state.runtime is not None
        state.cases.register_report(case_id)
        with state.database.session() as session:
            case = Repository(session).get_case(case_id)
            assert case is not None
            body = case_out(case, state.storage)
        return ReportOut(
            generated_at=datetime.now(UTC),
            case=body,
            model_version=state.runtime.model_version,
            code_version=state.runtime.code_version,
            warnings=REPORT_WARNINGS,
        )

    @app.get("/analyses/{analysis_id}", response_model=AnalysisOut, tags=["análises"])
    def get_analysis(analysis_id: str, state: State) -> AnalysisOut:
        """Análise de uma célula com o histórico de revisões."""
        with state.database.session() as session:
            row = Repository(session).get_analysis(analysis_id)
            if row is None:
                raise NotFoundError(user_message="Análise não encontrada.")
            return analysis_out(row, state.storage)

    @app.get("/analyses/{analysis_id}/images/{name}", tags=["análises"])
    def get_image(analysis_id: str, name: str, state: State) -> Response:
        """Imagem original em quadrado ou imagem de entrada das redes, em PNG."""
        if name not in ("original", "model_input"):
            raise NotFoundError(user_message="Imagem não encontrada.")
        path = state.storage.image_file(analysis_id, name)
        if path is None:
            raise NotFoundError(user_message="Imagem não encontrada.")
        return Response(content=path.read_bytes(), media_type="image/png")

    @app.get("/analyses/{analysis_id}/maps/{model}", tags=["análises"])
    def get_map(
        analysis_id: str,
        model: str,
        state: State,
        opacity: Annotated[float, Query(ge=0.0, le=1.0)] = 0.5,
        mode: Annotated[str, Query(pattern="^(overlay|map)$")] = "overlay",
    ) -> Response:
        """Mapa de um modelo em PNG, puro ou sobreposto à imagem."""
        if not model.isidentifier():
            raise NotFoundError(user_message="Mapa não encontrado.")
        content = state.storage.render_map(analysis_id, model, opacity, overlay=mode == "overlay")
        if content is None:
            raise NotFoundError(user_message="Mapa não encontrado.")
        return Response(content=content, media_type="image/png")

    @app.post("/analyses/{analysis_id}/review", response_model=ReviewOut, status_code=201, tags=["análises"])
    def review(analysis_id: str, body: ReviewIn, state: State) -> ReviewOut:
        """Registra a concordância ou a discordância do profissional."""
        review_id = state.reviews.record(analysis_id, body.agrees, body.final_class, body.justification)
        with state.database.session() as session:
            row = Repository(session).get_analysis(analysis_id)
            assert row is not None
            created = next(r for r in row.reviews if r.id == review_id)
            return ReviewOut(
                id=created.id,
                created_at=created.created_at,
                agrees=created.agrees,
                suggested_class=created.suggested_class,
                final_class=created.final_class,
                justification=created.justification,
            )

    @app.get("/audit", response_model=AuditListOut, tags=["auditoria"])
    def audit(
        state: State,
        offset: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
        event_type: Annotated[str | None, Query(max_length=32)] = None,
        entity_id: Annotated[str | None, Query(max_length=32)] = None,
    ) -> AuditListOut:
        """Trilha de auditoria paginada."""
        with state.database.session() as session:
            rows, total = Repository(session).list_audit(offset, limit, event_type, entity_id)
            items = [
                AuditEventOut(
                    id=r.id,
                    created_at=r.created_at,
                    event_type=r.event_type,
                    entity_type=r.entity_type,
                    entity_id=r.entity_id,
                    summary=r.summary,
                )
                for r in rows
            ]
        return AuditListOut(items=items, total=total, offset=offset, limit=limit)

    return app


def app_factory() -> FastAPI:
    """Ponto de entrada do uvicorn."""
    return create_app()
