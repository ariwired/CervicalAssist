"""Estado compartilhado pelas rotas, montado na inicialização."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from ..errors import CervicalAssistError
from ..inference import InferenceEngine
from ..persistence.database import Database
from ..services.analysis_service import AnalysisService, RuntimeInfo, describe_runtime
from ..services.case_service import CaseService
from ..services.review_service import ReviewService
from ..services.settings import Settings
from ..services.storage import ArtifactStorage
from ..triage.policy import TriagePolicy, load_policy

logger = logging.getLogger("cervicalassist.api")


@dataclass
class AppState:
    """Serviços e recursos da aplicação; failure guarda o motivo se o motor não carregou."""

    settings: Settings
    database: Database
    storage: ArtifactStorage
    reviews: ReviewService
    engine: InferenceEngine | None = None
    policy: TriagePolicy | None = None
    runtime: RuntimeInfo | None = None
    analyses: AnalysisService | None = None
    cases: CaseService | None = None
    failure: str | None = None

    @property
    def ready(self) -> bool:
        """Verdadeiro se os modelos foram carregados."""
        return self.cases is not None


def build_state(settings: Settings, engine: Any | None = None, policy: TriagePolicy | None = None) -> AppState:
    """Monta o estado da aplicação e tenta carregar o motor de inferência.

    Falhas de artefato (ausente, ilegível ou com hash divergente) não derrubam
    o serviço: ficam registradas para que a rota de saúde responda 503 com o
    motivo e as rotas de análise recusem novas requisições.
    """
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    database = Database(settings.resolved_database_url)
    database.migrate()
    storage = ArtifactStorage(settings.data_dir)
    state = AppState(settings, database, storage, ReviewService(database))
    try:
        state.engine = engine or InferenceEngine(manifest_path=settings.manifest_path, device=settings.device)
        state.policy = policy or load_policy(settings.policy_path)
        assert state.engine is not None
        state.runtime = describe_runtime(state.engine, settings.code_version)
        state.analyses = AnalysisService(
            state.engine, state.policy, database, storage, state.runtime, settings.store_uploads
        )
        state.cases = CaseService(
            database, storage, state.analyses, settings.max_upload_bytes, settings.max_images_per_case
        )
    except CervicalAssistError as exc:
        logger.error("engine unavailable: %s", exc)
        state.failure = exc.user_message
    except (OSError, KeyError, ValueError) as exc:
        logger.exception("engine unavailable")
        state.failure = f"Falha ao carregar os artefatos do modelo: {type(exc).__name__}."
    return state
