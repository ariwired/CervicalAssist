"""Registro da decisão do profissional."""

from __future__ import annotations

from ..errors import CervicalAssistError
from ..evaluation.metrics import CLASS_NAMES
from ..persistence.database import Database
from ..persistence.repository import STATUS_DONE, Repository
from .case_service import NotFoundError

EVENT_REVIEW_RECORDED = "revisao_registrada"
MAX_JUSTIFICATION = 2000


class InvalidReviewError(CervicalAssistError):
    """Revisão incompleta ou incoerente com a sugestão."""

    default_user_message = "Revisão inválida."


class ReviewService:
    """Grava revisões sem alterar a análise revisada."""

    def __init__(self, database: Database):
        self.database = database

    def record(self, analysis_id: str, agrees: bool, final_class: str | None, justification: str | None) -> int:
        """Grava a decisão do profissional sem alterar a sugestão do sistema.

        Ao concordar, a classe final é a sugerida. Ao discordar, é obrigatório
        informar uma classe diferente da sugerida. Cada chamada cria um novo
        registro; revisões anteriores permanecem no histórico.
        """
        text = (justification or "").strip() or None
        if text and len(text) > MAX_JUSTIFICATION:
            raise InvalidReviewError(user_message=f"A justificativa aceita até {MAX_JUSTIFICATION} caracteres.")
        with self.database.session() as session:
            repo = Repository(session)
            analysis = repo.get_analysis(analysis_id)
            if analysis is None:
                raise NotFoundError(user_message="Análise não encontrada.")
            if analysis.status != STATUS_DONE or not analysis.predicted_class:
                raise InvalidReviewError(user_message="A análise ainda não tem sugestão para revisar.")
            if agrees:
                chosen = analysis.predicted_class
            else:
                if final_class not in CLASS_NAMES:
                    raise InvalidReviewError(user_message="Informe a classe escolhida: HSIL, LSIL ou NILM.")
                if final_class == analysis.predicted_class:
                    raise InvalidReviewError(
                        user_message="Ao discordar, escolha uma classe diferente da sugerida pelo sistema."
                    )
                chosen = final_class
            review = repo.add_review(analysis, agrees, chosen, text)
            session.flush()
            verb = "concorda com a" if agrees else "discorda da"
            repo.add_audit(
                EVENT_REVIEW_RECORDED,
                "analise",
                analysis.id,
                f"Profissional {verb} sugestão {analysis.predicted_class}; classe final {chosen}",
            )
            return int(review.id)
