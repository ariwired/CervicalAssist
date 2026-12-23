"""Processamento de uma análise: motor de inferência, política de fila e persistência."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..config.integrity import sha256_file
from ..config.paths import MODELS_DIR
from ..errors import CervicalAssistError
from ..evaluation.ensemble import linear_contributions
from ..evaluation.ledger import git_commit
from ..evaluation.selective import margin_top2
from ..inference import InferenceEngine
from ..persistence.database import Database
from ..persistence.models import AnalysisRow
from ..persistence.repository import Repository
from ..triage.policy import TriagePolicy
from .storage import ArtifactStorage

logger = logging.getLogger("cervicalassist.services")

EVENT_ANALYSIS_CREATED = "analise_criada"
EVENT_ANALYSIS_FAILED = "analise_falhou"


@dataclass(frozen=True)
class RuntimeInfo:
    """Versões, hashes e dispositivo em uso, gravados em cada análise."""

    model_version: str
    artifact_hashes: dict[str, str]
    code_version: str
    device: str
    device_name: str


def describe_runtime(engine: InferenceEngine, code_version: str | None) -> RuntimeInfo:
    """Reúne as versões e os hashes dos artefatos carregados pelo motor."""
    hashes = {key: model.checkpoint_sha256 for key, model in engine.models.items()}
    hashes["stacking"] = sha256_file(engine.meta_path)
    manifest_path = MODELS_DIR / "model_manifest.json"
    if manifest_path.is_file():
        hashes["manifest"] = sha256_file(manifest_path)
    from ..models import describe_device

    return RuntimeInfo(
        str(engine.manifest.get("model_version")),
        hashes,
        code_version or git_commit(),
        engine.device.type,
        describe_device(engine.device),
    )


class AnalysisService:
    """Processa as análises pendentes, uma por vez.

    A trava impede que duas análises usem a rede ao mesmo tempo.
    """

    def __init__(
        self,
        engine: InferenceEngine,
        policy: TriagePolicy,
        database: Database,
        storage: ArtifactStorage,
        runtime: RuntimeInfo,
        store_uploads: bool = True,
    ):
        self.engine = engine
        self.policy = policy
        self.database = database
        self.storage = storage
        self.runtime = runtime
        self.store_uploads = store_uploads
        self._lock = threading.Lock()

    def _result_payload(self, raw: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        """Converte a saída do motor em registro persistível e campos de triagem.

        Calcula a contribuição linear de cada entrada para as três classes, os
        sinais de incerteza e a decisão de triagem com a política vigente.
        """
        classes = list(self.engine.class_order)
        ensemble = np.asarray([[raw["ensemble"]["probabilities"][c] for c in classes]], dtype=np.float64)
        base_keys = list(raw["base_models"])
        votes = np.asarray([[classes.index(raw["base_models"][k]["predicted_class"]) for k in base_keys]])
        decision = self.policy.decide(ensemble[0], votes[0])

        feature_names = list(raw["stacking_features"])
        features = np.asarray([[raw["stacking_features"][n] for n in feature_names]], dtype=np.float64)
        assert self.engine.meta is not None
        estimator = self.engine.meta.estimator
        contributions: dict[str, Any] | None = None
        if hasattr(estimator, "coef_"):
            values, intercept = linear_contributions(estimator, features)
            contributions = {
                "features": feature_names,
                "by_class": {
                    c: {
                        "intercept": float(intercept[i]),
                        "values": [float(v) for v in values[0, i]],
                        "logit": float(values[0, i].sum() + intercept[i]),
                    }
                    for i, c in enumerate(classes)
                },
                "inputs": [float(v) for v in features[0]],
            }

        maps = {}
        for key, info in raw.get("xai", {}).items():
            maps[key] = {
                "available": info.get("error") is None,
                "error": info.get("error"),
                "method": info.get("method"),
                "target_layers": info.get("target_layers"),
                "target_class": info.get("target_class"),
            }
        payload = {
            "class_order": classes,
            "ensemble": {
                "predicted_class": raw["predicted_class"],
                "confidence": float(raw["ensemble"]["confidence"]),
                "probabilities": {c: float(raw["ensemble"]["probabilities"][c]) for c in classes},
            },
            "base_models": {
                k: {
                    "display_name": v["display_name"],
                    "predicted_class": v["predicted_class"],
                    "confidence": float(v["confidence"]),
                    "probabilities": {c: float(v["probabilities"][c]) for c in classes},
                }
                for k, v in raw["base_models"].items()
            },
            "contributions": contributions,
            "uncertainty": {
                "entropy": decision.entropy,
                "agreement": decision.agreement,
                "n_models": len(base_keys),
                "margin": float(margin_top2(ensemble)[0]),
            },
            "triage": {
                "priority": decision.priority,
                "rule": decision.rule,
                "reason": decision.reason,
                "hsil_threshold": self.policy.hsil_threshold,
                "entropy_threshold": self.policy.entropy_threshold,
            },
            "maps": maps,
            "timings_ms": raw["metadata"]["timings_ms"],
            "device": raw["metadata"]["device"],
            "device_name": raw["metadata"]["device_name"],
            "clahe_clip_limit": raw["metadata"]["clahe_clip_limit"],
        }
        fields = {
            "predicted_class": raw["predicted_class"],
            "confidence": float(raw["ensemble"]["confidence"]),
            "hsil_probability": decision.hsil_probability,
            "priority": decision.priority,
            "triage_rule": decision.rule,
            "result": payload,
            "model_version": self.runtime.model_version,
            "artifact_hashes": self.runtime.artifact_hashes,
            "code_version": self.runtime.code_version,
            "policy_version": self.policy.version,
            "policy_sha256": self.policy.sha256,
        }
        return payload, fields

    def process(self, analysis_id: str) -> None:
        """Processa a análise pelo identificador; não faz nada se ela não existir."""
        with self._lock, self.database.session() as session:
            repo = Repository(session)
            row = repo.get_analysis(analysis_id)
            if row is None:
                return
            self._process_row(repo, row)

    def _process_row(self, repo: Repository, row: AnalysisRow) -> None:
        """Grava o resultado, as imagens e os mapas, ou registra a falha com um evento de auditoria."""
        try:
            content = self.storage.read_upload(row.image_sha256)
            raw = self.engine.predict(content, dataset_profile=row.profile, generate_xai=True)
            _, fields = self._result_payload(raw)
            self.storage.save_rgb(row.id, "original", raw["images"]["original_square"])
            self.storage.save_rgb(row.id, "model_input", raw["images"]["model_input"])
            for key, info in raw.get("xai", {}).items():
                if info.get("error") is None:
                    self.storage.save_heatmap(row.id, key, info["heatmap"])
            repo.complete_analysis(row, fields)
            repo.add_audit(
                EVENT_ANALYSIS_CREATED,
                "analise",
                row.id,
                f"Sugestão {fields['predicted_class']}, prioridade {fields['priority']}, modelo "
                f"{self.runtime.model_version}",
            )
        except CervicalAssistError as exc:
            logger.warning("analysis %s failed: %s", row.id, exc)
            repo.fail_analysis(row, exc.user_message)
            repo.add_audit(EVENT_ANALYSIS_FAILED, "analise", row.id, exc.user_message)
        except Exception:
            logger.exception("unexpected failure in analysis %s", row.id)
            message = "Falha inesperada ao processar a imagem."
            repo.fail_analysis(row, message)
            repo.add_audit(EVENT_ANALYSIS_FAILED, "analise", row.id, message)
        finally:
            if not self.store_uploads and not repo.has_other_pending(row):
                self.storage.discard_upload(row.image_sha256)
