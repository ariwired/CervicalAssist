"""Orquestração do pipeline de inferência do CervicalAssist."""

from __future__ import annotations

import logging
import os
import threading
from collections import Counter
from datetime import datetime, timezone
from typing import Any

import numpy as np
import torch
from PIL import Image

from .. import __version__
from ..config import git_revision, load_manifest, resolve_repo_path
from ..errors import MissingArtifactError, XAIError
from ..models import LoadedModel, ModelRepository, describe_device, resolve_device
from ..stacking import MetaModel, assemble_features, load_meta_model
from ..vision import load_image
from ..xai import generate_gradcam
from .classifier import predict_probabilities
from .preprocessing import PreprocessedImage, Preprocessor
from .timing import StageClock

logger = logging.getLogger("cervicalassist.engine")


class InferenceEngine:
    """Pré-processamento → três modelos-base → stacking → explicações.

    Uma instância mantém os modelos carregados e pode ser compartilhada entre
    sessões da interface. ``predict`` é serializado por um *lock*, porque o
    Grad-CAM registra *hooks* nos próprios módulos e duas chamadas
    simultâneas interfeririam entre si.

    Args:
        manifest_path: Manifest alternativo (padrão: ver ``load_manifest``).
        meta_path: Meta-modelo alternativo. Também pode vir de
            ``CERVICALASSIST_META_PATH``. Um meta-modelo alternativo não é
            conferido contra o SHA-256 do manifest.
        device: ``"cpu"`` força CPU; ``None`` usa CUDA quando disponível.
        load: Se ``False``, apenas resolve configuração e caminhos, sem ler
            pesos (útil para relatar artefatos ausentes).

    Raises:
        MissingArtifactError: Se ``load=True`` e faltar algum artefato.
        IntegrityError: Se algum artefato divergir do SHA-256 registrado.
    """

    def __init__(self, manifest_path=None, meta_path=None, device: str | None = None, load: bool = True):
        self.manifest = load_manifest(manifest_path)
        self.class_order: list[str] = list(self.manifest["class_order"])
        self.device = resolve_device(device)
        self.clock = StageClock(self.device)
        self.preprocessor = Preprocessor(self.manifest)
        self.repository = ModelRepository(self.manifest, self.device)
        default_meta = resolve_repo_path(self.manifest["stacking"]["artifact_path"])
        self.meta_path = resolve_repo_path(meta_path or os.environ.get("CERVICALASSIST_META_PATH") or default_meta)
        self._meta_expected_sha = (
            self.manifest["stacking"].get("artifact_sha256") if self.meta_path == default_meta else None
        )
        self.models: dict[str, LoadedModel] = {}
        self.meta: MetaModel | None = None
        self.code_revision = git_revision()
        self._lock = threading.Lock()
        if load:
            self.load()

    def artifact_report(self) -> list[dict]:
        """Situação dos artefatos para exibição.

        Returns:
            Uma linha por artefato com ``name``, ``path``, ``ok`` (arquivo
            existe), ``sha256_registered`` e, após ``load``, ``sha256``.
        """
        loaded = {key: m.checkpoint_sha256 for key, m in self.models.items()}
        rows = [
            {
                "name": self.manifest["base_models"][key]["display_name"],
                "path": status["found"] or status["candidates"][0],
                "ok": status["found"] is not None,
                "sha256_registered": bool(status["expected_sha256"]),
                "sha256": loaded.get(key),
            }
            for key, status in self.repository.checkpoint_status().items()
        ]
        rows.append({
            "name": "Meta-modelo (stacking)",
            "path": self.meta_path,
            "ok": self.meta_path.is_file(),
            "sha256_registered": bool(self._meta_expected_sha),
            "sha256": self.meta.sha256 if self.meta else None,
        })
        return rows

    def load(self) -> None:
        """Lê checkpoints e meta-modelo, verificando integridade.

        Raises:
            MissingArtifactError: Se faltar algum artefato.
            IntegrityError: Se algum SHA-256 divergir.
        """
        missing = self.repository.missing_checkpoints()
        if not self.meta_path.is_file():
            missing.append(f"{self.meta_path}  (gere com: python scripts/rebuild_stacking_meta.py)")
        if missing:
            raise MissingArtifactError(missing)
        self.models = self.repository.load_all()
        self.meta = load_meta_model(self.meta_path, self.manifest, expected_sha256=self._meta_expected_sha)

    def warmup(self) -> None:
        """Executa uma predição descartável para inicializar *kernels*.

        A primeira chamada em GPU costuma ser várias vezes mais lenta que as
        seguintes; aquecer evita essa espera durante a demonstração.
        """
        dummy = Image.new("RGB", (96, 96), (180, 160, 170))
        self.predict(dummy, next(iter(self.preprocessor.profiles)), generate_xai=True)
        logger.info("Engine aquecido em %s.", describe_device(self.device))

    def predict(
        self,
        image: Any,
        dataset_profile: str,
        generate_xai: bool = True,
        explain_stacking: bool = True,
    ) -> dict:
        """Classifica uma célula e, opcionalmente, explica a decisão.

        Args:
            image: ``PIL.Image``, bytes ou caminho da imagem **original**.
            dataset_profile: Perfil de pré-processamento (``sipakmed`` ou
                ``herlev``), que define o ``clipLimit`` do CLAHE.
            generate_xai: Gera o Grad-CAM de cada modelo-base.
            explain_stacking: Calcula a contribuição de cada feature no
                meta-modelo.

        Returns:
            Dicionário com ``predicted_class``, ``ensemble``, ``base_models``,
            ``agreement``, ``stacking_features``, ``stacking_explanation``,
            ``xai``, ``images`` e ``metadata``. As imagens e mapas são arrays
            NumPy.

        Raises:
            MissingArtifactError: Se os modelos não estiverem carregados.
            InvalidImageError: Se a imagem for ilegível.
            PreprocessingError: Se o perfil for inválido ou o
                pré-processamento falhar.
            InferenceError, MetaModelError: Se algum modelo produzir saída
                inválida. Falhas de explicação não interrompem a predição.
        """
        if not self.models or self.meta is None:
            raise MissingArtifactError(["Modelos não carregados: chame engine.load()."])

        with self._lock:
            timings: dict[str, Any] = {"models": {}, "gradcam": {}}
            started = self.clock.now()

            pre = self._preprocess(image, dataset_profile, timings)
            batch = pre.tensor.unsqueeze(0).to(self.device)
            base_models = self._run_base_models(batch, timings)
            X, feature_names, label, ensemble_probs = self._run_stacking(base_models, timings)
            stacking_explanation = self._explain_stacking(X, label, timings) if explain_stacking else None
            xai = self._explain_base_models(batch, pre, base_models, timings) if generate_xai else {}

            total_ms = (self.clock.now() - started) * 1000
            timings["total"] = total_ms
        return self._build_result(
            pre, base_models, X, feature_names, label, ensemble_probs, stacking_explanation, xai, timings, total_ms
        )

    def _preprocess(self, image: Any, dataset_profile: str, timings: dict) -> PreprocessedImage:
        pil = load_image(image)
        with self.clock.measure(timings, "preprocessing"):
            return self.preprocessor(pil, dataset_profile)

    def _run_base_models(self, batch: torch.Tensor, timings: dict) -> dict[str, dict]:
        base_models: dict[str, dict] = {}
        for key, model in self.models.items():
            with self.clock.measure(timings["models"], key):
                probs = predict_probabilities(model, batch, len(self.class_order))
            pdict = {c: float(probs[i]) for i, c in enumerate(self.class_order)}
            pred = max(pdict, key=pdict.get)
            base_models[key] = {
                "display_name": model.display_name,
                "predicted_class": pred,
                "confidence": pdict[pred],
                "probabilities": pdict,
            }
        return base_models

    def _run_stacking(self, base_models: dict[str, dict], timings: dict):
        base_probs = {key: info["probabilities"] for key, info in base_models.items()}
        with self.clock.measure(timings, "stacking"):
            X, feature_names = assemble_features(base_probs, self.manifest)
            label, ensemble_probs = self.meta.predict(X)
        return X, feature_names, label, ensemble_probs

    def _explain_stacking(self, X: np.ndarray, label: str, timings: dict) -> dict | None:
        explanation = None
        with self.clock.measure(timings, "stacking_explain"):
            try:
                explanation = self.meta.explain(X, label)
            except Exception:
                logger.exception("Falha ao explicar o stacking (ignorada; resultado principal preservado).")
        return explanation

    def _explain_base_models(
        self, batch: torch.Tensor, pre: PreprocessedImage, base_models: dict[str, dict], timings: dict
    ) -> dict[str, Any]:
        xai: dict[str, Any] = {}
        for key, model in self.models.items():
            cfg = self.manifest["base_models"][key].get("gradcam", {})
            target_idx = self.class_order.index(base_models[key]["predicted_class"])
            with self.clock.measure(timings["gradcam"], key):
                xai[key] = self._gradcam_or_error(model, batch, pre, target_idx, cfg, base_models[key])
        return xai

    def _gradcam_or_error(
        self, model: LoadedModel, batch: torch.Tensor, pre: PreprocessedImage, target_idx: int, cfg: dict, info: dict
    ) -> dict:
        try:
            out = generate_gradcam(model.arch_key, model.module, batch, pre.model_input_rgb, target_idx, cfg)
            out.update({
                "target_class": info["predicted_class"],
                "target_probability": info["confidence"],
                "error": None,
            })
            return out
        except XAIError as exc:
            logger.exception("Grad-CAM falhou para %s", model.key)
            return {"error": exc.user_message}
        except Exception:
            logger.exception("Grad-CAM falhou (inesperado) para %s", model.key)
            return {"error": "Falha inesperada ao gerar o Grad-CAM."}

    @staticmethod
    def _agreement(base_models: dict[str, dict], label: str) -> dict:
        votes = Counter(info["predicted_class"] for info in base_models.values())
        majority, count = votes.most_common(1)[0]
        return {
            "unanimous": len(votes) == 1,
            "majority_class": majority if count > len(base_models) / 2 else None,
            "votes": dict(votes),
            "stacking_matches_majority": count > len(base_models) / 2 and majority == label,
        }

    def _artifact_hashes(self) -> dict:
        hashes = {key: m.checkpoint_sha256 for key, m in self.models.items()}
        hashes["stacking"] = self.meta.sha256 if self.meta else None
        return hashes

    def _build_result(
        self,
        pre: PreprocessedImage,
        base_models: dict[str, dict],
        X: np.ndarray,
        feature_names: list[str],
        label: str,
        ensemble_probs: dict[str, float],
        stacking_explanation: dict | None,
        xai: dict[str, Any],
        timings: dict,
        total_ms: float,
    ) -> dict:
        return {
            "predicted_class": label,
            "ensemble": {"probabilities": ensemble_probs, "confidence": ensemble_probs[label]},
            "base_models": base_models,
            "agreement": self._agreement(base_models, label),
            "stacking_features": dict(zip(feature_names, [float(v) for v in X[0]])),
            "stacking_explanation": stacking_explanation,
            "xai": xai,
            "images": {"original_square": pre.original_square, "model_input": pre.model_input_rgb},
            "metadata": {
                "model_version": self.manifest.get("model_version"),
                "package_version": __version__,
                "code_revision": self.code_revision,
                "artifact_sha256": self._artifact_hashes(),
                "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "dataset_profile": pre.profile,
                "clahe_clip_limit": self.preprocessor.get_profile(pre.profile).clahe_clip_limit,
                "device": self.device.type,
                "device_name": describe_device(self.device),
                "meta_model": self.meta.type_name,
                "class_order": self.class_order,
                "original_size": pre.original_size,
                "processing_time_ms": total_ms,
                "timings_ms": timings,
            },
        }
