"""Orquestração de uma análise, da imagem ao resultado com explicações e tempos."""

from __future__ import annotations

import logging
import os
from typing import Any

import numpy as np
import torch

from ..config import load_manifest, resolve_repo_path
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
    """Mantém os modelos em memória e executa a análise de uma imagem por vez.

    Não conhece a API nem o banco. Com load=False, só lê o manifesto; os modelos
    entram em memória na chamada a load().
    """

    def __init__(self, manifest_path=None, meta_path=None, device: str | None = None, load: bool = True):
        self.manifest = load_manifest(manifest_path)
        self.class_order: list[str] = list(self.manifest["class_order"])
        self.device = resolve_device(device)
        self.clock = StageClock(self.device)
        self.preprocessor = Preprocessor(self.manifest)
        self.repository = ModelRepository(self.manifest, self.device)
        self.meta_path = resolve_repo_path(
            meta_path or os.environ.get("CERVICALASSIST_META_PATH") or self.manifest["stacking"]["artifact_path"]
        )
        self.models: dict[str, LoadedModel] = {}
        self.meta: MetaModel | None = None
        if load:
            self.load()

    def artifact_report(self) -> list[dict]:
        """Situação de cada artefato no disco, para a rota de saúde da API."""
        rows = [
            {
                "name": self.manifest["base_models"][key]["display_name"],
                "path": str(status["found"] or status["candidates"][0]),
                "ok": status["found"] is not None,
            }
            for key, status in self.repository.checkpoint_status().items()
        ]
        rows.append({"name": "Meta-modelo (stacking)", "path": str(self.meta_path), "ok": self.meta_path.is_file()})
        return rows

    def load(self) -> None:
        """Carrega os modelos-base e o meta-modelo, com os hashes conferidos."""
        missing = self.repository.missing_checkpoints()
        if not self.meta_path.is_file():
            missing.append(f"{self.meta_path}  (gere com: python scripts/rebuild_stacking_meta.py)")
        if missing:
            raise MissingArtifactError(missing)
        self.models = self.repository.load_all()
        self.meta = load_meta_model(self.meta_path, self.manifest)

    def predict(
        self,
        image: Any,
        dataset_profile: str = "external",
        generate_xai: bool = True,
        explain_stacking: bool = True,
    ) -> dict:
        """Analisa uma imagem e devolve sugestão, probabilidades, explicações, imagens e metadados.

        dataset_profile escolhe o limite do CLAHE. Uma falha nas explicações é registrada
        no resultado e não impede a sugestão.
        """
        if not self.models or self.meta is None:
            raise MissingArtifactError(["Modelos não carregados: chame engine.load()."])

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
            predicted = base_models[key]["predicted_class"]
            target_idx = self.class_order.index(predicted)
            with self.clock.measure(timings["gradcam"], key):
                xai[key] = self._gradcam_or_error(model, batch, pre, target_idx, cfg, base_models[key])
        return xai

    def _gradcam_or_error(
        self, model: LoadedModel, batch: torch.Tensor, pre: PreprocessedImage, target_idx: int, cfg: dict, info: dict
    ) -> dict:
        """Gera o mapa do modelo para a classe que ele previu ou devolve a mensagem de erro."""
        try:
            out = generate_gradcam(model.arch_key, model.module, batch, pre.model_input_rgb, target_idx, cfg)
            out.update(
                {
                    "target_class": info["predicted_class"],
                    "target_probability": info["confidence"],
                    "error": None,
                }
            )
            return out
        except XAIError as exc:
            logger.exception("Grad-CAM falhou para %s", model.key)
            return {"error": exc.user_message}
        except Exception:
            logger.exception("Grad-CAM falhou (inesperado) para %s", model.key)
            return {"error": "Falha inesperada ao gerar o Grad-CAM."}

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
            "stacking_features": dict(zip(feature_names, [float(v) for v in X[0]], strict=False)),
            "stacking_explanation": stacking_explanation,
            "xai": xai,
            "images": {"original_square": pre.original_square, "model_input": pre.model_input_rgb},
            "metadata": {
                "model_version": self.manifest.get("model_version"),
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
