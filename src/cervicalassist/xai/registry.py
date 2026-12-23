"""Associação entre cada arquitetura e o seu método de explicação."""

from __future__ import annotations

import numpy as np
import torch

from ..errors import XAIError
from .base import Explainer
from .gradcam_manual import ManualGradCAMExplainer
from .vit_gradcam import ViTGradCAMExplainer

EXPLAINERS: dict[str, Explainer] = {
    "resnet50": ManualGradCAMExplainer("resnet50"),
    "efficientnet": ManualGradCAMExplainer("efficientnet"),
    "vit": ViTGradCAMExplainer(),
}


def describe_target_layers(arch_key: str, cfg: dict) -> list[str]:
    """Camadas usadas no mapa da arquitetura; lista vazia se ela não tiver método definido."""
    explainer = EXPLAINERS.get(arch_key)
    return explainer.target_layers(cfg) if explainer else []


def generate_gradcam(
    arch_key: str,
    model: torch.nn.Module,
    tensor_batch: torch.Tensor,
    model_input_rgb: np.ndarray,
    target_idx: int,
    cfg: dict | None = None,
) -> dict:
    """Gera o mapa e a sobreposição, com o método e as camadas usadas.

    Qualquer falha é convertida em XAIError.
    """
    cfg = cfg or {}
    explainer = EXPLAINERS.get(arch_key)
    try:
        if explainer is None:
            raise XAIError(f"Arquitetura sem Grad-CAM definido: {arch_key}")
        heatmap, overlay = explainer.explain(model, tensor_batch, model_input_rgb, target_idx, cfg)
    except XAIError:
        raise
    except ImportError as exc:
        raise XAIError(
            f"Dependência ausente para Grad-CAM: {exc}",
            user_message="Dependência de Grad-CAM ausente (pip install grad-cam==1.5.4 scipy).",
        ) from exc
    except Exception as exc:
        raise XAIError(f"Falha no Grad-CAM de {arch_key}: {exc}") from exc

    return {
        "heatmap": heatmap,
        "overlay": np.asarray(overlay, dtype=np.uint8),
        "method": explainer.method,
        "target_layers": explainer.target_layers(cfg),
    }
