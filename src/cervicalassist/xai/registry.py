"""Seleção do explicador por arquitetura e normalização de erros de Grad-CAM."""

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

VISUALIZATION_NOTES = {
    "resnet50": "mapa 7×7 de uma camada, interpolado",
    "efficientnet": "mapa 7×7 de uma camada, interpolado",
    "vit": "média de 3 camadas, eigen_smooth e suavização gaussiana σ=6 (só visual)",
}


def describe_target_layers(arch_key: str, cfg: dict) -> list[str]:
    """Camadas usadas pelo explicador de ``arch_key`` (lista vazia se não houver)."""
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
    """Gera o Grad-CAM de um modelo-base para a classe ``target_idx``.

    Args:
        arch_key: Chave da arquitetura.
        model: Rede em modo ``eval``.
        tensor_batch: Entrada normalizada ``(1, 3, H, W)``.
        model_input_rgb: Entrada em ``uint8`` RGB, fundo da sobreposição.
        target_idx: Índice da classe explicada.
        cfg: Bloco ``gradcam`` do manifest.

    Returns:
        Dicionário com ``heatmap``, ``overlay``, ``method``, ``target_layers``
        e ``visualization_note``.

    Raises:
        XAIError: Para arquitetura sem explicador, dependência ausente ou
            qualquer falha durante o cálculo.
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
        "visualization_note": VISUALIZATION_NOTES.get(arch_key, ""),
    }
