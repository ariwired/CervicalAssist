from __future__ import annotations

import logging
from typing import Callable

import torch.nn as nn
from torchvision import models

logger = logging.getLogger("cervicalassist.models")

ModelBuilder = Callable[[int, bool], nn.Module]

_REGISTRY: dict[str, ModelBuilder] = {}


def register_model(name: str) -> Callable[[ModelBuilder], ModelBuilder]:
    def decorator(builder: ModelBuilder) -> ModelBuilder:
        _REGISTRY[name] = builder
        return builder

    return decorator


@register_model("resnet50")
def _build_resnet50(num_classes: int, pretrained: bool) -> nn.Module:
    weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet50(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


@register_model("efficientnet")
def _build_efficientnet_b0(num_classes: int, pretrained: bool) -> nn.Module:
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model


@register_model("vit")
def _build_vit_b16(num_classes: int, pretrained: bool) -> nn.Module:
    weights = models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.vit_b_16(weights=weights)
    model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
    return model


def available_models() -> list[str]:
    return list(_REGISTRY)


def build_model(name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    logger.info("Carregando arquitetura: %s", name)
    if name not in _REGISTRY:
        raise ValueError(
            f"[Erro] Modelo '{name}' não reconhecido. "
            f"Opções de modelo disponíveis: {available_models()}"
        )
    return _REGISTRY[name](num_classes, pretrained)
