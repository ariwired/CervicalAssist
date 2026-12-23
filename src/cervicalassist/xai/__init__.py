"""Mapas Grad-CAM das três redes e medidas para avaliá-los."""

from .gradcam_manual import GradCAMManual
from .registry import describe_target_layers, generate_gradcam
from .vit_gradcam import reshape_vit_patches

__all__ = [
    "GradCAMManual",
    "describe_target_layers",
    "generate_gradcam",
    "reshape_vit_patches",
]
