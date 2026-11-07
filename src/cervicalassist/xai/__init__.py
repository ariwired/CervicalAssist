"""Explicabilidade espacial (Grad-CAM) dos modelos-base.

O stacking não possui Grad-CAM; sua decisão é explicada em
``cervicalassist.stacking`` pela contribuição coeficiente × valor.
"""

from .gradcam_manual import GradCAMManual
from .registry import describe_target_layers, generate_gradcam
from .vit_gradcam import reshape_vit_patches

__all__ = [
    "GradCAMManual",
    "describe_target_layers",
    "generate_gradcam",
    "reshape_vit_patches",
]
