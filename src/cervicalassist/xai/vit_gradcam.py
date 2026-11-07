"""Grad-CAM do ViT-B/16 via biblioteca ``pytorch-grad-cam``.

Configuração herdada da IC (``validar_xai_vit``): média das três últimas
camadas ``ln_1`` do *encoder*, ``eigen_smooth`` e suavização gaussiana
(sigma = 6) aplicada apenas à visualização. Por isso os mapas do ViT são mais
difusos que os das CNNs e não devem ser comparados a eles pixel a pixel.
"""

from __future__ import annotations

import numpy as np
import torch

from .base import Explainer


def reshape_vit_patches(tensor: torch.Tensor, grid_height: int = 14, grid_width: int = 14) -> torch.Tensor:
    """Reorganiza a sequência de *tokens* do ViT em mapa espacial.

    Descarta o *token* CLS e dispõe os 196 *patches* em uma grade 14×14.

    Args:
        tensor: Ativações ``(B, 197, D)``.
        grid_height: Linhas da grade de *patches*.
        grid_width: Colunas da grade de *patches*.

    Returns:
        Tensor ``(B, D, grid_height, grid_width)``.
    """
    patch_tokens = tensor[:, 1:, :]
    batch, _, dim = patch_tokens.shape
    spatial = patch_tokens.reshape(batch, grid_height, grid_width, dim)
    return spatial.permute(0, 3, 1, 2)


class ViTGradCAMExplainer(Explainer):
    """Grad-CAM agregado sobre as últimas camadas do *encoder* do ViT."""

    method = "pytorch-grad-cam"

    DEFAULT_TARGET_LAYERS = 3
    DEFAULT_SIGMA = 6.0

    def explain(self, model, tensor_batch, model_input_rgb, target_idx, cfg):
        """Ver ``Explainer.explain``.

        Chaves lidas de ``cfg``: ``n_target_layers``, ``eigen_smooth`` e
        ``visual_gaussian_sigma``.
        """
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.image import show_cam_on_image
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
        from scipy.ndimage import gaussian_filter

        n_layers = max(1, min(int(cfg.get("n_target_layers", self.DEFAULT_TARGET_LAYERS)), len(model.encoder.layers)))
        eigen_smooth = bool(cfg.get("eigen_smooth", True))
        sigma = float(cfg.get("visual_gaussian_sigma", self.DEFAULT_SIGMA))
        layers = [model.encoder.layers[-(i + 1)].ln_1 for i in range(n_layers)]

        with GradCAM(model=model, target_layers=layers, reshape_transform=reshape_vit_patches) as cam:
            with torch.enable_grad():
                model.zero_grad()
                gray = cam(
                    input_tensor=tensor_batch.clone(),
                    targets=[ClassifierOutputTarget(int(target_idx))],
                    eigen_smooth=eigen_smooth,
                )
        model.zero_grad(set_to_none=True)

        heatmap = gray[0].copy()
        if sigma > 0:
            heatmap = gaussian_filter(heatmap, sigma=sigma)
            span = heatmap.max() - heatmap.min()
            heatmap = (heatmap - heatmap.min()) / (span + 1e-7)
        overlay = show_cam_on_image(model_input_rgb.astype(np.float32) / 255.0, heatmap, use_rgb=True)
        return heatmap.astype(np.float32), overlay

    def target_layers(self, cfg):
        """Ver ``Explainer.target_layers``."""
        n = int(cfg.get("n_target_layers", self.DEFAULT_TARGET_LAYERS))
        return [f"encoder.layers[-{i + 1}].ln_1" for i in range(n)]
