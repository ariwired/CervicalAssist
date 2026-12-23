"""Grad-CAM da ViT-B/16 sobre as normalizações de entrada dos últimos blocos."""

from __future__ import annotations

import numpy as np
import torch

from .base import Explainer
from .overlay import overlay_heatmap


def reshape_vit_patches(tensor: torch.Tensor, grid_height: int = 14, grid_width: int = 14) -> torch.Tensor:
    """Descarta o token de classe e reorganiza os demais numa grade espacial."""
    patch_tokens = tensor[:, 1:, :]
    B, _, D = patch_tokens.shape
    spatial = patch_tokens.reshape(B, grid_height, grid_width, D)
    return spatial.permute(0, 3, 1, 2)


class ViTGradCAMExplainer(Explainer):
    """Usa a biblioteca pytorch-grad-cam e suaviza o mapa com um filtro gaussiano."""

    method = "pytorch-grad-cam"

    DEFAULT_TARGET_LAYERS = 3
    DEFAULT_SIGMA = 6.0

    def explain(self, model, tensor_batch, model_input_rgb, target_idx, cfg):
        """Devolve o mapa suavizado e normalizado e a sobreposição.

        cfg pode trazer n_target_layers, eigen_smooth e visual_gaussian_sigma.
        """
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
        from scipy.ndimage import gaussian_filter

        n_layers = max(1, min(int(cfg.get("n_target_layers", self.DEFAULT_TARGET_LAYERS)), len(model.encoder.layers)))
        eigen_smooth = bool(cfg.get("eigen_smooth", True))
        sigma = float(cfg.get("visual_gaussian_sigma", self.DEFAULT_SIGMA))
        layers = [model.encoder.layers[-(i + 1)].ln_1 for i in range(n_layers)]

        with (
            GradCAM(model=model, target_layers=layers, reshape_transform=reshape_vit_patches) as cam,
            torch.enable_grad(),
        ):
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
        overlay = overlay_heatmap(model_input_rgb, np.clip(heatmap, 0.0, 1.0))
        return heatmap.astype(np.float32), overlay

    def target_layers(self, cfg):
        """Nomes das normalizações usadas, da última para a primeira."""
        n = int(cfg.get("n_target_layers", self.DEFAULT_TARGET_LAYERS))
        return [f"encoder.layers[-{i + 1}].ln_1" for i in range(n)]
