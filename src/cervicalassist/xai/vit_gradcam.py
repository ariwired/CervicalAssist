from __future__ import annotations

import numpy as np
import torch

from .base import Explainer


def reshape_vit_patches(tensor: torch.Tensor, grid_height: int = 14, grid_width: int = 14) -> torch.Tensor:
    patch_tokens = tensor[:, 1:, :]
    B, _, D = patch_tokens.shape
    spatial = patch_tokens.reshape(B, grid_height, grid_width, D)
    return spatial.permute(0, 3, 1, 2)


class ViTGradCAMExplainer(Explainer):
    method = "pytorch-grad-cam"

    DEFAULT_TARGET_LAYERS = 3
    DEFAULT_SIGMA = 6.0

    def explain(self, model, tensor_batch, model_input_rgb, target_idx, cfg):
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
        n = int(cfg.get("n_target_layers", self.DEFAULT_TARGET_LAYERS))
        return [f"encoder.layers[-{i + 1}].ln_1" for i in range(n)]
