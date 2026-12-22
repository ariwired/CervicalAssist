"""Grad-CAM das redes convolucionais, calculado na última camada convolucional."""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .base import Explainer
from .overlay import overlay_heatmap


class GradCAMManual:
    """Captura ativações e gradientes da última convolução da ResNet50 ou da EfficientNet-B0."""

    def __init__(self, model, nome_modelo="resnet50"):
        self.model = model
        self.nome_modelo = nome_modelo
        self._gradientes = None
        self._ativacoes = None
        self._hook_handles = []

        if self.nome_modelo == "resnet50":
            camada = self.model.layer4[-1].conv3
        elif self.nome_modelo == "efficientnet":
            camada = self.model.features[-1][0]
        else:
            raise ValueError("GradCAMManual suporta apenas resnet50 e efficientnet.")

        self._hook_handles.append(camada.register_forward_hook(lambda m, i, o: setattr(self, "_ativacoes", o.detach())))
        self._hook_handles.append(
            camada.register_full_backward_hook(lambda m, i, o: setattr(self, "_gradientes", o[0].detach()))
        )

    def remover_hooks(self):
        """Remove os hooks registrados no modelo."""
        for handle in self._hook_handles:
            handle.remove()

    def gerar_mapa(self, input_tensor, target_class):
        """Calcula o Grad-CAM da classe alvo, normalizado de 0 a 1."""
        self.model.eval()
        input_tensor = input_tensor.requires_grad_(True)
        logits = self.model(input_tensor)
        self.model.zero_grad()
        logits[0, target_class].backward()
        alphas = self._gradientes.mean(dim=(2, 3), keepdim=True)
        mapa = F.relu((alphas * self._ativacoes).sum(dim=1, keepdim=True)).squeeze().cpu().numpy()
        return (mapa - mapa.min()) / (mapa.max() - mapa.min() + 1e-8)


class ManualGradCAMExplainer(Explainer):
    """Adapta GradCAMManual à interface comum e remove os hooks depois de cada mapa."""

    method = "GradCAMManual"

    LAYERS = {
        "resnet50": "layer4[-1].conv3",
        "efficientnet": "features[-1][0]",
    }

    def __init__(self, arch_key: str):
        self.arch_key = arch_key

    def explain(self, model, tensor_batch, model_input_rgb, target_idx, cfg):
        """Devolve o mapa na resolução de entrada e a sobreposição."""
        size = model_input_rgb.shape[0]
        cam = GradCAMManual(model, self.arch_key)
        try:
            with torch.enable_grad():
                mapa = cam.gerar_mapa(tensor_batch.clone(), int(target_idx))
        finally:
            cam.remover_hooks()
            model.zero_grad(set_to_none=True)
        heatmap = cv2.resize(mapa.astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)
        return heatmap, overlay_heatmap(model_input_rgb, mapa)

    def target_layers(self, cfg):
        """Nome da camada convolucional da arquitetura."""
        return [self.LAYERS[self.arch_key]]
