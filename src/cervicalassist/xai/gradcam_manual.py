"""Grad-CAM implementado com *hooks* para as redes convolucionais.

As camadas-alvo foram herdadas da IC: ``layer4[-1].conv3`` na ResNet50 e
``features[-1][0]`` na EfficientNet-B0. Ambas produzem mapas 7×7, depois
interpolados para 224×224.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .base import Explainer
from .overlay import overlay_jet


class GradCAMManual:
    """Grad-CAM de Selvaraju et al. (2017) por *hooks* de *forward* e *backward*.

    Mantém a interface em português usada pelo código da IC.

    Args:
        model: ResNet50 ou EfficientNet-B0 do ``torchvision``.
        nome_modelo: ``"resnet50"`` ou ``"efficientnet"``.

    Raises:
        ValueError: Para qualquer outra arquitetura.
    """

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

        self._hook_handles.append(
            camada.register_forward_hook(lambda m, i, o: setattr(self, "_ativacoes", o.detach()))
        )
        self._hook_handles.append(
            camada.register_full_backward_hook(lambda m, i, o: setattr(self, "_gradientes", o[0].detach()))
        )

    def remover_hooks(self):
        """Remove os *hooks* registrados; deve ser chamado ao fim do uso."""
        for handle in self._hook_handles:
            handle.remove()

    def gerar_mapa(self, input_tensor, target_class):
        """Calcula o mapa Grad-CAM na resolução da camada-alvo.

        Args:
            input_tensor: Entrada normalizada ``(1, 3, H, W)``.
            target_class: Índice da classe explicada.

        Returns:
            ``np.ndarray`` 2D normalizado para ``[0, 1]``.
        """
        self.model.eval()
        input_tensor = input_tensor.requires_grad_(True)
        logits = self.model(input_tensor)
        self.model.zero_grad()
        logits[0, target_class].backward()
        alphas = self._gradientes.mean(dim=(2, 3), keepdim=True)
        mapa = F.relu((alphas * self._ativacoes).sum(dim=1, keepdim=True)).squeeze().cpu().numpy()
        return (mapa - mapa.min()) / (mapa.max() - mapa.min() + 1e-8)


class ManualGradCAMExplainer(Explainer):
    """Adapta ``GradCAMManual`` ao contrato ``Explainer``.

    Args:
        arch_key: ``"resnet50"`` ou ``"efficientnet"``.
    """

    method = "GradCAMManual"

    LAYERS = {
        "resnet50": "layer4[-1].conv3",
        "efficientnet": "features[-1][0]",
    }

    def __init__(self, arch_key: str):
        self.arch_key = arch_key

    def explain(self, model, tensor_batch, model_input_rgb, target_idx, cfg):
        """Ver ``Explainer.explain``. Os *hooks* são removidos mesmo em caso de erro."""
        size = model_input_rgb.shape[0]
        cam = GradCAMManual(model, self.arch_key)
        try:
            with torch.enable_grad():
                mapa = cam.gerar_mapa(tensor_batch.clone(), int(target_idx))
        finally:
            cam.remover_hooks()
            model.zero_grad(set_to_none=True)
        heatmap = cv2.resize(mapa.astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)
        return heatmap, overlay_jet(model_input_rgb, mapa)

    def target_layers(self, cfg):
        """Ver ``Explainer.target_layers``."""
        return [self.LAYERS[self.arch_key]]
