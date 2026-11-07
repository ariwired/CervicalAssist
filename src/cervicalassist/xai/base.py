"""Contrato comum dos explicadores Grad-CAM (padrão Strategy)."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import torch


class Explainer(ABC):
    """Gera um mapa de relevância espacial para um modelo-base.

    Attributes:
        method: Identificador do método, exibido na interface.
    """

    method: str

    @abstractmethod
    def explain(
        self,
        model: torch.nn.Module,
        tensor_batch: torch.Tensor,
        model_input_rgb: np.ndarray,
        target_idx: int,
        cfg: dict,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Calcula o mapa para a classe ``target_idx``.

        Args:
            model: Rede em modo ``eval``.
            tensor_batch: Entrada normalizada, forma ``(1, 3, H, W)``.
            model_input_rgb: A mesma entrada em ``uint8`` RGB ``(H, W, 3)``,
                usada como fundo da sobreposição.
            target_idx: Índice da classe explicada.
            cfg: Bloco ``gradcam`` do modelo no manifest.

        Returns:
            ``(heatmap, overlay)``: mapa ``float32`` em ``[0, 1]`` com forma
            ``(H, W)`` e sobreposição RGB ``uint8`` ``(H, W, 3)``.
        """

    @abstractmethod
    def target_layers(self, cfg: dict) -> list[str]:
        """Descreve as camadas usadas, para registro e exibição."""
