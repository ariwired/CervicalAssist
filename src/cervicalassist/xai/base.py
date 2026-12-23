"""Interface comum aos métodos de explicação."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import torch


class Explainer(ABC):
    """Método que gera o mapa de uma arquitetura para uma classe alvo."""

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
        """Devolve o mapa no intervalo de 0 a 1 e a sua sobreposição à imagem de entrada."""

    @abstractmethod
    def target_layers(self, cfg: dict) -> list[str]:
        """Nomes das camadas usadas, para registro no resultado."""
