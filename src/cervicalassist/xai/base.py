from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import torch


class Explainer(ABC):
    method: str

    @abstractmethod
    def explain(
        self,
        model: torch.nn.Module,
        tensor_batch: torch.Tensor,
        model_input_rgb: np.ndarray,
        target_idx: int,
        cfg: dict,
    ) -> tuple[np.ndarray, np.ndarray]: ...

    @abstractmethod
    def target_layers(self, cfg: dict) -> list[str]: ...
