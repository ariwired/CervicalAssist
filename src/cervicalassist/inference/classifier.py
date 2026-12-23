"""Inferência de um modelo-base para uma imagem."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..errors import InferenceError
from ..models import LoadedModel

PROBABILITY_SUM_TOLERANCE = 1e-4


def predict_probabilities(model: LoadedModel, batch: torch.Tensor, n_classes: int) -> np.ndarray:
    """Devolve as probabilidades das classes para um lote de uma imagem.

    Levanta InferenceError se a saída tiver outra dimensão, valores não finitos ou soma diferente de 1.
    """
    with torch.no_grad():
        logits = model.module(batch)
    if logits.ndim != 2 or tuple(logits.shape) != (1, n_classes):
        raise InferenceError(
            f"{model.key}: logits {tuple(logits.shape)} (esperado (1, {n_classes}))",
            user_message=f"{model.display_name} produziu saída com dimensão inesperada.",
        )
    probs = F.softmax(logits, dim=1)[0].detach().cpu().numpy().astype(np.float64)
    if not np.isfinite(probs).all() or abs(float(probs.sum()) - 1.0) > PROBABILITY_SUM_TOLERANCE:
        raise InferenceError(
            f"{model.key}: probabilidades inválidas {probs}",
            user_message=f"{model.display_name} produziu probabilidades inválidas.",
        )
    return probs
