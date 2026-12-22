"""Amostragem e perda do modelo 2, que equilibram as classes dentro de cada base."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Focal loss multiclasse (Lin et al., 2017) com peso alfa por classe.

    Com gamma = 0 e sem alfa, é a entropia cruzada. O alfa multiplica a perda
    de cada célula pelo peso da sua classe verdadeira.
    """

    def __init__(self, gamma: float = 2.0, alpha: list[float] | np.ndarray | torch.Tensor | None = None):
        super().__init__()
        if gamma < 0:
            raise ValueError("gamma precisa ser não negativo")
        self.gamma = float(gamma)
        alpha_t = None if alpha is None else torch.as_tensor(np.asarray(alpha, dtype=np.float32))
        self.register_buffer("alpha", alpha_t)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Média da perda focal do lote."""
        log_p = F.log_softmax(logits.float(), dim=1)
        log_pt = log_p.gather(1, targets.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp()
        loss = -((1.0 - pt) ** self.gamma) * log_pt
        if self.alpha is not None:
            loss = loss * self.alpha[targets]
        return loss.mean()


def sample_weights(origins: pd.Series, labels: pd.Series) -> np.ndarray:
    """Pesos de amostragem por célula.

    Dentro de cada base, cada classe presente recebe a mesma massa; a massa
    total de cada base é proporcional ao seu número de células. Assim a classe
    não é previsível pela origem onde a base tem a classe, e nenhuma base é
    sobreamostrada além do seu tamanho.
    """
    df = pd.DataFrame({"origin": origins.to_numpy(), "label": labels.to_numpy()})
    n_total = len(df)
    source_mass = df.groupby("origin").size() / n_total
    classes_in_source = df.groupby("origin")["label"].nunique()
    stratum_size = df.groupby(["origin", "label"]).size()
    keys = list(zip(df["origin"], df["label"], strict=True))
    weights = np.array(
        [source_mass[o] / classes_in_source[o] / stratum_size[(o, k)] for o, k in keys],
        dtype=np.float64,
    )
    return weights / weights.sum()


def effective_class_mass(labels: pd.Series, weights: np.ndarray, n_classes: int) -> np.ndarray:
    """Fração de cada classe esperada nos lotes com os pesos dados."""
    mass = np.bincount(labels.to_numpy(), weights=weights, minlength=n_classes)
    return mass / mass.sum()


def focal_alpha(class_mass: np.ndarray) -> np.ndarray:
    """Inverso da massa efetiva de cada classe, normalizado para média 1."""
    if (class_mass <= 0).any():
        raise ValueError("todas as classes precisam ter massa positiva no treino")
    inv = 1.0 / class_mass
    return inv / inv.mean()
