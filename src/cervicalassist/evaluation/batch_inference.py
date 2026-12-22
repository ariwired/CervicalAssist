"""Inferência em lote dos modelos-base, com o mesmo pré-processamento da aplicação."""

from __future__ import annotations

import os
import random
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from ..config import load_manifest
from ..inference.preprocessing import Preprocessor
from ..models import ModelRepository, resolve_device
from ..vision import load_image
from .metrics import FloatArray

MANIFEST_TO_EVALUATION = {"resnet50": "resnet50", "efficientnet_b0": "efficientnet", "vit_b16": "vit"}


def datasets_root() -> Path:
    """Pasta das bases de imagens: CERVICALASSIST_DATASETS ou ~/datasets."""
    return Path(os.environ.get("CERVICALASSIST_DATASETS") or Path.home() / "datasets")


def set_deterministic(seed: int = 42) -> None:
    """Fixa as sementes e desliga as otimizações não determinísticas da GPU."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class BatchPredictor:
    """Carrega os modelos do manifesto e prediz listas de imagens."""

    def __init__(self, device: str | None = None, manifest_path: Path | None = None):
        self.manifest = load_manifest(manifest_path)
        self.device = resolve_device(device)
        self.preprocessor = Preprocessor(self.manifest)
        self.models = ModelRepository(self.manifest, self.device).load_all()

    def predict(self, paths: Sequence[Path], profiles: Sequence[str], batch_size: int = 32) -> dict[str, FloatArray]:
        """Probabilidades dos três modelos-base para uma lista de imagens.

        Cada imagem passa pelo mesmo pré-processamento da aplicação, com o
        perfil indicado, e as probabilidades saem na ordem HSIL, LSIL, NILM.
        """
        out: dict[str, list[np.ndarray]] = {MANIFEST_TO_EVALUATION[k]: [] for k in self.models}
        for start in range(0, len(paths), batch_size):
            tensors = [
                self.preprocessor(load_image(p), prof).tensor
                for p, prof in zip(paths[start : start + batch_size], profiles[start : start + batch_size], strict=True)
            ]
            batch = torch.stack(tensors).to(self.device)
            with torch.no_grad():
                for key, model in self.models.items():
                    probs = torch.softmax(model.module(batch).float(), dim=1)
                    out[MANIFEST_TO_EVALUATION[key]].append(probs.cpu().numpy().astype(np.float64))
        return {k: np.concatenate(v) for k, v in out.items()}
