"""Treino do modelo 2, com parada antecipada pela AUPRC macro da validação."""

from __future__ import annotations

import copy
import json
import os
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

from ...vision import PadToSquare, apply_clahe
from .data import resolve
from .sampling import FocalLoss, effective_class_mass, focal_alpha, sample_weights
from .selection import macro_auprc

IMAGENET_STATS = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
IMG_SIZE = 224
CLAHE_CLIP_LIMIT = 2.0


def set_seed(seed: int) -> None:
    """Fixa as sementes e desliga as otimizações não determinísticas da GPU."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """Semente de cada processo do DataLoader."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_transforms(
    params: dict[str, Any], img_size: int = IMG_SIZE
) -> tuple[transforms.Compose, transforms.Compose]:
    """Transformações da IC (params_efficientnet.json); aumento de dados só no treino."""
    translate = float(params.get("aug_translate", 0.1))
    flip = float(params.get("aug_flip_prob", 0.5))
    geometric = [PadToSquare(), transforms.Resize((img_size, img_size), antialias=True)]
    tail = [transforms.ToTensor(), transforms.Normalize(*IMAGENET_STATS)]
    train = transforms.Compose(
        [
            *geometric,
            transforms.RandomAffine(
                degrees=int(params.get("aug_rotate_deg", 45)),
                translate=(translate, translate),
                scale=(float(params.get("aug_scale_min", 0.6)), 1.0),
            ),
            transforms.RandomHorizontalFlip(p=flip),
            transforms.RandomVerticalFlip(p=flip),
            transforms.ColorJitter(
                brightness=float(params.get("jitter_brightness", 0.3)),
                contrast=float(params.get("jitter_contrast", 0.3)),
                saturation=float(params.get("jitter_saturation", 0.3)),
                hue=float(params.get("jitter_hue", 0.1)),
            ),
            *tail,
        ]
    )
    return train, transforms.Compose([*geometric, *tail])


class CellDataset(Dataset):
    """Recortes de célula com CLAHE único (clipLimit 2,0) para todas as bases."""

    def __init__(self, df: pd.DataFrame, datasets_root: Path, transform: Callable[[Image.Image], torch.Tensor]):
        self.paths = [resolve(p, datasets_root) for p in df["path"]]
        self.labels = df["label"].astype(int).tolist()
        self.transform = transform

    def __len__(self) -> int:
        """Número de células."""
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        """Tensor e rótulo da célula."""
        with Image.open(self.paths[idx]) as img:
            image = img.convert("RGB")
        image = apply_clahe(image, clip_limit=CLAHE_CLIP_LIMIT)
        return self.transform(image), self.labels[idx]


def build_model(n_classes: int, pretrained: bool = True) -> nn.Module:
    """EfficientNet-B0 com a última camada trocada para o número de classes."""
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, n_classes)
    return model


@dataclass
class TrainConfig:
    """Hiperparâmetros e limites do treino.

    limit_train e limit_eval reduzem os conjuntos e servem só para testar o código.
    """

    params: dict[str, Any]
    max_epochs: int = 40
    patience: int = 8
    scheduler_patience: int = 3
    seed: int = 42
    workers: int = 4
    batch_size: int | None = None
    img_size: int = IMG_SIZE
    limit_train: int | None = None
    limit_eval: int | None = None


@dataclass
class TrainResult:
    """Melhores pesos, histórico por época e pesos de classe usados."""

    best_state: dict[str, torch.Tensor]
    best_epoch: int
    best_score: float
    history: list[dict[str, float]] = field(default_factory=list)
    alpha: list[float] = field(default_factory=list)
    class_mass: list[float] = field(default_factory=list)


def _loader(ds: Dataset, batch_size: int, workers: int, sampler: Any = None, seed: int = 0) -> DataLoader:
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        ds,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=False,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
        worker_init_fn=seed_worker,
        generator=g,
    )


@torch.no_grad()
def predict_proba(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    """Probabilidades de todas as células do carregador, na ordem dos dados."""
    model.eval()
    out = []
    for inputs, _ in loader:
        with autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(inputs.to(device, non_blocking=True))
        out.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def train(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    datasets_root: Path,
    cfg: TrainConfig,
    device: torch.device,
    n_classes: int = 3,
    log: Callable[[str], None] = print,
    checkpoint_path: Path | None = None,
) -> TrainResult:
    """Treina e devolve os pesos da melhor época; grava-os a cada melhora se houver checkpoint_path."""
    set_seed(cfg.seed)
    if cfg.limit_train:
        train_df = train_df.sample(n=min(cfg.limit_train, len(train_df)), random_state=cfg.seed)
    if cfg.limit_eval:
        val_df = val_df.sample(n=min(cfg.limit_eval, len(val_df)), random_state=cfg.seed)
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)

    weights = sample_weights(train_df["origin"], train_df["label"])
    mass = effective_class_mass(train_df["label"], weights, n_classes)
    alpha = focal_alpha(mass)
    log(f"massa efetiva por classe {np.round(mass, 3).tolist()} | alfa da focal {np.round(alpha, 3).tolist()}")

    train_tf, eval_tf = build_transforms(cfg.params, cfg.img_size)
    bs = int(cfg.batch_size or cfg.params["batch_size"])
    g = torch.Generator()
    g.manual_seed(cfg.seed)
    sampler = WeightedRandomSampler(torch.as_tensor(weights), len(train_df), replacement=True, generator=g)
    train_loader = _loader(CellDataset(train_df, datasets_root, train_tf), bs, cfg.workers, sampler, cfg.seed)
    val_loader = _loader(CellDataset(val_df, datasets_root, eval_tf), bs * 2, cfg.workers, None, cfg.seed)
    y_val = val_df["label"].to_numpy()

    model = build_model(n_classes).to(device)
    criterion = FocalLoss(gamma=float(cfg.params["focal_gamma"]), alpha=alpha).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(cfg.params["learning_rate"]), weight_decay=float(cfg.params["weight_decay"])
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=cfg.scheduler_patience
    )
    scaler = GradScaler(device.type, enabled=device.type == "cuda")

    result = TrainResult(copy.deepcopy(model.state_dict()), -1, -np.inf, alpha=alpha.tolist(), class_mass=mass.tolist())
    stale = 0
    for epoch in range(1, cfg.max_epochs + 1):
        start = time.perf_counter()
        model.train()
        running, seen = 0.0, 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(inputs)
            loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.item()) * inputs.size(0)
            seen += inputs.size(0)
        probs = predict_proba(model, val_loader, device)
        score = macro_auprc(y_val, probs)
        with torch.no_grad():
            log_probs = torch.log(torch.as_tensor(probs, device=device).clamp_min(1e-12))
            val_loss = float(criterion(log_probs, torch.as_tensor(y_val, device=device)).item())
        scheduler.step(score)
        row = {
            "epoch": epoch,
            "train_loss": running / max(seen, 1),
            "val_loss": val_loss,
            "val_macro_auprc": score,
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": time.perf_counter() - start,
        }
        result.history.append(row)
        improved = score > result.best_score
        if improved:
            result.best_score, result.best_epoch, stale = score, epoch, 0
            result.best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            if checkpoint_path is not None:
                torch.save(result.best_state, checkpoint_path)
        else:
            stale += 1
        log(
            f"época {epoch:02d} | perda treino {row['train_loss']:.4f} | perda val {val_loss:.4f} | "
            f"AUPRC macro val {score:.4f}{' *' if improved else ''} | lr {row['lr']:.2e} | {row['seconds']:.0f}s"
        )
        if stale >= cfg.patience:
            log(f"parada antecipada na época {epoch}; melhor época {result.best_epoch}")
            break
    return result


def save_history(result: TrainResult, path: Path) -> None:
    """Grava o histórico do treino em JSON."""
    path.write_text(
        json.dumps(
            {
                "best_epoch": result.best_epoch,
                "best_val_macro_auprc": result.best_score,
                "focal_alpha": result.alpha,
                "effective_class_mass": result.class_mass,
                "history": result.history,
            },
            indent=2,
        ),
        encoding="utf-8",
        newline="\n",
    )
