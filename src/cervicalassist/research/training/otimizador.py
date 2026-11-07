"""Otimização de hiperparâmetros da IC com Optuna, em duas fases.

- **Fase 1:** ResNet50, 30 *trials*, espaço completo (otimizador, perda focal
  e aumento de dados).
- **Fase 2:** EfficientNet-B0 e ViT-B/16, 15 *trials* cada, reaproveitando o
  aumento de dados e o ``gamma`` da Fase 1 e variando apenas ``lr`` e
  ``weight_decay``.

Os estudos são persistidos em ``hpo_estudo.db`` (SQLite), com os nomes
``resnet50_study``, ``efficientnet_study`` e ``vit_study``, os mesmos do banco
de 2026-08-18 que gerou os checkpoints.

Limitações conhecidas, mantidas para fidelidade ao que gerou os resultados:
o HPO usa 50% de 80% do treino, no máximo 8 épocas (12 no ViT), e divide
treino e validação internos por ``StratifiedShuffleSplit`` sem grupos, de
modo que recortes da mesma imagem podem cair nos dois lados e o F1 do HPO é
otimista.

Uso::

    python -m cervicalassist.research.training.otimizador --workers 8
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from datetime import datetime

import optuna
import pandas as pd
import torch
import torch.optim as optim
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, WeightedRandomSampler

from cervicalassist.models.factory import build_model
from cervicalassist.research.training.trainer import (
    CervicalCellDataset,
    FocalLoss,
    build_transforms,
    seed_worker,
    set_seed,
    train_one_epoch,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PASTA_CONFS = "experiments/configs"
STORAGE = "sqlite:///hpo_estudo.db"

N_TRIALS_FASE1 = 30
N_TRIALS_FASE2 = 15
MAX_EPOCHS_CNN = 8
MAX_EPOCHS_VIT = 12
SUBSET_FRAC = 0.5
HPO_VAL_FRAC = 0.2
PACIENCIA = 3


def get_hpo_loaders(df_train_full, params, batch_size, num_workers=2):
    """*Loaders* de treino (subamostrado e balanceado) e validação internos do HPO.

    Returns:
        ``(train_loader, val_loader, num_classes)``.
    """
    sss = StratifiedShuffleSplit(n_splits=1, test_size=HPO_VAL_FRAC, random_state=42)
    train_idx, val_idx = next(sss.split(df_train_full, df_train_full["label"]))
    df_tr = df_train_full.iloc[train_idx].reset_index(drop=True)
    df_val = df_train_full.iloc[val_idx].reset_index(drop=True)
    if SUBSET_FRAC < 1.0:
        sss2 = StratifiedShuffleSplit(n_splits=1, test_size=(1 - SUBSET_FRAC), random_state=42)
        sub_idx, _ = next(sss2.split(df_tr, df_tr["label"]))
        df_tr = df_tr.iloc[sub_idx].reset_index(drop=True)

    train_tf, val_tf = build_transforms(params)
    g = torch.Generator()
    g.manual_seed(42)
    class_counts = df_tr["label"].value_counts().sort_index().values
    sampler = WeightedRandomSampler([1.0 / class_counts[lbl] for lbl in df_tr["label"]], len(df_tr),
                                    replacement=True, generator=g)
    common = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=True,
                  persistent_workers=num_workers > 0, worker_init_fn=seed_worker, generator=g)
    train_loader = DataLoader(CervicalCellDataset(df_tr, transform=train_tf), sampler=sampler, **common)
    val_loader = DataLoader(CervicalCellDataset(df_val, transform=val_tf), shuffle=False, **common)
    return train_loader, val_loader, len(df_train_full["label"].unique())


def avaliar_f1(model, loader):
    """F1 macro do modelo no *loader* de validação interno."""
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for inputs, lbs in loader:
            preds.extend(model(inputs.to(device)).argmax(1).cpu().numpy())
            labels.extend(lbs.numpy())
    return f1_score(labels, preds, average="macro", zero_division=0)


def _treinar_trial(trial, nome_modelo, params, df_train, num_workers, max_epocas):
    train_loader, val_loader, num_classes = get_hpo_loaders(df_train, params, int(params["batch_size"]), num_workers)
    model = build_model(nome_modelo, num_classes=num_classes).to(device)
    criterion = FocalLoss(gamma=params["focal_gamma"]).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"])
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == 'cuda'))

    best_f1, sem_melhora = 0.0, 0
    for epoch in range(max_epocas):
        train_one_epoch(model, train_loader, criterion, optimizer, device, scaler)
        val_f1 = avaliar_f1(model, val_loader)
        trial.report(val_f1, epoch)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()
        if val_f1 > best_f1:
            best_f1, sem_melhora = val_f1, 0
        else:
            sem_melhora += 1
            if sem_melhora >= PACIENCIA:
                break

    del model, optimizer, criterion, train_loader, val_loader
    gc.collect()
    torch.cuda.empty_cache()
    return best_f1


def objective_resnet50(trial, df_train, num_workers=2):
    """Objetivo da Fase 1: espaço completo, ResNet50."""
    params = {
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
        "batch_size": trial.suggest_int("batch_size", 8, 16, step=8),
        "focal_gamma": trial.suggest_float("focal_gamma", 1.0, 3.0),
        "aug_flip_prob": trial.suggest_float("aug_flip_prob", 0.3, 0.5),
        "aug_rotate_deg": trial.suggest_int("aug_rotate_deg", 90, 180, step=15),
        "aug_translate": trial.suggest_float("aug_translate", 0.1, 0.2),
        "aug_scale_min": trial.suggest_float("aug_scale_min", 0.75, 0.90),
        "jitter_brightness": trial.suggest_float("jitter_brightness", 0.0, 0.05),
        "jitter_contrast": trial.suggest_float("jitter_contrast", 0.0, 0.05),
    }
    return _treinar_trial(trial, "resnet50", params, df_train, num_workers, MAX_EPOCHS_CNN)


def make_objective_fase2(nome_modelo, aug_params_fixos, df_train, num_workers=2):
    """Objetivo da Fase 2: só ``lr`` e ``weight_decay``, com o restante da Fase 1."""
    max_ep = MAX_EPOCHS_VIT if nome_modelo == "vit" else MAX_EPOCHS_CNN

    def objective(trial):
        params = dict(aug_params_fixos)
        params["learning_rate"] = trial.suggest_float("learning_rate", 1e-5, 1e-4 if nome_modelo == "vit" else 5e-4,
                                                      log=True)
        params["weight_decay"] = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)
        return _treinar_trial(trial, nome_modelo, params, df_train, num_workers, max_ep)

    return objective


def salvar_params(nome_modelo, params, best_f1):
    """Grava ``experiments/configs/params_<modelo>.json`` com data e F1 do HPO."""
    resultado = {
        "data_otimizacao": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "modelo": nome_modelo,
        "learning_rate": params["learning_rate"],
        "weight_decay": params["weight_decay"],
        "batch_size": int(params["batch_size"]),
        "focal_gamma": float(params["focal_gamma"]),
        "aug_flip_prob": float(params["aug_flip_prob"]),
        "aug_rotate_deg": int(params["aug_rotate_deg"]),
        "aug_translate": float(params["aug_translate"]),
        "aug_scale_min": float(params["aug_scale_min"]),
        "jitter_brightness": float(params.get("jitter_brightness", 0.0)),
        "jitter_contrast": float(params.get("jitter_contrast", 0.0)),
        "best_f1_score_otimizacao": best_f1,
    }
    path = f"{PASTA_CONFS}/params_{nome_modelo}.json"
    with open(path, "w") as f:
        json.dump(resultado, f, indent=4)
    print(f"\n[SALVO] {path} | F1={best_f1:.4f}")
    return resultado


def _criar_estudo(nome_modelo, pruner):
    return optuna.create_study(
        study_name=f"{nome_modelo}_study",
        storage=STORAGE,
        load_if_exists=True,
        direction="maximize",
        sampler=TPESampler(seed=42),
        pruner=pruner,
    )


def main(argv=None):
    """Executa as duas fases e grava os parâmetros de cada modelo."""
    parser = argparse.ArgumentParser(description="Otimização de hiperparâmetros (Optuna).")
    parser.add_argument('--workers', type=int, default=2, help='Workers do DataLoader (ideal: threads da CPU).')
    args = parser.parse_args(argv)
    set_seed(42)
    df_train = pd.read_csv("data/splits/train_split_clahe.csv")
    os.makedirs(PASTA_CONFS, exist_ok=True)

    print("=" * 50 + "\nFASE 1 — Otimização ResNet50\n" + "=" * 50)
    estudo = _criar_estudo("resnet50", MedianPruner(n_startup_trials=5, n_warmup_steps=2, interval_steps=1))
    estudo.optimize(lambda t: objective_resnet50(t, df_train, args.workers), n_trials=N_TRIALS_FASE1,
                    show_progress_bar=True)
    aug_otimizado = dict(estudo.best_trial.params)
    salvar_params("resnet50", aug_otimizado, estudo.best_trial.value)

    for nome_modelo in ("efficientnet", "vit"):
        print("=" * 50 + f"\nFASE 2 — Otimização {nome_modelo.upper()} (LR/WD)\n" + "=" * 50)
        estudo = _criar_estudo(nome_modelo, MedianPruner(n_startup_trials=3, n_warmup_steps=2))
        estudo.optimize(make_objective_fase2(nome_modelo, aug_otimizado, df_train, args.workers),
                        n_trials=N_TRIALS_FASE2, show_progress_bar=True)
        params = dict(aug_otimizado)
        params.update(estudo.best_trial.params)
        salvar_params(nome_modelo, params, estudo.best_trial.value)


if __name__ == "__main__":
    main()
