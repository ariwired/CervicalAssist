"""Busca de hiperparâmetros das três redes na iniciação científica.

A primeira fase busca todos os hiperparâmetros com a ResNet50. A segunda mantém o
aumento de dados e ajusta a taxa de aprendizado e o decaimento das outras duas redes.
"""

import os
import json
import copy
import numpy as np
import pandas as pd
from datetime import datetime

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler, Subset
from torchvision import transforms
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import f1_score

import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler

from cervicalassist.models.factory import build_model
from cervicalassist.research.training.trainer import CervicalCellDataset, train_one_epoch, FocalLoss, set_seed, seed_worker, build_transforms, _DEVICE_TYPE, set_seed

import argparse

import gc

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 224
STATS = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
PASTA_CONFS = "experiments/configs"

N_TRIALS_FASE1 = 30
N_TRIALS_FASE2 = 15
MAX_EPOCHS_CNN = 8
MAX_EPOCHS_VIT = 12
SUBSET_FRAC = 0.5
HPO_VAL_FRAC = 0.2

set_seed(42)

def get_hpo_loaders(df_train_full, params, batch_size, num_workers=2):
    """Carregadores de treino e validação da busca, com metade do treino e classes equilibradas."""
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
    sample_weights = [1.0 / class_counts[l] for l in df_tr["label"]]

    sampler = WeightedRandomSampler(sample_weights, len(df_tr), replacement=True, generator=g)

    train_loader = DataLoader(
        CervicalCellDataset(df_tr, transform=train_tf),
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False,
        worker_init_fn=seed_worker,
        generator=g
    )

    val_loader = DataLoader(
        CervicalCellDataset(df_val, transform=val_tf),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False,
        worker_init_fn=seed_worker,
        generator=g
    )

    num_classes = len(df_train_full["label"].unique())
    return train_loader, val_loader, num_classes

def avaliar_f1(model, loader):
    """F1 macro do modelo no carregador."""
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for inputs, lbs in loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, p = torch.max(outputs, 1)
            preds.extend(p.cpu().numpy())
            labels.extend(lbs.numpy())
    return f1_score(labels, preds, average="macro", zero_division=0)

def objective_resnet50(trial, df_train, num_workers=2):
    """Objetivo da primeira fase: melhor F1 macro da ResNet50 na validação da busca."""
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

    train_loader, val_loader, num_classes = get_hpo_loaders(df_train, params, int(params["batch_size"]), num_workers)

    model = build_model("resnet50", num_classes=num_classes).to(device)
    criterion = FocalLoss(gamma=params["focal_gamma"]).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"])

    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == 'cuda'))

    best_f1 = 0.0
    patience_count = 0
    patience = 3

    for epoch in range(MAX_EPOCHS_CNN):
        train_one_epoch(model, train_loader, criterion, optimizer, device, scaler)
        val_f1 = avaliar_f1(model, val_loader)

        trial.report(val_f1, epoch)

        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

        if val_f1 > best_f1:
            best_f1 = val_f1
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= patience:
                break

    del model, optimizer, criterion, train_loader, val_loader
    torch.cuda.empty_cache()

    return best_f1

def make_objective_fase2(nome_modelo, aug_params_fixos, df_train, num_workers=2):
    """Cria o objetivo da segunda fase para uma rede, com o aumento de dados fixo."""
    max_ep = MAX_EPOCHS_VIT if nome_modelo == "vit" else MAX_EPOCHS_CNN

    def objective(trial):
        params = dict(aug_params_fixos)
        params["learning_rate"] = trial.suggest_float("learning_rate", 1e-5, 1e-4 if nome_modelo == "vit" else 5e-4, log=True)
        params["weight_decay"] = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)

        train_loader, val_loader, num_classes = get_hpo_loaders(df_train, params, int(params["batch_size"]), num_workers)

        model = build_model(nome_modelo, num_classes=num_classes).to(device)
        criterion = FocalLoss(gamma=params["focal_gamma"]).to(device)
        optimizer = optim.AdamW(model.parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"])

        best_f1 = 0.0
        patience_count = 0
        patience = 3

        scaler = torch.amp.GradScaler(_DEVICE_TYPE, enabled=(_DEVICE_TYPE == 'cuda'))

        for epoch in range(max_ep):
            train_one_epoch(model, train_loader, criterion, optimizer, device, scaler)
            val_f1 = avaliar_f1(model, val_loader)

            trial.report(val_f1, epoch)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()

            if val_f1 > best_f1:
                best_f1 = val_f1
                patience_count = 0
            else:
                patience_count += 1
                if patience_count >= patience:
                    break

        del model, optimizer, criterion, train_loader, val_loader
        gc.collect()
        torch.cuda.empty_cache()

        return best_f1

    return objective

def salvar_params(nome_modelo, params, best_f1):
    """Grava os hiperparâmetros escolhidos e o F1 obtido."""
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

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Otimização de Hiperparâmetros")
    parser.add_argument('--workers', type=int, default=2, help='O número de workers para o DataLoader. Ideal: usar qtd de threads da CPU.')
    args = parser.parse_args()
    set_seed(42)

    df_train = pd.read_csv("data/splits/train_split_clahe.csv")
    os.makedirs(PASTA_CONFS, exist_ok=True)

    print("=======================================================")
    print("FASE 1 — Otimização ResNet50")
    print("=======================================================")

    study_r50 = optuna.create_study(
        direction="maximize",
        sampler=TPESampler(seed=42),
        pruner=MedianPruner(
            n_startup_trials=5,
            n_warmup_steps=2,
            interval_steps=1,
        ),
    )
    study_r50.optimize(
        lambda trial: objective_resnet50(trial, df_train, args.workers),
        n_trials=N_TRIALS_FASE1,
        show_progress_bar=True,
    )

    best_r50 = study_r50.best_trial
    print(f"\nMelhor F1 ResNet50: {best_r50.value:.4f}")
    
    aug_otimizado = dict(best_r50.params)
    r50_config = salvar_params("resnet50", aug_otimizado, best_r50.value)

    for nome_modelo in ["efficientnet", "vit"]:
        print("=" * 50)
        print(f"FASE 2 — Otimização {nome_modelo.upper()} (LR/WD apenas)")
        print("=" * 50)

        obj_f2 = make_objective_fase2(nome_modelo, aug_otimizado, df_train, args.workers)

        study_f2 = optuna.create_study(
            direction="maximize",
            sampler=TPESampler(seed=42),
            pruner=MedianPruner(n_startup_trials=3, n_warmup_steps=2),
        )
        study_f2.optimize(obj_f2, n_trials=N_TRIALS_FASE2, show_progress_bar=True)

        best_f2 = study_f2.best_trial
        print(f"\nMelhor F1 {nome_modelo}: {best_f2.value:.4f}")

        params_f2 = dict(aug_otimizado)
        params_f2.update(best_f2.params)
        salvar_params(nome_modelo, params_f2, best_f2.value)

    print("\n>>> teste de otimização concluída para os 3 modelos!")