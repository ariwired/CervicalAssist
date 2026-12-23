"""Treina o modelo 2 (EfficientNet-B0 com SIPaKMeD, Herlev e CRIC) e grava as predições.

Saídas:
  results/models/model2_efficientnet.pth           pesos da melhor época na validação
  outputs/model2/history.json                     curva de treino, alfa da focal, massa por classe
  outputs/model2/predictions_{val,test}.parquet   probabilidades por célula
  outputs/model2/run.json                         proveniência (hashes, commit, ambiente, parâmetros)

Uso típico:
  python scripts/model2_train.py                 # execução completa do protocolo
  python scripts/model2_train.py --smoke         # teste rápido do pipeline (não é resultado)
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import torch
import yaml

from cervicalassist.config.integrity import sha256_file
from cervicalassist.config.paths import REPO_ROOT
from cervicalassist.evaluation.batch_inference import datasets_root
from cervicalassist.evaluation.ledger import environment, git_commit, git_dirty
from cervicalassist.research.model2.data import CLASS_NAMES, SPLITS
from cervicalassist.research.model2.training import (
    CellDataset,
    TrainConfig,
    _loader,
    build_model,
    build_transforms,
    predict_proba,
    save_history,
    train,
)

PROTOCOL = REPO_ROOT / "configs" / "protocol_model2.yaml"
PARAMS = REPO_ROOT / "configs" / "model2" / "params_efficientnet.json"
SPLITS_DIR = REPO_ROOT / "data" / "splits_model2"


def write_predictions(
    model: torch.nn.Module, df: pd.DataFrame, cfg: TrainConfig, device: torch.device, path: Path
) -> None:
    """Grava as probabilidades do modelo para as células de uma partição."""
    _, eval_tf = build_transforms(cfg.params)
    bs = int(cfg.batch_size or cfg.params["batch_size"]) * 2
    loader = _loader(CellDataset(df, datasets_root(), eval_tf), bs, cfg.workers)
    probs = predict_proba(model, loader, device)
    out = df[["cell_id", "origin", "native_class", "target_class", "label", "group"]].copy()
    for k, name in enumerate(CLASS_NAMES):
        out[f"p_{name}"] = probs[:, k]
    out.to_parquet(path, index=False)


def main() -> int:
    """Treina, grava os pesos e as predições e registra a execução.

    O commit e o estado da árvore são lidos no início, para identificar o código que treinou.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int, default=None, help="sobrepõe o batch da IC (ex.: GPU com pouca memória)")
    ap.add_argument("--smoke", action="store_true", help="poucas células e duas épocas, saída em outputs/model2_smoke")
    args = ap.parse_args()

    protocol = yaml.safe_load(PROTOCOL.read_text(encoding="utf-8"))["training"]
    params = json.loads(PARAMS.read_text(encoding="utf-8"))
    cfg = TrainConfig(
        params=params,
        max_epochs=int(protocol["max_epochs"]),
        patience=int(protocol["early_stopping"]["patience"]),
        scheduler_patience=int(protocol["lr_scheduler"]["patience"]),
        seed=int(protocol["seed"]),
        workers=args.workers,
        batch_size=args.batch_size,
    )
    out_dir = REPO_ROOT / "outputs" / "model2"
    weights_path = REPO_ROOT / "results" / "models" / "model2_efficientnet.pth"
    if args.smoke:
        cfg.max_epochs, cfg.limit_train, cfg.limit_eval = 2, 512, 256
        out_dir = REPO_ROOT / "outputs" / "model2_smoke"
        weights_path = out_dir / "model2_efficientnet_smoke.pth"
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path.parent.mkdir(parents=True, exist_ok=True)

    splits = {s: pd.read_csv(SPLITS_DIR / f"{s}.csv") for s in SPLITS}
    device = torch.device(args.device)
    started = datetime.now(UTC).isoformat(timespec="seconds")
    commit, dirty = git_commit(), git_dirty(paths=("src", "configs", "scripts"))
    print(f"dispositivo {device} | treino {len(splits['train'])} | validação {len(splits['val'])} | {started}")

    log_path = out_dir / "train.log"
    with open(log_path, "w", encoding="utf-8") as log_file:

        def log(msg: str) -> None:
            print(msg, flush=True)
            log_file.write(msg + "\n")
            log_file.flush()

        result = train(
            splits["train"], splits["val"], datasets_root(), cfg, device, log=log, checkpoint_path=weights_path
        )

    save_history(result, out_dir / "history.json")
    torch.save(result.best_state, weights_path)
    model = build_model(len(CLASS_NAMES), pretrained=False).to(device)
    model.load_state_dict(result.best_state)

    for s in ("val", "test"):
        df = splits[s]
        if args.smoke:
            df = df.sample(n=min(256, len(df)), random_state=cfg.seed)
        write_predictions(model, df.reset_index(drop=True), cfg, device, out_dir / f"predictions_{s}.parquet")

    run = {
        "analysis": "model2_train",
        "smoke": args.smoke,
        "started_utc": started,
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": commit,
        "dirty": dirty,
        "environment": environment(),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "inputs": {
            "protocol_model2.yaml": sha256_file(PROTOCOL),
            "params_efficientnet.json": sha256_file(PARAMS),
            **{f"splits_model2/{s}.csv": sha256_file(SPLITS_DIR / f"{s}.csv") for s in SPLITS},
        },
        "config": {k: v for k, v in vars(cfg).items() if k != "params"},
        "params": params,
        "best_epoch": result.best_epoch,
        "best_val_macro_auprc": result.best_score,
        "weights": str(weights_path.relative_to(REPO_ROOT).as_posix()),
        "weights_sha256": sha256_file(weights_path),
    }
    (out_dir / "run.json").write_text(json.dumps(run, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(f"melhor época {result.best_epoch} | AUPRC macro val {result.best_score:.4f} | pesos {weights_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
