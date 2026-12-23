"""Treina os classificadores do experimento de campo inteiro (ver configs/protocol_fullfield.yaml).

  python scripts/fullfield_train.py --arm crops   # recortes manuais das imagens de treino (braços A, B1, B2)
  python scripts/fullfield_train.py --arm full    # imagens de campo inteiro (braço C)

Pesos em results/models/fullfield_<braço>.pth; histórico e proveniência em
outputs/fullfield/<braço>/.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime

import pandas as pd
import torch
import yaml

from cervicalassist.config.integrity import sha256_file
from cervicalassist.config.paths import REPO_ROOT
from cervicalassist.evaluation.batch_inference import datasets_root
from cervicalassist.evaluation.ledger import environment, git_commit, git_dirty
from cervicalassist.research.fullfield.annotations import LABEL_NAMES
from cervicalassist.research.model2.training import TrainConfig, save_history, train

PROTOCOL = REPO_ROOT / "configs" / "protocol_fullfield.yaml"
PARAMS = REPO_ROOT / "configs" / "model2" / "params_efficientnet.json"
DATA = REPO_ROOT / "data" / "fullfield"


def frames(arm: str) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Tabelas de treino e validação de um braço e o CSV de origem."""
    if arm == "crops":
        df = pd.read_csv(DATA / "cells.csv").rename(columns={"crop_path": "path"})
        source = "cells.csv"
    else:
        df = pd.read_csv(DATA / "images.csv")
        source = "images.csv"
    df = df.assign(origin="sipakmed")
    return df[df["split"] == "train"].reset_index(drop=True), df[df["split"] == "val"].reset_index(drop=True), source


def main() -> int:
    """Treina o braço pedido e grava pesos, histórico e run.json."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=["crops", "full"], required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    protocol = yaml.safe_load(PROTOCOL.read_text(encoding="utf-8"))
    common = protocol["classifiers"]["common"]
    params = json.loads(PARAMS.read_text(encoding="utf-8"))
    cfg = TrainConfig(
        params=params,
        max_epochs=int(common["max_epochs"]),
        patience=int(common["early_stopping"]["patience"]),
        seed=int(common["seed"]),
        workers=args.workers,
    )
    if args.arm == "full":
        full = protocol["arms"]["C_full_field"]
        cfg.batch_size = int(full["batch_size"])
        cfg.img_size = 512
    else:
        cfg.img_size = int(protocol["classifiers"]["crop_classifier"]["input"])

    train_df, val_df, source = frames(args.arm)
    out_dir = REPO_ROOT / "outputs" / "fullfield" / args.arm
    out_dir.mkdir(parents=True, exist_ok=True)
    weights = REPO_ROOT / "results" / "models" / f"fullfield_{args.arm}.pth"
    weights.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    started = datetime.now(UTC).isoformat(timespec="seconds")
    commit, dirty = git_commit(), git_dirty(paths=("src", "configs", "scripts"))
    print(f"braço {args.arm} | treino {len(train_df)} | validação {len(val_df)} | entrada {cfg.img_size} | {device}")

    with open(out_dir / "train.log", "w", encoding="utf-8") as log_file:

        def log(msg: str) -> None:
            print(msg, flush=True)
            log_file.write(msg + "\n")
            log_file.flush()

        result = train(
            train_df, val_df, datasets_root(), cfg, device, n_classes=len(LABEL_NAMES), log=log, checkpoint_path=weights
        )

    torch.save(result.best_state, weights)
    save_history(result, out_dir / "history.json")
    run = {
        "analysis": f"fullfield_train_{args.arm}",
        "started_utc": started,
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": commit,
        "dirty": dirty,
        "environment": environment(),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "inputs": {
            "protocol_fullfield.yaml": sha256_file(PROTOCOL),
            "params_efficientnet.json": sha256_file(PARAMS),
            f"fullfield/{source}": sha256_file(DATA / source),
        },
        "config": {k: v for k, v in vars(cfg).items() if k != "params"},
        "label_names": list(LABEL_NAMES),
        "best_epoch": result.best_epoch,
        "best_val_macro_auprc": result.best_score,
        "weights": weights.relative_to(REPO_ROOT).as_posix(),
        "weights_sha256": sha256_file(weights),
    }
    (out_dir / "run.json").write_text(json.dumps(run, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(f"melhor época {result.best_epoch} | AUPRC macro val {result.best_score:.4f} | pesos {weights}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
