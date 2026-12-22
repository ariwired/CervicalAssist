"""Detecção de células no campo inteiro: treino do YOLO e predição com YOLO ou Cellpose.

Roda no ambiente separado .venv-detect (ultralytics e cellpose exigem versões
de numpy e OpenCV diferentes das fixadas nos resultados). Ver
configs/protocol_fullfield.yaml.

  .venv-detect/Scripts/python scripts/fullfield_detect.py train-yolo
  .venv-detect/Scripts/python scripts/fullfield_detect.py predict --detector yolo --source sipakmed
  .venv-detect/Scripts/python scripts/fullfield_detect.py predict --detector cellpose --source cric

As caixas saem nas coordenadas da imagem original em
outputs/fullfield/detections_<detector>_<fonte>.parquet.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
PROTOCOL = REPO / "configs" / "protocol_fullfield.yaml"
OUT = REPO / "outputs" / "fullfield"
YOLO_RUN = OUT / "runs" / "yolo"
YOLO_WEIGHTS = YOLO_RUN / "weights" / "best.pt"


def datasets_root() -> Path:
    """Pasta das bases; repetida aqui para o ambiente do detector não depender do pacote."""
    return Path(os.environ.get("CERVICALASSIST_DATASETS") or Path.home() / "datasets")


def resolve(path: str) -> Path:
    """Troca o prefixo datasets: pela pasta das bases."""
    prefix = "datasets:"
    if not path.startswith(prefix):
        raise ValueError(f"caminho sem raiz conhecida: {path!r}")
    return datasets_root() / path[len(prefix) :]


def protocol() -> dict:
    """Protocolo do experimento de campo inteiro."""
    return yaml.safe_load(PROTOCOL.read_text(encoding="utf-8"))


def sources(name: str) -> pd.DataFrame:
    """Imagens a detectar, com o fator de escala para o tamanho do SIPaKMeD."""
    if name == "sipakmed":
        df = pd.read_csv(REPO / "data" / "fullfield" / "images.csv")
        df = df[df["split"].isin(["val", "test"])]
        return pd.DataFrame({"image_id": df["image_id"], "path": df["path"], "scale": 1.0})
    if name == "cric":
        df = pd.read_csv(REPO / "data" / "fullfield" / "cric_images.csv")
        scale = float(protocol()["data"]["measured_scale"]["cric_rescale_factor"])
        return pd.DataFrame({"image_id": df["image_key"], "path": df["path"], "scale": scale})
    raise ValueError(name)


def load_scaled(path: Path, scale: float) -> Image.Image:
    """Lê a imagem em RGB e a redimensiona pelo fator dado."""
    with Image.open(path) as im:
        image = im.convert("RGB")
    if scale != 1.0:
        image = image.resize((round(image.width * scale), round(image.height * scale)), Image.BICUBIC)
    return image


def train_yolo(args: argparse.Namespace) -> None:
    """Treina o YOLO com os parâmetros do protocolo."""
    from ultralytics import YOLO

    cfg = protocol()["arms"]["B1_yolo_crop"]["detector"]
    model = YOLO(cfg["model"])
    model.train(
        data=str(OUT / "yolo" / "dataset.yaml"),
        imgsz=int(cfg["imgsz"]),
        epochs=int(cfg["epochs"]),
        patience=int(cfg["patience"]),
        batch=int(cfg["batch"]),
        seed=int(cfg["seed"]),
        deterministic=True,
        workers=args.workers,
        project=str(OUT / "runs"),
        name="yolo",
        exist_ok=True,
        single_cls=True,
        plots=True,
        verbose=True,
    )


def yolo_predictor():  # noqa: ANN201
    """Função que devolve as caixas e as confianças do YOLO para uma imagem."""
    from ultralytics import YOLO

    inference = protocol()["arms"]["B1_yolo_crop"]["inference"]
    model = YOLO(str(YOLO_WEIGHTS))

    def predict(image: Image.Image) -> np.ndarray:
        """Usa metade do maior lado como imgsz, a mesma redução do treino (2048 px para 1024)."""
        imgsz = int(math.ceil(max(image.size) * 0.5 / 32) * 32)
        result = model.predict(
            image,
            imgsz=imgsz,
            conf=float(inference["conf"]),
            iou=float(inference["iou"]),
            max_det=int(inference["max_det"]),
            verbose=False,
        )[0]
        boxes = result.boxes
        return np.column_stack([boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy()]).reshape(-1, 5)

    return predict


def cellpose_predictor():  # noqa: ANN201
    """Função que devolve as caixas do Cellpose e as áreas na escala original.

    Descarta objetos com menos de 10% da área mediana das caixas de treino, em pixels do SIPaKMeD.
    """
    import torch
    from cellpose import models

    cfg = protocol()["arms"]["B2_cellpose_crop"]["detector"]
    cells = pd.read_csv(REPO / "data" / "fullfield" / "cells.csv")
    train = cells[cells["split"] == "train"]
    median_area = float(np.median((train["x1"] - train["x0"]) * (train["y1"] - train["y0"])))
    min_area = 0.1 * median_area
    down = float(cfg["downscale"])
    model = models.Cellpose(gpu=torch.cuda.is_available(), model_type=cfg["model"])

    def predict(image: Image.Image) -> np.ndarray:
        small = image.resize((round(image.width * down), round(image.height * down)), Image.BILINEAR)
        masks, *_ = model.eval(
            np.asarray(small), diameter=float(cfg["diameter_px_at_downscale"]), channels=list(cfg["channels"])
        )
        out = []
        for label in range(1, int(masks.max()) + 1):
            ys, xs = np.nonzero(masks == label)
            if xs.size == 0:
                continue
            x0, y0, x1, y1 = xs.min() / down, ys.min() / down, (xs.max() + 1) / down, (ys.max() + 1) / down
            if (x1 - x0) * (y1 - y0) < min_area:
                continue
            out.append([x0, y0, x1, y1, xs.size / down**2])
        return np.asarray(out, dtype=np.float64).reshape(-1, 5)

    return predict


def predict(args: argparse.Namespace) -> None:
    """Aplica o detector às imagens da base pedida e grava as caixas."""
    predictor = yolo_predictor() if args.detector == "yolo" else cellpose_predictor()
    table = sources(args.source)
    rows = []
    start = time.perf_counter()
    for i, row in enumerate(table.itertuples(), 1):
        image = load_scaled(resolve(row.path), row.scale)
        det = predictor(image)
        for x0, y0, x1, y1, score in det:
            rows.append(
                {
                    "image_id": row.image_id,
                    "x0": x0 / row.scale,
                    "y0": y0 / row.scale,
                    "x1": x1 / row.scale,
                    "y1": y1 / row.scale,
                    "score": score,
                    "scale": row.scale,
                }
            )
        if i % 25 == 0 or i == len(table):
            print(
                f"{args.detector} {args.source}: {i}/{len(table)} imagens, {time.perf_counter() - start:.0f}s",
                flush=True,
            )
    out = pd.DataFrame(rows, columns=["image_id", "x0", "y0", "x1", "y1", "score", "scale"])
    path = OUT / f"detections_{args.detector}_{args.source}.parquet"
    out.to_parquet(path, index=False)
    meta = {
        "detector": args.detector,
        "source": args.source,
        "n_images": len(table),
        "n_detections": len(out),
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "weights": str(YOLO_WEIGHTS.relative_to(REPO)) if args.detector == "yolo" else "cellpose cyto3",
    }
    (OUT / f"detections_{args.detector}_{args.source}.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8", newline="\n"
    )
    print(f"gravado em {path} ({len(out)} caixas)")


def main() -> int:
    """Lê o subcomando e executa o treino ou a predição."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train-yolo")
    t.add_argument("--workers", type=int, default=4)
    p = sub.add_parser("predict")
    p.add_argument("--detector", choices=["yolo", "cellpose"], required=True)
    p.add_argument("--source", choices=["sipakmed", "cric"], required=True)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.cmd == "train-yolo":
        train_yolo(args)
    else:
        predict(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
