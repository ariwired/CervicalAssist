"""Aplica os classificadores do experimento de campo inteiro (ver configs/protocol_fullfield.yaml).

Classificador de recortes: recortes manuais (validação e teste do SIPaKMeD),
caixas do YOLO e do Cellpose (SIPaKMeD e CRIC) e recortes de 140 px dos núcleos
anotados do CRIC. Classificador de campo inteiro: imagens de validação e teste
do SIPaKMeD e imagens do CRIC ampliadas por 1,584.

Grava outputs/fullfield/cells_<fonte>.parquet (P(anormal) por recorte) e
outputs/fullfield/full_<fonte>.parquet (P(anormal) por campo).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image

from cervicalassist.config.paths import REPO_ROOT
from cervicalassist.evaluation.batch_inference import datasets_root
from cervicalassist.research.fullfield.annotations import ABNORMAL, expand_box
from cervicalassist.research.model2.data import resolve
from cervicalassist.research.model2.training import CLAHE_CLIP_LIMIT, build_model, build_transforms
from cervicalassist.vision import apply_clahe

PROTOCOL = REPO_ROOT / "configs" / "protocol_fullfield.yaml"
PARAMS = REPO_ROOT / "configs" / "model2" / "params_efficientnet.json"
DATA = REPO_ROOT / "data" / "fullfield"
OUT = REPO_ROOT / "outputs" / "fullfield"
CRIC_CROPS = REPO_ROOT / "outputs" / "cric"


def load_classifier(arm: str, device: torch.device) -> torch.nn.Module:
    """Classificador binário de um braço, em modo de avaliação."""
    model = build_model(2, pretrained=False).to(device)
    state = torch.load(
        REPO_ROOT / "results" / "models" / f"fullfield_{arm}.pth", map_location=device, weights_only=True
    )
    model.load_state_dict(state)
    return model.eval()


def open_rgb(path: Path, scale: float = 1.0) -> Image.Image:
    """Lê a imagem em RGB e a redimensiona pelo fator dado."""
    with Image.open(path) as im:
        image = im.convert("RGB")
    if scale != 1.0:
        image = image.resize((round(image.width * scale), round(image.height * scale)), Image.BICUBIC)
    return image


@torch.no_grad()
def classify(model: torch.nn.Module, images: Iterator[Image.Image], img_size: int, device: torch.device) -> np.ndarray:
    """P(anormal) de cada imagem, com CLAHE 2,0 e as transformações de avaliação."""
    _, eval_tf = build_transforms({}, img_size)
    probs, batch = [], []

    def flush() -> None:
        x = torch.stack(batch).to(device)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(x)
        probs.append(torch.softmax(logits.float(), dim=1)[:, ABNORMAL].cpu().numpy())
        batch.clear()

    for image in images:
        batch.append(eval_tf(apply_clahe(image, clip_limit=CLAHE_CLIP_LIMIT)))
        if len(batch) == 32:
            flush()
    if batch:
        flush()
    return np.concatenate(probs) if probs else np.zeros(0)


def crops_from_boxes(boxes: pd.DataFrame, paths: dict[str, Path], margin: float) -> Iterator[Image.Image]:
    """Recortes das caixas (coordenadas da imagem original), uma leitura de imagem por campo."""
    for image_id, group in boxes.groupby("image_id", sort=False):
        image = open_rgb(paths[image_id])
        for row in group.itertuples():
            m = margin / float(getattr(row, "scale", 1.0))
            x0, y0, x1, y1 = expand_box((row.x0, row.y0, row.x1, row.y1), m, image.width, image.height)
            yield image.crop((x0, y0, x1, y1))


def image_paths() -> dict[str, Path]:
    """Caminho de cada campo das duas bases."""
    root = datasets_root()
    sip = pd.read_csv(DATA / "images.csv")
    cric = pd.read_csv(DATA / "cric_images.csv")
    paths = {i: resolve(p, root) for i, p in zip(sip["image_id"], sip["path"], strict=True)}
    paths.update({i: resolve(p, root) for i, p in zip(cric["image_key"], cric["path"], strict=True)})
    return paths


def main() -> int:
    """Classifica recortes, detecções e campos inteiros e grava as probabilidades."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["crops", "detections", "full", "all"], default="all")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    protocol = yaml.safe_load(PROTOCOL.read_text(encoding="utf-8"))
    margin = float(protocol["data"]["crop_margin_px"])
    scale = float(protocol["data"]["measured_scale"]["cric_rescale_factor"])
    crop_size = int(protocol["classifiers"]["crop_classifier"]["input"])
    device = torch.device(args.device)
    root = datasets_root()
    paths = image_paths()
    OUT.mkdir(parents=True, exist_ok=True)

    if args.part in ("crops", "detections", "all"):
        model = load_classifier("crops", device)
        if args.part in ("crops", "all"):
            cells = pd.read_csv(DATA / "cells.csv")
            cells = cells[cells["split"].isin(["val", "test"])].reset_index(drop=True)
            imgs = (open_rgb(resolve(p, root)) for p in cells["crop_path"])
            cells["p_abnormal"] = classify(model, imgs, crop_size, device)
            cells.to_parquet(OUT / "cells_manual_sipakmed.parquet", index=False)
            print("recortes manuais:", len(cells))

            manifest = pd.read_csv(CRIC_CROPS / "manifest_140.csv")
            imgs = (open_rgb(CRIC_CROPS / p) for p in manifest["crop_path"])
            out = manifest[["cell_key", "image_id", "bethesda", "nucleus_x", "nucleus_y"]].copy()
            out["image_id"] = "cric:" + out["image_id"].astype(str)
            out["p_abnormal"] = classify(model, imgs, crop_size, device)
            out.to_parquet(OUT / "cells_manual_cric.parquet", index=False)
            print("recortes do CRIC (núcleos anotados):", len(out))

        if args.part in ("detections", "all"):
            for detector in ("yolo", "cellpose"):
                for source in ("sipakmed", "cric"):
                    path = OUT / f"detections_{detector}_{source}.parquet"
                    if not path.exists():
                        print(f"faltam as detecções {path.name}; rode scripts/fullfield_detect.py antes")
                        continue
                    boxes = pd.read_parquet(path)
                    boxes = boxes.sort_values("image_id", kind="stable").reset_index(drop=True)
                    boxes["p_abnormal"] = classify(model, crops_from_boxes(boxes, paths, margin), crop_size, device)
                    boxes.to_parquet(OUT / f"cells_{detector}_{source}.parquet", index=False)
                    print(f"recortes {detector} {source}:", len(boxes))
        del model

    if args.part in ("full", "all"):
        model = load_classifier("full", device)
        images = pd.read_csv(DATA / "images.csv")
        images = images[images["split"].isin(["val", "test"])].reset_index(drop=True)
        images["p_abnormal"] = classify(model, (open_rgb(paths[i]) for i in images["image_id"]), 512, device)
        images.to_parquet(OUT / "full_sipakmed.parquet", index=False)
        cric = pd.read_csv(DATA / "cric_images.csv")
        cric["p_abnormal"] = classify(model, (open_rgb(paths[i], scale) for i in cric["image_key"]), 512, device)
        cric.to_parquet(OUT / "full_cric.parquet", index=False)
        print("campos inteiros:", len(images), "SIPaKMeD;", len(cric), "CRIC")
    return 0


if __name__ == "__main__":
    sys.exit(main())
