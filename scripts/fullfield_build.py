"""Monta as tabelas do experimento de campo inteiro e o conjunto do YOLO.

Grava:
  data/fullfield/images.csv        imagens de campo do SIPaKMeD com partição e rótulo binário
  data/fullfield/cells.csv         células anotadas (caixa do citoplasma) e recorte manual
  data/fullfield/cric_images.csv   imagens do CRIC com rótulo de campo (alguma célula não NILM)
  outputs/fullfield/yolo/          imagens (links físicos) e rótulos no formato YOLO, mais dataset.yaml
  outputs/metrics/fullfield_data.json
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys

import pandas as pd
import yaml
from PIL import Image

from cervicalassist.config.paths import REPO_ROOT, SPLITS_DIR
from cervicalassist.evaluation.batch_inference import datasets_root
from cervicalassist.evaluation.ledger import Ledger
from cervicalassist.research.fullfield.annotations import sipakmed_tables, yolo_label_lines
from cervicalassist.research.model2.data import resolve

PROTOCOL = REPO_ROOT / "configs" / "protocol_fullfield.yaml"
OUT = REPO_ROOT / "data" / "fullfield"
YOLO_DIR = REPO_ROOT / "outputs" / "fullfield" / "yolo"
CRIC = datasets_root() / "CRIC" / "classifications.csv"
YOLO_SPLITS = {"train": "train", "val": "val", "test": "test"}


def link_or_copy(src: str, dst: str) -> None:
    """Cria um link físico ou, se não der, uma cópia."""
    if os.path.exists(dst):
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def build_yolo(images: pd.DataFrame, cells: pd.DataFrame) -> None:
    """Monta a pasta do YOLO: imagens, caixas e dataset.yaml."""
    by_image = cells.groupby("image_id")
    for split in YOLO_SPLITS.values():
        (YOLO_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (YOLO_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)
    for row in images.itertuples():
        src = resolve(row.path, datasets_root())
        name = row.image_id.replace(":", "__")
        dst = YOLO_DIR / "images" / row.split / f"{name}{src.suffix.lower()}"
        link_or_copy(str(src), str(dst))
        with Image.open(src) as im:
            width, height = im.size
        boxes = by_image.get_group(row.image_id)[["x0", "y0", "x1", "y1"]].to_numpy()
        lines = yolo_label_lines(boxes, width, height)
        (YOLO_DIR / "labels" / row.split / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    spec = {
        "path": str(YOLO_DIR),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "cell"},
    }
    (YOLO_DIR / "dataset.yaml").write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")


def cric_images() -> pd.DataFrame:
    """Uma linha por imagem do CRIC, com os rótulos de campo."""
    df = pd.read_csv(CRIC)
    grouped = df.groupby(["image_id", "image_filename"])
    out = grouped["bethesda_system"].agg(
        n_cells="size",
        abnormal=lambda s: int((s != "Negative for intraepithelial lesion").any()),
        has_lsil_plus=lambda s: int(s.isin(["LSIL", "HSIL", "SCC"]).any()),
    )
    out = out.reset_index()
    out["image_key"] = "cric:" + out["image_id"].astype(str)
    out["path"] = "datasets:CRIC/images/" + out["image_filename"]
    return out


def main() -> int:
    """Grava as tabelas de imagens e células e o conjunto do detector."""
    argparse.ArgumentParser(description=__doc__).parse_args()
    canonical = pd.concat(
        [pd.read_csv(SPLITS_DIR / f"{s}_split.csv").assign(split=s) for s in ("train", "val", "test")],
        ignore_index=True,
    )
    images, cells = sipakmed_tables(datasets_root() / "Sipakmed", canonical)
    cric = cric_images()
    OUT.mkdir(parents=True, exist_ok=True)
    images.to_csv(OUT / "images.csv", index=False, lineterminator="\n")
    cells.to_csv(OUT / "cells.csv", index=False, lineterminator="\n")
    cric.to_csv(OUT / "cric_images.csv", index=False, lineterminator="\n")
    build_yolo(images, cells)

    ledger = Ledger("fullfield_data")
    for p in (PROTOCOL, OUT / "images.csv", OUT / "cells.csv", OUT / "cric_images.csv"):
        ledger.add_input(p)
    for split in ("train", "val", "test"):
        part = images[images["split"] == split]
        ledger.add_value(split, "sipakmed", "n_images", len(part))
        ledger.add_value(split, "sipakmed", "n_images_abnormal", int((part["label"] == 0).sum()))
        ledger.add_value(split, "sipakmed", "n_annotated_cells", int((cells["split"] == split).sum()))
    ledger.add_value("cric", "cric", "n_images", len(cric))
    ledger.add_value("cric", "cric", "n_images_abnormal", int(cric["abnormal"].sum()))
    ledger.add_value("cric", "cric", "n_images_lsil_plus", int(cric["has_lsil_plus"].sum()))
    print("gravado em", ledger.write())
    print(images.groupby(["split", "native_class"]).size().unstack(fill_value=0).to_string())
    print(f"\nCRIC: {len(cric)} imagens, {int(cric['abnormal'].sum())} com alguma célula não NILM")
    return 0


if __name__ == "__main__":
    sys.exit(main())
