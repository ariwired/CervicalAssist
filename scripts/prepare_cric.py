"""Recorta as células do CRIC nas janelas do protocolo congelado."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from cervicalassist.config.paths import REPO_ROOT
from cervicalassist.external.cric import cropping, dataset
from cervicalassist.external.cric.protocol import load_frozen_protocol

CRIC_OUTPUT = REPO_ROOT / "outputs" / "cric"
MANIFEST_COLUMNS = [
    "cell_key",
    "image_id",
    "image_filename",
    "cell_id",
    "bethesda",
    "nucleus_x",
    "nucleus_y",
    "window_side",
    "window_left",
    "window_top",
    "uses_reflection",
    "crop_path",
]


def crops_dir(side: int) -> Path:
    """Pasta dos recortes de um tamanho de janela."""
    return CRIC_OUTPUT / "crops" / str(side)


def manifest_path(side: int) -> Path:
    """CSV com os recortes de um tamanho de janela."""
    return CRIC_OUTPUT / f"manifest_{side}.csv"


def main() -> int:
    """Grava os recortes, um manifesto por janela e a lista de exclusões."""
    protocol, _ = load_frozen_protocol()
    sides = sorted({int(v) for v in protocol["cropping"]["windows"].values()})
    cells = dataset.load_cells()
    by_image: dict[str, list[dataset.CricCell]] = {}
    for cell in cells:
        by_image.setdefault(cell.image_filename, []).append(cell)

    CRIC_OUTPUT.mkdir(parents=True, exist_ok=True)
    rows: dict[int, list[list[object]]] = {side: [] for side in sides}
    exclusions: list[list[object]] = []
    for side in sides:
        crops_dir(side).mkdir(parents=True, exist_ok=True)
    for filename, group in sorted(by_image.items()):
        try:
            with Image.open(dataset.cric_root() / "images" / filename) as img:
                pixels = np.asarray(img.convert("RGB"))
        except OSError as exc:
            exclusions.extend([[c.key, c.bethesda, f"falha de leitura da imagem: {exc}"] for c in group])
            continue
        for cell in group:
            for side in sides:
                try:
                    crop, window = cropping.crop_cell(pixels, cell.x, cell.y, side)
                except ValueError as exc:
                    exclusions.append([cell.key, cell.bethesda, f"janela {side}: {exc}"])
                    continue
                target = crops_dir(side) / f"{cell.image_id}_{cell.cell_id}.png"
                Image.fromarray(crop).save(target)
                rows[side].append(
                    [
                        cell.key,
                        cell.image_id,
                        cell.image_filename,
                        cell.cell_id,
                        cell.bethesda,
                        cell.x,
                        cell.y,
                        side,
                        window.left,
                        window.top,
                        int(window.uses_reflection),
                        target.relative_to(CRIC_OUTPUT).as_posix(),
                    ]
                )
    for side in sides:
        with open(manifest_path(side), "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(MANIFEST_COLUMNS)
            writer.writerows(rows[side])
        print(f"janela {side}: {len(rows[side])} recortes")
    with open(CRIC_OUTPUT / "exclusions.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["cell_key", "bethesda", "reason"])
        writer.writerows(exclusions)
    print("exclusões:", len(exclusions))
    return 0


if __name__ == "__main__":
    sys.exit(main())
