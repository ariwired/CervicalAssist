"""Reconstrói as partições do modelo 1 a partir dos nomes de arquivo das predições registradas.

Validação e teste vêm das predições; o treino é o restante das imagens no disco.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

from cervicalassist.config.paths import SPLITS_DIR
from cervicalassist.domain.bethesda import BETHESDA_MAPPING
from cervicalassist.evaluation.batch_inference import datasets_root
from cervicalassist.evaluation.cells import (
    CellRef,
    cell_ref_from_raw,
    load_recorded_oof,
    load_recorded_split,
    parse_cell_path,
    raw_relative_path,
)
from cervicalassist.evaluation.metrics import CLASS_NAMES

EXPECTED = {"train": 3169, "val": 705, "test": 1092}
COLUMNS = ["cell_id", "relative_path", "origin", "native_class", "target_class", "label", "group", "herlev_partition"]


def scan_datasets(root: Path) -> dict[str, tuple[str, CellRef]]:
    """Localiza todas as células das duas bases no disco."""
    found: dict[str, tuple[str, CellRef]] = {}
    for class_dir in sorted((root / "Sipakmed").iterdir()):
        native = class_dir.name.removeprefix("im_")
        for path in sorted((class_dir / class_dir.name / "CROPPED").glob("*.bmp")):
            ref = cell_ref_from_raw("sipakmed", native, path.name)
            found[ref.cell_id] = (path.relative_to(root).as_posix(), ref)
    for partition in ("train", "test"):
        for class_dir in sorted((root / "Herlev" / partition).iterdir()):
            for path in sorted(class_dir.glob("*.BMP")):
                ref = cell_ref_from_raw("herlev", class_dir.name, path.name, partition)
                if ref.cell_id in found:
                    raise ValueError(f"duplicate Herlev cell: {ref.cell_id}")
                found[ref.cell_id] = (path.relative_to(root).as_posix(), ref)
    return found


def row(relative_path: str, ref: CellRef) -> list[str]:
    """Linha do CSV de partição para uma célula."""
    target = BETHESDA_MAPPING[ref.native_class]
    return [
        ref.cell_id,
        relative_path,
        ref.origin,
        ref.native_class,
        target,
        str(CLASS_NAMES.index(target)),
        ref.group,
        ref.partition or "",
    ]


def main() -> int:
    """Monta as três partições, confere as contagens e grava os CSV."""
    root = datasets_root()
    available = scan_datasets(root)
    rows: dict[str, list[list[str]]] = {}
    used: set[str] = set()
    for split in ("val", "test"):
        recorded = load_recorded_split(split)
        rows[split] = []
        for filepath in recorded.filepaths:
            ref = parse_cell_path(filepath)
            relative = raw_relative_path(filepath)
            if ref.cell_id not in available or available[ref.cell_id][0] != relative:
                raise ValueError(f"{split}: {relative} not found under {root}")
            rows[split].append(row(relative, ref))
            used.add(ref.cell_id)
    rows["train"] = [row(rel, ref) for cid, (rel, ref) in sorted(available.items()) if cid not in used]

    oof_labels, _ = load_recorded_oof()
    train_counts = np.bincount([int(r[5]) for r in rows["train"]], minlength=3)
    if not (train_counts == np.bincount(oof_labels, minlength=3)).all():
        raise ValueError(f"train class counts {train_counts.tolist()} differ from the recorded OOF labels")
    for split, expected in EXPECTED.items():
        if len(rows[split]) != expected:
            raise ValueError(f"{split}: {len(rows[split])} rows, expected {expected}")

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    for split, content in rows.items():
        with open(SPLITS_DIR / f"{split}_split.csv", "w", newline="\n", encoding="utf-8") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(COLUMNS)
            writer.writerows(content)
        print(split, len(content))
    return 0


if __name__ == "__main__":
    sys.exit(main())
