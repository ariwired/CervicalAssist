"""Leitura das partições de treino, validação e teste do modelo 1."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from ..config.paths import SPLITS_DIR

SPLIT_NAMES: tuple[str, str, str] = ("train", "val", "test")


@dataclass(frozen=True)
class SplitRow:
    """Célula de uma partição, com origem, classe e grupo."""

    cell_id: str
    relative_path: str
    origin: str
    native_class: str
    target_class: str
    label: int
    group: str
    herlev_partition: str


def split_path(split: str, directory: Path = SPLITS_DIR) -> Path:
    """Caminho do CSV de uma partição."""
    return directory / f"{split}_split.csv"


def load_split(split: str, directory: Path = SPLITS_DIR) -> list[SplitRow]:
    """Lê uma partição."""
    with open(split_path(split, directory), newline="", encoding="utf-8") as f:
        return [
            SplitRow(
                r["cell_id"],
                r["relative_path"],
                r["origin"],
                r["native_class"],
                r["target_class"],
                int(r["label"]),
                r["group"],
                r["herlev_partition"],
            )
            for r in csv.DictReader(f)
        ]


def shared_groups(a: list[SplitRow], b: list[SplitRow], origin: str) -> set[str]:
    """Grupos de uma base presentes nas duas listas."""
    return {r.group for r in a if r.origin == origin} & {r.group for r in b if r.origin == origin}
