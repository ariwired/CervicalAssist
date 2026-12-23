"""Leitura das anotações da base CRIC."""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from ...evaluation.batch_inference import datasets_root
from ...evaluation.metrics import CLASS_NAMES

CSV_NAME = "classifications.csv"
EXPECTED_COLUMNS = (
    "image_id",
    "image_filename",
    "image_doi",
    "cell_id",
    "bethesda_system",
    "nucleus_x",
    "nucleus_y",
)
NATIVE_TO_SHORT = {
    "Negative for intraepithelial lesion": "NILM",
    "ASC-US": "ASC-US",
    "LSIL": "LSIL",
    "ASC-H": "ASC-H",
    "HSIL": "HSIL",
    "SCC": "SCC",
}
PRIMARY_CLASSES = frozenset(CLASS_NAMES)
SECONDARY_CLASSES = ("ASC-US", "ASC-H", "SCC")


@dataclass(frozen=True)
class CricCell:
    """Célula anotada, com a imagem, a classe e a posição do núcleo."""

    image_id: int
    image_filename: str
    cell_id: int
    bethesda: str
    x: int
    y: int

    @property
    def key(self) -> str:
        """Identificador da célula."""
        return f"cric:{self.image_id}:{self.cell_id}"

    @property
    def group(self) -> str:
        """Grupo da célula: a imagem de origem."""
        return f"cric:{self.image_id}"

    @property
    def is_primary(self) -> bool:
        """Verdadeiro para NILM, LSIL e HSIL, as classes da avaliação principal."""
        return self.bethesda in PRIMARY_CLASSES

    @property
    def label(self) -> int:
        """Índice da classe; só é definido para as classes principais."""
        return CLASS_NAMES.index(self.bethesda)


def cric_root() -> Path:
    """Pasta da base CRIC."""
    return datasets_root() / "CRIC"


def load_cells(root: Path | None = None) -> list[CricCell]:
    """Lê o arquivo de classificação do CRIC e valida o esquema.

    As coordenadas do núcleo são mantidas como publicadas (base 1). Classes
    fora do vocabulário documentado e identificadores repetidos são erro.
    """
    path = (root or cric_root()) / CSV_NAME
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != EXPECTED_COLUMNS:
            raise ValueError(f"unexpected CRIC columns: {reader.fieldnames}")
        cells = [
            CricCell(
                int(r["image_id"]),
                r["image_filename"],
                int(r["cell_id"]),
                NATIVE_TO_SHORT[r["bethesda_system"]],
                int(r["nucleus_x"]),
                int(r["nucleus_y"]),
            )
            for r in reader
        ]
    keys = Counter(c.key for c in cells)
    duplicated = [k for k, v in keys.items() if v > 1]
    if duplicated:
        raise ValueError(f"duplicate CRIC cells, for example {duplicated[0]}")
    return cells


def image_path(cell: CricCell, root: Path | None = None) -> Path:
    """Caminho da imagem de campo da célula."""
    return (root or cric_root()) / "images" / cell.image_filename
