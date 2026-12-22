"""Identificação das células e carga das predições registradas da iniciação científica."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..config.paths import PREDICTIONS_DIR
from ..domain.bethesda import BETHESDA_MAPPING
from .metrics import CLASS_NAMES, FloatArray, IntArray, predicted_labels
from .resampling import ClusterDesign

BASE_CLASSIFIERS: tuple[str, str, str] = ("resnet50", "efficientnet", "vit")
STACKING = "stacking"
CLASSIFIERS: tuple[str, ...] = (*BASE_CLASSIFIERS, STACKING)
DISPLAY_NAMES = {
    "resnet50": "ResNet50",
    "efficientnet": "EfficientNet-B0",
    "vit": "ViT-B/16",
    "stacking": "Stacking",
}

_SIPAKMED = re.compile(
    r"Sipakmed_im_(?P<cls>[A-Za-z-]+)_im_(?P=cls)_CROPPED_(?P<image>\d+)_(?P<cell>\d+)\.bmp$", re.IGNORECASE
)
_HERLEV = re.compile(
    r"Herlev_(?P<part>train|test)_(?P<cls>[a-z_]+?)_(?P<prefix>\d+-\d+)-(?P<cell>\d+)\.BMP$", re.IGNORECASE
)
_SIPAKMED_RAW = re.compile(r"(?P<image>\d+)_(?P<cell>\d+)\.bmp$", re.IGNORECASE)
_HERLEV_RAW = re.compile(r"(?P<prefix>\d+-\d+)-(?P<cell>\d+)\.BMP$", re.IGNORECASE)


@dataclass(frozen=True)
class CellRef:
    """Origem, classe nativa, grupo e identificador de uma célula."""

    origin: str
    native_class: str
    group: str
    cell_id: str
    partition: str | None = None


def parse_cell_path(filepath: str) -> CellRef:
    """Extrai origem, classe nativa e grupo de um caminho de recorte da IC.

    O grupo do SIPaKMeD é a imagem de agrupamento dentro da classe nativa; o
    do Herlev é o prefixo numérico compartilhado pelos recortes do mesmo campo.
    """
    name = filepath.replace("\\", "/").rsplit("/", 1)[-1]
    m = _SIPAKMED.search(name)
    if m:
        cls = m.group("cls")
        return CellRef(
            "sipakmed",
            cls,
            f"sipakmed:{cls}:{m.group('image')}",
            f"sipakmed:{cls}:{m.group('image')}_{m.group('cell')}",
        )
    m = _HERLEV.search(name)
    if m:
        cls = m.group("cls")
        prefix = m.group("prefix")
        return CellRef("herlev", cls, f"herlev:{prefix}", f"herlev:{prefix}-{m.group('cell')}", m.group("part"))
    raise ValueError(f"unrecognized cell path: {filepath!r}")


def cell_ref_from_raw(origin: str, native_class: str, filename: str, partition: str | None = None) -> CellRef:
    """Monta a referência a partir do nome do arquivo como distribuído pela base."""
    if origin == "sipakmed":
        m = _SIPAKMED_RAW.search(filename)
        if not m:
            raise ValueError(f"unrecognized SIPaKMeD file name: {filename!r}")
        image, cell = m.group("image"), m.group("cell")
        return CellRef(
            origin, native_class, f"sipakmed:{native_class}:{image}", f"sipakmed:{native_class}:{image}_{cell}"
        )
    if origin == "herlev":
        m = _HERLEV_RAW.search(filename)
        if not m:
            raise ValueError(f"unrecognized Herlev file name: {filename!r}")
        prefix = m.group("prefix")
        return CellRef(origin, native_class, f"herlev:{prefix}", f"herlev:{prefix}-{m.group('cell')}", partition)
    raise ValueError(f"unknown origin: {origin!r}")


@dataclass(frozen=True)
class PredictionSet:
    """Células com rótulo, origem, grupo e probabilidades de cada classificador."""

    name: str
    cell_ids: tuple[str, ...]
    y_true: IntArray
    origins: tuple[str, ...]
    groups: tuple[str, ...]
    probs: dict[str, FloatArray]
    filepaths: tuple[str, ...] = ()
    native_classes: tuple[str, ...] = ()

    @property
    def n(self) -> int:
        """Número de células."""
        return int(self.y_true.shape[0])

    def design(self, stratified: bool = True) -> ClusterDesign:
        """Agrupamento por imagem, estratificado por base de origem se pedido."""
        return ClusterDesign.from_labels(self.groups, self.origins if stratified else None)

    def predictions(self, classifier: str) -> IntArray:
        """Classe mais provável de cada célula para o classificador."""
        return predicted_labels(self.probs[classifier])

    def base_predictions(self) -> IntArray:
        """Classe prevista por cada uma das três redes, uma por coluna."""
        return np.stack([self.predictions(c) for c in BASE_CLASSIFIERS], axis=1)

    def stacking_features(self) -> FloatArray:
        """As nove probabilidades de entrada do meta-modelo."""
        return np.hstack([self.probs[c] for c in BASE_CLASSIFIERS])

    def with_probs(self, classifier: str, probs: FloatArray) -> PredictionSet:
        """Cópia do conjunto com as probabilidades de mais um classificador."""
        merged = dict(self.probs)
        merged[classifier] = np.asarray(probs, dtype=np.float64)
        return PredictionSet(
            self.name,
            self.cell_ids,
            self.y_true,
            self.origins,
            self.groups,
            merged,
            self.filepaths,
            self.native_classes,
        )

    def subset(self, mask: Any, name: str | None = None) -> PredictionSet:
        """Cópia restrita às células da máscara."""
        m = np.asarray(mask, dtype=bool)
        idx = np.flatnonzero(m)

        def pick(values: tuple[str, ...]) -> tuple[str, ...]:
            return tuple(values[i] for i in idx) if values else ()

        return PredictionSet(
            name or self.name,
            pick(self.cell_ids),
            self.y_true[m],
            pick(self.origins),
            pick(self.groups),
            {k: v[m] for k, v in self.probs.items()},
            pick(self.filepaths),
            pick(self.native_classes),
        )

    def origin_mask(self, origin: str) -> NDArrayBool:
        """Máscara das células de uma base."""
        return np.asarray([o == origin for o in self.origins], dtype=bool)


NDArrayBool = np.ndarray[Any, np.dtype[np.bool_]]


def check_prediction_set(ps: PredictionSet, tolerance: float = 1e-4) -> None:
    """Checagens de sanidade exigidas antes de qualquer cálculo.

    Identificadores únicos, rótulos dentro da ordem HSIL, LSIL, NILM, todas as
    matrizes de probabilidade com o mesmo número de linhas e somando um.
    """
    if len(set(ps.cell_ids)) != ps.n:
        raise ValueError(f"{ps.name}: duplicate cell identifiers")
    if ps.n and (ps.y_true.min() < 0 or ps.y_true.max() >= len(CLASS_NAMES)):
        raise ValueError(f"{ps.name}: label outside class order")
    for name, p in ps.probs.items():
        if p.shape != (ps.n, len(CLASS_NAMES)):
            raise ValueError(f"{ps.name}/{name}: unexpected shape {p.shape}")
        if not np.isfinite(p).all() or np.abs(p.sum(axis=1) - 1.0).max() > tolerance:
            raise ValueError(f"{ps.name}/{name}: probabilities do not sum to one")


def prediction_file(classifier: str, split: str, directory: Path = PREDICTIONS_DIR) -> Path:
    """Caminho do arquivo de predições de um classificador numa partição."""
    return directory / f"{classifier}_previsoes_{split}.json"


def load_recorded_split(split: str, directory: Path = PREDICTIONS_DIR) -> PredictionSet:
    """Carrega as predições salvas da IC para validação ou teste.

    Exige que os três arquivos listem as mesmas células na mesma ordem e com
    os mesmos rótulos, e confere o rótulo Bethesda contra a classe nativa
    extraída do nome do arquivo.
    """
    reference: list[dict[str, Any]] | None = None
    probs: dict[str, FloatArray] = {}
    for classifier in BASE_CLASSIFIERS:
        rows = json.loads(prediction_file(classifier, split, directory).read_text(encoding="utf-8"))
        if reference is None:
            reference = rows
        elif [r["filepath"] for r in rows] != [r["filepath"] for r in reference] or [r["true_label"] for r in rows] != [
            r["true_label"] for r in reference
        ]:
            raise ValueError(f"{split}: {classifier} lists different cells")
        probs[classifier] = np.asarray([r["all_probs"] for r in rows], dtype=np.float64)
    assert reference is not None
    refs = [parse_cell_path(r["filepath"]) for r in reference]
    for row, ref in zip(reference, refs, strict=True):
        if BETHESDA_MAPPING[ref.native_class] != row["true_label"]:
            raise ValueError(f"{split}: label mismatch for {row['filepath']}")
    y_true = np.asarray([CLASS_NAMES.index(r["true_label"]) for r in reference], dtype=np.int64)
    ps = PredictionSet(
        split,
        tuple(r.cell_id for r in refs),
        y_true,
        tuple(r.origin for r in refs),
        tuple(r.group for r in refs),
        probs,
        tuple(r["filepath"] for r in reference),
        tuple(r.native_class for r in refs),
    )
    check_prediction_set(ps)
    return ps


def load_recorded_oof(directory: Path = PREDICTIONS_DIR) -> tuple[IntArray, FloatArray]:
    """Carrega rótulos e probabilidades fora da dobra das três redes, na mesma ordem."""
    labels: list[str] | None = None
    blocks: list[FloatArray] = []
    for classifier in BASE_CLASSIFIERS:
        rows = json.loads(prediction_file(classifier, "oof", directory).read_text(encoding="utf-8"))
        current = [r["true_label"] for r in rows]
        if labels is None:
            labels = current
        elif current != labels:
            raise ValueError(f"oof: {classifier} lists different labels")
        blocks.append(np.asarray([r["all_probs"] for r in rows], dtype=np.float64))
    assert labels is not None
    return np.asarray([CLASS_NAMES.index(v) for v in labels], dtype=np.int64), np.hstack(blocks)


def raw_relative_path(filepath: str) -> str:
    """Converte o caminho do recorte da iniciação científica no caminho dentro da base original."""
    name = filepath.replace("\\", "/").rsplit("/", 1)[-1]
    m = _SIPAKMED.search(name)
    if m:
        cls = m.group("cls")
        return f"Sipakmed/im_{cls}/im_{cls}/CROPPED/{m.group('image')}_{m.group('cell')}.bmp"
    m = _HERLEV.search(name)
    if m:
        return f"Herlev/{m.group('part')}/{m.group('cls')}/{m.group('prefix')}-{m.group('cell')}.BMP"
    raise ValueError(f"unrecognized cell path: {filepath!r}")
