"""Anotações e caixas do experimento de campo inteiro.

O rótulo é binário: 0 para anormal, a classe positiva, e 1 para NILM.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

NILM_CLASSES = ("Superficial-Intermediate", "Parabasal", "Metaplastic")
ABNORMAL_CLASSES = ("Koilocytotic", "Dyskeratotic")
SIPAKMED_CLASSES = NILM_CLASSES + ABNORMAL_CLASSES
ABNORMAL, NILM = 0, 1
LABEL_NAMES = ("abnormal", "NILM")

_CYT = re.compile(r"^(?P<image>\d+)_cyt(?P<cell>\d+)\.dat$", re.IGNORECASE)


def binary_label(native_class: str) -> int:
    """Rótulo binário da classe nativa do SIPaKMeD."""
    if native_class in ABNORMAL_CLASSES:
        return ABNORMAL
    if native_class in NILM_CLASSES:
        return NILM
    raise KeyError(f"classe do SIPaKMeD desconhecida: {native_class!r}")


def read_contour(path: Path) -> np.ndarray:
    """Lê os pontos (x, y) de um arquivo de contorno."""
    pts = np.loadtxt(path, delimiter=",", ndmin=2)
    if pts.shape[1] != 2 or len(pts) < 3:
        raise ValueError(f"contorno inválido em {path}")
    return pts


def contour_box(pts: np.ndarray) -> tuple[float, float, float, float]:
    """Caixa que envolve o contorno."""
    return float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())


def expand_box(
    box: tuple[float, float, float, float], margin: float, width: int, height: int
) -> tuple[int, int, int, int]:
    """Caixa com margem, recortada aos limites da imagem, em pixels inteiros (x1 e y1 exclusivos)."""
    x0, y0, x1, y1 = box
    return (
        max(0, int(np.floor(x0 - margin))),
        max(0, int(np.floor(y0 - margin))),
        min(width, int(np.ceil(x1 + margin)) + 1),
        min(height, int(np.ceil(y1 + margin)) + 1),
    )


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU entre caixas (x0, y0, x1, y1): linhas de `a`, colunas de `b`."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    ix0 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy0 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix1 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def match_boxes(truth: np.ndarray, detected: np.ndarray, threshold: float = 0.5) -> list[tuple[int, int]]:
    """Pareamento guloso um a um por IoU decrescente; devolve (índice verdade, índice detecção)."""
    iou = iou_matrix(truth, detected)
    pairs: list[tuple[int, int]] = []
    used_t: set[int] = set()
    used_d: set[int] = set()
    for flat in np.argsort(-iou, axis=None):
        t, d = np.unravel_index(flat, iou.shape)
        if iou[t, d] < threshold:
            break
        if t in used_t or d in used_d:
            continue
        pairs.append((int(t), int(d)))
        used_t.add(int(t))
        used_d.add(int(d))
    return pairs


def points_in_boxes(points: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Para cada ponto (x, y), se ele cai em alguma caixa."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if len(boxes) == 0:
        return np.zeros(len(points), dtype=bool)
    inside = (
        (points[:, None, 0] >= boxes[None, :, 0])
        & (points[:, None, 0] <= boxes[None, :, 2])
        & (points[:, None, 1] >= boxes[None, :, 1])
        & (points[:, None, 1] <= boxes[None, :, 3])
    )
    return np.asarray(inside.any(axis=1))


def image_scores(cells: pd.DataFrame, images: pd.Index, prob_col: str = "p_abnormal") -> pd.DataFrame:
    """Pontuação do campo: maior e média de P(anormal); campo sem célula recebe 0."""
    grouped = cells.groupby("image_id")[prob_col]
    out = pd.DataFrame(index=images)
    out["score_max"] = grouped.max().reindex(images).fillna(0.0)
    out["score_mean"] = grouped.mean().reindex(images).fillna(0.0)
    out["n_cells"] = grouped.size().reindex(images).fillna(0).astype(int)
    return out


def yolo_label_lines(boxes: np.ndarray, width: int, height: int) -> list[str]:
    """Linhas do formato YOLO (classe 0, centro e tamanho normalizados)."""
    lines = []
    for x0, y0, x1, y1 in np.asarray(boxes, dtype=np.float64).reshape(-1, 4):
        x0, x1 = np.clip([x0, x1], 0, width)
        y0, y1 = np.clip([y0, y1], 0, height)
        if x1 <= x0 or y1 <= y0:
            continue
        cx, cy = (x0 + x1) / 2 / width, (y0 + y1) / 2 / height
        lines.append(f"0 {cx:.6f} {cy:.6f} {(x1 - x0) / width:.6f} {(y1 - y0) / height:.6f}")
    return lines


def sipakmed_tables(root: Path, canonical: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tabelas de imagens de campo e de células anotadas do SIPaKMeD.

    `canonical` é a união dos splits canônicos (colunas origin, group, split).
    Cada imagem de campo herda a partição do seu grupo; uma imagem sem grupo
    nos splits é erro.
    """
    sip = canonical[canonical["origin"] == "sipakmed"]
    split_of = sip.groupby("group")["split"].agg(lambda s: s.iloc[0] if s.nunique() == 1 else "conflict")
    if (split_of == "conflict").any():
        raise ValueError("grupo do SIPaKMeD em mais de uma partição")
    images, cells = [], []
    for cls in SIPAKMED_CLASSES:
        folder = root / f"im_{cls}" / f"im_{cls}"
        for bmp in sorted(folder.glob("*.bmp")):
            image_id = f"sipakmed:{cls}:{bmp.stem}"
            if image_id not in split_of.index:
                raise ValueError(f"imagem sem grupo nos splits canônicos: {image_id}")
            images.append(
                {
                    "image_id": image_id,
                    "path": f"datasets:Sipakmed/im_{cls}/im_{cls}/{bmp.name}",
                    "native_class": cls,
                    "label": binary_label(cls),
                    "split": split_of[image_id],
                }
            )
        for dat in sorted(folder.glob("*_cyt*.dat")):
            m = _CYT.match(dat.name)
            if not m:
                continue
            x0, y0, x1, y1 = contour_box(read_contour(dat))
            cell = m.group("cell")
            cells.append(
                {
                    "image_id": f"sipakmed:{cls}:{m.group('image')}",
                    "cell_id": f"sipakmed:{cls}:{m.group('image')}_{cell}",
                    "x0": x0,
                    "y0": y0,
                    "x1": x1,
                    "y1": y1,
                    "crop_path": f"datasets:Sipakmed/im_{cls}/im_{cls}/CROPPED/{m.group('image')}_{cell}.bmp",
                }
            )
    img = pd.DataFrame(images)
    cel = pd.DataFrame(cells).merge(img[["image_id", "native_class", "label", "split"]], on="image_id", how="left")
    if cel["split"].isna().any():
        raise ValueError("célula anotada sem imagem de campo correspondente")
    return img, cel
