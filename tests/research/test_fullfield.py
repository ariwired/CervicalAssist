"""Testes do experimento de campo inteiro: caixas, pareamento e pontuação por imagem."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cervicalassist.research.fullfield.annotations import (
    ABNORMAL,
    NILM,
    binary_label,
    contour_box,
    expand_box,
    image_scores,
    iou_matrix,
    match_boxes,
    points_in_boxes,
    read_contour,
    sipakmed_tables,
    yolo_label_lines,
)


def test_binary_label() -> None:
    assert binary_label("Koilocytotic") == ABNORMAL
    assert binary_label("Dyskeratotic") == ABNORMAL
    assert binary_label("Metaplastic") == NILM
    with pytest.raises(KeyError):
        binary_label("carcinoma_in_situ")


def test_contour_box_and_margin(tmp_path: Path) -> None:
    f = tmp_path / "001_cyt01.dat"
    f.write_text("10,20\n30,25\n25,40\n12,38\n", encoding="utf-8")
    pts = read_contour(f)
    assert contour_box(pts) == (10.0, 20.0, 30.0, 40.0)
    assert expand_box((10.0, 20.0, 30.0, 40.0), 10, 100, 100) == (0, 10, 41, 51)
    assert expand_box((90.0, 90.0, 99.0, 99.0), 10, 100, 100) == (80, 80, 100, 100)


def test_iou_and_matching() -> None:
    truth = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=float)
    det = np.array([[0, 0, 10, 5], [21, 21, 31, 31], [0, 0, 10, 10]], dtype=float)
    iou = iou_matrix(truth, det)
    assert iou[0, 2] == pytest.approx(1.0)
    assert iou[0, 0] == pytest.approx(0.5)
    assert iou[1, 1] == pytest.approx(81 / 119)
    pairs = match_boxes(truth, det, 0.5)
    assert sorted(pairs) == [(0, 2), (1, 1)]
    assert match_boxes(truth, np.empty((0, 4)), 0.5) == []


def test_points_in_boxes() -> None:
    pts = np.array([[5, 5], [50, 50], [10, 10]])
    boxes = np.array([[0, 0, 10, 10]])
    assert points_in_boxes(pts, boxes).tolist() == [True, False, True]
    assert points_in_boxes(pts, np.empty((0, 4))).tolist() == [False, False, False]


def test_image_scores_fill_images_without_cells() -> None:
    cells = pd.DataFrame({"image_id": ["a", "a", "b"], "p_abnormal": [0.2, 0.8, 0.4]})
    out = image_scores(cells, pd.Index(["a", "b", "c"]))
    assert out.loc["a", "score_max"] == pytest.approx(0.8)
    assert out.loc["a", "score_mean"] == pytest.approx(0.5)
    assert out.loc["c", "score_max"] == 0.0
    assert out["n_cells"].tolist() == [2, 1, 0]


def test_yolo_label_lines_normalize_and_clip() -> None:
    lines = yolo_label_lines(np.array([[0, 0, 100, 50], [-10, 0, 10, 10], [5, 5, 5, 9]]), 200, 100)
    assert lines[0] == "0 0.250000 0.250000 0.500000 0.500000"
    assert lines[1] == "0 0.025000 0.050000 0.050000 0.100000"
    assert len(lines) == 2


def _fake_sipakmed(root: Path) -> None:
    for cls, images in (("Koilocytotic", ["001", "002"]), ("Metaplastic", ["001"])):
        folder = root / f"im_{cls}" / f"im_{cls}"
        folder.mkdir(parents=True)
        for img in images:
            (folder / f"{img}.bmp").write_bytes(b"")
            (folder / f"{img}_cyt01.dat").write_text("1,1\n5,1\n5,5\n", encoding="utf-8")
            (folder / f"{img}_nuc01.dat").write_text("2,2\n3,2\n3,3\n", encoding="utf-8")


def test_sipakmed_tables_inherit_canonical_split(tmp_path: Path) -> None:
    _fake_sipakmed(tmp_path)
    canonical = pd.DataFrame(
        {
            "origin": ["sipakmed"] * 3,
            "group": ["sipakmed:Koilocytotic:001", "sipakmed:Koilocytotic:002", "sipakmed:Metaplastic:001"],
            "split": ["train", "test", "val"],
        }
    )
    images, cells = sipakmed_tables(tmp_path, canonical)
    assert dict(zip(images["image_id"], images["split"], strict=True)) == {
        "sipakmed:Koilocytotic:001": "train",
        "sipakmed:Koilocytotic:002": "test",
        "sipakmed:Metaplastic:001": "val",
    }
    assert "sipakmed:Koilocytotic:001_01" in set(cells["cell_id"])
    assert set(cells["label"]) == {ABNORMAL, NILM}
    with pytest.raises(ValueError, match="sem grupo"):
        sipakmed_tables(tmp_path, canonical.iloc[:2])
    conflict = pd.concat([canonical, canonical.iloc[[0]].assign(split="test")])
    with pytest.raises(ValueError, match="mais de uma"):
        sipakmed_tables(tmp_path, conflict)
