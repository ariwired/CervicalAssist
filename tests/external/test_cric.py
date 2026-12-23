"""Testes da leitura, do recorte e do protocolo congelado do CRIC."""

from __future__ import annotations

import numpy as np
import pytest
import torchvision.transforms.functional as TF
from PIL import Image

from cervicalassist.config.integrity import sha256_file
from cervicalassist.errors import IntegrityError
from cervicalassist.external.cric import cropping, dataset, protocol

HEADER = "image_id,image_filename,image_doi,cell_id,bethesda_system,nucleus_x,nucleus_y\n"


def write_csv(tmp_path, rows: list[str]):
    (tmp_path / dataset.CSV_NAME).write_text(HEADER + "".join(rows), encoding="utf-8")
    return tmp_path


def test_load_cells_maps_classes(tmp_path):
    root = write_csv(
        tmp_path,
        [
            "400,a.png,doi,1,SCC,792,462\n",
            "400,a.png,doi,2,Negative for intraepithelial lesion,10,20\n",
            "401,b.png,doi,1,HSIL,5,6\n",
        ],
    )
    cells = dataset.load_cells(root)
    assert [c.bethesda for c in cells] == ["SCC", "NILM", "HSIL"]
    assert [c.is_primary for c in cells] == [False, True, True]
    assert cells[1].label == 2 and cells[2].label == 0
    assert cells[0].group == "cric:400" and cells[2].key == "cric:401:1"


def test_load_cells_rejects_duplicates_and_bad_schema(tmp_path):
    root = write_csv(tmp_path, ["1,a.png,doi,1,HSIL,5,6\n", "1,a.png,doi,1,HSIL,7,8\n"])
    with pytest.raises(ValueError):
        dataset.load_cells(root)
    (tmp_path / dataset.CSV_NAME).write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        dataset.load_cells(tmp_path)


def image(height: int = 60, width: int = 80) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, (height, width, 3), dtype=np.uint8)


def test_interior_crop_is_centered_on_nucleus():
    img = image()
    crop, window = cropping.crop_cell(img, x=41, y=31, side=20)
    assert crop.shape == (20, 20, 3)
    assert not window.uses_reflection
    assert (crop[10, 10] == img[30, 40]).all()
    assert (crop == img[20:40, 30:50]).all()


def test_border_crop_uses_reflection_like_torchvision():
    img = image()
    crop, window = cropping.crop_cell(img, x=3, y=58, side=20)
    assert window.uses_reflection
    assert (window.pad_left, window.pad_top, window.pad_right, window.pad_bottom) == (8, 0, 0, 7)
    inner = Image.fromarray(img[47:60, 0:12])
    expected = np.asarray(TF.pad(inner, (8, 0, 0, 7), padding_mode="reflect"))
    assert (crop == expected).all()
    assert (crop[10, 10] == img[57, 2]).all()


def test_nucleus_outside_image_is_rejected():
    with pytest.raises(ValueError):
        cropping.crop_cell(image(), x=81, y=10, side=20)


def test_windows_overlap():
    a = cropping.window_for(50, 50, 20, 200, 200)
    assert cropping.windows_overlap(a, cropping.window_for(60, 60, 20, 200, 200))
    assert not cropping.windows_overlap(a, cropping.window_for(80, 50, 20, 200, 200))


def test_polygon_area_and_diameter():
    square = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]])
    assert cropping.polygon_area(square) == pytest.approx(16.0)
    assert cropping.equivalent_diameter(np.pi * 25.0) == pytest.approx(10.0)


def test_threshold_diameter_of_synthetic_disc():
    patch = np.full((101, 101, 3), 220, dtype=np.uint8)
    yy, xx = np.mgrid[0:101, 0:101]
    patch[(yy - 50) ** 2 + (xx - 50) ** 2 <= 15**2] = 40
    assert cropping.nucleus_diameter_by_threshold(patch) == pytest.approx(30.0, abs=1.5)
    assert np.isnan(cropping.nucleus_diameter_by_threshold(np.full((101, 101, 3), 220, dtype=np.uint8)))


def test_frozen_protocol_requires_matching_hash(tmp_path):
    path = tmp_path / "protocol.yaml"
    hash_path = tmp_path / "protocol.sha256"
    path.write_text("margin: 0.05\nartifacts: {}\n", encoding="utf-8")
    with pytest.raises(IntegrityError):
        protocol.load_frozen_protocol(path, hash_path, require_clean_tree=False)
    hash_path.write_text(sha256_file(path) + "\n", encoding="utf-8")
    data, digest = protocol.load_frozen_protocol(path, hash_path, require_clean_tree=False)
    assert data["margin"] == 0.05 and digest == sha256_file(path)
    path.write_text("margin: 0.10\nartifacts: {}\n", encoding="utf-8")
    with pytest.raises(IntegrityError):
        protocol.load_frozen_protocol(path, hash_path, require_clean_tree=False)


def test_verify_artifacts_detects_change(tmp_path):
    artifact = tmp_path / "model.bin"
    artifact.write_bytes(b"abc")
    protocol.verify_artifacts({"artifacts": {"model.bin": sha256_file(artifact)}}, tmp_path)
    artifact.write_bytes(b"abd")
    with pytest.raises(IntegrityError):
        protocol.verify_artifacts({"artifacts": {"model.bin": "0" * 64}}, tmp_path)
