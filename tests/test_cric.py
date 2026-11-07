import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from cervicalassist.evaluation import cric


@pytest.fixture
def field_image():
    rng = np.random.default_rng(3)
    return Image.fromarray(rng.integers(0, 255, (120, 160, 3), dtype=np.uint8), "RGB")


@pytest.mark.parametrize("policy", cric.BORDER_POLICIES)
def test_crop_inside_is_identical_for_all_policies(field_image, policy):
    crop = cric.crop_cell(field_image, 80, 60, 40, policy)
    assert crop.size == (40, 40)
    assert np.array_equal(np.asarray(crop), np.asarray(field_image)[40:80, 60:100])


def test_crop_at_border_by_policy(field_image):
    assert cric.crop_cell(field_image, 5, 5, 40, "exclude") is None
    shifted = cric.crop_cell(field_image, 5, 5, 40, "shift_inside")
    assert np.array_equal(np.asarray(shifted), np.asarray(field_image)[:40, :40])
    padded = cric.crop_cell(field_image, 5, 5, 40, "pad_reflect")
    assert padded.size == (40, 40)


def _write_dataset(root, field_image):
    images = root / "images"
    images.mkdir()
    rows = []
    for i, label in enumerate(["Negative for intraepithelial lesion", "LSIL", "HSIL", "ASC-US", "HSIL"]):
        name = f"img{i // 2}.png"
        if not (images / name).exists():
            field_image.save(images / name)
        rows.append({"image_id": str(i // 2), "image_filename": name, "cell_id": str(i),
                     "bethesda_system": label, "nucleus_x": 80, "nucleus_y": 60})
    pd.DataFrame(rows).to_csv(root / "classifications.csv", index=False)


def _protocol(root, **overrides):
    base = json.loads((cric.resolve_repo_path("protocols/cric_v1.json")).read_text(encoding="utf-8"))
    base["dataset"]["annotations_csv"] = str(root / "classifications.csv")
    base["dataset"]["images_dir"] = str(root / "images")
    base["crop"]["size_px"] = 64
    base["crop"]["border_policy"] = "pad_reflect"
    base["preprocessing_profile"] = "sipakmed"
    base["bootstrap"]["iterations"] = 20
    for path, value in overrides.items():
        node = base
        *parents, leaf = path.split(".")
        for p in parents:
            node = node[p]
        node[leaf] = value
    path = root / "protocol.json"
    path.write_text(json.dumps(base), encoding="utf-8")
    return path


def test_versioned_draft_cannot_be_frozen(manifest):
    problems = cric.validate_protocol(cric.load_protocol("protocols/cric_v1.json"), manifest)
    assert any("preprocessing_profile" in p for p in problems)
    assert any("crop.size_px" in p for p in problems)


def test_check_reports_counts_without_inference(tmp_path, field_image):
    _write_dataset(tmp_path, field_image)
    report = cric.check_protocol(_protocol(tmp_path))
    assert report["problems"] == []
    assert report["n_cells"] == 5 and report["main_label_counts"]["HSIL"] == 2


def test_unknown_label_is_an_error(tmp_path, field_image):
    _write_dataset(tmp_path, field_image)
    with pytest.raises(cric.ProtocolError):
        cric.load_cells(cric.load_protocol(_protocol(tmp_path, secondary_labels=["ASC-H"])))


def test_run_requires_freeze_and_ethics(tmp_path, field_image, synthetic_engine):
    _write_dataset(tmp_path, field_image)
    protocol = _protocol(tmp_path)
    with pytest.raises(cric.ProtocolError, match="não congelado"):
        cric.run_cric_evaluation(protocol, out_dir=tmp_path, engine=synthetic_engine)
    cric.freeze_protocol(protocol)
    with pytest.raises(cric.ProtocolError, match="ético"):
        cric.run_cric_evaluation(protocol, out_dir=tmp_path, engine=synthetic_engine)
    with pytest.raises(cric.ProtocolError, match="já existe"):
        cric.freeze_protocol(protocol)


def test_changing_protocol_after_freeze_is_rejected(tmp_path, field_image, synthetic_engine):
    _write_dataset(tmp_path, field_image)
    protocol = _protocol(tmp_path, **{"ethics_clearance.confirmed": True, "ethics_clearance.reference": "teste"})
    cric.freeze_protocol(protocol)
    data = json.loads(protocol.read_text(encoding="utf-8"))
    data["crop"]["size_px"] = 96
    protocol.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(cric.ProtocolError, match="alterado"):
        cric.run_cric_evaluation(protocol, out_dir=tmp_path, engine=synthetic_engine)


def test_full_run_on_synthetic_cric(tmp_path, field_image, synthetic_engine):
    _write_dataset(tmp_path, field_image)
    protocol = _protocol(tmp_path, **{"ethics_clearance.confirmed": True, "ethics_clearance.reference": "teste"})
    cric.freeze_protocol(protocol)
    out = tmp_path / "out"
    out.mkdir()
    cric.run_cric_evaluation(protocol, out_dir=out, engine=synthetic_engine)
    cells = pd.read_csv(out / "predictions_cells.csv")
    assert len(cells) == 5 and cells["y_true"].isna().sum() == 1
    assert {"metrics.json", "bootstrap_ci.csv", "mcnemar.csv", "run.json", "exclusions.csv"} <= {p.name for p in out.iterdir()}
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert run["n_cells_processed"] == 5 and run["freeze_record"]["protocol_sha256"]
