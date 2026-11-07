import json
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from cervicalassist.app.export import record_to_json, result_to_record
from cervicalassist.app.samples import load_samples


def _render_all(result, ground_truth):
    from cervicalassist.app.components.base_models import render_base_models_table, render_explainability
    from cervicalassist.app.components.details import render_details
    from cervicalassist.app.components.stacking import render_stacking_explanation
    from cervicalassist.app.components.summary import render_summary

    render_summary(result, ground_truth)
    render_base_models_table(result)
    render_explainability(result)
    render_stacking_explanation(result)
    render_details(result, "ab" * 32, "celula.png", ground_truth)


def test_components_render_real_result(synthetic_engine, random_image):
    result = synthetic_engine.predict(random_image, "sipakmed", generate_xai=True)
    truth = {"true_label": "HSIL", "native_class": "severe_dysplastic"}
    at = AppTest.from_function(_render_all, args=(result, truth)).run(timeout=60)
    assert not at.exception
    assert any("Resultado" in h.value for h in at.header)
    assert any("Rótulo de referência" in m.value for m in at.markdown)


def test_divergence_warning_is_shown(synthetic_engine, random_image):
    result = synthetic_engine.predict(random_image, "sipakmed", generate_xai=False)
    result["agreement"] = {"unanimous": False, "votes": {"HSIL": 1, "NILM": 2}}
    at = AppTest.from_function(_render_all, args=(result, None)).run(timeout=60)
    assert any("não concordam" in w.value for w in at.warning)


def test_export_record_is_json_without_images(synthetic_engine, random_image):
    result = synthetic_engine.predict(random_image, "herlev", generate_xai=True)
    record = json.loads(record_to_json(result_to_record(result, "ab" * 32, "x.png", None)))
    assert record["predicted_class"] == result["predicted_class"]
    assert "images" not in record and "overlay" not in json.dumps(record["gradcam"])
    assert set(record["metadata"]["artifact_sha256"]) >= {"stacking"}


def test_samples_catalog_tolerates_missing_files(tmp_path):
    assert load_samples(tmp_path) == []
    (tmp_path / "a.png").write_bytes(b"x")
    (tmp_path / "samples.json").write_text(json.dumps({"samples": [
        {"file": "a.png", "title": "A", "origin": "herlev", "true_label": "HSIL", "native_class": "x"},
        {"file": "ausente.png", "title": "B", "origin": "herlev", "true_label": "NILM", "native_class": "y"},
    ]}), encoding="utf-8")
    samples = load_samples(tmp_path)
    assert [s.title for s in samples] == ["A"]


def test_app_without_artifacts_shows_error(monkeypatch, tmp_path):
    monkeypatch.setenv("CERVICALASSIST_MANIFEST", str(tmp_path / "absent.json"))
    script = Path(__file__).resolve().parents[1] / "demo" / "app.py"
    at = AppTest.from_file(str(script)).run(timeout=60)
    assert not at.exception
    assert any("Não foi possível iniciar" in e.value for e in at.error)
