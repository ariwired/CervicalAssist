import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest


def _render_all(result):
    from cervicalassist.app.components.base_models import render_base_models_table, render_explainability
    from cervicalassist.app.components.details import render_details
    from cervicalassist.app.components.stacking import render_stacking_explanation
    from cervicalassist.app.components.summary import render_summary

    render_summary(result)
    render_base_models_table(result)
    render_explainability(result)
    render_stacking_explanation(result)
    render_details(result)


def test_components_render_real_result(synthetic_engine, random_image):
    result = synthetic_engine.predict(random_image, "sipakmed", generate_xai=True)
    at = AppTest.from_function(_render_all, args=(result,)).run(timeout=60)
    assert not at.exception
    assert any("Resultado" in h.value for h in at.header)
    assert len(at.tabs) == 3


def test_app_without_artifacts_shows_error(monkeypatch, tmp_path):
    monkeypatch.setenv("CERVICALASSIST_MANIFEST", str(tmp_path / "absent.json"))
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "demo" / "app.py"
    at = AppTest.from_file(str(script)).run(timeout=60)
    assert not at.exception
    assert any("Não foi possível iniciar" in e.value for e in at.error)
