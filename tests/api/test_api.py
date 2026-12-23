"""Testes das rotas da API, do envio da imagem ao relatório e à auditoria."""

from __future__ import annotations

import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import text

from cervicalassist.api.main import create_app
from cervicalassist.services.settings import Settings

from .conftest import ORIGIN, png_bytes, upload


def test_health_reports_artifacts(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["code_version"] == "teste"
    names = {a["name"] for a in body["artifacts"]}
    assert {"resnet50", "efficientnet_b0", "vit_b16", "stacking"} <= names
    assert all(len(a["sha256"]) == 64 for a in body["artifacts"])


def test_health_is_503_when_artifact_hash_diverges(settings, synthetic_manifest_path, tmp_path, test_policy):
    manifest = json.loads(synthetic_manifest_path.read_text(encoding="utf-8"))
    manifest["base_models"]["vit_b16"]["checkpoint_sha256"] = "0" * 64
    broken = tmp_path / "manifest.json"
    broken.write_text(json.dumps(manifest), encoding="utf-8")
    bad = Settings(data_dir=settings.data_dir, manifest_path=broken, device="cpu", cors_origins=(ORIGIN,))
    with TestClient(create_app(bad, policy=test_policy)) as c:
        response = c.get("/health")
        assert response.status_code == 503
        assert response.json()["status"] == "indisponivel"
        assert "manifesto" in response.json()["reason"]
        refused = c.post("/analyses", files={"file": ("a.png", png_bytes(), "image/png")})
        assert refused.status_code == 503
        assert refused.json()["error"]["code"] == "servico_indisponivel"


def test_models_describes_profiles_and_policy(client):
    body = client.get("/models").json()
    assert body["class_order"] == ["HSIL", "LSIL", "NILM"]
    assert body["default_profile"] == "external"
    profiles = {p["name"]: p for p in body["profiles"]}
    assert profiles["external"]["research_only"] is False
    assert profiles["herlev"]["research_only"] is True
    assert body["triage_policy"]["hsil_threshold"] == 0.4
    assert body["reference_metrics"] == []
    assert body["external_evaluation_available"] is False


def test_models_reads_reference_metrics_from_ledger(client, settings):
    settings.metrics_dir.mkdir(parents=True)
    ledger = {
        "entries": [
            {"dataset": "test", "classifier": "stacking", "metric": "sensitivity_HSIL", "value": 0.7, "ci_low": 0.6},
            {"dataset": "test", "classifier": "a-vs-b", "metric": "accuracy", "value": 0.1},
            {"dataset": "test", "classifier": "stacking", "metric": "outra", "value": 0.1},
        ]
    }
    (settings.metrics_dir / "internal_test.json").write_text(json.dumps(ledger), encoding="utf-8")
    metrics = client.get("/models").json()["reference_metrics"]
    assert len(metrics) == 1 and metrics[0]["value"] == 0.7


def test_single_analysis_is_complete_and_persisted(client):
    response = upload(client)
    assert response.status_code == 201
    body = response.json()
    assert body["status"] == "concluida"
    assert body["profile"] == "external"
    assert body["predicted_class"] in ("HSIL", "LSIL", "NILM")
    result = body["result"]
    assert sum(result["ensemble"]["probabilities"].values()) == pytest.approx(1.0, abs=1e-6)
    assert set(result["base_models"]) == {"resnet50", "efficientnet_b0", "vit_b16"}
    assert result["uncertainty"]["agreement"] in (1, 2, 3)
    assert result["triage"]["priority"] == body["priority"]
    assert body["policy_version"] == "teste"
    assert len(body["image"]["sha256"]) == 64
    assert set(body["images"]) == {"original", "model_input"}
    assert client.get(f"/analyses/{body['id']}").json() == body


def test_contributions_sum_to_logit_and_match_probabilities(client):
    result = upload(client).json()["result"]
    contributions = result["contributions"]
    assert len(contributions["features"]) == 9
    logits = []
    for name in result["class_order"]:
        entry = contributions["by_class"][name]
        assert sum(entry["values"]) + entry["intercept"] == pytest.approx(entry["logit"], abs=1e-9)
        logits.append(entry["logit"])
    softmax = np.exp(logits) / np.exp(logits).sum()
    expected = [result["ensemble"]["probabilities"][c] for c in result["class_order"]]
    assert softmax.tolist() == pytest.approx(expected, abs=1e-9)


def test_inference_is_deterministic_on_cpu(client):
    first = upload(client, seed=3).json()["result"]
    second = upload(client, seed=3).json()["result"]
    assert first["ensemble"]["probabilities"] == second["ensemble"]["probabilities"]
    assert first["base_models"] == second["base_models"]


def test_maps_are_rendered_with_opacity_and_mode(client):
    body = upload(client).json()
    assert set(body["maps"]) == {"resnet50", "efficientnet_b0", "vit_b16"}
    url = body["maps"]["resnet50"]
    overlay = client.get(url, params={"opacity": 0.3})
    pure = client.get(url, params={"mode": "map"})
    transparent = client.get(url, params={"opacity": 0.0})
    assert overlay.headers["content-type"] == "image/png"
    assert Image.open(io.BytesIO(overlay.content)).size == (224, 224)
    assert overlay.content != pure.content
    model_input = client.get(body["images"]["model_input"]).content
    assert np.array_equal(
        np.asarray(Image.open(io.BytesIO(transparent.content))), np.asarray(Image.open(io.BytesIO(model_input)))
    )
    assert client.get(url, params={"opacity": 2}).status_code == 422
    assert client.get(f"/analyses/{body['id']}/maps/inexistente").status_code == 404
    assert client.get(f"/analyses/{body['id']}/images/outra").status_code == 404


def test_case_with_valid_and_invalid_files(client):
    files = [
        ("files", ("a.png", png_bytes(1), "image/png")),
        ("files", ("b.bmp", png_bytes(2, fmt="BMP"), "image/bmp")),
        ("files", ("texto.png", b"isto nao e uma imagem", "image/png")),
        ("files", ("pequena.png", png_bytes(3, size=(10, 10)), "image/png")),
    ]
    response = client.post("/cases", files=files)
    assert response.status_code == 201
    body = response.json()
    assert {r["filename"] for r in body["rejected"]} == {"texto.png", "pequena.png"}
    assert body["case"]["n_cells"] == 2
    case = client.get(f"/cases/{body['case']['id']}").json()
    assert case["processing"] is False
    assert case["n_processed"] == 2
    assert [a["status"] for a in case["analyses"]] == ["concluida", "concluida"]
    assert case["review_status"] == "pendente"
    ranks = [("prioritaria", "inconclusiva", "rotina").index(a["priority"]) for a in case["analyses"]]
    assert ranks == sorted(ranks)


def test_case_limits_and_empty_uploads(client):
    too_many = [("files", (f"{i}.png", png_bytes(i), "image/png")) for i in range(6)]
    response = client.post("/cases", files=too_many)
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "limite_do_caso"
    only_bad = client.post("/cases", files=[("files", ("x.png", b"", "image/png"))])
    assert only_bad.status_code == 422
    assert only_bad.json()["error"]["code"] == "imagem_invalida"
    assert client.post("/cases").status_code == 422


def test_upload_above_size_limit_is_rejected(settings, synthetic_engine, test_policy):
    small = Settings(data_dir=settings.data_dir, cors_origins=(ORIGIN,), max_upload_bytes=1000)
    with TestClient(create_app(small, engine=synthetic_engine, policy=test_policy)) as c:
        response = c.post("/analyses", files={"file": ("a.png", png_bytes(), "image/png")})
        assert response.status_code == 422
        assert "limite" in response.json()["error"]["message"]


def test_unknown_profile_is_rejected(client):
    response = upload(client, profile="inexistente")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "perfil_invalido"


def test_queue_lists_cases_with_filters(client):
    ids = [upload(client, seed=i).json()["case_id"] for i in range(3)]
    listing = client.get("/cases").json()
    assert listing["total"] == 3
    ranks = [("prioritaria", "inconclusiva", "rotina").index(i["priority"]) for i in listing["items"]]
    assert ranks == sorted(ranks)
    assert client.get("/cases", params={"search": ids[0][:6]}).json()["total"] >= 1
    assert client.get("/cases", params={"review_status": "concluida"}).json()["total"] == 0
    total_by_priority = sum(
        client.get("/cases", params={"priority": p}).json()["total"] for p in ("prioritaria", "inconclusiva", "rotina")
    )
    assert total_by_priority == 3


def test_review_is_recorded_without_changing_suggestion(client):
    analysis = upload(client).json()
    suggested = analysis["predicted_class"]
    other = next(c for c in ("HSIL", "LSIL", "NILM") if c != suggested)
    url = f"/analyses/{analysis['id']}/review"

    agree = client.post(url, json={"agrees": True})
    assert agree.status_code == 201
    assert agree.json()["final_class"] == suggested

    assert client.post(url, json={"agrees": False}).status_code == 422
    assert client.post(url, json={"agrees": False, "final_class": suggested}).status_code == 422
    assert client.post(url, json={"agrees": False, "final_class": "ASC-US"}).status_code == 422

    disagree = client.post(url, json={"agrees": False, "final_class": other, "justification": " núcleo atípico "})
    assert disagree.status_code == 201
    assert disagree.json()["justification"] == "núcleo atípico"

    after = client.get(f"/analyses/{analysis['id']}").json()
    assert after["predicted_class"] == suggested
    assert after["result"] == analysis["result"]
    assert [r["final_class"] for r in after["reviews"]] == [suggested, other]
    assert client.get(f"/cases/{analysis['case_id']}").json()["review_status"] == "concluida"
    assert client.post("/analyses/naoexiste/review", json={"agrees": True}).status_code == 404


def test_reviews_and_audit_are_append_only_in_the_database(client):
    analysis = upload(client).json()
    client.post(f"/analyses/{analysis['id']}/review", json={"agrees": True})
    database = client.app.state.app_state.database
    for statement in (
        "UPDATE reviews SET final_class = 'NILM'",
        "DELETE FROM reviews",
        "UPDATE audit_events SET summary = 'x'",
        "DELETE FROM audit_events",
    ):
        with pytest.raises(Exception, match="append-only"), database.session() as session:
            session.execute(text(statement))


def test_audit_trail_registers_each_event(client):
    analysis = upload(client).json()
    client.post(f"/analyses/{analysis['id']}/review", json={"agrees": True})
    report = client.get(f"/cases/{analysis['case_id']}/report")
    assert report.status_code == 200
    assert len(report.json()["warnings"]) == 3
    assert report.json()["case"]["analyses"][0]["reviews"][0]["agrees"] is True
    events = client.get("/audit").json()
    types = [e["event_type"] for e in events["items"]]
    assert types == ["relatorio_gerado", "revisao_registrada", "analise_criada", "caso_criado"]
    assert events["total"] == 4
    only_reviews = client.get("/audit", params={"event_type": "revisao_registrada"}).json()
    assert only_reviews["total"] == 1
    page = client.get("/audit", params={"limit": 1, "offset": 1}).json()
    assert len(page["items"]) == 1 and page["items"][0]["event_type"] == "revisao_registrada"
    assert client.get("/audit", params={"entity_id": analysis["id"]}).json()["total"] == 2
    assert client.get("/cases/naoexiste/report").status_code == 404


def test_audit_summary_of_a_review_reads_as_portuguese(client):
    analysis = upload(client).json()
    suggested = analysis["predicted_class"]
    other = next(c for c in ("HSIL", "LSIL", "NILM") if c != suggested)
    url = f"/analyses/{analysis['id']}/review"
    client.post(url, json={"agrees": True})
    client.post(url, json={"agrees": False, "final_class": other})
    reviews = client.get("/audit", params={"event_type": "revisao_registrada"}).json()["items"]
    assert [e["summary"] for e in reviews] == [
        f"Profissional discorda da sugestão {suggested}; classe final {other}",
        f"Profissional concorda com a sugestão {suggested}; classe final {suggested}",
    ]


def test_errors_are_standardized_and_without_stack_trace(client):
    for path in ("/analyses/naoexiste", "/cases/naoexiste", "/rota/inexistente"):
        response = client.get(path)
        assert response.status_code == 404
        body = response.json()
        assert set(body) == {"error"} and set(body["error"]) == {"code", "message"}
        assert "Traceback" not in response.text


def test_cors_allows_only_configured_origin(client):
    allowed = client.get("/health", headers={"Origin": ORIGIN})
    assert allowed.headers["access-control-allow-origin"] == ORIGIN
    denied = client.get("/health", headers={"Origin": "http://outro.test"})
    assert "access-control-allow-origin" not in denied.headers


def test_uploads_are_discarded_when_storage_is_disabled(settings, synthetic_engine, test_policy):
    no_store = Settings(data_dir=settings.data_dir, cors_origins=(ORIGIN,), store_uploads=False)
    with TestClient(create_app(no_store, engine=synthetic_engine, policy=test_policy)) as c:
        body = upload(c).json()
        assert body["status"] == "concluida"
        assert not (settings.data_dir / "uploads" / body["image"]["sha256"]).exists()


def test_failed_xai_does_not_break_the_analysis(client, monkeypatch):
    from cervicalassist.errors import XAIError
    from cervicalassist.inference import engine as engine_module

    original = engine_module.generate_gradcam

    def flaky(arch_key, *args, **kwargs):
        if arch_key == "vit":
            raise XAIError("falha simulada", user_message="Mapa indisponível para este modelo.")
        return original(arch_key, *args, **kwargs)

    monkeypatch.setattr(engine_module, "generate_gradcam", flaky)
    body = upload(client, seed=9).json()
    assert body["status"] == "concluida"
    assert "vit_b16" not in body["maps"]
    assert body["result"]["maps"]["vit_b16"]["error"] == "Mapa indisponível para este modelo."
    assert "resnet50" in body["maps"]
