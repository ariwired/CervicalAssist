import numpy as np
import pytest

from cervicalassist.errors import InvalidImageError, MissingArtifactError, PreprocessingError
from cervicalassist.errors import XAIError
from cervicalassist.inference import InferenceEngine
from cervicalassist.vision import load_image
from cervicalassist.xai import generate_gradcam


def test_engine_predict_end_to_end(synthetic_engine, random_image):
    result = synthetic_engine.predict(random_image, "sipakmed", generate_xai=True)
    assert result["predicted_class"] in synthetic_engine.class_order
    assert abs(sum(result["ensemble"]["probabilities"].values()) - 1.0) < 1e-6
    assert set(result["base_models"]) == set(synthetic_engine.models)
    assert len(result["stacking_features"]) == 9
    for key, explanation in result["xai"].items():
        assert explanation["error"] is None, key
        assert explanation["overlay"].shape == (224, 224, 3) and explanation["overlay"].dtype == np.uint8
        assert explanation["heatmap"].shape == (224, 224)
        assert np.isfinite(explanation["heatmap"]).all()
    timings = result["metadata"]["timings_ms"]
    assert {"preprocessing", "stacking", "total", "models", "gradcam"} <= set(timings)
    assert set(result["metadata"]["artifact_sha256"]) == set(synthetic_engine.models) | {"stacking"}
    assert result["metadata"]["code_revision"].keys() == {"commit", "dirty"}
    votes = result["agreement"]["votes"]
    assert sum(votes.values()) == 3
    assert result["agreement"]["unanimous"] == (len(votes) == 1)


def test_engine_warmup_runs(synthetic_engine):
    synthetic_engine.warmup()


def test_engine_without_xai(synthetic_engine, random_image):
    result = synthetic_engine.predict(random_image, "herlev", generate_xai=False, explain_stacking=False)
    assert result["xai"] == {}
    assert result["stacking_explanation"] is None
    assert "stacking_explain" not in result["metadata"]["timings_ms"]


def test_engine_profile_changes_clahe(synthetic_engine, random_image):
    a = synthetic_engine.predict(random_image, "sipakmed", generate_xai=False)
    b = synthetic_engine.predict(random_image, "herlev", generate_xai=False)
    assert a["metadata"]["clahe_clip_limit"] == 2.0
    assert b["metadata"]["clahe_clip_limit"] == 1.0


def test_engine_rejects_invalid_inputs(synthetic_engine, random_image):
    with pytest.raises(InvalidImageError):
        synthetic_engine.predict(b"garbage", "sipakmed")
    with pytest.raises(PreprocessingError):
        synthetic_engine.predict(random_image, "unknown")


def test_engine_requires_loaded_models(manifest, tmp_path):
    import json

    patched = json.loads(json.dumps(manifest))
    for cfg in patched["base_models"].values():
        cfg["checkpoint_candidates"] = [str(tmp_path / "absent.pth")]
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(patched), encoding="utf-8")
    with pytest.raises(MissingArtifactError):
        InferenceEngine(manifest_path=path, device="cpu")
    engine = InferenceEngine(manifest_path=path, device="cpu", load=False)
    assert not all(row["ok"] for row in engine.artifact_report())
    with pytest.raises(MissingArtifactError):
        engine.predict(None, "sipakmed")


@pytest.mark.parametrize("key", ["resnet50", "efficientnet_b0", "vit_b16"])
def test_gradcam_per_architecture(synthetic_engine, random_image, key):
    pre = synthetic_engine.preprocessor(load_image(random_image), "herlev")
    batch = pre.tensor.unsqueeze(0)
    model = synthetic_engine.models[key]
    out = generate_gradcam(model.arch_key, model.module, batch, pre.model_input_rgb, 0,
                           synthetic_engine.manifest["base_models"][key].get("gradcam", {}))
    assert out["overlay"].shape == (224, 224, 3)
    with pytest.raises(XAIError):
        generate_gradcam("unknown", model.module, batch, pre.model_input_rgb, 0, {})
