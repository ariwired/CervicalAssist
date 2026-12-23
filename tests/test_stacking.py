"""Testes da ordem das entradas e da explicação do meta-modelo."""

import pytest

from cervicalassist.config import REPO_ROOT
from cervicalassist.errors import MetaModelError
from cervicalassist.stacking import assemble_features, load_meta_model


def _uniform_probs(manifest, value=None):
    n = len(manifest["class_order"])
    return {k: {c: (value or {}).get(c, 1.0 / n) for c in manifest["class_order"]} for k in manifest["base_models"]}


def test_assemble_features_order(manifest):
    X, names = assemble_features(_uniform_probs(manifest), manifest)
    assert X.shape == (1, 9)
    assert names == [
        "resnet50_HSIL",
        "resnet50_LSIL",
        "resnet50_NILM",
        "efficientnet_HSIL",
        "efficientnet_LSIL",
        "efficientnet_NILM",
        "vit_HSIL",
        "vit_LSIL",
        "vit_NILM",
    ]


def test_assemble_features_missing_model(manifest):
    probs = _uniform_probs(manifest)
    probs.pop(next(iter(probs)))
    with pytest.raises(MetaModelError):
        assemble_features(probs, manifest)


@pytest.fixture(scope="module")
def meta(manifest):
    path = REPO_ROOT / manifest["stacking"]["artifact_path"]
    if not path.is_file():
        pytest.skip(f"MISSING ARTIFACT: {path}")
    return load_meta_model(path, manifest)


def test_meta_predict_returns_probabilities(meta, manifest):
    X, _ = assemble_features(_uniform_probs(manifest, {"HSIL": 0.7, "LSIL": 0.2, "NILM": 0.1}), manifest)
    label, probs = meta.predict(X)
    assert label in manifest["class_order"]
    assert abs(sum(probs.values()) - 1.0) < 1e-6


def test_meta_explain_linear(meta, manifest):
    X, _ = assemble_features(_uniform_probs(manifest), manifest)
    label, _ = meta.predict(X)
    explanation = meta.explain(X, label)
    assert explanation["kind"] == "linear_local"
    assert len(explanation["items"]) == 9
