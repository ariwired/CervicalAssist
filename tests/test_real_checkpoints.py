"""Testes com os pesos reais, ignorados quando eles não estão no disco."""

import numpy as np
import pytest
import torch

from cervicalassist.inference.preprocessing import Preprocessor
from cervicalassist.models import ModelRepository, resolve_device
from cervicalassist.vision import load_image
from cervicalassist.xai import generate_gradcam


@pytest.fixture(scope="module")
def loaded(manifest):
    repo = ModelRepository(manifest, resolve_device())
    missing = repo.missing_checkpoints()
    if missing:
        pytest.skip("MISSING ARTIFACT: " + "; ".join(missing))
    return repo.load_all()


def test_real_checkpoints_load(loaded, model_keys):
    assert set(loaded) == set(model_keys)


def test_real_logits_and_softmax(loaded, manifest, random_image, n_classes):
    pre = Preprocessor(manifest)
    x = pre(load_image(random_image), "sipakmed").tensor.unsqueeze(0)
    for key, model in loaded.items():
        with torch.no_grad():
            logits = model.module(x.to(next(model.module.parameters()).device))
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
        assert logits.shape == (1, n_classes), key
        assert np.isfinite(probs).all() and abs(probs.sum() - 1.0) < 1e-4, key


@pytest.mark.parametrize("key", ["resnet50", "efficientnet_b0", "vit_b16"])
def test_real_gradcam(loaded, manifest, random_image, key):
    pre = Preprocessor(manifest)
    p = pre(load_image(random_image), "herlev")
    model = loaded[key]
    device = next(model.module.parameters()).device
    out = generate_gradcam(
        model.arch_key,
        model.module,
        p.tensor.unsqueeze(0).to(device),
        p.model_input_rgb,
        0,
        manifest["base_models"][key].get("gradcam", {}),
    )
    assert out["overlay"].shape == (224, 224, 3) and np.isfinite(out["heatmap"]).all()
