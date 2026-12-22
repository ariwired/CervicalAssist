"""Fixtures comuns: manifesto real, motor com pesos sintéticos e imagens de teste."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from cervicalassist.config import REPO_ROOT, load_manifest
from cervicalassist.config.integrity import sha256_file
from cervicalassist.models import build_model

CHECKPOINT_NAMES = {"resnet50": 1, "efficientnet_b0": 2, "vit_b16": 3}


@pytest.fixture(scope="session")
def manifest() -> dict:
    return load_manifest()


@pytest.fixture(scope="session")
def model_keys(manifest) -> list[str]:
    return list(manifest["base_models"])


@pytest.fixture(scope="session")
def n_classes(manifest) -> int:
    return len(manifest["class_order"])


@pytest.fixture(scope="session")
def synthetic_manifest_path(tmp_path_factory, manifest) -> Path:
    root = tmp_path_factory.mktemp("synthetic_checkpoints")
    patched = json.loads(json.dumps(manifest))
    for key, cfg in patched["base_models"].items():
        torch.manual_seed(CHECKPOINT_NAMES.get(key, 0))
        model = build_model(cfg["arch_key"], num_classes=len(manifest["class_order"]), pretrained=False)
        path = root / f"{key}.pth"
        torch.save(model.state_dict(), path)
        cfg["checkpoint_candidates"] = [str(path)]
        cfg["checkpoint_sha256"] = sha256_file(path)
    manifest_path = root / "model_manifest.json"
    manifest_path.write_text(json.dumps(patched), encoding="utf-8")
    return manifest_path


@pytest.fixture(scope="session")
def synthetic_engine(synthetic_manifest_path):
    from cervicalassist.inference import InferenceEngine

    meta = REPO_ROOT / "models" / "stacking_logreg.joblib"
    if not meta.is_file():
        pytest.skip(f"MISSING ARTIFACT: {meta}")
    return InferenceEngine(manifest_path=synthetic_manifest_path, device="cpu")


@pytest.fixture
def random_image() -> Image.Image:
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 255, (95, 130, 3), dtype=np.uint8)
    arr[20:70, 30:90] = (arr[20:70, 30:90] * 0.3).astype(np.uint8)
    return Image.fromarray(arr, "RGB")


@pytest.fixture
def low_contrast_image() -> Image.Image:
    size = 160
    yy, xx = np.mgrid[0:size, 0:size]
    base = 110 + 18 * np.sin(xx / 9.0) * np.cos(yy / 13.0) + 6 * np.exp(-(((xx - 80) ** 2 + (yy - 70) ** 2) / 600.0))
    arr = np.clip(np.stack([base, base * 0.95, base * 1.05], axis=-1), 0, 255).astype(np.uint8)
    return Image.fromarray(arr, "RGB")
