"""Fixtures da API: serviço com motor sintético e banco temporário."""

from __future__ import annotations

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from cervicalassist.api.main import create_app
from cervicalassist.services.settings import Settings
from cervicalassist.triage.policy import TriagePolicy

ORIGIN = "http://frontend.test"


def png_bytes(seed: int = 0, size: tuple[int, int] = (96, 120), fmt: str = "PNG") -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(arr, "RGB").save(buffer, format=fmt)
    return buffer.getvalue()


@pytest.fixture(scope="session")
def test_policy() -> TriagePolicy:
    return TriagePolicy(hsil_threshold=0.4, entropy_threshold=0.56, version="teste", sha256="0" * 64)


@pytest.fixture
def settings(tmp_path, tmp_path_factory) -> Settings:
    return Settings(
        data_dir=tmp_path / "var",
        cors_origins=(ORIGIN,),
        metrics_dir=tmp_path / "metrics",
        code_version="teste",
        max_images_per_case=5,
    )


@pytest.fixture
def client(settings, synthetic_engine, test_policy):
    with TestClient(create_app(settings, engine=synthetic_engine, policy=test_policy)) as c:
        yield c


def upload(client: TestClient, seed: int = 0, profile: str | None = None):
    data = {"profile": profile} if profile else None
    return client.post("/analyses", files={"file": (f"celula_{seed}.png", png_bytes(seed), "image/png")}, data=data)
