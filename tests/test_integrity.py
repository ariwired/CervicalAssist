import json

import pytest
import torch

from cervicalassist.config import REPO_ROOT, git_revision, sha256_file, verify_sha256
from cervicalassist.errors import IntegrityError
from cervicalassist.models import ModelRepository
from cervicalassist.stacking import load_meta_model


def test_sha256_file_matches_known_digest(tmp_path):
    path = tmp_path / "x.bin"
    path.write_bytes(b"abc")
    assert sha256_file(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_verify_sha256_accepts_match_and_none(tmp_path):
    path = tmp_path / "x.bin"
    path.write_bytes(b"abc")
    digest = sha256_file(path)
    assert verify_sha256(path, digest.upper()) == digest
    assert verify_sha256(path, None) == digest


def test_verify_sha256_rejects_mismatch(tmp_path):
    path = tmp_path / "x.bin"
    path.write_bytes(b"abc")
    with pytest.raises(IntegrityError):
        verify_sha256(path, "0" * 64)


def test_manifest_registers_all_hashes(manifest):
    for key, cfg in manifest["base_models"].items():
        assert cfg["checkpoint_sha256"] and len(cfg["checkpoint_sha256"]) == 64, key
    assert len(manifest["stacking"]["artifact_sha256"]) == 64


def test_versioned_meta_model_matches_manifest(manifest):
    path = REPO_ROOT / manifest["stacking"]["artifact_path"]
    assert sha256_file(path) == manifest["stacking"]["artifact_sha256"]


def test_meta_model_with_wrong_hash_is_not_unpickled(manifest):
    path = REPO_ROOT / manifest["stacking"]["artifact_path"]
    with pytest.raises(IntegrityError):
        load_meta_model(path, manifest, expected_sha256="f" * 64)


def test_repository_rejects_tampered_checkpoint(synthetic_manifest_path, tmp_path):
    patched = json.loads(synthetic_manifest_path.read_text(encoding="utf-8"))
    key = next(iter(patched["base_models"]))
    patched["base_models"][key]["checkpoint_sha256"] = "0" * 64
    repo = ModelRepository(patched, torch.device("cpu"))
    with pytest.raises(IntegrityError):
        repo.load_all()


def test_git_revision_shape():
    rev = git_revision()
    assert set(rev) == {"commit", "dirty"}
