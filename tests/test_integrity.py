"""Testes da conferência de hash dos artefatos."""

from __future__ import annotations

import json

import pytest

from cervicalassist.config import load_manifest
from cervicalassist.config.integrity import sha256_file, verify_sha256
from cervicalassist.errors import IntegrityError
from cervicalassist.models import ModelRepository
from cervicalassist.stacking import load_meta_model


def test_sha256_of_known_content(tmp_path):
    path = tmp_path / "abc.bin"
    path.write_bytes(b"abc")
    assert sha256_file(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_verify_rejects_missing_and_wrong_hash(tmp_path):
    path = tmp_path / "abc.bin"
    path.write_bytes(b"abc")
    with pytest.raises(IntegrityError):
        verify_sha256(path, None, "artefato")
    with pytest.raises(IntegrityError):
        verify_sha256(path, "0" * 64, "artefato")


def test_checkpoint_with_wrong_hash_is_refused(synthetic_manifest_path, tmp_path):
    manifest = json.loads(synthetic_manifest_path.read_text(encoding="utf-8"))
    manifest["base_models"]["resnet50"]["checkpoint_sha256"] = "0" * 64
    with pytest.raises(IntegrityError):
        ModelRepository(manifest).load_all()


def test_meta_model_with_wrong_hash_is_refused(manifest):
    from cervicalassist.config import resolve_repo_path

    tampered = json.loads(json.dumps(manifest))
    tampered["stacking"]["meta_model_sha256"] = "0" * 64
    with pytest.raises(IntegrityError):
        load_meta_model(resolve_repo_path(manifest["stacking"]["artifact_path"]), tampered)


def test_manifest_registers_all_hashes():
    manifest = load_manifest()
    assert all(len(cfg["checkpoint_sha256"]) == 64 for cfg in manifest["base_models"].values())
    assert len(manifest["stacking"]["meta_model_sha256"]) == 64
    assert manifest["canonical_generation"]["splits"]["test"]["n_cells"] == 1092
