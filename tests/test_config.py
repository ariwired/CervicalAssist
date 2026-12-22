"""Testes da leitura do manifesto."""

import pytest

from cervicalassist.config import expected_feature_order, load_manifest
from cervicalassist.errors import ManifestError


def test_manifest_feature_order_matches_declared(manifest):
    assert manifest["stacking"]["feature_order"] == expected_feature_order(manifest)
    assert len(expected_feature_order(manifest)) == 9


def test_manifest_missing_file_raises(tmp_path):
    with pytest.raises(ManifestError):
        load_manifest(tmp_path / "absent.json")


def test_manifest_invalid_feature_order_raises(tmp_path, manifest):
    import json

    broken = json.loads(json.dumps(manifest))
    broken["stacking"]["feature_order"] = list(reversed(broken["stacking"]["feature_order"]))
    path = tmp_path / "broken.json"
    path.write_text(json.dumps(broken), encoding="utf-8")
    with pytest.raises(ManifestError):
        load_manifest(path)
