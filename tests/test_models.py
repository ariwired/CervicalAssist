"""Testes da construção das redes e da carga de pesos."""

import pytest
import torch

from cervicalassist.errors import IncompatibleCheckpointError, MissingArtifactError
from cervicalassist.models import ModelRepository, available_models, build_model, load_state_dict


def test_registry_lists_expected_architectures():
    assert set(available_models()) == {"resnet50", "efficientnet", "vit"}


def test_unknown_architecture_fails_fast():
    with pytest.raises(ValueError):
        build_model("unknown", num_classes=3, pretrained=False)


@pytest.mark.parametrize("arch", ["resnet50", "efficientnet", "vit"])
def test_each_architecture_outputs_class_logits(arch, n_classes):
    model = build_model(arch, num_classes=n_classes, pretrained=False).eval()
    with torch.no_grad():
        assert model(torch.zeros(1, 3, 224, 224)).shape == (1, n_classes)


def test_missing_checkpoints_are_reported(manifest, tmp_path):
    import json

    patched = json.loads(json.dumps(manifest))
    for cfg in patched["base_models"].values():
        cfg["checkpoint_candidates"] = [str(tmp_path / "absent.pth")]
    repo = ModelRepository(patched, torch.device("cpu"))
    assert len(repo.missing_checkpoints()) == len(patched["base_models"])
    with pytest.raises(MissingArtifactError):
        repo.load_all()


def test_unreadable_checkpoint_raises(tmp_path):
    path = tmp_path / "bad.pth"
    path.write_bytes(b"garbage")
    with pytest.raises(IncompatibleCheckpointError):
        load_state_dict(path)


def test_state_dict_prefixes_are_stripped(tmp_path):
    path = tmp_path / "wrapped.pth"
    torch.save({"_orig_mod.module.fc.weight": torch.zeros(1)}, path)
    assert list(load_state_dict(path)) == ["fc.weight"]
