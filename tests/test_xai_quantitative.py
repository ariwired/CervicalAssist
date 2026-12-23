"""Testes das medidas aplicadas aos mapas Grad-CAM."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from cervicalassist.models import build_model
from cervicalassist.xai import quantitative as q


def test_spearman_limits():
    rng = np.random.default_rng(0)
    a = rng.random((20, 20))
    assert q.spearman(a, a) == pytest.approx(1.0)
    assert q.spearman(a, -a) == pytest.approx(-1.0)
    assert np.isnan(q.spearman(a, np.ones_like(a)))


def test_ssim_identity_and_degradation():
    rng = np.random.default_rng(1)
    a = rng.random((64, 64))
    assert q.ssim(a, a) == pytest.approx(1.0)
    assert q.ssim(a, rng.random((64, 64))) < 0.2


def test_polygon_mask_follows_padding_geometry():
    square = np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 50.0], [0.0, 50.0]])
    mask = q.polygon_mask(square, width=100, height=50, size=200)
    assert not mask[:45].any() and not mask[155:].any()
    assert mask[60:140].all()
    full = q.polygon_mask(np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]), 10, 10, 224)
    assert full.mean() > 0.98


def test_energy_fraction_and_pointing():
    heat = np.zeros((10, 10))
    heat[2, 3] = 3.0
    heat[8, 8] = 1.0
    mask = np.zeros((10, 10), dtype=bool)
    mask[:5, :5] = True
    assert q.energy_fraction(heat, mask) == pytest.approx(0.75)
    assert q.pointing_hit(heat, mask) == 1.0
    assert q.pointing_hit(heat, ~mask) == 0.0
    assert q.energy_fraction(q.uniform_map(10), mask) == pytest.approx(0.25)
    assert np.isnan(q.energy_fraction(np.zeros((10, 10)), mask))


def test_centered_gaussian_and_peak_distance():
    g = q.centered_gaussian(224)
    assert q.peak_distance_to_center(g) < 0.01
    corner = np.zeros((224, 224))
    corner[0, 0] = 1.0
    assert q.peak_distance_to_center(corner) == pytest.approx(np.hypot(111.5, 111.5) / 224)


def test_block_ranking_orders_by_mean():
    heat = np.zeros((4, 4))
    heat[2:, 2:] = 1.0
    heat[:2, 2:] = 0.5
    assert q.block_ranking(heat, grid=2).tolist() == [3, 1, 0, 2]


def test_trapezoid_area():
    assert q.trapezoid_area([1.0, 0.0]) == pytest.approx(0.5)
    assert q.trapezoid_area([1.0, 1.0, 1.0]) == pytest.approx(1.0)


class BrightnessModel(torch.nn.Module):
    """Modelo cuja saída depende só do brilho, para conferir remoção e inserção."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        left = x[:, :, :, :14].mean(dim=(1, 2, 3))
        return torch.stack([left * 20, torch.zeros_like(left)], dim=1)


def test_deletion_insertion_rewards_correct_ordering():
    image = torch.zeros(3, 28, 28)
    image[:, :, :14] = 1.0
    baseline = torch.zeros(3, 28, 28)
    good = np.array([0, 2, 1, 3])
    bad = np.array([1, 3, 0, 2])
    model = BrightnessModel()
    del_good, ins_good = q.deletion_insertion(model, image, baseline, good, target=0, grid=2, steps=4)
    del_bad, ins_bad = q.deletion_insertion(model, image, baseline, bad, target=0, grid=2, steps=4)
    assert del_good < del_bad
    assert ins_good > ins_bad


def test_randomized_stages_are_cumulative_and_keep_original():
    torch.manual_seed(0)
    model = build_model("resnet50", num_classes=3, pretrained=False).eval()
    reference = {k: v.clone() for k, v in model.state_dict().items()}
    snapshots = [
        {k: v.clone() for k, v in m.state_dict().items() if k in ("fc.weight", "layer4.0.conv1.weight", "conv1.weight")}
        for m in q.randomized_stages(model, "resnet50", seed=1)
    ]
    assert len(snapshots) == len(q.RANDOMIZATION_STAGES["resnet50"])
    for key, value in model.state_dict().items():
        assert torch.equal(value, reference[key])
    first, last = snapshots[0], snapshots[-1]
    assert not torch.equal(first["fc.weight"], reference["fc.weight"])
    assert torch.equal(first["layer4.0.conv1.weight"], reference["layer4.0.conv1.weight"])
    assert not torch.equal(last["conv1.weight"], reference["conv1.weight"])
    assert torch.equal(first["fc.weight"], last["fc.weight"])


def test_randomization_stage_names_exist_in_each_architecture():
    for arch in ("resnet50", "efficientnet", "vit"):
        modules = dict(build_model(arch, num_classes=3, pretrained=False).named_modules())
        for stage in q.RANDOMIZATION_STAGES[arch]:
            for name in stage:
                assert name in modules, (arch, name)
