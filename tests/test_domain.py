"""Testes do mapeamento das classes nativas para o Sistema Bethesda."""

import pytest

from cervicalassist.domain import BETHESDA_CLASSES, BETHESDA_MAPPING, NATIVE_CLASSES, map_to_bethesda


def test_mapping_covers_all_native_classes():
    assert set(BETHESDA_MAPPING) == set(NATIVE_CLASSES)
    assert len(NATIVE_CLASSES) == 12


def test_mapping_targets_are_bethesda_classes():
    assert set(BETHESDA_MAPPING.values()) == set(BETHESDA_CLASSES)


@pytest.mark.parametrize(
    "native,expected",
    [("Parabasal", "NILM"), ("Koilocytotic", "LSIL"), ("severe_dysplastic", "HSIL"), ("carcinoma_in_situ", "HSIL")],
)
def test_map_to_bethesda(native, expected):
    assert map_to_bethesda(native) == expected


def test_unknown_class_raises():
    with pytest.raises(KeyError):
        map_to_bethesda("unknown")


def test_class_order_matches_manifest(manifest):
    assert tuple(manifest["class_order"]) == BETHESDA_CLASSES
