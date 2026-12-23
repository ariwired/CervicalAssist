"""Confere que as predições registradas reproduzem os números da iniciação científica."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import chi2

from cervicalassist.evaluation import hypothesis, metrics
from cervicalassist.evaluation.cells import CLASSIFIERS, load_recorded_oof, parse_cell_path, raw_relative_path
from cervicalassist.evaluation.ensemble import canonical_meta_estimator, linear_contributions, load_canonical
from cervicalassist.evaluation.metrics import HSIL, NILM

PUBLISHED = {
    "accuracy": (87.36, 88.64, 90.20, 89.38),
    "accuracy_herlev": (60.58, 63.50, 70.44, 65.69),
    "accuracy_sipakmed": (96.33, 97.07, 96.82, 97.31),
    "recall_hsil": (61.90, 69.39, 79.59, 73.47),
    "hsil_to_nilm": (48, 36, 13, 31),
}
PUBLISHED_MCNEMAR = {
    ("resnet50", "efficientnet"): 0.1410,
    ("resnet50", "vit"): 0.0019,
    ("efficientnet", "vit"): 0.0472,
}


@pytest.fixture(scope="module")
def test_set():
    return load_canonical("test")


def test_counts_of_canonical_test_set(test_set):
    assert test_set.n == 1092
    assert test_set.origins.count("sipakmed") == 818
    assert test_set.origins.count("herlev") == 274
    assert np.bincount(test_set.y_true).tolist() == [147, 411, 534]


def test_published_table_is_reproduced(test_set):
    y = test_set.y_true
    herlev = test_set.origin_mask("herlev")
    for i, classifier in enumerate(CLASSIFIERS):
        pred = test_set.predictions(classifier)
        cm = metrics.confusion_matrix(y, pred)
        assert round(100 * float(metrics.accuracy(cm)), 2) == PUBLISHED["accuracy"][i]
        assert round(100 * float((pred[herlev] == y[herlev]).mean()), 2) == PUBLISHED["accuracy_herlev"][i]
        assert round(100 * float((pred[~herlev] == y[~herlev]).mean()), 2) == PUBLISHED["accuracy_sipakmed"][i]
        assert round(100 * float(metrics.recall_of(HSIL)(cm)), 2) == PUBLISHED["recall_hsil"][i]
        assert int(cm[HSIL, NILM]) == PUBLISHED["hsil_to_nilm"][i]


def test_published_mcnemar_matches_continuity_corrected_chi2(test_set):
    y = test_set.y_true
    for (a, b), published in PUBLISHED_MCNEMAR.items():
        counts = hypothesis.paired_counts(test_set.predictions(a) == y, test_set.predictions(b) == y)
        statistic = (abs(counts.only_a - counts.only_b) - 1) ** 2 / (counts.only_a + counts.only_b)
        assert round(float(chi2.sf(statistic, 1)), 4) == published


def test_stacking_contributions_sum_to_logit(test_set):
    estimator = canonical_meta_estimator()
    x = test_set.stacking_features()
    contributions, intercept = linear_contributions(estimator, x)
    logits = contributions.sum(axis=2) + intercept[None, :]
    assert np.abs(logits - estimator.decision_function(x)).max() < 1e-9


def test_oof_shape_and_class_counts():
    y, x = load_recorded_oof()
    assert x.shape == (3169, 9)
    assert np.bincount(y).tolist() == [265, 1161, 1743]


def test_cell_path_parsing():
    sip = parse_cell_path(
        "data/processed_clahe/test/1/home_ari_datasets_Sipakmed_im_Dyskeratotic_im_Dyskeratotic_CROPPED_001_01.bmp"
    )
    assert (sip.origin, sip.native_class, sip.group) == ("sipakmed", "Dyskeratotic", "sipakmed:Dyskeratotic:001")
    her = parse_cell_path("x/home_ari_datasets_Herlev_test_carcinoma_in_situ_149315671-149315740-003.BMP")
    assert (her.origin, her.native_class, her.group, her.partition) == (
        "herlev",
        "carcinoma_in_situ",
        "herlev:149315671-149315740",
        "test",
    )
    assert (
        raw_relative_path("x/home_ari_datasets_Herlev_test_carcinoma_in_situ_149315671-149315740-003.BMP")
        == "Herlev/test/carcinoma_in_situ/149315671-149315740-003.BMP"
    )
    with pytest.raises(ValueError):
        parse_cell_path("foo.png")
