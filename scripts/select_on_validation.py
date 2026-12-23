"""Define na validação as temperaturas, os limiares da fila e o comparador de H1."""

from __future__ import annotations

import sys
from datetime import date

import numpy as np
import yaml

from cervicalassist.config.paths import MODELS_DIR
from cervicalassist.evaluation import calibration, metrics
from cervicalassist.evaluation.cells import BASE_CLASSIFIERS, CLASSIFIERS, STACKING, prediction_file
from cervicalassist.evaluation.ensemble import load_canonical
from cervicalassist.evaluation.ledger import Ledger
from cervicalassist.evaluation.metrics import HSIL, NILM
from cervicalassist.evaluation.selective import normalized_entropy
from cervicalassist.triage.policy import DEFAULT_POLICY_PATH, select_hsil_threshold

TARGET_RECALL = 0.95
ENTROPY_PERCENTILE = 90.0
POLICY_VERSION = "1"


def main() -> int:
    """Grava as escolhas em validation_selection.json e a política de fila em YAML."""
    val = load_canonical("val")
    ledger = Ledger("validation_selection")
    for classifier in BASE_CLASSIFIERS:
        ledger.add_input(prediction_file(classifier, "val"))
    ledger.add_input(MODELS_DIR / "stacking_logreg.joblib")
    ledger.parameters = {
        "target_hsil_recall": TARGET_RECALL,
        "entropy_percentile": ENTROPY_PERCENTILE,
        "comparator_rule": "maior recall de HSIL na validação; empate pelo menor número de HSIL→NILM e depois pela "
        "ordem resnet50, efficientnet, vit",
    }

    ranking = []
    for position, classifier in enumerate(BASE_CLASSIFIERS):
        cm = metrics.confusion_matrix(val.y_true, val.predictions(classifier))
        recall = float(metrics.recall_of(HSIL)(cm))
        ledger.add_value("val", classifier, "recall_hsil", recall, n_cells=int(cm[HSIL].sum()))
        ledger.add_value("val", classifier, "hsil_to_nilm_count", float(cm[HSIL, NILM]))
        ranking.append((-recall, int(cm[HSIL, NILM]), position, classifier))
    comparator = sorted(ranking)[0][3]
    ledger.tables["h1_comparator"] = comparator

    hsil = val.y_true == HSIL
    ensemble = val.probs[STACKING]
    tau = select_hsil_threshold(ensemble[hsil, HSIL], TARGET_RECALL)
    eta = float(np.percentile(normalized_entropy(ensemble), ENTROPY_PERCENTILE))
    ledger.add_value("val", STACKING, "triage_hsil_threshold", tau, n_cells=int(hsil.sum()))
    ledger.add_value("val", STACKING, "triage_entropy_threshold", eta, n_cells=val.n)
    ledger.add_value(
        "val",
        STACKING,
        "recall_hsil_at_threshold",
        float((ensemble[hsil, HSIL] >= tau).mean()),
        n_cells=int(hsil.sum()),
    )

    for classifier in CLASSIFIERS:
        temperature = calibration.fit_temperature(val.y_true, val.probs[classifier])
        ledger.add_value("val", classifier, "temperature", temperature, n_cells=val.n)

    policy = {
        "version": POLICY_VERSION,
        "frozen_on": date.today().isoformat(),
        "hsil_threshold": tau,
        "entropy_threshold": eta,
        "selection": {
            "dataset": "validação da geração canônica",
            "hsil_threshold": f"maior limiar de P(HSIL) do ensemble com recall de HSIL >= {TARGET_RECALL}",
            "entropy_threshold": f"percentil {ENTROPY_PERCENTILE:g} da entropia normalizada do ensemble",
            "inputs": dict(ledger.inputs),
        },
        "rules": {
            "prioritaria": "P(HSIL) do ensemble >= hsil_threshold, ou algum modelo-base prevê HSIL sem unanimidade",
            "inconclusiva": "os três modelos-base em classes distintas, ou entropia normalizada >= entropy_threshold",
            "rotina": "demais casos",
        },
    }
    DEFAULT_POLICY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(DEFAULT_POLICY_PATH, "w", encoding="utf-8", newline="\n") as f:
        yaml.safe_dump(policy, f, allow_unicode=True, sort_keys=False)
    ledger.add_input(DEFAULT_POLICY_PATH)
    print("comparador H1:", comparator, "| tau:", tau, "| eta:", eta)
    print("gravado em", ledger.write())
    return 0


if __name__ == "__main__":
    sys.exit(main())
