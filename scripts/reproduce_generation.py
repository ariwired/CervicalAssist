"""Refaz as predições de validação e teste a partir dos pesos e compara com as registradas."""

from __future__ import annotations

import argparse
import sys

import numpy as np

from cervicalassist.evaluation.batch_inference import BatchPredictor, datasets_root, set_deterministic
from cervicalassist.evaluation.cells import BASE_CLASSIFIERS, load_recorded_split, prediction_file, raw_relative_path
from cervicalassist.evaluation.ledger import Ledger, sha256_file
from cervicalassist.evaluation.metrics import predicted_labels

TOLERANCE = 1e-3


def main() -> int:
    """Grava as diferenças por base e classificador; falha se alguma passar da tolerância."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    set_deterministic()
    predictor = BatchPredictor(args.device)
    root = datasets_root()
    ledger = Ledger("generation_reproduction")
    ledger.parameters = {"tolerance": TOLERANCE, "device": str(predictor.device)}
    for model in predictor.models.values():
        ledger.inputs[model.checkpoint_path.name] = sha256_file(model.checkpoint_path)

    worst = 0.0
    for split in ("val", "test"):
        recorded = load_recorded_split(split)
        for classifier in BASE_CLASSIFIERS:
            ledger.add_input(prediction_file(classifier, split))
        paths = [root / raw_relative_path(f) for f in recorded.filepaths]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            print(f"{split}: {len(missing)} imagens ausentes, por exemplo {missing[0]}")
            return 2
        new = predictor.predict(paths, list(recorded.origins), args.batch_size)
        for classifier in BASE_CLASSIFIERS:
            diff = np.abs(new[classifier] - recorded.probs[classifier]).max(axis=1)
            flips = predicted_labels(new[classifier]) != recorded.predictions(classifier)
            for origin in ("sipakmed", "herlev"):
                mask = recorded.origin_mask(origin)
                dataset = f"{split}:{origin}"
                n = int(mask.sum())
                ledger.add_value(dataset, classifier, "max_abs_probability_diff", float(diff[mask].max()), n_cells=n)
                ledger.add_value(
                    dataset, classifier, "cells_above_tolerance", float((diff[mask] > TOLERANCE).sum()), n_cells=n
                )
                ledger.add_value(dataset, classifier, "predicted_class_changes", float(flips[mask].sum()), n_cells=n)
                print(
                    f"{dataset:15s} {classifier:13s} n={n:4d} max={diff[mask].max():.2e} "
                    f"acima={int((diff[mask] > TOLERANCE).sum())} trocas={int(flips[mask].sum())}"
                )
            worst = max(worst, float(diff.max()))

    reproduced = worst <= TOLERANCE
    ledger.add_value("all", "all", "max_abs_probability_diff", worst)
    ledger.add_value("all", "all", "reproduced", float(reproduced))
    print(f"gravado em {ledger.write()}; reproduz: {reproduced}")
    return 0 if reproduced else 1


if __name__ == "__main__":
    sys.exit(main())
