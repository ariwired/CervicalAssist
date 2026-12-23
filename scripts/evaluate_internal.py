"""Avaliação do modelo 1 no teste interno, com a calibração e a política definidas na validação."""

from __future__ import annotations

import argparse
import sys

import numpy as np
from scipy.stats import chi2
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from cervicalassist.config.paths import MODELS_DIR
from cervicalassist.evaluation import hypothesis, metrics, resampling
from cervicalassist.evaluation.analysis import EvaluationContext, evaluate_all, evaluate_confusion, evaluate_pairs
from cervicalassist.evaluation.cells import (
    BASE_CLASSIFIERS,
    CLASSIFIERS,
    STACKING,
    PredictionSet,
    load_recorded_oof,
    prediction_file,
)
from cervicalassist.evaluation.ensemble import canonical_meta_estimator, linear_contributions, load_canonical
from cervicalassist.evaluation.ledger import METRICS_DIR as LEDGER_DIR
from cervicalassist.evaluation.ledger import Ledger, find_entry, read_ledger
from cervicalassist.evaluation.metrics import HSIL, NILM
from cervicalassist.evaluation.splits import load_split, shared_groups, split_path
from cervicalassist.triage.policy import DEFAULT_POLICY_PATH, load_policy

SEED = 20261116
SECOND_SEED = 20261117
ORIGINS = ("sipakmed", "herlev")
SENSITIVITY_META_MODELS = {
    "stacking_random_forest": RandomForestClassifier(
        n_estimators=200, max_depth=5, class_weight="balanced", random_state=42
    ),
    "stacking_gradient_boosting": GradientBoostingClassifier(
        n_estimators=100, learning_rate=0.05, max_depth=3, random_state=42
    ),
}


def new_ledger(name: str, n_boot: int) -> Ledger:
    """Registro com as predições, os artefatos e os parâmetros usados."""
    ledger = Ledger(name)
    for split in ("val", "test"):
        for classifier in BASE_CLASSIFIERS:
            ledger.add_input(prediction_file(classifier, split))
    ledger.add_input(MODELS_DIR / "stacking_logreg.joblib")
    ledger.add_input(MODELS_DIR / "model_manifest.json")
    ledger.add_input(DEFAULT_POLICY_PATH)
    ledger.parameters = {"seed": SEED, "second_seed": SECOND_SEED, "n_boot": n_boot, "ci_level": 0.95}
    return ledger


def temperatures() -> dict[str, float]:
    """Temperaturas de cada classificador, ajustadas na validação."""
    selection = read_ledger(LEDGER_DIR / "validation_selection.json")
    return {c: float(find_entry(selection, "val", c, "temperature")["value"]) for c in CLASSIFIERS}


def ic_reproduction(test: PredictionSet) -> Ledger:
    """Recalcula os números da tabela da IC a partir das predições canônicas.

    Inclui o McNemar com correção de continuidade sobre a acurácia global, que
    é a variante compatível com os p-valores publicados, ao lado do exato.
    """
    ledger = Ledger("internal_ic_reproduction")
    for classifier in BASE_CLASSIFIERS:
        ledger.add_input(prediction_file(classifier, "test"))
    ledger.add_input(MODELS_DIR / "stacking_logreg.joblib")
    y = test.y_true
    herlev = test.origin_mask("herlev")
    for classifier in CLASSIFIERS:
        pred = test.predictions(classifier)
        cm = metrics.confusion_matrix(y, pred)
        ledger.add_value("test", classifier, "accuracy", float(metrics.accuracy(cm)), n_cells=test.n)
        ledger.add_value("test:herlev", classifier, "accuracy", float((pred[herlev] == y[herlev]).mean()))
        ledger.add_value("test:sipakmed", classifier, "accuracy", float((pred[~herlev] == y[~herlev]).mean()))
        ledger.add_value("test", classifier, "sensitivity_HSIL", float(metrics.recall_of(HSIL)(cm)))
        ledger.add_value("test", classifier, "hsil_to_nilm_count", float(cm[HSIL, NILM]))
    for a, b in (("resnet50", "efficientnet"), ("resnet50", "vit"), ("efficientnet", "vit")):
        counts = hypothesis.paired_counts(test.predictions(a) == y, test.predictions(b) == y)
        discordant = counts.only_a + counts.only_b
        corrected = (abs(counts.only_a - counts.only_b) - 1) ** 2 / discordant
        label = f"{a}-vs-{b}"
        extra = {"only_first": counts.only_a, "only_second": counts.only_b}
        ledger.add_value("test", label, "mcnemar_chi2_continuity_p", float(chi2.sf(corrected, 1)), extra=extra)
        ledger.add_value(
            "test", label, "mcnemar_exact_accuracy_p", hypothesis.mcnemar_exact(counts.only_a, counts.only_b)
        )
    return ledger


def origin_probe(val: PredictionSet, ledger: Ledger, n_boot: int) -> None:
    """Teste de atalho: a origem é previsível a partir das nove probabilidades?

    Restrito às classes presentes nas duas bases (LSIL e NILM) da validação.
    Uma regressão logística é avaliada por validação cruzada agrupada e a AUROC
    das predições fora da dobra recebe IC por bootstrap agrupado.
    """
    mask = val.y_true != HSIL
    subset = val.subset(mask, "val")
    x = subset.stacking_features()
    is_herlev = subset.origin_mask("herlev")
    strata = np.asarray([f"{o}:{t}" for o, t in zip(subset.origins, subset.y_true, strict=True)])
    scores = np.zeros(subset.n, dtype=np.float64)
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for train_idx, test_idx in folds.split(x, strata, groups=np.asarray(subset.groups)):
        model = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
        model.fit(x[train_idx], is_herlev[train_idx])
        scores[test_idx] = model.predict_proba(x[test_idx])[:, 1]
    design = subset.design(stratified=True)
    counts = resampling.group_counts(design, n_boot, SEED)
    ranked = resampling.ranked_levels(scores, np.column_stack([is_herlev, ~is_herlev]), design)
    result = resampling.bootstrap_ranked(resampling.auroc_from_levels, ranked, counts)
    ledger.add_bootstrap(
        "val:lsil+nilm",
        "origin_probe",
        "auroc_origin",
        result,
        SEED,
        design.n_cells,
        design.n_groups,
        n_herlev=int(is_herlev.sum()),
        n_sipakmed=int((~is_herlev).sum()),
    )
    for label, k in (("LSIL", 1), ("NILM", 2)):
        m = subset.y_true == k
        ledger.add_value(
            f"val:{label.lower()}",
            "origin_probe",
            "auroc_origin",
            metrics.auroc_binary(is_herlev[m], scores[m]),
            n_cells=int(m.sum()),
        )


def leakage_sensitivity(test: PredictionSet, ledger: Ledger, n_boot: int) -> None:
    """Repete a avaliação sem as células de grupos do Herlev presentes em mais de uma partição."""
    train, held_out = load_split("train"), load_split("test")
    leaked = shared_groups(train, held_out, "herlev") | shared_groups(load_split("val"), held_out, "herlev")
    keep = np.asarray([g not in leaked for g in test.groups], dtype=bool)
    ledger.add_value("test", "all", "cells_removed_for_leakage", float((~keep).sum()), n_groups=len(leaked))
    for name, mask in (
        ("test_without_leaked_groups", keep),
        ("test_without_leaked_groups:herlev", keep & test.origin_mask("herlev")),
    ):
        ctx = EvaluationContext.create(ledger, test.subset(mask, name), name, SEED, n_boot)
        evaluate_confusion(ctx)


def meta_model_sensitivity(test: PredictionSet, ledger: Ledger, n_boot: int) -> None:
    """Compara a regressão logística com os outros meta-modelos, ajustados nas mesmas predições OOF."""
    y_oof, x_oof = load_recorded_oof()
    probs = {STACKING: test.probs[STACKING]}
    for name, estimator in SENSITIVITY_META_MODELS.items():
        estimator.fit(x_oof, y_oof)
        if [int(c) for c in estimator.classes_] != [0, 1, 2]:
            raise ValueError("unexpected class order in sensitivity meta-model")
        probs[name] = np.asarray(estimator.predict_proba(test.stacking_features()), dtype=np.float64)
        ledger.tables[f"{name}|hyperparameters"] = {
            k: v for k, v in estimator.get_params().items() if isinstance(v, int | float | str | type(None))
        }
    for dataset, mask in (("test", np.ones(test.n, dtype=bool)), ("test:herlev", test.origin_mask("herlev"))):
        subset = PredictionSet(
            dataset,
            tuple(np.asarray(test.cell_ids, dtype=object)[mask]),
            test.y_true[mask],
            tuple(np.asarray(test.origins, dtype=object)[mask]),
            tuple(np.asarray(test.groups, dtype=object)[mask]),
            {k: v[mask] for k, v in probs.items()},
        )
        ctx = EvaluationContext.create(ledger, subset, dataset, SEED, n_boot)
        evaluate_confusion(ctx)
        evaluate_pairs(ctx, {name: {} for name in probs})


def stacking_identity(test: PredictionSet, ledger: Ledger) -> None:
    """Confere que as contribuições somadas ao intercepto reproduzem a saída do stacking."""
    estimator = canonical_meta_estimator()
    x = test.stacking_features()
    contributions, intercept = linear_contributions(estimator, x)
    logits = contributions.sum(axis=2) + intercept[None, :]
    gap = float(np.abs(logits - estimator.decision_function(x)).max())
    ledger.add_value("test", STACKING, "contribution_identity_max_abs_error", gap, n_cells=test.n)
    mean_abs = np.abs(contributions).mean(axis=0)
    ledger.tables["test|stacking|mean_abs_contribution"] = {
        "classes": list(metrics.CLASS_NAMES),
        "features": [f"{c}_{k}" for c in BASE_CLASSIFIERS for k in metrics.CLASS_NAMES],
        "values": mean_abs.tolist(),
        "coefficients": np.asarray(estimator.coef_).tolist(),
        "intercept": intercept.tolist(),
    }
    per_model = mean_abs.reshape(3, 3, 3).sum(axis=2)
    for i, classifier in enumerate(BASE_CLASSIFIERS):
        for k, label in enumerate(metrics.CLASS_NAMES):
            ledger.add_value("test", classifier, f"mean_abs_contribution_to_{label}", float(per_model[k, i]))


def main() -> int:
    """Grava a comparação com a iniciação científica, o teste, a validação e as sensibilidades."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-boot", type=int, default=resampling.DEFAULT_B)
    args = parser.parse_args()

    policy = load_policy()
    temps = temperatures()
    val, test = load_canonical("val"), load_canonical("test")

    reproduction = ic_reproduction(test)
    print("gravado em", reproduction.write())

    main_ledger = new_ledger("internal_test", args.n_boot)
    evaluate_all(main_ledger, test, "test", SEED, args.n_boot, policy, temps, SECOND_SEED)
    for origin in ORIGINS:
        subset = test.subset(test.origin_mask(origin), f"test:{origin}")
        evaluate_all(main_ledger, subset, f"test:{origin}", SEED, args.n_boot, policy, temps, SECOND_SEED)
    print("gravado em", main_ledger.write())

    val_ledger = new_ledger("internal_validation", args.n_boot)
    evaluate_all(val_ledger, val, "val", SEED, args.n_boot, policy, None, None)
    for origin in ORIGINS:
        subset = val.subset(val.origin_mask(origin), f"val:{origin}")
        evaluate_confusion(EvaluationContext.create(val_ledger, subset, f"val:{origin}", SEED, args.n_boot))
    print("gravado em", val_ledger.write())

    sensitivity = new_ledger("internal_sensitivity", args.n_boot)
    for name in ("train", "val", "test"):
        sensitivity.add_input(split_path(name))
    origin_probe(val, sensitivity, args.n_boot)
    leakage_sensitivity(test, sensitivity, args.n_boot)
    stacking_identity(test, sensitivity)
    print("gravado em", sensitivity.write())

    meta = new_ledger("internal_meta_model_sensitivity", args.n_boot)
    for classifier in BASE_CLASSIFIERS:
        meta.add_input(prediction_file(classifier, "oof"))
    meta_model_sensitivity(test, meta, args.n_boot)
    print("gravado em", meta.write())
    return 0


if __name__ == "__main__":
    sys.exit(main())
