"""Avaliação externa no CRIC conforme o protocolo congelado, com as análises de sensibilidade."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier

from cervicalassist.config.integrity import sha256_file
from cervicalassist.config.paths import REPO_ROOT
from cervicalassist.evaluation import hypothesis, metrics, resampling
from cervicalassist.evaluation.analysis import (
    EvaluationContext,
    evaluate_all,
    evaluate_confusion,
    matrix_statistics,
    on_matrix,
)
from cervicalassist.evaluation.batch_inference import BatchPredictor, set_deterministic
from cervicalassist.evaluation.cells import (
    BASE_CLASSIFIERS,
    CLASSIFIERS,
    STACKING,
    PredictionSet,
    check_prediction_set,
    load_recorded_oof,
)
from cervicalassist.evaluation.ensemble import canonical_meta_estimator, linear_contributions, load_canonical
from cervicalassist.evaluation.ledger import Ledger
from cervicalassist.evaluation.metrics import CLASS_NAMES, HSIL, LSIL, NILM
from cervicalassist.evaluation.resampling import BootstrapResult, ClusterDesign
from cervicalassist.external.cric.dataset import SECONDARY_CLASSES
from cervicalassist.external.cric.protocol import load_frozen_protocol, verify_artifacts
from cervicalassist.triage.policy import load_policy

CRIC_OUTPUT = REPO_ROOT / "outputs" / "cric"
H2_EXTRA_METRICS = ("sensitivity_LSIL", "sensitivity_NILM", "accuracy")
SENSITIVITY_META_MODELS = {
    "stacking_random_forest": RandomForestClassifier(
        n_estimators=200, max_depth=5, class_weight="balanced", random_state=42
    ),
    "stacking_gradient_boosting": GradientBoostingClassifier(
        n_estimators=100, learning_rate=0.05, max_depth=3, random_state=42
    ),
}


def predictions_path(variant: str) -> Path:
    """Arquivo de predições de uma variante de recorte."""
    return CRIC_OUTPUT / ("predictions.parquet" if variant == "primary" else f"predictions_{variant}.parquet")


def run_inference(predictor: BatchPredictor, side: int, profile: str, variant: str, estimator: Any) -> pd.DataFrame:
    """Inferência dos quatro classificadores em todos os recortes de uma janela.

    Grava uma linha por célula das seis classes do CRIC, com as probabilidades
    em ordem HSIL, LSIL, NILM para cada classificador.
    """
    manifest = pd.read_csv(CRIC_OUTPUT / f"manifest_{side}.csv")
    paths = [CRIC_OUTPUT / p for p in manifest["crop_path"]]
    base = predictor.predict(paths, [profile] * len(paths), batch_size=64)
    features = np.hstack([base[c] for c in BASE_CLASSIFIERS])
    base[STACKING] = np.asarray(estimator.predict_proba(features), dtype=np.float64)
    frame = manifest[["cell_key", "image_id", "cell_id", "bethesda", "uses_reflection"]].copy()
    for classifier in CLASSIFIERS:
        for k, label in enumerate(CLASS_NAMES):
            frame[f"{classifier}_{label}"] = base[classifier][:, k]
    frame.to_parquet(predictions_path(variant), index=False)
    return frame


def probabilities(frame: pd.DataFrame, classifier: str) -> np.ndarray:
    """Probabilidades de um classificador, na ordem das classes."""
    return frame[[f"{classifier}_{label}" for label in CLASS_NAMES]].to_numpy(dtype=np.float64)


def primary_set(frame: pd.DataFrame, name: str, classifiers: tuple[str, ...] = CLASSIFIERS) -> PredictionSet:
    """Conjunto de predições só com as células NILM, LSIL e HSIL."""
    sub = frame[frame["bethesda"].isin(CLASS_NAMES)].reset_index(drop=True)
    ps = PredictionSet(
        name,
        tuple(sub["cell_key"]),
        np.asarray([CLASS_NAMES.index(b) for b in sub["bethesda"]], dtype=np.int64),
        tuple("cric" for _ in range(len(sub))),
        tuple(f"cric:{i}" for i in sub["image_id"]),
        {c: probabilities(sub, c) for c in classifiers},
    )
    check_prediction_set(ps)
    return ps


def statistic_bootstrap(ps: PredictionSet, classifier: str, metric: str, seed: int, n_boot: int) -> BootstrapResult:
    """Bootstrap por imagem de uma métrica de um classificador."""
    design = ps.design(stratified=True)
    counts = resampling.group_counts(design, n_boot, seed)
    sums = resampling.aggregate_by_group(metrics.pair_features(ps.y_true, ps.predictions(classifier)), design)
    return resampling.bootstrap_statistic(on_matrix(matrix_statistics()[metric]), sums, counts)


def decide_h1(ledger: Ledger, ctx: EvaluationContext, comparator: str, margin: float, dataset: str) -> None:
    """Diferença pareada de sensibilidade para HSIL e decisão de não inferioridade."""
    stat = on_matrix(metrics.recall_of(HSIL))
    result = resampling.paired_difference(
        stat, ctx.pair_sums(STACKING), stat, ctx.pair_sums(comparator), ctx.counts, level=0.90
    )
    decision = hypothesis.non_inferiority(result, margin)
    label = f"{STACKING}-minus-{comparator}"
    ledger.add_bootstrap(
        dataset,
        label,
        "h1_diff_sensitivity_HSIL",
        result,
        ctx.seed,
        ctx.design.n_cells,
        ctx.design.n_groups,
        one_sided_lower_95=decision.lower_bound,
        margin=margin,
    )
    ledger.add_value(dataset, label, "h1_one_sided_lower_bound_95", decision.lower_bound)
    ledger.add_value(dataset, label, "h1_non_inferior", float(decision.non_inferior))
    ledger.add_value(dataset, label, "h1_superior", float(decision.superior))


def decide_h2(ledger: Ledger, cric: PredictionSet, protocol: dict[str, Any], n_boot: int) -> None:
    """Diferença interno menos externo com bootstrap independente em cada conjunto.

    As réplicas do teste interno e do CRIC usam seeds distintas e os grupos são
    reamostrados separadamente; a hipótese é confirmada quando o IC de 95% da
    diferença fica inteiramente acima de zero.
    """
    stats = protocol["statistics"]
    internal = load_canonical("test")
    internal_sets = {
        "test": internal,
        "test:herlev": internal.subset(internal.origin_mask("herlev"), "test:herlev"),
    }
    primary = tuple(protocol["hypotheses"]["h2"]["metrics"])
    for classifier in CLASSIFIERS:
        for metric in (*primary, *H2_EXTRA_METRICS):
            external = statistic_bootstrap(cric, classifier, metric, int(stats["seed"]), n_boot)
            for name, ps in internal_sets.items():
                inner = statistic_bootstrap(ps, classifier, metric, int(stats["internal_seed_for_h2"]), n_boot)
                diff = resampling.independent_difference(inner, external)
                dataset = f"{name}-minus-cric"
                ledger.add_interval(
                    dataset,
                    classifier,
                    f"h2_diff_{metric}",
                    diff.percentile,
                    int(stats["seed"]),
                    cric.n,
                    len(set(cric.groups)),
                    internal_value=inner.estimate,
                    external_value=external.estimate,
                    primary=metric in primary,
                )
                if metric in primary:
                    ledger.add_value(dataset, classifier, f"h2_confirmed_{metric}", float(diff.percentile.low > 0))


def secondary_classes(ledger: Ledger, frame: pd.DataFrame, seed: int, n_boot: int) -> None:
    """Descreve para onde vão as células ASC-US, ASC-H e SCC, que as redes não preveem."""
    for label in SECONDARY_CLASSES:
        sub = frame[frame["bethesda"] == label].reset_index(drop=True)
        design = ClusterDesign.from_labels([f"cric:{i}" for i in sub["image_id"]])
        counts = resampling.group_counts(design, n_boot, seed)
        target = LSIL if label == "ASC-US" else HSIL
        for classifier in CLASSIFIERS:
            pred = metrics.predicted_labels(probabilities(sub, classifier))
            features = resampling.aggregate_by_group(
                np.column_stack([np.ones(len(sub)), pred == target, pred != NILM]), design
            )
            for name, column in ((f"fraction_predicted_{CLASS_NAMES[target]}", 1), ("fraction_predicted_abnormal", 2)):
                result = resampling.bootstrap_statistic(
                    lambda s, column=column: metrics.safe_divide(s[..., column], s[..., 0]), features, counts
                )
                ledger.add_bootstrap(f"cric:{label}", classifier, name, result, seed, len(sub), design.n_groups)
            ledger.tables[f"cric:{label}|{classifier}|predicted_counts"] = np.bincount(pred, minlength=3).tolist()


def image_level(ledger: Ledger, frame: pd.DataFrame, threshold: float, seed: int, n_boot: int) -> None:
    """Análise exploratória por imagem, com cada imagem como unidade.

    O risco é o maior P(HSIL) do ensemble entre as células anotadas da imagem.
    São avaliados dois rótulos: presença de célula HSIL ou SCC e presença de
    qualquer célula anormal.
    """
    grouped = frame.groupby("image_id")
    risk = grouped[f"{STACKING}_HSIL"].max()
    labels = {
        "hsil_or_scc": grouped["bethesda"].agg(lambda s: bool(s.isin(["HSIL", "SCC"]).any())),
        "any_abnormal": grouped["bethesda"].agg(lambda s: bool((s != "NILM").any())),
    }
    design = ClusterDesign.from_labels([str(i) for i in risk.index])
    counts = resampling.group_counts(design, n_boot, seed)
    flagged = (risk.to_numpy() >= threshold).astype(np.float64)
    for name, series in labels.items():
        positive = series.to_numpy(dtype=bool)
        dataset = f"cric:image:{name}"
        ledger.add_value(dataset, STACKING, "n_images_positive", float(positive.sum()), n_groups=len(positive))
        if positive.all() or not positive.any():
            continue
        ranked = resampling.ranked_levels(risk.to_numpy(), np.column_stack([positive, ~positive]), design)
        ledger.add_bootstrap(
            dataset,
            STACKING,
            "auroc",
            resampling.bootstrap_ranked(resampling.auroc_from_levels, ranked, counts),
            seed,
            len(positive),
            design.n_groups,
        )
        features = resampling.aggregate_by_group(
            np.column_stack([positive, positive * flagged, ~positive, ~positive * (1 - flagged)]), design
        )
        for metric, (num, den) in (("sensitivity_at_threshold", (1, 0)), ("specificity_at_threshold", (3, 2))):
            result = resampling.bootstrap_statistic(
                lambda s, num=num, den=den: metrics.safe_divide(s[..., num], s[..., den]), features, counts
            )
            ledger.add_bootstrap(dataset, STACKING, metric, result, seed, len(positive), design.n_groups)


def contributions(ledger: Ledger, cric: PredictionSet, estimator: Any) -> None:
    """Contribuição média absoluta de cada rede para a saída do stacking no CRIC."""
    values, _ = linear_contributions(estimator, cric.stacking_features())
    mean_abs = np.abs(values).mean(axis=0)
    ledger.tables["cric|stacking|mean_abs_contribution"] = {
        "classes": list(CLASS_NAMES),
        "features": [f"{c}_{k}" for c in BASE_CLASSIFIERS for k in CLASS_NAMES],
        "values": mean_abs.tolist(),
    }
    per_model = mean_abs.reshape(3, 3, 3).sum(axis=2)
    for i, classifier in enumerate(BASE_CLASSIFIERS):
        for k, label in enumerate(CLASS_NAMES):
            ledger.add_value("cric", classifier, f"mean_abs_contribution_to_{label}", float(per_model[k, i]))


def sensitivity_variant(
    ledger: Ledger, ps: PredictionSet, dataset: str, comparator: str, margin: float, seed: int, n_boot: int
) -> None:
    """Repete a matriz de confusão e a decisão de H1 num conjunto alternativo."""
    ctx = EvaluationContext.create(ledger, ps, dataset, seed, n_boot)
    ledger.add_value(dataset, "all", "n_cells", ps.n, n_groups=ctx.design.n_groups)
    evaluate_confusion(ctx)
    if STACKING in ps.probs and comparator in ps.probs:
        decide_h1(ledger, ctx, comparator, margin, dataset)


def main() -> int:
    """Prediz ou reaproveita as predições e grava os registros da avaliação externa."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=None)
    parser.add_argument("--reuse-predictions", action="store_true")
    args = parser.parse_args()

    protocol, protocol_hash = load_frozen_protocol()
    verify_artifacts(protocol)
    stats = protocol["statistics"]
    seed, n_boot = int(stats["seed"]), int(stats["n_boot"])
    comparator = protocol["frozen_from_validation"]["h1_comparator"]
    margin = float(protocol["hypotheses"]["h1"]["margin"])
    windows = {k: int(v) for k, v in protocol["cropping"]["windows"].items()}
    policy = load_policy()
    if abs(policy.hsil_threshold - float(protocol["frozen_from_validation"]["triage_hsil_threshold"])) > 0:
        raise ValueError("triage policy differs from the frozen protocol")
    estimator = canonical_meta_estimator()

    variants = {"primary": (windows["primary"], protocol["preprocessing"]["primary_profile"])}
    variants["clahe_1"] = (windows["primary"], protocol["preprocessing"]["sensitivity_profile"])
    for name, side in windows.items():
        if name != "primary":
            variants[f"window_{name}"] = (side, protocol["preprocessing"]["primary_profile"])

    frames: dict[str, pd.DataFrame] = {}
    if args.reuse_predictions and all(predictions_path(v).is_file() for v in variants):
        frames = {v: pd.read_parquet(predictions_path(v)) for v in variants}
    else:
        set_deterministic()
        predictor = BatchPredictor(args.device)
        for variant, (side, profile) in variants.items():
            frames[variant] = run_inference(predictor, side, profile, variant, estimator)
            print(variant, len(frames[variant]), "células")

    def base_ledger(name: str) -> Ledger:
        ledger = Ledger(name, protocol_sha256=protocol_hash)
        ledger.parameters = {"seed": seed, "n_boot": n_boot, "margin": margin, "comparator": comparator}
        for variant in variants:
            ledger.inputs[f"outputs/cric/{predictions_path(variant).name}"] = sha256_file(predictions_path(variant))
        return ledger

    frame = frames["primary"]
    cric = primary_set(frame, "cric")
    main_ledger = base_ledger("external_cric")
    with open(CRIC_OUTPUT / "exclusions.csv", newline="", encoding="utf-8") as f:
        main_ledger.add_value("cric", "all", "n_excluded_cells", float(sum(1 for _ in csv.DictReader(f))))
    main_ledger.add_value("cric", "all", "n_cells_all_classes", float(len(frame)))
    ctx = evaluate_all(
        main_ledger,
        cric,
        "cric",
        seed,
        n_boot,
        policy,
        {c: float(t) for c, t in protocol["frozen_from_validation"]["temperatures"].items()},
        int(stats["second_seed"]),
    )
    decide_h1(main_ledger, ctx, comparator, margin, "cric")
    contributions(main_ledger, cric, estimator)
    print("gravado em", main_ledger.write())

    hypotheses = base_ledger("external_h2")
    decide_h2(hypotheses, cric, protocol, n_boot)
    print("gravado em", hypotheses.write())

    secondary = base_ledger("external_secondary")
    secondary_classes(secondary, frame, seed, n_boot)
    image_level(secondary, frame, policy.hsil_threshold, seed, n_boot)
    print("gravado em", secondary.write())

    sensitivity = base_ledger("external_sensitivity")
    for variant in variants:
        if variant != "primary":
            sensitivity_variant(
                sensitivity, primary_set(frames[variant], variant), f"cric:{variant}", comparator, margin, seed, n_boot
            )
    no_reflection = frame[frame["uses_reflection"] == 0]
    sensitivity_variant(
        sensitivity, primary_set(no_reflection, "no_reflection"), "cric:no_reflection", comparator, margin, seed, n_boot
    )
    y_oof, x_oof = load_recorded_oof()
    meta_probs = {comparator: cric.probs[comparator], STACKING: cric.probs[STACKING]}
    for name, model in SENSITIVITY_META_MODELS.items():
        model.fit(x_oof, y_oof)
        meta_probs[name] = np.asarray(model.predict_proba(cric.stacking_features()), dtype=np.float64)
    meta_set = PredictionSet("cric:meta_models", cric.cell_ids, cric.y_true, cric.origins, cric.groups, meta_probs)
    meta_ctx = EvaluationContext.create(sensitivity, meta_set, "cric:meta_models", seed, n_boot)
    evaluate_confusion(meta_ctx)
    stat = on_matrix(metrics.recall_of(HSIL))
    for name in SENSITIVITY_META_MODELS:
        result = resampling.paired_difference(
            stat, meta_ctx.pair_sums(name), stat, meta_ctx.pair_sums(comparator), meta_ctx.counts, level=0.90
        )
        sensitivity.add_bootstrap(
            "cric:meta_models",
            f"{name}-minus-{comparator}",
            "h1_diff_sensitivity_HSIL",
            result,
            seed,
            cric.n,
            meta_ctx.design.n_groups,
            one_sided_lower_95=result.lower_bound(0.95),
        )
    print("gravado em", sensitivity.write())
    return 0


if __name__ == "__main__":
    sys.exit(main())
