"""Avaliação completa de um conjunto de predições, com os resultados gravados num registro.

Todas as métricas de um conjunto usam as mesmas réplicas do bootstrap agrupado, o
que torna pareadas as diferenças entre classificadores.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np

from ..triage.policy import INCONCLUSIVE, PRIORITY, PRIORITY_ORDER, TriagePolicy
from . import agreement, calibration, hypothesis, metrics, resampling, selective
from .cells import BASE_CLASSIFIERS, STACKING, PredictionSet
from .ledger import Ledger
from .metrics import CLASS_NAMES, HSIL, NILM, FloatArray
from .resampling import BootstrapResult, ClusterDesign

MatrixStatistic = Callable[[Any], FloatArray]

AGGREGATE_STATISTICS: dict[str, MatrixStatistic] = {
    "accuracy": metrics.accuracy,
    "balanced_accuracy": metrics.balanced_accuracy,
    "f1_macro": metrics.f1_macro,
    "f1_weighted": metrics.f1_weighted,
    "mcc": metrics.mcc,
    "kappa": lambda cm: agreement.kappa_from_matrix(cm, "unweighted"),
    "kappa_quadratic": lambda cm: agreement.kappa_from_matrix(cm, "quadratic"),
    "hsil_to_nilm_rate": metrics.critical_error_rate,
    "binary_sensitivity": metrics.binary_sensitivity,
    "binary_specificity": metrics.binary_specificity,
    "pabak": agreement.pabak,
    "prevalence_index": agreement.prevalence_index,
    "bias_index": agreement.bias_index,
}
PER_CLASS = ("sensitivity", "specificity", "ppv", "npv", "f1")
PAIRED_STATISTICS = ("accuracy", "balanced_accuracy", "f1_macro", "sensitivity_HSIL", "hsil_to_nilm_rate")


def matrix_statistics() -> dict[str, MatrixStatistic]:
    """Todas as estatísticas que dependem só da matriz de confusão, agregadas e por classe."""
    out = dict(AGGREGATE_STATISTICS)
    for name in PER_CLASS:
        for k, label in enumerate(CLASS_NAMES):
            out[f"{name}_{label}"] = metrics.class_metric(name, k)
    return out


def on_matrix(stat: MatrixStatistic) -> resampling.Statistic:
    """Adapta uma estatística de matriz de confusão às somas por grupo do bootstrap."""

    def fn(sums: FloatArray) -> FloatArray:
        return np.asarray(stat(metrics.as_matrix(sums)), dtype=np.float64)

    return fn


def column_ratio(numerator: int, denominator: int) -> resampling.Statistic:
    """Estatística que divide uma coluna das somas por outra."""

    def fn(sums: FloatArray) -> FloatArray:
        return metrics.safe_divide(sums[..., numerator], sums[..., denominator])

    return fn


@dataclass
class EvaluationContext:
    """Conjunto avaliado, registro de destino e réplicas compartilhadas por todas as métricas."""

    ledger: Ledger
    ps: PredictionSet
    dataset: str
    seed: int
    n_boot: int
    design: ClusterDesign
    counts: FloatArray

    @classmethod
    def create(cls, ledger: Ledger, ps: PredictionSet, dataset: str, seed: int, n_boot: int) -> EvaluationContext:
        """Sorteia as réplicas agrupadas por imagem e estratificadas por base de origem."""
        design = ps.design(stratified=True)
        return cls(ledger, ps, dataset, seed, n_boot, design, resampling.group_counts(design, n_boot, seed))

    def record(self, classifier: str, metric: str, result: BootstrapResult, **extra: Any) -> None:
        """Grava uma métrica com os intervalos percentil e BCa."""
        self.ledger.add_bootstrap(
            self.dataset, classifier, metric, result, self.seed, self.design.n_cells, self.design.n_groups, **extra
        )

    def group_sums(self, features: Any) -> FloatArray:
        """Soma os atributos por grupo."""
        return resampling.aggregate_by_group(features, self.design)

    def pair_sums(self, classifier: str) -> FloatArray:
        """Matriz de confusão do classificador, somada por grupo."""
        return self.group_sums(metrics.pair_features(self.ps.y_true, self.ps.predictions(classifier)))


def classifiers_of(ps: PredictionSet) -> list[str]:
    """Classificadores presentes no conjunto."""
    return list(ps.probs)


def evaluate_confusion(ctx: EvaluationContext) -> None:
    """Grava a matriz de confusão e as métricas derivadas dela, com intervalo de Wilson na sensibilidade."""
    for classifier in classifiers_of(ctx.ps):
        pred = ctx.ps.predictions(classifier)
        cm = metrics.confusion_matrix(ctx.ps.y_true, pred)
        ctx.ledger.tables[f"{ctx.dataset}|{classifier}|confusion"] = cm.tolist()
        ctx.ledger.tables[f"{ctx.dataset}|{classifier}|one_vs_rest_counts"] = {
            k: v.tolist() for k, v in metrics.one_vs_rest_counts(cm).items()
        }
        ctx.ledger.add_value(ctx.dataset, classifier, "hsil_to_nilm_count", float(cm[HSIL, NILM]))
        sums = ctx.pair_sums(classifier)
        for name, stat in matrix_statistics().items():
            ctx.record(classifier, name, resampling.bootstrap_statistic(on_matrix(stat), sums, ctx.counts))
        for k, label in enumerate(CLASS_NAMES):
            low, high = hypothesis.wilson_interval(int(cm[k, k]), int(cm[k].sum()))
            ctx.ledger.add_value(ctx.dataset, classifier, f"sensitivity_{label}_wilson_low", low)
            ctx.ledger.add_value(ctx.dataset, classifier, f"sensitivity_{label}_wilson_high", high)


def _ranked(ctx: EvaluationContext, score: Any, positive: Any) -> resampling.RankedLevels:
    pos = np.asarray(positive, dtype=bool)
    return resampling.ranked_levels(score, np.column_stack([pos, ~pos]), ctx.design)


def discrimination_results(ctx: EvaluationContext, classifier: str) -> dict[str, BootstrapResult]:
    """AUROC por classe, macro e de anormal, e AUPRC de HSIL, só para as classes presentes."""
    probs = ctx.ps.probs[classifier]
    y = ctx.ps.y_true
    out: dict[str, BootstrapResult] = {}
    for k, label in enumerate(CLASS_NAMES):
        if (y == k).any() and (y != k).any():
            out[f"auroc_{label}"] = resampling.bootstrap_ranked(
                resampling.auroc_from_levels, _ranked(ctx, probs[:, k], y == k), ctx.counts
            )
    if (y != NILM).any() and (y == NILM).any():
        out["auroc_abnormal"] = resampling.bootstrap_ranked(
            resampling.auroc_from_levels, _ranked(ctx, 1.0 - probs[:, NILM], y != NILM), ctx.counts
        )
    if (y == HSIL).any():
        out["auprc_HSIL"] = resampling.bootstrap_ranked(
            resampling.average_precision_from_levels, _ranked(ctx, probs[:, HSIL], y == HSIL), ctx.counts
        )
    per_class = [out[f"auroc_{label}"] for label in CLASS_NAMES if f"auroc_{label}" in out]
    if per_class:
        estimate = float(np.mean([r.estimate for r in per_class]))
        reps = np.nanmean(np.stack([r.replicates for r in per_class]), axis=0)
        pct = resampling.percentile_interval(estimate, reps)
        nan_bca = resampling.Interval(estimate, float("nan"), float("nan"), "bca", 0.95, pct.n_boot, pct.n_undefined)
        out["auroc_macro"] = BootstrapResult(estimate, reps, pct, nan_bca)
    return out


def evaluate_discrimination(ctx: EvaluationContext) -> dict[str, dict[str, BootstrapResult]]:
    """Grava as métricas de discriminação e as devolve para as comparações pareadas."""
    results = {c: discrimination_results(ctx, c) for c in classifiers_of(ctx.ps)}
    for classifier, by_metric in results.items():
        for name, result in by_metric.items():
            ctx.record(classifier, name, result)
    return results


def _classwise_features(y_true: Any, probs: FloatArray, edges: FloatArray) -> FloatArray:
    y = calibration.one_hot(y_true, probs.shape[1])
    return np.hstack([calibration.bin_features(probs[:, k], y[:, k], edges) for k in range(probs.shape[1])])


def _classwise_ece(sums: FloatArray) -> FloatArray:
    width = sums.shape[-1] // len(CLASS_NAMES)
    parts = [calibration.ece_from_sums(sums[..., k * width : (k + 1) * width]) for k in range(len(CLASS_NAMES))]
    return np.asarray(np.mean(np.stack(parts), axis=0), dtype=np.float64)


def evaluate_calibration(ctx: EvaluationContext, temperatures: dict[str, float] | None = None) -> None:
    """Grava Brier, ECE e curvas de confiabilidade, antes e depois da temperatura."""
    y = ctx.ps.y_true
    width_edges = calibration.equal_width_edges()
    for classifier in classifiers_of(ctx.ps):
        variants = {"": ctx.ps.probs[classifier]}
        if temperatures and classifier in temperatures:
            variants["_temperature_scaled"] = calibration.apply_temperature(
                ctx.ps.probs[classifier], temperatures[classifier]
            )
        for suffix, probs in variants.items():
            conf, hit = calibration.top_label(y, probs)
            brier = ctx.group_sums(np.column_stack([np.ones(ctx.ps.n), calibration.brier_per_cell(y, probs)]))
            ctx.record(
                classifier,
                f"brier{suffix}",
                resampling.bootstrap_statistic(lambda s: metrics.safe_divide(s[..., 1], s[..., 0]), brier, ctx.counts),
            )
            for name, edges in (
                ("ece_equal_width", width_edges),
                ("ece_equal_frequency", calibration.equal_frequency_edges(conf)),
            ):
                sums = ctx.group_sums(calibration.bin_features(conf, hit, edges))
                ctx.record(
                    classifier,
                    f"{name}{suffix}",
                    resampling.bootstrap_statistic(calibration.ece_from_sums, sums, ctx.counts),
                )
            ctx.record(
                classifier,
                f"ece_classwise{suffix}",
                resampling.bootstrap_statistic(
                    _classwise_ece, ctx.group_sums(_classwise_features(y, probs, width_edges)), ctx.counts
                ),
            )
            curve = calibration.reliability_curve(y, probs)
            ctx.ledger.tables[f"{ctx.dataset}|{classifier}|reliability{suffix}"] = {
                "edges": curve.edges.tolist(),
                "count": curve.count.tolist(),
                "mean_confidence": curve.mean_confidence.tolist(),
                "accuracy": curve.accuracy.tolist(),
            }


def evaluate_inter_model_agreement(ctx: EvaluationContext) -> None:
    """Grava o kappa entre pares de classificadores e o de Fleiss entre as três redes."""
    names = classifiers_of(ctx.ps)
    for a, b in combinations(names, 2):
        features = ctx.group_sums(metrics.pair_features(ctx.ps.predictions(a), ctx.ps.predictions(b)))
        label = f"{a}~{b}"
        ctx.record(
            label,
            "kappa_between_classifiers",
            resampling.bootstrap_statistic(on_matrix(AGGREGATE_STATISTICS["kappa"]), features, ctx.counts),
        )
        ctx.record(
            label,
            "observed_agreement",
            resampling.bootstrap_statistic(on_matrix(agreement.observed_agreement), features, ctx.counts),
        )
    if all(c in ctx.ps.probs for c in BASE_CLASSIFIERS):
        features = ctx.group_sums(agreement.fleiss_features(ctx.ps.base_predictions()))
        ctx.record(
            "base_models",
            "fleiss_kappa",
            resampling.bootstrap_statistic(agreement.fleiss_from_sums, features, ctx.counts),
        )


def _restricted_design(ctx: EvaluationContext, mask: Any) -> ClusterDesign:
    return ctx.design.subset(mask)


def evaluate_pairs(ctx: EvaluationContext, discrimination: dict[str, dict[str, BootstrapResult]]) -> None:
    """Comparações pareadas entre todos os classificadores do conjunto.

    Para cada par grava diferenças com IC por bootstrap agrupado (mesmas
    réplicas para os dois), McNemar exato e agrupado na acurácia e restrito às
    células HSIL, e a razão de discordantes. O ajuste de Holm é feito dentro
    de cada família de seis comparações.
    """
    y = ctx.ps.y_true
    stats = matrix_statistics()
    pairs = list(combinations(classifiers_of(ctx.ps), 2))
    hsil = y == HSIL
    families: dict[str, list[float]] = {
        "mcnemar_exact_accuracy": [],
        "mcnemar_clustered_accuracy": [],
        "mcnemar_exact_hsil": [],
        "mcnemar_clustered_hsil": [],
    }
    for a, b in pairs:
        label = f"{a}-vs-{b}"
        sums_a, sums_b = ctx.pair_sums(a), ctx.pair_sums(b)
        for name in PAIRED_STATISTICS:
            stat = on_matrix(stats[name])
            result = resampling.paired_difference(stat, sums_a, stat, sums_b, ctx.counts)
            ctx.record(label, f"diff_{name}", result, one_sided_lower_95=result.lower_bound(0.95))
        for name in ("auroc_HSIL", "auroc_macro", "auroc_abnormal"):
            if name in discrimination[a] and name in discrimination[b]:
                ra, rb = discrimination[a][name], discrimination[b][name]
                estimate = ra.estimate - rb.estimate
                reps = ra.replicates - rb.replicates
                ctx.ledger.add_interval(
                    ctx.dataset,
                    label,
                    f"diff_{name}",
                    resampling.percentile_interval(estimate, reps),
                    ctx.seed,
                    ctx.design.n_cells,
                    ctx.design.n_groups,
                )
        correct_a = ctx.ps.predictions(a) == y
        correct_b = ctx.ps.predictions(b) == y
        for scope, mask in (("accuracy", np.ones_like(hsil)), ("hsil", hsil)):
            if not mask.any():
                continue
            counts = hypothesis.paired_counts(correct_a[mask], correct_b[mask])
            exact = hypothesis.mcnemar_exact(counts.only_a, counts.only_b)
            clustered = hypothesis.mcnemar_clustered(correct_a[mask], correct_b[mask], _restricted_design(ctx, mask))
            ratio = hypothesis.discordant_ratio(counts.only_a, counts.only_b)
            families[f"mcnemar_exact_{scope}"].append(exact)
            families[f"mcnemar_clustered_{scope}"].append(clustered.p_value)
            ctx.ledger.add_value(
                ctx.dataset,
                label,
                f"mcnemar_exact_{scope}_p",
                exact,
                n_cells=counts.n,
                extra={"only_first": counts.only_a, "only_second": counts.only_b},
            )
            ctx.ledger.add_value(
                ctx.dataset,
                label,
                f"mcnemar_clustered_{scope}_p",
                clustered.p_value,
                n_cells=counts.n,
                n_groups=clustered.n_clusters,
                extra={"statistic": clustered.statistic, "informative_clusters": clustered.n_informative},
            )
            ctx.ledger.add(
                _ratio_entry(ctx.dataset, label, f"discordant_ratio_{scope}", ratio),
            )
    for family, p_values in families.items():
        if len(p_values) != len(pairs):
            continue
        for (a, b), adjusted in zip(pairs, hypothesis.holm(p_values), strict=True):
            ctx.ledger.add_value(ctx.dataset, f"{a}-vs-{b}", f"{family}_p_holm", float(adjusted))


def _ratio_entry(dataset: str, label: str, metric: str, ratio: hypothesis.DiscordantRatio) -> Any:
    from .ledger import Entry

    return Entry(dataset, label, metric, ratio.ratio, ratio.low, ratio.high, "clopper-pearson", 0.95)


def evaluate_selective(ctx: EvaluationContext) -> None:
    """Grava as curvas de cobertura e risco do stacking e o desempenho com e sem unanimidade."""
    if STACKING not in ctx.ps.probs:
        return
    y = ctx.ps.y_true
    pred = ctx.ps.predictions(STACKING)
    error = (pred != y).astype(np.float64)
    votes = ctx.ps.base_predictions()
    level = selective.agreement_level(votes)
    for name, uncertainty in (
        ("entropy", selective.normalized_entropy(ctx.ps.probs[STACKING])),
        ("disagreement", selective.disagreement_score(votes)),
    ):
        ranked = resampling.ranked_levels(uncertainty, np.column_stack([np.ones(ctx.ps.n), error]), ctx.design)
        ctx.record(
            STACKING, f"aurc_{name}", resampling.bootstrap_ranked(resampling.aurc_from_levels, ranked, ctx.counts)
        )
        curve = selective.risk_coverage(uncertainty, error)
        ctx.ledger.tables[f"{ctx.dataset}|{STACKING}|risk_coverage_{name}"] = {
            "coverage": curve.coverage.tolist(),
            "risk": curve.risk.tolist(),
        }
    features = metrics.pair_features(y, pred)
    for name, mask in (("unanimous", level == 3), ("not_unanimous", level < 3)):
        sums = ctx.group_sums(features * mask[:, None])
        ctx.ledger.add_value(ctx.dataset, STACKING, f"n_cells_{name}", float(mask.sum()))
        ctx.ledger.add_value(ctx.dataset, STACKING, f"n_hsil_{name}", float((mask & (y == HSIL)).sum()))
        ctx.record(
            STACKING, f"accuracy_{name}", resampling.bootstrap_statistic(on_matrix(metrics.accuracy), sums, ctx.counts)
        )
        ctx.record(
            STACKING,
            f"sensitivity_HSIL_{name}",
            resampling.bootstrap_statistic(on_matrix(metrics.recall_of(HSIL)), sums, ctx.counts),
        )
    share = ctx.group_sums(np.column_stack([np.ones(ctx.ps.n), level == 3]))
    ctx.record(
        STACKING,
        "fraction_unanimous",
        resampling.bootstrap_statistic(lambda s: metrics.safe_divide(s[..., 1], s[..., 0]), share, ctx.counts),
    )


def evaluate_triage(ctx: EvaluationContext, policy: TriagePolicy) -> None:
    """Grava a fração de células em cada fila e a parte das HSIL que cai na prioritária."""
    if STACKING not in ctx.ps.probs:
        return
    y = ctx.ps.y_true
    priority, rule = policy.classify(ctx.ps.probs[STACKING], ctx.ps.base_predictions())
    is_priority = priority == PRIORITY_ORDER.index(PRIORITY)
    is_inconclusive = priority == PRIORITY_ORDER.index(INCONCLUSIVE)
    hsil = y == HSIL
    abnormal = y != NILM
    features = ctx.group_sums(
        np.column_stack(
            [
                np.ones(ctx.ps.n),
                is_priority,
                is_inconclusive,
                hsil,
                hsil & is_priority,
                abnormal,
                abnormal & is_priority,
            ]
        )
    )
    ratios = {
        "triage_fraction_priority": (1, 0),
        "triage_fraction_inconclusive": (2, 0),
        "triage_hsil_recall_in_priority": (4, 3),
        "triage_abnormal_recall_in_priority": (6, 5),
    }
    for name, (num, den) in ratios.items():
        ctx.record(
            STACKING,
            name,
            resampling.bootstrap_statistic(column_ratio(num, den), features, ctx.counts),
            policy_sha256=policy.sha256,
        )
    ctx.ledger.tables[f"{ctx.dataset}|triage|priority_by_class"] = [
        [int(((y == k) & (priority == p)).sum()) for p in range(len(PRIORITY_ORDER))] for k in range(len(CLASS_NAMES))
    ]
    ctx.ledger.tables[f"{ctx.dataset}|triage|rule_counts"] = np.bincount(rule, minlength=5).tolist()


def evaluate_seed_stability(ctx: EvaluationContext, second_seed: int) -> float:
    """Mede quanto os limites da sensibilidade para HSIL mudam com outra semente."""
    counts = resampling.group_counts(ctx.design, ctx.n_boot, second_seed)
    worst = 0.0
    for classifier in classifiers_of(ctx.ps):
        sums = ctx.pair_sums(classifier)
        stat = on_matrix(metrics.recall_of(HSIL))
        first = resampling.bootstrap_statistic(stat, sums, ctx.counts).percentile
        second = resampling.bootstrap_statistic(stat, sums, counts).percentile
        shift = resampling.seed_stability(first, second)
        if not np.isnan(shift):
            ctx.ledger.add_value(
                ctx.dataset,
                classifier,
                "sensitivity_HSIL_ci_shift_between_seeds",
                shift,
                seed=second_seed,
                n_boot=ctx.n_boot,
            )
            worst = max(worst, shift)
    return worst


def evaluate_all(
    ledger: Ledger,
    ps: PredictionSet,
    dataset: str,
    seed: int,
    n_boot: int,
    policy: TriagePolicy | None = None,
    temperatures: dict[str, float] | None = None,
    second_seed: int | None = None,
) -> EvaluationContext:
    """Executa todas as avaliações de um conjunto; política, temperaturas e segunda semente são opcionais."""
    ctx = EvaluationContext.create(ledger, ps, dataset, seed, n_boot)
    ledger.add_value(dataset, "all", "n_cells", ps.n, n_groups=ctx.design.n_groups)
    for k, label in enumerate(CLASS_NAMES):
        ledger.add_value(dataset, "all", f"n_cells_{label}", float((ps.y_true == k).sum()))
    evaluate_confusion(ctx)
    discrimination = evaluate_discrimination(ctx)
    evaluate_calibration(ctx, temperatures)
    evaluate_inter_model_agreement(ctx)
    evaluate_pairs(ctx, discrimination)
    evaluate_selective(ctx)
    if policy is not None:
        evaluate_triage(ctx, policy)
    if second_seed is not None and (ps.y_true == HSIL).any():
        evaluate_seed_stability(ctx, second_seed)
    return ctx
