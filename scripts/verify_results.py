"""Recalcula os resultados com a segunda implementação das métricas e compara com os registros.

Também confere a estabilidade entre sementes, os números do relatório e o hash do protocolo.
"""

from __future__ import annotations

import math
import re
import sys
from typing import Any

import numpy as np
import pandas as pd

from cervicalassist.config.integrity import sha256_file
from cervicalassist.config.paths import REPO_ROOT
from cervicalassist.evaluation import agreement, calibration, hypothesis, metrics, reference, resampling
from cervicalassist.evaluation.analysis import on_matrix
from cervicalassist.evaluation.cells import CLASSIFIERS, PredictionSet, check_prediction_set
from cervicalassist.evaluation.ensemble import load_canonical
from cervicalassist.evaluation.metrics import CLASS_NAMES, HSIL
from cervicalassist.evaluation.reporting import Ledgers, ledger_candidates, unmatched_numbers
from cervicalassist.evaluation.splits import load_split

TIGHT = 1e-12
AUC_TOLERANCE = 1e-9
CLUSTERED_TOLERANCE = 1e-9
SEED_STABILITY = 0.005
LOOP_REPLICATES = 200
REPORT = REPO_ROOT / "reports" / "resultados.md"
CRIC_PREDICTIONS = REPO_ROOT / "outputs" / "cric" / "predictions.parquet"


class Checker:
    """Acumula as conferências feitas e as falhas."""

    def __init__(self) -> None:
        self.failures: list[str] = []
        self.checks = 0

    def close(self, label: str, ledger_value: Any, expected: float, tolerance: float) -> None:
        """Compara um valor registrado com a referência, dentro da tolerância."""
        self.checks += 1
        if ledger_value is None:
            if not (isinstance(expected, float) and math.isnan(expected)):
                self.failures.append(f"{label}: ausente no ledger (esperado {expected})")
            return
        if isinstance(expected, float) and math.isnan(expected):
            self.failures.append(f"{label}: ledger {ledger_value}, referência indefinida")
            return
        if abs(float(ledger_value) - float(expected)) > tolerance:
            self.failures.append(f"{label}: ledger {ledger_value} difere da referência {expected}")

    def true(self, label: str, condition: bool) -> None:
        """Registra uma falha se a condição for falsa."""
        self.checks += 1
        if not condition:
            self.failures.append(label)


def cric_set() -> PredictionSet | None:
    """Predições no CRIC, ou None se ainda não existirem."""
    if not CRIC_PREDICTIONS.is_file():
        return None
    frame = pd.read_parquet(CRIC_PREDICTIONS)
    sub = frame[frame["bethesda"].isin(CLASS_NAMES)].reset_index(drop=True)
    return PredictionSet(
        "cric",
        tuple(sub["cell_key"]),
        np.asarray([CLASS_NAMES.index(b) for b in sub["bethesda"]], dtype=np.int64),
        tuple("cric" for _ in range(len(sub))),
        tuple(f"cric:{i}" for i in sub["image_id"]),
        {c: sub[[f"{c}_{k}" for k in CLASS_NAMES]].to_numpy(dtype=np.float64) for c in CLASSIFIERS},
    )


def sanity(check: Checker, ps: PredictionSet, expected_counts: list[int] | None) -> None:
    """Confere a integridade do conjunto e o número de células por classe."""
    try:
        check_prediction_set(ps)
        check.true(f"{ps.name}: sanidade", True)
    except ValueError as exc:
        check.true(f"{ps.name}: {exc}", False)
    check.true(f"{ps.name}: ordem de classes", tuple(CLASS_NAMES) == ("HSIL", "LSIL", "NILM"))
    check.true(f"{ps.name}: mesmos classificadores", set(ps.probs) == set(CLASSIFIERS))
    if expected_counts is not None:
        check.true(
            f"{ps.name}: N por classe igual ao split", np.bincount(ps.y_true, minlength=3).tolist() == expected_counts
        )


def point_estimates(check: Checker, L: Ledgers, ledger: str, dataset: str, ps: PredictionSet) -> None:
    """Confere cada estimativa pontual do ledger contra a implementação de referência."""
    y = ps.y_true
    for clf in CLASSIFIERS:
        pred = ps.predictions(clf)
        probs = ps.probs[clf]
        cm_ref = reference.confusion_matrix(y, pred)
        table = L.table(ledger, f"{dataset}|{clf}|confusion")
        check.true(
            f"{ledger}/{dataset}/{clf}: matriz de confusão",
            table is not None and np.array_equal(np.asarray(table), cm_ref),
        )
        check.true(f"{ledger}/{dataset}/{clf}: soma da matriz = N", int(cm_ref.sum()) == ps.n)
        per = reference.per_class(y, pred)
        for name, values in per.items():
            for k, label in enumerate(CLASS_NAMES):
                expected = float(values[k])
                if (y == k).sum() == 0 and name in ("sensitivity", "f1"):
                    expected = float("nan") if name == "sensitivity" else expected
                check.close(
                    f"{ledger}/{dataset}/{clf}/{name}_{label}",
                    L.value(ledger, dataset, clf, f"{name}_{label}"),
                    expected,
                    TIGHT,
                )
        for metric, fn in (
            ("accuracy", reference.accuracy),
            ("balanced_accuracy", reference.balanced_accuracy),
            ("f1_macro", reference.f1_macro),
            ("f1_weighted", reference.f1_weighted),
            ("mcc", reference.mcc),
        ):
            check.close(f"{ledger}/{dataset}/{clf}/{metric}", L.value(ledger, dataset, clf, metric), fn(y, pred), TIGHT)
        check.close(
            f"{ledger}/{dataset}/{clf}/kappa",
            L.value(ledger, dataset, clf, "kappa"),
            reference.kappa_formula(y, pred),
            TIGHT,
        )
        check.close(
            f"{ledger}/{dataset}/{clf}/kappa_quadratic",
            L.value(ledger, dataset, clf, "kappa_quadratic"),
            reference.kappa_formula(y, pred, True),
            TIGHT,
        )
        for k, label in enumerate(CLASS_NAMES):
            if (y == k).any() and (y != k).any():
                check.close(
                    f"{ledger}/{dataset}/{clf}/auroc_{label}",
                    L.value(ledger, dataset, clf, f"auroc_{label}"),
                    reference.auroc_trapezoid(y == k, probs[:, k]),
                    AUC_TOLERANCE,
                )
        if (y == HSIL).any():
            check.close(
                f"{ledger}/{dataset}/{clf}/auprc_HSIL",
                L.value(ledger, dataset, clf, "auprc_HSIL"),
                reference.average_precision_steps(y == HSIL, probs[:, HSIL]),
                AUC_TOLERANCE,
            )
        check.close(
            f"{ledger}/{dataset}/{clf}/brier",
            L.value(ledger, dataset, clf, "brier"),
            reference.brier_loop(y, probs),
            TIGHT,
        )
        conf, hit = calibration.top_label(y, probs)
        check.close(
            f"{ledger}/{dataset}/{clf}/ece_equal_width",
            L.value(ledger, dataset, clf, "ece_equal_width"),
            reference.ece_loop(conf, hit, calibration.equal_width_edges()),
            TIGHT,
        )
        check.close(
            f"{ledger}/{dataset}/{clf}/ece_equal_frequency",
            L.value(ledger, dataset, clf, "ece_equal_frequency"),
            reference.ece_loop(conf, hit, calibration.equal_frequency_edges(conf)),
            TIGHT,
        )
        for k, label in enumerate(CLASS_NAMES):
            low, high = reference.wilson_formula(int(cm_ref[k, k]), int(cm_ref[k].sum()))
            if cm_ref[k].sum():
                check.close(
                    f"{ledger}/{dataset}/{clf}/wilson_low_{label}",
                    L.value(ledger, dataset, clf, f"sensitivity_{label}_wilson_low"),
                    low,
                    TIGHT,
                )
                check.close(
                    f"{ledger}/{dataset}/{clf}/wilson_high_{label}",
                    L.value(ledger, dataset, clf, f"sensitivity_{label}_wilson_high"),
                    high,
                    TIGHT,
                )
    check.close(
        f"{ledger}/{dataset}/fleiss",
        L.value(ledger, dataset, "base_models", "fleiss_kappa"),
        reference.fleiss_formula(ps.base_predictions()),
        TIGHT,
    )
    tests(check, L, ledger, dataset, ps)


def tests(check: Checker, L: Ledgers, ledger: str, dataset: str, ps: PredictionSet) -> None:
    """Recalcula os testes pareados entre classificadores."""
    y = ps.y_true
    names = list(ps.probs)
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1 :]]
    for scope in ("accuracy", "hsil"):
        mask = np.ones(ps.n, dtype=bool) if scope == "accuracy" else y == HSIL
        if not mask.any():
            continue
        groups = np.asarray(ps.groups, dtype=object)[mask]
        exact_p, clustered_p = [], []
        for a, b in pairs:
            ca = (ps.predictions(a) == y)[mask]
            cb = (ps.predictions(b) == y)[mask]
            counts = hypothesis.paired_counts(ca, cb)
            p_exact = reference.mcnemar_binomial(counts.only_a, counts.only_b)
            _, p_clustered = reference.mcnemar_clustered_loop(ca, cb, groups)
            label = f"{a}-vs-{b}"
            check.close(
                f"{ledger}/{dataset}/{label}/mcnemar_exact_{scope}",
                L.value(ledger, dataset, label, f"mcnemar_exact_{scope}_p"),
                p_exact,
                TIGHT,
            )
            check.close(
                f"{ledger}/{dataset}/{label}/mcnemar_clustered_{scope}",
                L.value(ledger, dataset, label, f"mcnemar_clustered_{scope}_p"),
                p_clustered,
                CLUSTERED_TOLERANCE,
            )
            exact_p.append(p_exact)
            clustered_p.append(p_clustered)
        for family, values in (
            (f"mcnemar_exact_{scope}_p_holm", exact_p),
            (f"mcnemar_clustered_{scope}_p_holm", clustered_p),
        ):
            for (a, b), adjusted in zip(pairs, reference.holm_manual(values), strict=True):
                check.close(
                    f"{ledger}/{dataset}/{a}-vs-{b}/{family}",
                    L.value(ledger, dataset, f"{a}-vs-{b}", family),
                    float(adjusted),
                    CLUSTERED_TOLERANCE,
                )


def bootstrap(check: Checker, L: Ledgers, ledger: str, dataset: str, ps: PredictionSet, seed: int, n_boot: int) -> None:
    """Refaz o bootstrap com a mesma seed e confere o IC gravado e o laço explícito.

    As réplicas vetorizadas são recalculadas com a seed do ledger e devem
    reproduzir exatamente o IC gravado; as primeiras réplicas são conferidas
    contra a implementação em laço sobre os mesmos índices de grupo.
    """
    design = ps.design(stratified=True)
    indices = resampling.draw_group_indices(design, n_boot, seed)
    counts = resampling.counts_from_indices(design, indices)
    y = ps.y_true
    for clf in CLASSIFIERS:
        pred = ps.predictions(clf)
        features = resampling.aggregate_by_group(metrics.pair_features(y, pred), design)
        for metric, stat, loop in (
            ("accuracy", metrics.accuracy, lambda idx, pred=pred: reference.accuracy(y[idx], pred[idx])),
            (
                "kappa_quadratic",
                lambda cm: agreement.kappa_from_matrix(cm, "quadratic"),
                lambda idx, pred=pred: reference.kappa_formula(y[idx], pred[idx], True),
            ),
            (
                "sensitivity_HSIL",
                metrics.recall_of(HSIL),
                lambda idx, pred=pred: (
                    float(reference.per_class(y[idx], pred[idx])["sensitivity"][HSIL])
                    if (y[idx] == HSIL).any()
                    else float("nan")
                ),
            ),
        ):
            entry = L.entry(ledger, dataset, clf, metric)
            if entry is None or entry.get("ci_low") is None:
                continue
            result = resampling.bootstrap_statistic(on_matrix(stat), features, counts)
            check.close(f"{ledger}/{dataset}/{clf}/{metric}/ic_inferior", entry["ci_low"], result.percentile.low, TIGHT)
            check.close(
                f"{ledger}/{dataset}/{clf}/{metric}/ic_superior", entry["ci_high"], result.percentile.high, TIGHT
            )
            subset = [idx[:LOOP_REPLICATES] for idx in indices]
            loop_values = reference.bootstrap_loop(loop, design, subset)
            check.true(
                f"{ledger}/{dataset}/{clf}/{metric}: bootstrap vetorizado difere do laço",
                bool(np.allclose(result.replicates[:LOOP_REPLICATES], loop_values, atol=TIGHT, rtol=0, equal_nan=True)),
            )


def seed_stability(check: Checker, L: Ledgers) -> None:
    """Confere que o intervalo muda pouco ao trocar a semente do bootstrap."""
    for name, data in L.data.items():
        for e in data["entries"]:
            if e["metric"] == "sensitivity_HSIL_ci_shift_between_seeds" and e["value"] is not None:
                check.true(
                    f"{name}/{e['dataset']}/{e['classifier']}: instabilidade entre seeds {e['value']}",
                    e["value"] <= SEED_STABILITY,
                )


def report_numbers(check: Checker, L: Ledgers) -> None:
    """Confere cada número do relatório contra os registros, se ele já tiver sido gerado."""
    if not REPORT.is_file():
        print("aviso: relatório não conferido; gere reports/resultados.md com scripts/build_results.py")
        return
    missing = unmatched_numbers(REPORT.read_text(encoding="utf-8"), ledger_candidates(L))
    check.true(f"números do relatório sem correspondência no ledger: {sorted(set(missing))[:20]}", not missing)
    text = REPORT.read_text(encoding="utf-8")
    for match in re.finditer(r"(sim|não) <!-- check ([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|(sim|não) -->", text):
        shown, name, dataset, classifier, metric, recorded = match.groups()
        value = L.value(name, dataset, classifier, metric)
        expected = None if value is None else ("sim" if value else "não")
        check.true(
            f"decisão no relatório difere do ledger: {name}/{dataset}/{classifier}/{metric}",
            shown == recorded == expected,
        )


def protocol(check: Checker, L: Ledgers) -> None:
    """Confere o hash do protocolo e o gravado em cada registro da avaliação externa."""
    path = REPO_ROOT / "configs" / "protocol_cric.yaml"
    recorded = (REPO_ROOT / "configs" / "protocol_cric.sha256").read_text(encoding="utf-8").split()[0]
    check.true("hash do protocolo difere do congelado", sha256_file(path) == recorded)
    for name, data in L.data.items():
        if name.startswith("external_") and name != "external_design":
            check.true(f"{name}: hash do protocolo diferente", data.get("protocol_sha256") == recorded)


def main() -> int:
    """Executa todas as conferências e lista as falhas."""
    L = Ledgers()
    check = Checker()
    test = load_canonical("test")
    split_counts = np.bincount([r.label for r in load_split("test")], minlength=3).tolist()
    sanity(check, test, split_counts)
    seed = int(L.data["internal_test"]["parameters"]["seed"])
    n_boot = int(L.data["internal_test"]["parameters"]["n_boot"])
    for dataset, mask in (
        ("test", np.ones(test.n, dtype=bool)),
        ("test:herlev", test.origin_mask("herlev")),
        ("test:sipakmed", test.origin_mask("sipakmed")),
    ):
        subset = test.subset(mask, dataset)
        point_estimates(check, L, "internal_test", dataset, subset)
        bootstrap(check, L, "internal_test", dataset, subset, seed, n_boot)
    cric = cric_set()
    if cric is not None and L.has("external_cric"):
        sanity(check, cric, None)
        point_estimates(check, L, "external_cric", "cric", cric)
        params = L.data["external_cric"]["parameters"]
        bootstrap(check, L, "external_cric", "cric", cric, int(params["seed"]), int(params["n_boot"]))
        protocol(check, L)
    seed_stability(check, L)
    for name, data in L.data.items():
        unstable = [
            f"{e['dataset']}/{e['classifier']}/{e['metric']}"
            for e in data["entries"]
            if (e.get("extra") or {}).get("unstable")
        ]
        if unstable:
            print(
                f"aviso: {name} tem {len(unstable)} IC com mais de 1% de réplicas indefinidas (relatados como instáveis)"
            )
    report_numbers(check, L)
    print(f"verificações: {check.checks}; falhas: {len(check.failures)}")
    for failure in check.failures[:50]:
        print(" -", failure)
    return 0 if not check.failures else 1


if __name__ == "__main__":
    sys.exit(main())
