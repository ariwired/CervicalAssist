"""Avalia o modelo 2 conforme configs/protocol_model2.yaml e compara com o modelo 1 nas mesmas células.

Escolhas na validação de cada modelo (temperatura e limiar de P(HSIL) com
sensibilidade >= 0,90), avaliação do teste por origem com bootstrap agrupado,
diferenças pareadas e teste de atalho de origem. Grava:
  outputs/metrics/model2_validation_selection.json
  outputs/metrics/model2_test.json
  outputs/metrics/model2_origin_probe.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from cervicalassist.config.paths import REPO_ROOT
from cervicalassist.evaluation import calibration, metrics, resampling
from cervicalassist.evaluation.analysis import (
    EvaluationContext,
    evaluate_calibration,
    evaluate_confusion,
    evaluate_discrimination,
    on_matrix,
)
from cervicalassist.evaluation.cells import PredictionSet
from cervicalassist.evaluation.ensemble import load_canonical
from cervicalassist.evaluation.ledger import METRICS_DIR, Ledger
from cervicalassist.evaluation.metrics import CLASS_NAMES, HSIL, LSIL, NILM
from cervicalassist.research.model2.selection import hsil_threshold_for_sensitivity, predict_with_threshold

PROTOCOL = REPO_ROOT / "configs" / "protocol_model2.yaml"
M2_DIR = REPO_ROOT / "outputs" / "model2"
M1_CRIC = REPO_ROOT / "outputs" / "cric" / "predictions.parquet"
SPLITS_DIR = REPO_ROOT / "data" / "splits_model2"

MODEL2 = "model2"
M1_STACKING = "model1_stacking"
M1_EFFNET = "model1_efficientnet"
CLASSIFIERS = (MODEL2, M1_STACKING, M1_EFFNET)
M1_SOURCE = {M1_STACKING: "stacking", M1_EFFNET: "efficientnet"}
TARGET_SENSITIVITY = 0.90
ORIGINS = ("sipakmed", "herlev", "cric")
THRESHOLD_STATS = {
    "sensitivity_HSIL": metrics.recall_of(HSIL),
    "sensitivity_LSIL": metrics.recall_of(LSIL),
    "sensitivity_NILM": metrics.recall_of(NILM),
    "ppv_HSIL": metrics.class_metric("ppv", HSIL),
    "specificity_HSIL": metrics.class_metric("specificity", HSIL),
    "hsil_to_nilm_rate": metrics.critical_error_rate,
    "balanced_accuracy": metrics.balanced_accuracy,
    "binary_sensitivity": metrics.binary_sensitivity,
    "binary_specificity": metrics.binary_specificity,
}
PAIRED = ("sensitivity_HSIL", "balanced_accuracy", "hsil_to_nilm_rate", "binary_sensitivity", "binary_specificity")


def probs_of(df: pd.DataFrame, prefix: str) -> np.ndarray:
    """Probabilidades das colunas com o prefixo dado, na ordem das classes."""
    return df[[f"{prefix}{c}" for c in CLASS_NAMES]].to_numpy(dtype=np.float64)


def model1_frame(split: str, cells: pd.DataFrame) -> pd.DataFrame:
    """Probabilidades do modelo 1 para as células do split, na ordem de `cells`."""
    canonical = load_canonical(split)
    rows = {"cell_id": list(canonical.cell_ids)}
    for name, source in M1_SOURCE.items():
        for k, c in enumerate(CLASS_NAMES):
            rows[f"{name}_{c}"] = canonical.probs[source][:, k]
    m1 = pd.DataFrame(rows)
    cric = pd.read_parquet(M1_CRIC)
    cric_rows = {"cell_id": cric["cell_key"].astype(str)}
    for name, source in M1_SOURCE.items():
        for c in CLASS_NAMES:
            cric_rows[f"{name}_{c}"] = cric[f"{source}_{c}"]
    m1 = pd.concat([m1, pd.DataFrame(cric_rows)], ignore_index=True)
    merged = cells[["cell_id"]].merge(m1, on="cell_id", how="left", validate="one_to_one")
    if merged.isna().any().any():
        missing = merged[merged.isna().any(axis=1)]["cell_id"].head().tolist()
        raise ValueError(f"{split}: células sem predição do modelo 1: {missing}")
    return merged


def prediction_set(name: str, preds: pd.DataFrame, m1: pd.DataFrame) -> PredictionSet:
    """Junta as predições dos dois modelos; exige a mesma ordem de células."""
    if not (preds["cell_id"].to_numpy() == m1["cell_id"].to_numpy()).all():
        raise ValueError("ordem das células diverge entre os modelos")
    probs = {MODEL2: probs_of(preds, "p_")}
    for c in M1_SOURCE:
        probs[c] = probs_of(m1, f"{c}_")
    return PredictionSet(
        name,
        tuple(preds["cell_id"]),
        preds["label"].to_numpy(dtype=np.int64),
        tuple(preds["origin"]),
        tuple(preds["group"]),
        probs,
        (),
        tuple(preds["native_class"]),
    )


def select_on_validation(val: PredictionSet, ledger: Ledger) -> dict[str, dict[str, float]]:
    """Temperatura e limiar de cada modelo na sua própria validação.

    Modelo 2: validação das três bases. Modelo 1: validação canônica (SIPaKMeD e
    Herlev), a mesma usada nas escolhas do protocolo original; as células de
    validação do CRIC não entram nas escolhas do modelo 1.
    """
    out: dict[str, dict[str, float]] = {}
    canonical = val.subset(np.asarray([o != "cric" for o in val.origins]), "val:canonical")
    for c in CLASSIFIERS:
        ps = val if c == MODEL2 else canonical
        temperature = calibration.fit_temperature(ps.y_true, ps.probs[c])
        scaled = calibration.apply_temperature(ps.probs[c], temperature)
        threshold = hsil_threshold_for_sensitivity(ps.y_true, scaled[:, HSIL], TARGET_SENSITIVITY)
        out[c] = {"temperature": temperature, "hsil_threshold": threshold}
        ledger.add_value(ps.name, c, "temperature", temperature, n_cells=ps.n)
        ledger.add_value(ps.name, c, "hsil_threshold", threshold, extra={"target_sensitivity": TARGET_SENSITIVITY})
        pred = predict_with_threshold(scaled, threshold)
        cm = metrics.confusion_matrix(ps.y_true, pred)
        ledger.add_value(ps.name, c, "sensitivity_HSIL_at_threshold", float(metrics.recall_of(HSIL)(cm)))
    return out


def thresholded(ps: PredictionSet, classifier: str, sel: dict[str, float]) -> np.ndarray:
    """Rótulos com a temperatura e o limiar de HSIL escolhidos na validação."""
    scaled = calibration.apply_temperature(ps.probs[classifier], sel["temperature"])
    return predict_with_threshold(scaled, sel["hsil_threshold"])


def ranked_auprc(ctx: EvaluationContext, score: np.ndarray, positive: np.ndarray) -> resampling.BootstrapResult:
    """AUPRC de uma pontuação com bootstrap por grupo."""
    ranked = resampling.ranked_levels(score, np.column_stack([positive, ~positive]), ctx.design)
    return resampling.bootstrap_ranked(resampling.average_precision_from_levels, ranked, ctx.counts)


def evaluate_subset(ctx: EvaluationContext, selections: dict[str, dict[str, float]]) -> None:
    """Métricas de cada modelo num conjunto e diferenças entre o modelo 2 e os do modelo 1.

    As réplicas usam as mesmas reamostragens de grupos, então as diferenças são pareadas.
    """
    ps, y = ctx.ps, ctx.ps.y_true
    for k, label in enumerate(CLASS_NAMES):
        ctx.ledger.add_value(ctx.dataset, "all", f"n_cells_{label}", float((y == k).sum()))
    evaluate_confusion(ctx)
    discrimination = evaluate_discrimination(ctx)
    evaluate_calibration(ctx, {c: s["temperature"] for c, s in selections.items()})

    auprc: dict[str, dict[str, resampling.BootstrapResult]] = {c: {} for c in CLASSIFIERS}
    for c in CLASSIFIERS:
        p = ps.probs[c]
        for k, label in ((LSIL, "LSIL"), (NILM, "NILM")):
            if (y == k).any() and (y != k).any():
                auprc[c][f"auprc_{label}"] = ranked_auprc(ctx, p[:, k], y == k)
        if (y == NILM).any() and (y != NILM).any():
            auprc[c]["auprc_abnormal"] = ranked_auprc(ctx, 1.0 - p[:, NILM], y != NILM)
        for metric, result in auprc[c].items():
            ctx.record(c, metric, result)
        if "auprc_HSIL" in discrimination[c]:
            auprc[c]["auprc_HSIL"] = discrimination[c]["auprc_HSIL"]

    features: dict[str, np.ndarray] = {}
    for c in CLASSIFIERS:
        pred = thresholded(ps, c, selections[c])
        cm = metrics.confusion_matrix(y, pred)
        ctx.ledger.tables[f"{ctx.dataset}|{c}@threshold|confusion"] = cm.tolist()
        features[c] = ctx.group_sums(metrics.pair_features(y, pred))
        for name, stat in THRESHOLD_STATS.items():
            ctx.record(f"{c}@threshold", name, resampling.bootstrap_statistic(on_matrix(stat), features[c], ctx.counts))

    argmax_sums = {c: ctx.pair_sums(c) for c in CLASSIFIERS}
    for other in (M1_STACKING, M1_EFFNET):
        label = f"{MODEL2}-minus-{other}"
        for name in PAIRED:
            stat = on_matrix(THRESHOLD_STATS[name])
            ctx.record(
                f"{label}@threshold",
                f"diff_{name}",
                resampling.paired_difference(stat, features[MODEL2], stat, features[other], ctx.counts),
            )
            ctx.record(
                label,
                f"diff_{name}",
                resampling.paired_difference(stat, argmax_sums[MODEL2], stat, argmax_sums[other], ctx.counts),
            )
        for metric in ("auprc_HSIL", "auprc_abnormal", "auprc_LSIL", "auprc_NILM"):
            if metric in auprc[MODEL2] and metric in auprc[other]:
                diff = resampling.independent_difference(auprc[MODEL2][metric], auprc[other][metric])
                ctx.record(label, f"diff_{metric}", diff)


def origin_probe(val: PredictionSet, ledger: Ledger, seed: int, n_boot: int) -> None:
    """A origem é previsível a partir das probabilidades? Restrito a LSIL e NILM da validação.

    Para cada par de bases e cada classificador, uma regressão logística é
    avaliada por validação cruzada agrupada (cinco dobras) e a AUROC das
    predições fora da dobra recebe IC por bootstrap agrupado. Valores perto de
    0,5 indicam que as probabilidades não carregam a assinatura da base.
    """
    base = val.subset(val.y_true != HSIL, "val:lsil+nilm")
    for a, b in (("herlev", "sipakmed"), ("herlev", "cric"), ("cric", "sipakmed")):
        mask = np.asarray([o in (a, b) for o in base.origins])
        sub = base.subset(mask, f"val:lsil+nilm:{a}-vs-{b}")
        target = sub.origin_mask(a)
        strata = np.asarray([f"{o}:{t}" for o, t in zip(sub.origins, sub.y_true, strict=True)])
        design = sub.design(stratified=True)
        counts = resampling.group_counts(design, n_boot, seed)
        for c in CLASSIFIERS:
            x = sub.probs[c]
            scores = np.zeros(sub.n)
            folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
            for tr, te in folds.split(x, strata, groups=np.asarray(sub.groups)):
                model = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
                model.fit(x[tr], target[tr])
                scores[te] = model.predict_proba(x[te])[:, 1]
            ranked = resampling.ranked_levels(scores, np.column_stack([target, ~target]), design)
            result = resampling.bootstrap_ranked(resampling.auroc_from_levels, ranked, counts)
            ledger.add_bootstrap(
                sub.name, c, "auroc_origin", result, seed, design.n_cells, design.n_groups,
                n_first=int(target.sum()), n_second=int((~target).sum()),
            )  # fmt: skip


def load_split(split: str, m2_dir: Path) -> PredictionSet:
    """Predições dos dois modelos numa partição, depois de conferir que cobrem as mesmas células."""
    preds = pd.read_parquet(m2_dir / f"predictions_{split}.parquet")
    expected = pd.read_csv(SPLITS_DIR / f"{split}.csv")
    if sorted(preds["cell_id"]) != sorted(expected["cell_id"]):
        raise ValueError(f"{split}: predições do modelo 2 não cobrem exatamente o split")
    return prediction_set(split, preds, model1_frame(split, preds))


def new_ledger(name: str, stats: dict[str, object], m2_dir: Path) -> Ledger:
    """Registro com o protocolo, as predições e as partições usadas."""
    ledger = Ledger(name)
    ledger.add_input(PROTOCOL)
    for s in ("val", "test"):
        ledger.add_input(m2_dir / f"predictions_{s}.parquet")
        ledger.add_input(SPLITS_DIR / f"{s}.csv")
    ledger.add_input(M1_CRIC)
    ledger.add_input(m2_dir / "run.json")
    ledger.parameters = dict(stats)
    return ledger


def summary_line(ledger: Ledger, dataset: str, classifier: str, metric: str) -> str:
    """Valor e intervalo de uma métrica, para a saída do terminal."""
    for e in ledger.entries:
        if (e.dataset, e.classifier, e.metric) == (dataset, classifier, metric) and e.value == e.value:
            return f"{e.value:.3f} ({e.ci_low:.3f} a {e.ci_high:.3f})"
    return "—"


def main() -> int:
    """Escolhe os limiares na validação, avalia o teste e grava os registros."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=None)
    ap.add_argument("--model2-dir", type=Path, default=M2_DIR, help="pasta com run.json e predictions_*.parquet")
    ap.add_argument("--metrics-dir", type=Path, default=METRICS_DIR, help="onde gravar os registros")
    ap.add_argument("--allow-smoke", action="store_true", help="só para testar o próprio script")
    args = ap.parse_args()
    m2_dir, out = args.model2_dir, args.metrics_dir
    stats = yaml.safe_load(PROTOCOL.read_text(encoding="utf-8"))["evaluation"]["statistics"]
    seed = int(stats["seed"])
    n_boot = int(args.n_boot or stats["n_boot"])
    params = {"seed": seed, "n_boot": n_boot, "target_sensitivity": TARGET_SENSITIVITY}
    run = json.loads((m2_dir / "run.json").read_text(encoding="utf-8"))
    if run.get("smoke") and not args.allow_smoke:
        raise SystemExit("outputs/model2/run.json é de um teste rápido; rode o treino completo antes de avaliar")

    val, test = load_split("val", m2_dir), load_split("test", m2_dir)

    selection = new_ledger("model2_validation_selection", params, m2_dir)
    selections = select_on_validation(val, selection)
    print("gravado em", selection.write(out))

    ledger = new_ledger("model2_test", params, m2_dir)
    for name in ("all", *ORIGINS):
        ps = test if name == "all" else test.subset(test.origin_mask(name), f"test:{name}")
        evaluate_subset(EvaluationContext.create(ledger, ps, f"test:{name}", seed, n_boot), selections)
    print("gravado em", ledger.write(out))

    probe = new_ledger("model2_origin_probe", params, m2_dir)
    origin_probe(val, probe, seed, n_boot)
    print("gravado em", probe.write(out))

    print("\nResumo (IC 95% por bootstrap agrupado)")
    rows = []
    for name in ("cric", "herlev", "sipakmed"):
        for c in CLASSIFIERS:
            rows.append(
                {
                    "teste": name,
                    "modelo": c,
                    "sens HSIL (argmax)": summary_line(ledger, f"test:{name}", c, "sensitivity_HSIL"),
                    "sens HSIL (limiar)": summary_line(ledger, f"test:{name}", f"{c}@threshold", "sensitivity_HSIL"),
                    "sens NILM (limiar)": summary_line(ledger, f"test:{name}", f"{c}@threshold", "sensitivity_NILM"),
                    "AUPRC HSIL": summary_line(ledger, f"test:{name}", c, "auprc_HSIL"),
                    "AUPRC anormal": summary_line(ledger, f"test:{name}", c, "auprc_abnormal"),
                }
            )
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(pd.DataFrame(rows).to_string(index=False))
    print("\nAtalho de origem (AUROC; 0,5 = sem assinatura da base):")
    for e in probe.entries:
        print(f"  {e.dataset:40s} {e.classifier:22s} {e.value:.3f} ({e.ci_low:.3f} a {e.ci_high:.3f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
