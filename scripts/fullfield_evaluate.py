"""Avalia o experimento de campo inteiro (ver configs/protocol_fullfield.yaml).

Nível do campo: AUPRC e AUROC de "campo anormal" por braço no teste do
SIPaKMeD, diferenças pareadas, sensibilidade e especificidade com limiar
escolhido na validação. Detecção: sensibilidade contra as células anotadas.
Nível da célula: AUPRC do classificador de recortes nos recortes manuais e nas
detecções pareadas. CRIC (exploratório): AUPRC no nível do campo e fração dos
núcleos anotados cobertos pelas detecções.

Grava outputs/metrics/fullfield_test.json e outputs/metrics/fullfield_cric.json.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd
import yaml

from cervicalassist.config.paths import REPO_ROOT
from cervicalassist.evaluation import metrics, resampling
from cervicalassist.evaluation.ledger import METRICS_DIR, Ledger
from cervicalassist.research.fullfield.annotations import ABNORMAL, image_scores, match_boxes, points_in_boxes

PROTOCOL = REPO_ROOT / "configs" / "protocol_fullfield.yaml"
DATA = REPO_ROOT / "data" / "fullfield"
OUT = REPO_ROOT / "outputs" / "fullfield"
TARGET_SENSITIVITY = 0.90
CELL_ARMS = {"A_manual": "manual", "B1_yolo": "yolo", "B2_cellpose": "cellpose"}
PAIRS = (
    ("B1_yolo", "A_manual"),
    ("B2_cellpose", "A_manual"),
    ("C_full", "A_manual"),
    ("C_full", "B1_yolo"),
    ("C_full", "B2_cellpose"),
)


def threshold_for_sensitivity(positive: np.ndarray, score: np.ndarray, target: float) -> float:
    """Maior limiar que atinge a sensibilidade alvo nos campos positivos."""
    s = np.sort(score[positive])[::-1]
    return float(s[int(np.ceil(target * s.size)) - 1])


def sipakmed_scores(split: str, aggregate: str) -> pd.DataFrame:
    """Pontuação de cada campo do split, por braço."""
    images = pd.read_csv(DATA / "images.csv")
    images = images[images["split"] == split].set_index("image_id")
    out = images[["native_class", "label"]].copy()
    for arm, source in CELL_ARMS.items():
        cells = pd.read_parquet(OUT / f"cells_{source}_sipakmed.parquet")
        if "split" in cells:
            cells = cells[cells["split"] == split]
        scores = image_scores(cells, images.index)
        out[arm] = scores[f"score_{aggregate}"]
        out[f"{arm}_n_cells"] = scores["n_cells"]
    full = pd.read_parquet(OUT / "full_sipakmed.parquet").set_index("image_id")
    out["C_full"] = full.loc[images.index, "p_abnormal"]
    return out


def ap_result(score: np.ndarray, positive: np.ndarray, design: resampling.ClusterDesign, counts: np.ndarray):  # noqa: ANN201
    """AUPRC e AUROC com bootstrap, nas mesmas reamostragens."""
    ranked = resampling.ranked_levels(score, np.column_stack([positive, ~positive]), design)
    return (
        resampling.bootstrap_ranked(resampling.average_precision_from_levels, ranked, counts),
        resampling.bootstrap_ranked(resampling.auroc_from_levels, ranked, counts),
    )


def evaluate_images(ledger: Ledger, aggregate: str, seed: int, n_boot: int) -> None:
    """Resultados por campo no teste do SIPaKMeD, com o limiar da validação.

    As diferenças entre braços são pareadas, porque todos usam as mesmas reamostragens.
    """
    val, test = sipakmed_scores("val", aggregate), sipakmed_scores("test", aggregate)
    arms = [*CELL_ARMS, "C_full"]
    dataset = f"test:{aggregate}"
    pos = (test["label"] == ABNORMAL).to_numpy()
    design = resampling.ClusterDesign.from_labels(list(test.index), list(test["native_class"]))
    counts = resampling.group_counts(design, n_boot, seed)
    ap: dict[str, resampling.BootstrapResult] = {}
    for arm in arms:
        score = test[arm].to_numpy(dtype=np.float64)
        ap[arm], auroc = ap_result(score, pos, design, counts)
        ledger.add_bootstrap(dataset, arm, "auprc_field", ap[arm], seed, design.n_cells, design.n_groups)
        ledger.add_bootstrap(dataset, arm, "auroc_field", auroc, seed, design.n_cells, design.n_groups)
        vpos = (val["label"] == ABNORMAL).to_numpy()
        t = threshold_for_sensitivity(vpos, val[arm].to_numpy(dtype=np.float64), TARGET_SENSITIVITY)
        ledger.add_value(f"val:{aggregate}", arm, "threshold", t, extra={"target_sensitivity": TARGET_SENSITIVITY})
        pred = np.where(score >= t, ABNORMAL, 1)
        features = metrics.pair_features(np.where(pos, ABNORMAL, 1), pred, n_classes=2)
        sums = resampling.aggregate_by_group(features, design)
        for name, k in (("sensitivity_field", 0), ("specificity_field", 1)):

            def stat(s: np.ndarray, k: int = k) -> np.ndarray:
                cm = metrics.as_matrix(s, 2)
                return np.asarray(metrics.safe_divide(cm[..., k, k], cm[..., k, :].sum(axis=-1)))

            ledger.add_bootstrap(
                dataset,
                arm,
                name,
                resampling.bootstrap_statistic(stat, sums, counts),
                seed,
                design.n_cells,
                design.n_groups,
            )
        if arm in CELL_ARMS:
            ledger.add_value(dataset, arm, "fields_without_cells", float((test[f"{arm}_n_cells"] == 0).sum()))
            ledger.add_value(dataset, arm, "cells_per_field_median", float(test[f"{arm}_n_cells"].median()))
    for a, b in PAIRS:
        diff = resampling.independent_difference(ap[a], ap[b])
        ledger.add_bootstrap(dataset, f"{a}-minus-{b}", "diff_auprc_field", diff, seed, design.n_cells, design.n_groups)


def evaluate_detection(ledger: Ledger, seed: int, n_boot: int) -> None:
    """Sensibilidade de detecção e AUPRC no nível da célula no teste do SIPaKMeD."""
    cells = pd.read_csv(DATA / "cells.csv")
    cells = cells[cells["split"] == "test"].reset_index(drop=True)
    manual = pd.read_parquet(OUT / "cells_manual_sipakmed.parquet").set_index("cell_id")
    design = resampling.ClusterDesign.from_labels(list(cells["image_id"]), list(cells["native_class"]))
    counts = resampling.group_counts(design, n_boot, seed)
    pos = (cells["label"] == ABNORMAL).to_numpy()
    p_manual = manual.loc[cells["cell_id"], "p_abnormal"].to_numpy()
    for detector in ("yolo", "cellpose"):
        det = pd.read_parquet(OUT / f"cells_{detector}_sipakmed.parquet")
        by_image = {k: g for k, g in det.groupby("image_id")}
        found = np.zeros(len(cells), dtype=bool)
        p_det = np.full(len(cells), np.nan)
        for image_id, idx in cells.groupby("image_id").groups.items():
            idx = np.asarray(idx)
            g = by_image.get(image_id)
            if g is None:
                continue
            truth = cells.loc[idx, ["x0", "y0", "x1", "y1"]].to_numpy()
            for t, d in match_boxes(truth, g[["x0", "y0", "x1", "y1"]].to_numpy(), 0.5):
                found[idx[t]] = True
                p_det[idx[t]] = g["p_abnormal"].iloc[d]
        sums = resampling.aggregate_by_group(np.column_stack([np.ones(len(cells)), found]), design)
        recall = resampling.bootstrap_statistic(lambda s: metrics.safe_divide(s[..., 1], s[..., 0]), sums, counts)
        ledger.add_bootstrap(
            "test:cells", detector, "detection_recall_iou50", recall, seed, design.n_cells, design.n_groups
        )
        ledger.add_value(
            "test:cells", detector, "detections_total", float(len(det[det["image_id"].isin(cells["image_id"])]))
        )
        sub = design.subset(found)
        sub_counts = resampling.group_counts(sub, n_boot, seed)
        for name, score in (("manual", p_manual[found]), (detector, p_det[found])):
            res, _ = ap_result(score, pos[found], sub, sub_counts)
            ledger.add_bootstrap(
                f"test:cells_found_by_{detector}", name, "auprc_cell", res, seed, sub.n_cells, sub.n_groups
            )
    res, _ = ap_result(p_manual, pos, design, counts)
    ledger.add_bootstrap("test:cells", "manual", "auprc_cell", res, seed, design.n_cells, design.n_groups)


def evaluate_cric(ledger: Ledger, seed: int, n_boot: int) -> None:
    """AUPRC e AUROC por imagem no CRIC, para os dois rótulos de campo."""
    images = pd.read_csv(DATA / "cric_images.csv").set_index("image_key")
    full = pd.read_parquet(OUT / "full_cric.parquet").set_index("image_key")
    scores = {"C_full": full.loc[images.index, "p_abnormal"].to_numpy()}
    manual = pd.read_parquet(OUT / "cells_manual_cric.parquet")
    for aggregate in ("max", "mean"):
        scores[f"A_cric_annotated_{aggregate}"] = image_scores(manual, images.index)[f"score_{aggregate}"].to_numpy()
    nuclei = pd.read_parquet(OUT / "cells_manual_cric.parquet")
    for detector in ("yolo", "cellpose"):
        det = pd.read_parquet(OUT / f"cells_{detector}_cric.parquet")
        for aggregate in ("max", "mean"):
            scores[f"B_{detector}_{aggregate}"] = image_scores(det, images.index)[f"score_{aggregate}"].to_numpy()
        by_image = {k: g[["x0", "y0", "x1", "y1"]].to_numpy() for k, g in det.groupby("image_id")}
        inside = np.zeros(len(nuclei), dtype=bool)
        for image_id, idx in nuclei.groupby("image_id").groups.items():
            idx = np.asarray(idx)
            boxes = by_image.get(image_id, np.empty((0, 4)))
            pts = nuclei.loc[idx, ["nucleus_x", "nucleus_y"]].to_numpy(dtype=np.float64) - 1.0
            inside[idx] = points_in_boxes(pts, boxes)
        ndesign = resampling.ClusterDesign.from_labels(list(nuclei["image_id"]), None)
        for subset, mask in (
            ("all", np.ones(len(nuclei), bool)),
            ("abnormal", (nuclei["bethesda"] != "NILM").to_numpy()),
        ):
            sub = ndesign.subset(mask)
            sums = resampling.aggregate_by_group(np.column_stack([np.ones(mask.sum()), inside[mask]]), sub)
            res = resampling.bootstrap_statistic(
                lambda s: metrics.safe_divide(s[..., 1], s[..., 0]), sums, resampling.group_counts(sub, n_boot, seed)
            )
            ledger.add_bootstrap(
                f"cric:nuclei:{subset}", detector, "nucleus_coverage", res, seed, sub.n_cells, sub.n_groups
            )
    for label_col in ("abnormal", "has_lsil_plus"):
        pos = images[label_col].to_numpy().astype(bool)
        design = resampling.ClusterDesign.from_labels(list(images.index), None)
        counts = resampling.group_counts(design, n_boot, seed)
        for arm, score in scores.items():
            ap, auroc = ap_result(score, pos, design, counts)
            ledger.add_bootstrap(f"cric:{label_col}", arm, "auprc_field", ap, seed, design.n_cells, design.n_groups)
            ledger.add_bootstrap(f"cric:{label_col}", arm, "auroc_field", auroc, seed, design.n_cells, design.n_groups)
        ledger.add_value(f"cric:{label_col}", "all", "prevalence", float(pos.mean()))


def new_ledger(name: str, params: dict[str, object]) -> Ledger:
    """Registro com o protocolo, as predições e as tabelas usadas."""
    ledger = Ledger(name)
    ledger.add_input(PROTOCOL)
    for p in sorted(OUT.glob("*.parquet")):
        ledger.add_input(p)
    for p in ("images.csv", "cells.csv", "cric_images.csv"):
        ledger.add_input(DATA / p)
    for arm in ("crops", "full"):
        ledger.add_input(OUT / arm / "run.json")
    ledger.parameters = dict(params)
    return ledger


def show(ledger: Ledger, prefix: str) -> None:
    """Imprime as linhas com intervalo de um conjunto."""
    for e in ledger.entries:
        if e.dataset.startswith(prefix) and e.ci_low is not None:
            print(
                f"  {e.dataset:28s} {e.classifier:28s} {e.metric:24s} {e.value:.3f} ({e.ci_low:.3f} a {e.ci_high:.3f})"
            )


def main() -> int:
    """Grava os registros do teste do SIPaKMeD e do CRIC."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=None)
    args = ap.parse_args()
    stats = yaml.safe_load(PROTOCOL.read_text(encoding="utf-8"))["evaluation"]["statistics"]
    seed, n_boot = int(stats["seed"]), int(args.n_boot or stats["n_boot"])
    params = {"seed": seed, "n_boot": n_boot, "target_sensitivity": TARGET_SENSITIVITY}

    ledger = new_ledger("fullfield_test", params)
    for aggregate in ("max", "mean"):
        evaluate_images(ledger, aggregate, seed, n_boot)
    evaluate_detection(ledger, seed, n_boot)
    print("gravado em", ledger.write(METRICS_DIR))

    cric = new_ledger("fullfield_cric", params)
    evaluate_cric(cric, seed, n_boot)
    print("gravado em", cric.write(METRICS_DIR))

    print("\nSIPaKMeD, teste (campo anormal como positivo; IC 95% por bootstrap de imagens)")
    show(ledger, "test")
    print("\nCRIC (exploratório)")
    show(cric, "cric")
    return 0


if __name__ == "__main__":
    sys.exit(main())
