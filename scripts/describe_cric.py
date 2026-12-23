"""Descreve a base CRIC e planeja a avaliação externa só com rótulos, sem predições no CRIC."""

from __future__ import annotations

import sys
from collections import Counter

import numpy as np
from PIL import Image

from cervicalassist.config.integrity import sha256_file
from cervicalassist.evaluation import hypothesis
from cervicalassist.evaluation.batch_inference import datasets_root
from cervicalassist.evaluation.cells import STACKING
from cervicalassist.evaluation.ensemble import load_canonical
from cervicalassist.evaluation.ledger import METRICS_DIR, Ledger, read_ledger
from cervicalassist.evaluation.metrics import HSIL
from cervicalassist.evaluation.splits import load_split, split_path
from cervicalassist.external.cric import cropping, dataset

SEED = 20261116
N_NUCLEUS_SAMPLE = 50
PATCH_SIDE = 101
SENSITIVITY_FACTORS = (0.75, 1.5)
MARGIN = 0.05
N_SIMULATIONS = 5000
TRUE_DIFFERENCES = np.round(np.arange(-0.05, 0.1001, 0.005), 3)
CRIC_CLASSES = ("NILM", "ASC-US", "LSIL", "ASC-H", "HSIL", "SCC")


def summarize(ledger: Ledger, dataset_name: str, group: str, metric: str, values: list[float]) -> float:
    """Registra os quartis de uma medida e devolve a mediana."""
    arr = np.asarray(values, dtype=np.float64)
    for name, q in (("p25", 25), ("median", 50), ("p75", 75)):
        ledger.add_value(dataset_name, group, f"{metric}_{name}", float(np.percentile(arr, q)), n_cells=int(arr.size))
    return float(np.median(arr))


def training_geometry(ledger: Ledger) -> float:
    """Mede, no treino canônico, o lado dos recortes e a razão núcleo/recorte.

    A razão usa o contorno de núcleo distribuído com os recortes do SIPaKMeD e
    é o diâmetro equivalente do núcleo dividido pelo lado maior do recorte. É
    calculada para as células NILM, que são as comparáveis à amostra do CRIC.
    """
    root = datasets_root()
    sides: dict[str, list[float]] = {"sipakmed": [], "herlev": []}
    ratios: dict[str, list[float]] = {"NILM": [], "LSIL": []}
    outside = 0
    for row in load_split("train"):
        path = root / row.relative_path
        with Image.open(path) as img:
            width, height = img.size
        sides[row.origin].append(float(max(width, height)))
        if row.origin != "sipakmed":
            continue
        contour = np.loadtxt(path.with_name(path.stem + "_nuc.dat"), delimiter=",", ndmin=2)
        if contour[:, 0].max() > width or contour[:, 1].max() > height or contour.min() < 0:
            outside += 1
        diameter = cropping.equivalent_diameter(cropping.polygon_area(contour))
        ratios[row.target_class].append(diameter / max(width, height))
    for origin, values in sides.items():
        summarize(ledger, "train", origin, "crop_larger_side_px", values)
    ledger.add_value("train", "sipakmed", "nucleus_contours_outside_crop", float(outside))
    summarize(ledger, "train", "sipakmed:LSIL", "nucleus_to_crop_ratio", ratios["LSIL"])
    return summarize(ledger, "train", "sipakmed:NILM", "nucleus_to_crop_ratio", ratios["NILM"])


def cric_nucleus_diameter(ledger: Ledger, cells: list[dataset.CricCell]) -> float:
    """Diâmetro típico de núcleo NILM no CRIC, sem uso de predições.

    Percorre as células NILM em ordem aleatória de seed fixa e mede o núcleo
    por limiarização em um recorte centrado no ponto anotado, até obter o
    número previsto de medições válidas.
    """
    nilm = [c for c in cells if c.bethesda == "NILM"]
    order = np.random.default_rng(SEED).permutation(len(nilm))
    diameters: list[float] = []
    attempts = 0
    for i in order:
        if len(diameters) == N_NUCLEUS_SAMPLE:
            break
        cell = nilm[int(i)]
        attempts += 1
        with Image.open(dataset.image_path(cell)) as img:
            pixels = np.asarray(img.convert("RGB"))
        patch, _ = cropping.crop_cell(pixels, cell.x, cell.y, PATCH_SIDE)
        diameter = cropping.nucleus_diameter_by_threshold(patch)
        if not np.isnan(diameter):
            diameters.append(diameter)
    ledger.add_value("cric", "NILM", "nucleus_sample_attempts", float(attempts))
    return summarize(ledger, "cric", "NILM", "nucleus_diameter_px", diameters)


def describe_labels(ledger: Ledger, cells: list[dataset.CricCell], sizes: dict[str, tuple[int, int]]) -> None:
    """Registra células por classe, imagens por classe e tamanhos das imagens."""
    per_class = Counter(c.bethesda for c in cells)
    per_image = Counter(c.image_id for c in cells)
    ledger.add_value("cric", "all", "n_cells", float(len(cells)), n_groups=len(per_image))
    ledger.add_value("cric", "all", "n_images", float(len(per_image)))
    for label in CRIC_CLASSES:
        ledger.add_value("cric", label, "n_cells", float(per_class[label]))
        ledger.add_value(
            "cric", label, "n_images_with_class", float(len({c.image_id for c in cells if c.bethesda == label}))
        )
    summarize(ledger, "cric", "all", "cells_per_image", [float(v) for v in per_image.values()])
    ledger.add_value("cric", "all", "cells_per_image_max", float(max(per_image.values())))
    ledger.tables["cric|image_sizes"] = {f"{w}x{h}": n for (w, h), n in Counter(sizes.values()).items()}


def describe_windows(
    ledger: Ledger, cells: list[dataset.CricCell], sizes: dict[str, tuple[int, int]], sides: dict[str, int]
) -> None:
    """Registra, por tamanho de janela, as células com reflexão e com sobreposição."""
    by_image: dict[int, list[dataset.CricCell]] = {}
    for c in cells:
        by_image.setdefault(c.image_id, []).append(c)
    for name, side in sides.items():
        reflected = 0
        overlapping = 0
        for group in by_image.values():
            width, height = sizes[group[0].image_filename]
            windows = [cropping.window_for(c.x, c.y, side, width, height) for c in group]
            reflected += sum(w.uses_reflection for w in windows)
            overlapping += sum(
                any(cropping.windows_overlap(w, other) for j, other in enumerate(windows) if j != i)
                for i, w in enumerate(windows)
            )
        ledger.add_value("cric", name, "window_side_px", float(side))
        ledger.add_value("cric", name, "cells_using_reflection", float(reflected), n_cells=len(cells))
        ledger.add_value("cric", name, "cells_with_overlapping_window", float(overlapping), n_cells=len(cells))


def intraclass_correlation(values: np.ndarray, groups: list[str]) -> float:
    """Correlação intraclasse pelo estimador de ANOVA de um fator.

    Usa o tamanho médio de grupo ajustado para grupos desbalanceados e trunca
    em zero quando a variância entre grupos é menor que a esperada ao acaso.
    """
    labels, index = np.unique(np.asarray(groups, dtype=object), return_inverse=True)
    k = labels.shape[0]
    n = values.shape[0]
    sizes = np.bincount(index).astype(np.float64)
    means = np.bincount(index, weights=values) / sizes
    grand = values.mean()
    ms_between = float((sizes * (means - grand) ** 2).sum() / (k - 1))
    ms_within = float(((values - means[index]) ** 2).sum() / (n - k))
    n0 = (n - (sizes**2).sum() / n) / (k - 1)
    denominator = ms_between + (n0 - 1) * ms_within
    return max(0.0, (ms_between - ms_within) / denominator) if denominator > 0 else 0.0


def power_analysis(ledger: Ledger, cells: list[dataset.CricCell]) -> None:
    """Planejamento da H1 com parâmetros do teste interno, antes da inferência.

    Estima, nas células HSIL do teste interno, a correlação intraclasse dos
    acertos e as taxas de discordância entre stacking e comparador. Com os
    tamanhos de grupo HSIL do CRIC, simula pares agrupados e calcula o poder
    de concluir não inferioridade para cada diferença verdadeira.
    """
    comparator = read_ledger(METRICS_DIR / "validation_selection.json")["tables"]["h1_comparator"]
    test = load_canonical("test")
    hsil = test.y_true == HSIL
    groups = [g for g, m in zip(test.groups, hsil, strict=True) if m]
    correct_stacking = (test.predictions(STACKING) == test.y_true)[hsil].astype(np.float64)
    correct_comparator = (test.predictions(comparator) == test.y_true)[hsil].astype(np.float64)
    icc = intraclass_correlation(correct_stacking, groups)
    counts = hypothesis.paired_counts(correct_stacking.astype(bool), correct_comparator.astype(bool))
    discordance = (counts.only_a + counts.only_b) / counts.n
    recall = float(correct_stacking.mean())

    cluster_sizes = np.asarray(list(Counter(c.image_id for c in cells if c.bethesda == "HSIL").values()))
    n_hsil = int(cluster_sizes.sum())
    mean_size = float((cluster_sizes**2).sum() / n_hsil)
    design_effect = 1.0 + (mean_size - 1.0) * icc
    half_width = 1.96 * np.sqrt(design_effect * recall * (1 - recall) / n_hsil)
    ledger.add_value("test:hsil", STACKING, "icc_correctness", icc, n_cells=counts.n, n_groups=len(set(groups)))
    ledger.add_value("test:hsil", f"{STACKING}-vs-{comparator}", "discordance_rate", discordance, n_cells=counts.n)
    ledger.add_value("cric:hsil", "all", "n_cells", float(n_hsil), n_groups=int(cluster_sizes.shape[0]))
    ledger.add_value("cric:hsil", STACKING, "design_effect", design_effect)
    ledger.add_value("cric:hsil", STACKING, "expected_ci_half_width_recall", float(half_width))

    rng = np.random.default_rng(SEED)
    concentration = (1 - icc) / icc if icc > 0 else np.inf
    power = []
    for delta in TRUE_DIFFERENCES:
        p_b = (discordance + delta) / 2
        p_c = (discordance - delta) / 2
        if p_b < 0 or p_c < 0:
            power.append(float("nan"))
            continue
        base = np.asarray([p_b, p_c, 1 - p_b - p_c])
        wins = 0
        for _ in range(N_SIMULATIONS):
            probs = (
                np.tile(base, (cluster_sizes.shape[0], 1))
                if np.isinf(concentration)
                else rng.dirichlet(np.maximum(base * concentration, 1e-9), cluster_sizes.shape[0])
            )
            draws = np.stack([rng.multinomial(n, p) for n, p in zip(cluster_sizes, probs, strict=True)])
            d_k = (draws[:, 0] - draws[:, 1]).astype(np.float64)
            estimate = d_k.sum() / n_hsil
            g = cluster_sizes.shape[0]
            se = np.sqrt(g / (g - 1) * ((d_k - cluster_sizes * estimate) ** 2).sum()) / n_hsil
            wins += estimate - 1.645 * se > -MARGIN
        power.append(wins / N_SIMULATIONS)
    ledger.tables["h1_power_curve"] = {"true_difference": TRUE_DIFFERENCES.tolist(), "power": power}
    reachable = [d for d, p in zip(TRUE_DIFFERENCES, power, strict=True) if not np.isnan(p) and p >= 0.8]
    ledger.add_value(
        "cric:hsil",
        f"{STACKING}-vs-{comparator}",
        "min_true_difference_for_80_power",
        float(min(reachable)) if reachable else float("nan"),
        extra={"margin": MARGIN, "simulations": N_SIMULATIONS},
    )


def main() -> int:
    """Calcula a janela de recorte e o poder amostral e grava external_design.json."""
    cells = dataset.load_cells()
    ledger = Ledger("external_design")
    ledger.add_input(split_path("train"))
    ledger.parameters = {"seed": SEED, "nucleus_sample": N_NUCLEUS_SAMPLE, "patch_side": PATCH_SIDE, "margin": MARGIN}
    ledger.inputs["CRIC/classifications.csv"] = sha256_file(dataset.cric_root() / dataset.CSV_NAME)
    sizes: dict[str, tuple[int, int]] = {}
    for name in sorted({c.image_filename for c in cells}):
        with Image.open(dataset.cric_root() / "images" / name) as img:
            sizes[name] = img.size

    describe_labels(ledger, cells, sizes)
    ratio = training_geometry(ledger)
    diameter = cric_nucleus_diameter(ledger, cells)
    primary = int(round(diameter / ratio / 10.0) * 10)
    sides = {"primary": primary}
    for factor in SENSITIVITY_FACTORS:
        sides[f"factor_{factor:g}"] = int(round(primary * factor))
    ledger.tables["crop_windows"] = sides
    describe_windows(ledger, cells, sizes, sides)
    power_analysis(ledger, cells)
    print("janelas:", sides)
    print("gravado em", ledger.write())
    return 0


if __name__ == "__main__":
    sys.exit(main())
