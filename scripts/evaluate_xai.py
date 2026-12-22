"""Avalia os mapas Grad-CAM: sanidade, concentração, remoção, concordância entre redes e pranchas."""

from __future__ import annotations

import argparse
import sys
from itertools import combinations
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import torch

from cervicalassist.config.paths import REPO_ROOT
from cervicalassist.evaluation import metrics, resampling
from cervicalassist.evaluation.batch_inference import (
    MANIFEST_TO_EVALUATION,
    BatchPredictor,
    datasets_root,
    set_deterministic,
)
from cervicalassist.evaluation.cells import STACKING
from cervicalassist.evaluation.ensemble import load_canonical
from cervicalassist.evaluation.ledger import Ledger
from cervicalassist.evaluation.metrics import CLASS_NAMES, HSIL, NILM
from cervicalassist.evaluation.resampling import ClusterDesign
from cervicalassist.evaluation.selective import agreement_level
from cervicalassist.evaluation.splits import SplitRow, load_split, split_path
from cervicalassist.vision import load_image
from cervicalassist.xai import generate_gradcam
from cervicalassist.xai import quantitative as q

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEED = 20261116
N_BOOT = 10_000
FIGURES_DIR = REPO_ROOT / "outputs" / "figures" / "xai"
CRIC_OUTPUT = REPO_ROOT / "outputs" / "cric"
STRATA = (("sipakmed", "LSIL"), ("sipakmed", "NILM"), ("herlev", "HSIL"), ("herlev", "LSIL"), ("herlev", "NILM"))
PLATE_SIZE = 6
CRIC_PLATE_SIZE = 4
CRIC_CELLS_PER_CLASS = 67
DISPLAY_NAMES = {"resnet50": "ResNet50", "efficientnet": "EfficientNet-B0", "vit": "ViT-B/16"}


class MapMaker:
    """Gera probabilidades e mapas de cada rede para uma imagem."""

    def __init__(self, predictor: BatchPredictor):
        self.predictor = predictor
        self.keys = list(predictor.models)

    def name(self, key: str) -> str:
        """Nome do classificador usado nos registros."""
        return MANIFEST_TO_EVALUATION[key]

    def prepare(self, path: Path, profile: str) -> Any:
        """Lê e pré-processa uma imagem no perfil da base."""
        return self.predictor.preprocessor(load_image(path), profile)

    def predict(self, pre: Any, module: torch.nn.Module) -> np.ndarray:
        """Probabilidades de uma imagem no módulo dado."""
        with torch.no_grad():
            logits = module(pre.tensor.unsqueeze(0).to(self.predictor.device)).float()
        return np.asarray(torch.softmax(logits, dim=1)[0].cpu().numpy(), dtype=np.float64)

    def heatmap(
        self, key: str, pre: Any, target: int, module: torch.nn.Module | None = None, sigma: float = 0.0
    ) -> np.ndarray:
        """Mapa da classe alvo; aceita outro módulo, como o de pesos aleatorizados."""
        model = self.predictor.models[key]
        cfg = dict(self.predictor.manifest["base_models"][key].get("gradcam", {}))
        cfg["visual_gaussian_sigma"] = sigma
        batch = pre.tensor.unsqueeze(0).to(self.predictor.device)
        out = generate_gradcam(model.arch_key, module or model.module, batch, pre.model_input_rgb, target, cfg)
        return np.asarray(out["heatmap"], dtype=np.float64)


def stratified_sample(rows: list[SplitRow], per_stratum: int) -> list[SplitRow]:
    """Amostra determinística: os primeiros identificadores de cada estrato.

    Os estratos são as combinações de origem e classe presentes no teste; a
    ordem é a dos identificadores de célula, sem escolha manual.
    """
    chosen: list[SplitRow] = []
    for origin, label in STRATA:
        stratum = sorted((r for r in rows if r.origin == origin and r.target_class == label), key=lambda r: r.cell_id)
        chosen.extend(stratum[:per_stratum])
    return chosen


def mean_with_ci(
    ledger: Ledger, dataset: str, classifier: str, metric: str, values: Any, groups: list[str], **extra: Any
) -> None:
    """Registra a média de uma medida por imagem com bootstrap por grupo, sem os valores ausentes."""
    v = np.asarray(values, dtype=np.float64)
    valid = ~np.isnan(v)
    design = ClusterDesign.from_labels(groups)
    counts = resampling.group_counts(design, N_BOOT, SEED)
    features = resampling.aggregate_by_group(np.column_stack([valid, np.where(valid, v, 0.0)]), design)
    result = resampling.bootstrap_statistic(lambda s: metrics.safe_divide(s[..., 1], s[..., 0]), features, counts)
    ledger.add_bootstrap(dataset, classifier, metric, result, SEED, int(valid.sum()), design.n_groups, **extra)


def sanity_check(maker: MapMaker, rows: list[SplitRow], ledger: Ledger) -> None:
    """Compara o mapa original com o da rede com pesos aleatorizados, etapa por etapa."""
    root = datasets_root()
    groups = [r.group for r in rows]
    prepared = [maker.prepare(root / row.relative_path, row.origin) for row in rows]
    for key in maker.keys:
        model = maker.predictor.models[key]
        targets = [int(np.argmax(maker.predict(pre, model.module))) for pre in prepared]
        originals = [maker.heatmap(key, pre, t) for pre, t in zip(prepared, targets, strict=True)]
        for i, randomized in enumerate(q.randomized_stages(model.module, model.arch_key, seed=SEED)):
            spearman, similarity = [], []
            for pre, target, original in zip(prepared, targets, originals, strict=True):
                other = maker.heatmap(key, pre, target, module=randomized)
                spearman.append(q.spearman(original, other))
                similarity.append(q.ssim(original, other))
            stage = "+".join(q.RANDOMIZATION_STAGES[model.arch_key][i])
            mean_with_ci(
                ledger, "test:sanity", maker.name(key), f"spearman_stage_{i + 1}", spearman, groups, stage=stage
            )
            mean_with_ci(ledger, "test:sanity", maker.name(key), f"ssim_stage_{i + 1}", similarity, groups, stage=stage)
        torch.cuda.empty_cache()


def concentration(maker: MapMaker, rows: list[SplitRow], ledger: Ledger) -> dict[str, dict[str, float]]:
    """Concentração dos mapas no núcleo e na célula, com linhas de base.

    Usa os contornos distribuídos com os recortes do SIPaKMeD. Para cada modelo
    mede a fração da energia do mapa dentro do núcleo e da célula e se o pico
    cai no núcleo, e repete as medidas para um mapa uniforme e um centrado.
    """
    root = datasets_root()
    sipakmed = [r for r in rows if r.origin == "sipakmed"]
    groups = [r.group for r in sipakmed]
    variants = [(key, maker.name(key), 0.0) for key in maker.keys] + [("vit_b16", "vit_sigma6", 6.0)]
    records: dict[str, dict[str, list[float]]] = {
        name: {"nucleus": [], "cell": [], "pointing": [], "correct": []} for _, name, _ in variants
    }
    baselines = {"baseline_uniform": q.uniform_map(), "baseline_centered": q.centered_gaussian()}
    base_records: dict[str, dict[str, list[float]]] = {
        name: {"nucleus": [], "cell": [], "pointing": []} for name in baselines
    }
    per_cell: dict[str, dict[str, float]] = {}
    for row in sipakmed:
        path = root / row.relative_path
        pre = maker.prepare(path, row.origin)
        width, height = pre.original_size
        nucleus = q.polygon_mask(
            np.loadtxt(path.with_name(path.stem + "_nuc.dat"), delimiter=",", ndmin=2), width, height
        )
        cell = q.polygon_mask(np.loadtxt(path.with_name(path.stem + "_cyt.dat"), delimiter=",", ndmin=2), width, height)
        cell = cell | nucleus
        per_cell[row.cell_id] = {}
        for key, name, sigma in variants:
            probs = maker.predict(pre, maker.predictor.models[key].module)
            target = int(np.argmax(probs))
            heat = maker.heatmap(key, pre, target, sigma=sigma)
            records[name]["nucleus"].append(q.energy_fraction(heat, nucleus))
            records[name]["cell"].append(q.energy_fraction(heat, cell))
            records[name]["pointing"].append(q.pointing_hit(heat, nucleus))
            records[name]["correct"].append(float(target == row.label))
            per_cell[row.cell_id][name] = records[name]["nucleus"][-1]
        for name, heat in baselines.items():
            base_records[name]["nucleus"].append(q.energy_fraction(heat, nucleus))
            base_records[name]["cell"].append(q.energy_fraction(heat, cell))
            base_records[name]["pointing"].append(q.pointing_hit(heat, nucleus))
    dataset = "test:sipakmed"
    for name, data in {**records, **base_records}.items():
        mean_with_ci(ledger, dataset, name, "energy_in_nucleus", data["nucleus"], groups)
        mean_with_ci(ledger, dataset, name, "energy_in_cell", data["cell"], groups)
        mean_with_ci(ledger, dataset, name, "pointing_game_nucleus", data["pointing"], groups)
    for name, data in records.items():
        correct = np.asarray(data["correct"], dtype=bool)
        values = np.asarray(data["nucleus"], dtype=np.float64)
        for label, mask in (("correct", correct), ("wrong", ~correct)):
            if mask.any():
                mean_with_ci(
                    ledger,
                    dataset,
                    name,
                    f"energy_in_nucleus_{label}",
                    values[mask],
                    [g for g, m in zip(groups, mask, strict=True) if m],
                )
        for label, index in (("LSIL", 1), ("NILM", 2)):
            mask = np.asarray([r.label == index for r in sipakmed], dtype=bool)
            mean_with_ci(
                ledger,
                dataset,
                name,
                f"energy_in_nucleus_{label}",
                values[mask],
                [g for g, m in zip(groups, mask, strict=True) if m],
            )
    return per_cell


def removal_fidelity(maker: MapMaker, rows: list[SplitRow], ledger: Ledger) -> None:
    """Remove e insere blocos da imagem na ordem do mapa e em ordem aleatória e compara as curvas."""
    root = datasets_root()
    rng = np.random.default_rng(SEED)
    groups = [r.group for r in rows]
    for key in maker.keys:
        module = maker.predictor.models[key].module
        out: dict[str, list[float]] = {"deletion": [], "insertion": [], "deletion_random": [], "insertion_random": []}
        for row in rows:
            pre = maker.prepare(root / row.relative_path, row.origin)
            target = int(np.argmax(maker.predict(pre, module)))
            heat = maker.heatmap(key, pre, target)
            image = pre.tensor.to(maker.predictor.device)
            baseline = q.blurred_baseline(image)
            deletion, insertion = q.deletion_insertion(module, image, baseline, q.block_ranking(heat), target)
            random_order = rng.permutation(14 * 14).astype(np.int64)
            deletion_r, insertion_r = q.deletion_insertion(module, image, baseline, random_order, target)
            out["deletion"].append(deletion)
            out["insertion"].append(insertion)
            out["deletion_random"].append(deletion_r)
            out["insertion_random"].append(insertion_r)
        name = maker.name(key)
        for metric, values in out.items():
            mean_with_ci(ledger, "test:removal", name, f"{metric}_auc", values, groups)
        mean_with_ci(
            ledger,
            "test:removal",
            name,
            "deletion_auc_map_minus_random",
            np.asarray(out["deletion"]) - np.asarray(out["deletion_random"]),
            groups,
        )
        mean_with_ci(
            ledger,
            "test:removal",
            name,
            "insertion_auc_map_minus_random",
            np.asarray(out["insertion"]) - np.asarray(out["insertion_random"]),
            groups,
        )


def spatial_agreement(maker: MapMaker, rows: list[SplitRow], ledger: Ledger) -> None:
    """Correlação de Spearman entre os mapas das redes, par a par."""
    root = datasets_root()
    groups = [r.group for r in rows]
    pairs = list(combinations(maker.keys, 2))
    values: dict[tuple[str, str], list[float]] = {p: [] for p in pairs}
    unanimous: list[bool] = []
    for row in rows:
        pre = maker.prepare(root / row.relative_path, row.origin)
        heat = {}
        votes = []
        for key in maker.keys:
            target = int(np.argmax(maker.predict(pre, maker.predictor.models[key].module)))
            votes.append(target)
            heat[key] = maker.heatmap(key, pre, target)
        unanimous.append(int(agreement_level(np.asarray([votes]))[0]) == len(votes))
        for a, b in pairs:
            values[(a, b)].append(q.spearman(heat[a], heat[b]))
    mask = np.asarray(unanimous, dtype=bool)
    for (a, b), series in values.items():
        label = f"{maker.name(a)}~{maker.name(b)}"
        arr = np.asarray(series, dtype=np.float64)
        mean_with_ci(ledger, "test:sanity", label, "map_spearman_between_models", arr, groups)
        for name, m in (("unanimous", mask), ("not_unanimous", ~mask)):
            if m.any():
                mean_with_ci(
                    ledger,
                    "test:sanity",
                    label,
                    f"map_spearman_between_models_{name}",
                    arr[m],
                    [g for g, keep in zip(groups, m, strict=True) if keep],
                )


def cric_sample() -> pd.DataFrame:
    """Primeiras células do CRIC de cada classe, em ordem de imagem e de célula."""
    frame = pd.read_parquet(CRIC_OUTPUT / "predictions.parquet")
    parts = [
        frame[frame["bethesda"] == label].sort_values(["image_id", "cell_id"]).head(CRIC_CELLS_PER_CLASS)
        for label in CLASS_NAMES
    ]
    return pd.concat(parts).reset_index(drop=True)


def cric_peak_distance(maker: MapMaker, ledger: Ledger, primary_side: int) -> pd.DataFrame:
    """Distância entre o pico do mapa e o centro do recorte, que é o núcleo anotado, na amostra do CRIC."""
    sample = cric_sample()
    groups = [f"cric:{i}" for i in sample["image_id"]]
    distances: dict[str, list[float]] = {maker.name(k): [] for k in maker.keys}
    for record in sample.itertuples():
        path = CRIC_OUTPUT / "crops" / str(primary_side) / f"{record.image_id}_{record.cell_id}.png"
        pre = maker.prepare(path, "external")
        for key in maker.keys:
            target = int(np.argmax(maker.predict(pre, maker.predictor.models[key].module)))
            distances[maker.name(key)].append(q.peak_distance_to_center(maker.heatmap(key, pre, target)))
    for name, values in distances.items():
        mean_with_ci(ledger, "cric:xai_sample", name, "peak_distance_to_nucleus_center", values, groups)
    ledger.add_value(
        "cric:xai_sample",
        "baseline_centered",
        "peak_distance_to_nucleus_center",
        q.peak_distance_to_center(q.centered_gaussian()),
    )
    return sample


def overlay(pre: Any, heat: np.ndarray) -> np.ndarray:
    """Mistura a imagem de entrada com o mapa colorido."""
    colored = matplotlib.colormaps["viridis"](np.clip(heat, 0, 1))[:, :, :3]
    return np.asarray(0.5 * pre.model_input_rgb / 255.0 + 0.5 * colored)


def decimal(value: float) -> str:
    """Duas casas com vírgula decimal, como no texto do TCC."""
    return f"{value:.2f}".replace(".", ",")


def plate(maker: MapMaker, title: str | None, cells: list[tuple[str, Path, str, str]], filename: str) -> None:
    """Uma linha por célula: a imagem e o mapa Grad-CAM de cada rede sobre a classe que ela previu.

    Cada mapa é normalizado pelo seu mínimo e máximo, e a barra de cores mostra essa escala. Sem título,
    a figura vai para o texto, onde a legenda faz esse papel.
    """
    if not cells:
        return
    fig, axes = plt.subplots(len(cells), 4, figsize=(8, 2 * len(cells)), squeeze=False, layout="constrained")
    for i, (label, path, profile, caption) in enumerate(cells):
        pre = maker.prepare(path, profile)
        axes[i, 0].imshow(pre.original_square)
        axes[i, 0].set_ylabel(label, fontsize=9)
        axes[i, 0].set_title(caption, fontsize=10)
        for j, key in enumerate(maker.keys):
            probs = maker.predict(pre, maker.predictor.models[key].module)
            target = int(np.argmax(probs))
            name = DISPLAY_NAMES.get(maker.name(key), maker.name(key))
            axes[i, j + 1].imshow(overlay(pre, maker.heatmap(key, pre, target)))
            axes[i, j + 1].set_title(f"{name}\n{CLASS_NAMES[target]} ({decimal(probs[target])})", fontsize=10)
        for ax in axes[i]:
            ax.set_xticks([])
            ax.set_yticks([])
    bar = fig.colorbar(
        matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0, 1), cmap="viridis"),
        ax=axes[:, 1:].ravel().tolist(),
        location="bottom",
        shrink=0.6,
        aspect=40,
        ticks=[0, 1],
    )
    bar.set_label("Grad-CAM normalizado em cada mapa (0 = mínimo, 1 = máximo)", fontsize=9)
    bar.ax.tick_params(labelsize=9)
    if title:
        fig.suptitle(title, fontsize=10)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / filename, dpi=150)
    plt.close(fig)


def cric_plate_cells(cric: pd.DataFrame, mask: np.ndarray) -> pd.DataFrame:
    """Uma célula por imagem de origem, sorteada com semente fixa, e depois CRIC_PLATE_SIZE imagens.

    Recebe o quadro completo das predições do CRIC: a amostra de cric_sample() concentra as células
    HSIL em duas imagens, e a prancha mostraria a diferença entre duas imagens.
    """
    one_per_image = cric[mask].groupby("image_id").sample(1, random_state=SEED)
    chosen = one_per_image.sample(min(CRIC_PLATE_SIZE, len(one_per_image)), random_state=SEED)
    return chosen.sort_values(["image_id", "cell_id"])


def plates(
    maker: MapMaker,
    ledger: Ledger,
    concentration_by_cell: dict[str, dict[str, float]],
    cric: pd.DataFrame,
    primary_side: int,
) -> None:
    """Pranchas de casos escolhidos por regra fixa, sem seleção manual.

    No teste interno, em cada categoria entram as primeiras células por ordem de
    identificador; nas categorias de concentração, as de maior e menor valor
    médio entre os modelos, com desempate pelo identificador. No CRIC, `cric` é
    o quadro completo das predições, e cada prancha sorteia uma célula por
    imagem de origem (cric_plate_cells).
    """
    root = datasets_root()
    test = load_canonical("test")
    rows = {r.cell_id: r for r in load_split("test")}
    pred = test.predictions(STACKING)
    level = agreement_level(test.base_predictions())
    order = np.argsort(np.asarray(test.cell_ids, dtype=object))

    def pick(mask: np.ndarray) -> list[tuple[str, Path, str, str]]:
        chosen = [i for i in order if mask[i]][:PLATE_SIZE]
        return [
            (
                test.cell_ids[i],
                root / rows[test.cell_ids[i]].relative_path,
                test.origins[i],
                f"referência {CLASS_NAMES[test.y_true[i]]}\nsugestão {CLASS_NAMES[pred[i]]}",
            )
            for i in chosen
        ]

    y = test.y_true
    categories = {
        "hsil_correto": (y == HSIL) & (pred == HSIL),
        "hsil_sugerido_nilm": (y == HSIL) & (pred == NILM),
        "hsil_outros_erros": (y == HSIL) & (pred != HSIL) & (pred != NILM),
        "modelos_discordam": level < 3,
    }
    selections = {name: pick(mask) for name, mask in categories.items()}
    plate(
        maker,
        "Teste interno: HSIL com sugestão correta e HSIL sugerido como NILM",
        selections["hsil_correto"] + selections["hsil_sugerido_nilm"],
        "prancha_hsil_interno.png",
    )
    plate(
        maker,
        "Teste interno: demais erros em HSIL e células com discordância entre modelos",
        selections["hsil_outros_erros"] + selections["modelos_discordam"],
        "prancha_discordancia_interno.png",
    )

    ranked = sorted(concentration_by_cell.items(), key=lambda kv: (float(np.nanmean(list(kv[1].values()))), kv[0]))
    extremes = {
        "menor_concentracao_no_nucleo": ranked[:PLATE_SIZE],
        "maior_concentracao_no_nucleo": ranked[-PLATE_SIZE:],
    }
    cells = []
    for name, items in extremes.items():
        selections[name] = []
        for cell_id, values in items:
            entry = (
                cell_id,
                root / rows[cell_id].relative_path,
                "sipakmed",
                f"energia no núcleo {decimal(float(np.nanmean(list(values.values()))))}",
            )
            selections[name].append(entry)
            cells.append(entry)
    plate(
        maker,
        "SIPaKMeD (teste): menor e maior concentração do mapa no núcleo",
        cells,
        "prancha_concentracao_nucleo.png",
    )

    stacking_probs = cric[[f"{STACKING}_{c}" for c in CLASS_NAMES]].to_numpy()
    cric_pred = stacking_probs.argmax(axis=1)
    hsil = cric["bethesda"].to_numpy() == "HSIL"
    for name, mask, filename in (
        ("cric_hsil_correto", hsil & (cric_pred == HSIL), "prancha_hsil_cric_acerto.png"),
        ("cric_hsil_erro", hsil & (cric_pred != HSIL), "prancha_hsil_cric_erro.png"),
    ):
        selections[name] = []
        for record in cric_plate_cells(cric, mask).itertuples():
            index = int(np.flatnonzero(cric["cell_key"].to_numpy() == record.cell_key)[0])
            suggestion = int(cric_pred[index])
            entry = (
                str(record.cell_key),
                CRIC_OUTPUT / "crops" / str(primary_side) / f"{record.image_id}_{record.cell_id}.png",
                "external",
                f"Stacking\n{CLASS_NAMES[suggestion]} ({decimal(stacking_probs[index, suggestion])})",
            )
            selections[name].append(entry)
        plate(maker, None, selections[name], filename)
    ledger.tables["plates"] = {name: [c[0] for c in cells_] for name, cells_ in selections.items()}
    ledger.tables["plate_rule"] = (
        "teste interno: primeiras células por ordem de identificador em cada categoria; "
        "extremos de concentração pela média entre modelos; "
        f"CRIC: uma célula HSIL por imagem de origem, sorteada com semente {SEED}, "
        f"e {CRIC_PLATE_SIZE} imagens sorteadas com a mesma semente, a partir de todas as células HSIL"
    )


STAGES = ("sanity", "concentration", "removal", "cric", "plates")


def main() -> int:
    """Executa a etapa pedida e grava o registro correspondente."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=None)
    parser.add_argument("--primary-side", type=int, required=True)
    parser.add_argument("--stage", choices=STAGES, required=True)
    args = parser.parse_args()

    set_deterministic()
    maker = MapMaker(BatchPredictor(args.device))
    rows = load_split("test")
    ledger = Ledger(f"xai_{args.stage}")
    ledger.add_input(split_path("test"))
    ledger.parameters = {
        "seed": SEED,
        "n_boot": N_BOOT,
        "vit_sigma_for_metrics": 0.0,
        "removal_baseline": "desfoque gaussiano",
        "grid": 14,
    }
    if args.stage == "sanity":
        sample = stratified_sample(rows, 20)
        ledger.tables["sanity_sample"] = [r.cell_id for r in sample]
        sanity_check(maker, sample, ledger)
        spatial_agreement(maker, sample, ledger)
    elif args.stage == "concentration":
        per_cell = concentration(maker, rows, ledger)
        ledger.tables["nucleus_energy_by_cell"] = per_cell
    elif args.stage == "removal":
        sample = stratified_sample(rows, 40)
        ledger.tables["removal_sample"] = [r.cell_id for r in sample]
        removal_fidelity(maker, sample, ledger)
    elif args.stage == "cric":
        cric_peak_distance(maker, ledger, args.primary_side)
    else:
        from cervicalassist.evaluation.ledger import METRICS_DIR, read_ledger

        per_cell = read_ledger(METRICS_DIR / "xai_concentration.json")["tables"]["nucleus_energy_by_cell"]
        cric_all = pd.read_parquet(CRIC_OUTPUT / "predictions.parquet")
        plates(maker, ledger, per_cell, cric_all, args.primary_side)
    print("gravado em", ledger.write())
    return 0


if __name__ == "__main__":
    sys.exit(main())
