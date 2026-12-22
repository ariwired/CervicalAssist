"""Congela o protocolo da avaliação externa e grava o hash."""

from __future__ import annotations

import argparse
import hashlib
import sys
from datetime import date

import yaml

from cervicalassist.config.integrity import sha256_file
from cervicalassist.config.paths import REPO_ROOT
from cervicalassist.evaluation.cells import CLASSIFIERS
from cervicalassist.evaluation.ledger import METRICS_DIR, find_entry, git_commit, git_dirty, read_ledger
from cervicalassist.external.cric import dataset
from cervicalassist.external.cric.protocol import GUARDED_PATHS, PROTOCOL_HASH_PATH, PROTOCOL_PATH

MODEL_ARTIFACTS = (
    "results/models/resnet50_best.pth",
    "results/models/efficientnet_best.pth",
    "results/models/vit_best.pth",
    "models/stacking_logreg.joblib",
    "models/model_manifest.json",
    "configs/triage_policy.yaml",
    "data/splits/train_split.csv",
    "data/splits/val_split.csv",
    "data/splits/test_split.csv",
)


def images_digest() -> tuple[str, int]:
    """Resumo único das imagens do CRIC usadas na avaliação.

    É o SHA-256 da lista ordenada de linhas nome e hash de cada imagem citada
    no arquivo de classificação.
    """
    names = sorted({c.image_filename for c in dataset.load_cells()})
    lines = [f"{name}:{sha256_file(dataset.cric_root() / 'images' / name)}" for name in names]
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest(), len(names)


def main() -> int:
    """Escreve o YAML do protocolo; recusa se ele já existir ou se houver alteração não commitada."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--margin", type=float, default=0.05)
    parser.add_argument("--ethics-note", required=True)
    args = parser.parse_args()

    if PROTOCOL_HASH_PATH.exists():
        print("protocolo já congelado; não será regravado")
        return 1
    if git_dirty(REPO_ROOT, GUARDED_PATHS):
        print("há alterações não commitadas em", ", ".join(GUARDED_PATHS))
        return 1

    selection = read_ledger(METRICS_DIR / "validation_selection.json")
    design = read_ledger(METRICS_DIR / "external_design.json")
    comparator = selection["tables"]["h1_comparator"]
    digest, n_images = images_digest()

    protocol = {
        "title": "Protocolo da avaliação externa no CRIC Cervix",
        "frozen_on": date.today().isoformat(),
        "code_commit": git_commit(),
        "ethics": args.ethics_note,
        "dataset": {
            "name": "CRIC Cervix Cell Classification",
            "source": "figshare, coleção 10.6084/m9.figshare.c.4960286.v2, licença CC BY 4.0",
            "files": {
                "classifications.csv": sha256_file(dataset.cric_root() / "classifications.csv"),
                "classifications.json": sha256_file(dataset.cric_root() / "classifications.json"),
                "images_digest": digest,
                "n_images": n_images,
            },
            "unit": "célula",
            "group": "imagem (image_id)",
            "primary_classes": {"Negative for intraepithelial lesion": "NILM", "LSIL": "LSIL", "HSIL": "HSIL"},
            "secondary_classes": ["ASC-US", "ASC-H", "SCC"],
        },
        "artifacts": {path: sha256_file(REPO_ROOT / path) for path in MODEL_ARTIFACTS},
        "class_order": ["HSIL", "LSIL", "NILM"],
        "classifiers": list(CLASSIFIERS),
        "meta_model": {
            "primary": "regressão logística (C=0,01, class_weight balanced, random_state 42, max_iter 2000)",
            "criterion": "critério de projeto: a explicação local do stacking precisa ser aditiva e exata "
            "(coeficiente × entrada), o que só o modelo linear oferece; a escolha não se baseia em desempenho",
            "sensitivity": ["RandomForest", "GradientBoosting"],
        },
        "cropping": {
            "windows": design["tables"]["crop_windows"],
            "procedure": "janela quadrada centrada no núcleo que reproduz, em mediana, a razão núcleo/recorte das "
            "células NILM do SIPaKMeD no treino canônico, com o diâmetro de núcleo NILM do CRIC medido por "
            "limiarização em amostra de 50 células; arredondada para múltiplo de 10 px",
            "nucleus_to_crop_ratio_median": find_entry(
                design, "train", "sipakmed:NILM", "nucleus_to_crop_ratio_median"
            )["value"],
            "cric_nucleus_diameter_median_px": find_entry(design, "cric", "NILM", "nucleus_diameter_px_median")[
                "value"
            ],
            "border": "reflexão sem repetição da borda; análise de sensibilidade excluindo células com reflexão",
            "overlap": "células com janelas sobrepostas são mantidas",
        },
        "preprocessing": {
            "primary_profile": "external",
            "primary_clahe_clip_limit": 2.0,
            "sensitivity_profile": "herlev",
            "sensitivity_clahe_clip_limit": 1.0,
        },
        "frozen_from_validation": {
            "h1_comparator": comparator,
            "h1_comparator_rule": selection["parameters"]["comparator_rule"],
            "triage_hsil_threshold": find_entry(selection, "val", "stacking", "triage_hsil_threshold")["value"],
            "triage_entropy_threshold": find_entry(selection, "val", "stacking", "triage_entropy_threshold")["value"],
            "temperatures": {c: find_entry(selection, "val", c, "temperature")["value"] for c in CLASSIFIERS},
        },
        "hypotheses": {
            "h1": {
                "statement": "o stacking é não inferior ao comparador em sensibilidade para HSIL no CRIC",
                "primary_metric": "sensibilidade (recall) para HSIL",
                "margin": args.margin,
                "margin_rationale": "diferença considerada pequena para um sistema de apoio cuja saída é revisada "
                "por humano",
                "rule": "não inferior se o limite inferior do IC unilateral de 95% da diferença pareada "
                "(stacking − comparador), por bootstrap agrupado por imagem, for maior que −margem; "
                "superioridade relatada se o limite for maior que zero",
            },
            "h2": {
                "statement": "o desempenho cai do teste interno para o CRIC",
                "metrics": ["sensitivity_HSIL", "f1_macro", "balanced_accuracy"],
                "internal_sets": ["test:herlev", "test"],
                "rule": "confirmada para um classificador e métrica se o IC de 95% da diferença (interno − externo), "
                "por bootstrap independente nos dois conjuntos, excluir zero com sinal positivo",
            },
        },
        "statistics": {
            "n_boot": 10000,
            "seed": 20261116,
            "second_seed": 20261117,
            "internal_seed_for_h2": 20261118,
            "ci_level": 0.95,
            "ci_method": "bootstrap agrupado por imagem, percentil; BCa relatado quando disponível",
            "multiple_comparisons": "Holm dentro de cada família de seis pares, alfa 0,05 bilateral",
            "paired_tests": "McNemar exato e McNemar para dados agrupados (Durkalski); a decisão usa o agrupado",
            "seed_stability_tolerance": 0.005,
        },
        "power": {
            "icc_correctness_internal_hsil": find_entry(design, "test:hsil", "stacking", "icc_correctness")["value"],
            "n_hsil_cells": find_entry(design, "cric:hsil", "all", "n_cells")["value"],
            "n_hsil_images": find_entry(design, "cric:hsil", "all", "n_cells")["n_groups"],
            "design_effect": find_entry(design, "cric:hsil", "stacking", "design_effect")["value"],
            "expected_ci_half_width_recall": find_entry(
                design, "cric:hsil", "stacking", "expected_ci_half_width_recall"
            )["value"],
            "min_true_difference_for_80_power": find_entry(
                design, "cric:hsil", f"stacking-vs-{comparator}", "min_true_difference_for_80_power"
            )["value"],
        },
        "secondary_analyses": [
            "métricas por classe, agregadas, binária anormal versus NILM, discriminação, calibração e concordância",
            "predição seletiva e política de triagem",
            "ASC-H e SCC: proporção prevista como HSIL e como anormal; ASC-US: proporção prevista como LSIL e anormal",
            "análise exploratória por imagem: risco = máximo de P(HSIL); rótulo = alguma célula HSIL ou SCC "
            "(alternativa: alguma célula anormal)",
        ],
        "sensitivity_analyses": [
            "perfil CLAHE 1,0",
            "janelas de recorte × 0,75 e × 1,5",
            "exclusão das células cuja janela usa reflexão",
            "meta-modelos RandomForest e GradientBoosting",
            "calibração por temperatura ajustada na validação, sem aplicar às entradas do stacking",
        ],
        "exclusions": "apenas falhas de leitura ou de recorte, registradas com motivo; nenhuma exclusão após a "
        "inferência",
    }
    with open(PROTOCOL_PATH, "w", encoding="utf-8", newline="\n") as f:
        yaml.safe_dump(protocol, f, allow_unicode=True, sort_keys=False, width=110)
    with open(PROTOCOL_HASH_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"{sha256_file(PROTOCOL_PATH)}  {PROTOCOL_PATH.name}\n")
    print("protocolo congelado:", sha256_file(PROTOCOL_PATH))
    return 0


if __name__ == "__main__":
    sys.exit(main())
