"""Gera reports/RESULTADOS_TCC.md e as figuras a partir dos registros de outputs/metrics.

Cada número sai com uma marca que o liga ao registro de origem, conferida por verify_results.py.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import yaml

from cervicalassist.config.paths import REPO_ROOT
from cervicalassist.evaluation.reporting import Ledgers, count, pct, pp, pvalue, ratio, with_ci

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPORT = REPO_ROOT / "reports" / "RESULTADOS_TCC.md"
FIGURES = REPO_ROOT / "outputs" / "figures" / "results"
CLASSIFIERS = ("resnet50", "efficientnet", "vit", "stacking")
NAMES = {"resnet50": "ResNet50", "efficientnet": "EfficientNet-B0", "vit": "ViT-B/16", "stacking": "Stacking"}
COLORS = {"resnet50": "#2a78d6", "efficientnet": "#eb6834", "vit": "#1baf7a", "stacking": "#6250d6"}
INK = "#0b0b0b"
MUTED = "#52514e"
GRID = "#d9d8d4"
CLASSES = ("HSIL", "LSIL", "NILM")
ORIGIN_NAMES = {"test:sipakmed": "SIPaKMeD", "test:herlev": "Herlev", "test": "Agregado", "cric": "CRIC"}
PAIR_ORDER = (
    ("resnet50", "efficientnet"),
    ("resnet50", "vit"),
    ("resnet50", "stacking"),
    ("efficientnet", "vit"),
    ("efficientnet", "stacking"),
    ("vit", "stacking"),
)


def yes_no(L: Ledgers, ledger: str, dataset: str, classifier: str, metric: str) -> str:
    """Escreve um indicador do registro como sim ou não, com a marca de conferência."""
    value = L.value(ledger, dataset, classifier, metric)
    if value is None:
        return "—"
    text = "sim" if value else "não"
    return f"{text} <!-- check {ledger}|{dataset}|{classifier}|{metric}|{text} -->"


class Doc:
    """Relatório em Markdown montado por partes, com os registros usados em cada seção."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.sources: dict[str, set[str]] = {}
        self.section = ""

    def h(self, level: int, text: str) -> None:
        """Acrescenta um título; o de nível 2 abre uma nova seção."""
        self.section = text if level == 2 else self.section
        self.lines += ["", "#" * level + " " + text, ""]

    def p(self, text: str) -> None:
        """Acrescenta um parágrafo."""
        self.lines += [text, ""]

    def bullets(self, items: list[str]) -> None:
        """Acrescenta uma lista."""
        self.lines += [f"- {i}" for i in items] + [""]

    def table(self, header: list[str], rows: list[list[str]]) -> None:
        """Acrescenta uma tabela."""
        self.lines.append("| " + " | ".join(header) + " |")
        self.lines.append("|" + "|".join("---" for _ in header) + "|")
        self.lines += ["| " + " | ".join(r) + " |" for r in rows]
        self.lines.append("")

    def image(self, alt: str, path: Path) -> None:
        """Acrescenta uma figura com caminho relativo ao relatório."""
        self.lines += [f"![{alt}]({Path('..') / path.relative_to(REPO_ROOT)})".replace("\\", "/"), ""]

    def source(self, *ledgers: str) -> None:
        """Associa registros à seção atual."""
        self.sources.setdefault(self.section, set()).update(ledgers)


def style(ax: Any) -> None:
    """Aplica o estilo comum aos eixos."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig: Any, name: str) -> Path:
    """Grava a figura em PNG e devolve o caminho."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / name
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def confusion_figure(L: Ledgers, ledger: str, datasets: list[str], name: str) -> Path | None:
    """Matrizes de confusão dos quatro classificadores, uma linha por conjunto."""
    available = [d for d in datasets if L.table(ledger, f"{d}|stacking|confusion") is not None]
    if not available:
        return None
    fig, axes = plt.subplots(len(available), 4, figsize=(11, 2.9 * len(available)), squeeze=False)
    for i, dataset in enumerate(available):
        for j, clf in enumerate(CLASSIFIERS):
            cm = np.asarray(L.table(ledger, f"{dataset}|{clf}|confusion"), dtype=float)
            rows = cm.sum(axis=1, keepdims=True)
            norm = np.divide(cm, rows, out=np.zeros_like(cm), where=rows > 0)
            ax = axes[i, j]
            ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
            for r in range(3):
                for c in range(3):
                    ax.text(
                        c,
                        r,
                        f"{int(cm[r, c])}\n{pct(norm[r, c]) if rows[r, 0] else '—'}",
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="white" if norm[r, c] > 0.55 else INK,
                    )
            ax.set_xticks(range(3), CLASSES, fontsize=8)
            ax.set_yticks(range(3), CLASSES, fontsize=8)
            ax.set_title(f"{NAMES[clf]} — {ORIGIN_NAMES.get(dataset, dataset)}", fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel("Referência", fontsize=8, color=MUTED)
            ax.set_xlabel("Sugestão", fontsize=8, color=MUTED)
    fig.tight_layout()
    return save(fig, name)


def reliability_figure(L: Ledgers, ledger: str, dataset: str, name: str) -> Path | None:
    """Curvas de confiabilidade dos classificadores num conjunto."""
    curves = {c: L.table(ledger, f"{dataset}|{c}|reliability") for c in CLASSIFIERS}
    if any(v is None for v in curves.values()):
        return None
    fig, ax = plt.subplots(figsize=(5, 4.4))
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--", label="Calibração perfeita")
    for clf, curve in curves.items():
        conf = np.asarray(curve["mean_confidence"], dtype=float)
        acc = np.asarray(curve["accuracy"], dtype=float)
        ok = ~np.isnan(conf) & ~np.isnan(acc)
        ax.plot(conf[ok], acc[ok], color=COLORS[clf], linewidth=2, marker="o", markersize=4, label=NAMES[clf])
    style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_xlabel("Confiança média da classe sugerida", fontsize=8, color=MUTED)
    ax.set_ylabel("Proporção de acertos", fontsize=8, color=MUTED)
    ax.set_title(f"Diagrama de confiabilidade — {ORIGIN_NAMES.get(dataset, dataset)}", fontsize=9, color=INK)
    ax.legend(fontsize=7, frameon=False)
    return save(fig, name)


def risk_coverage_figure(L: Ledgers, items: list[tuple[str, str, str]], name: str) -> Path | None:
    """Curvas de risco e cobertura do stacking, ordenado pela entropia."""
    available = [(lg, d, lbl) for lg, d, lbl in items if L.table(lg, f"{d}|stacking|risk_coverage_entropy")]
    if not available:
        return None
    fig, ax = plt.subplots(figsize=(5.2, 4))
    for (ledger, dataset, label), color in zip(available, ("#2a78d6", "#eb6834"), strict=False):
        curve = L.table(ledger, f"{dataset}|stacking|risk_coverage_entropy")
        ax.plot(curve["coverage"], curve["risk"], color=color, linewidth=2, label=label)
    style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_xlabel("Cobertura (fração de células com sugestão aceita)", fontsize=8, color=MUTED)
    ax.set_ylabel("Taxa de erro do stacking", fontsize=8, color=MUTED)
    ax.set_title("Cobertura-risco ordenando pela entropia do ensemble", fontsize=9, color=INK)
    ax.legend(fontsize=7, frameon=False)
    return save(fig, name)


def interval_figure(
    rows: list[tuple[str, str, dict[str, Any]]], title: str, xlabel: str, name: str, margin: float | None = None
) -> Path | None:
    """Estimativas com intervalo de confiança e, se houver, a margem de não inferioridade."""
    rows = [r for r in rows if r[2] is not None and r[2].get("value") is not None]
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 0.45 * len(rows) + 1.3))
    for i, (_label, clf, e) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([e["ci_low"] * 100, e["ci_high"] * 100], [y, y], color=COLORS.get(clf, MUTED), linewidth=2)
        ax.plot(e["value"] * 100, y, "o", color=COLORS.get(clf, MUTED), markersize=7, markeredgecolor="white")
    ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)], fontsize=8)
    ax.axvline(0, color=MUTED, linewidth=1)
    if margin is not None:
        ax.axvline(-margin * 100, color="#e34948", linewidth=1, linestyle="--")
        ax.text(-margin * 100, len(rows) - 0.4, " margem", color="#e34948", fontsize=7, va="bottom")
    style(ax)
    ax.set_xlabel(xlabel, fontsize=8, color=MUTED)
    ax.set_title(title, fontsize=9, color=INK)
    return save(fig, name)


def protocol() -> dict[str, Any]:
    """Protocolo da avaliação externa, ou vazio se ainda não existir."""
    path = REPO_ROOT / "configs" / "protocol_cric.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else {}


def metric_table(doc: Doc, L: Ledgers, ledger: str, datasets: list[str], metrics: list[tuple[str, str, Any]]) -> None:
    """Tabela de métricas por conjunto e classificador."""
    header = ["Conjunto", "Classificador"] + [m[1] for m in metrics]
    rows = []
    for dataset in datasets:
        for clf in CLASSIFIERS:
            row = [ORIGIN_NAMES.get(dataset, dataset), NAMES[clf]]
            for metric, _, fmt in metrics:
                row.append(with_ci(L.entry(ledger, dataset, clf, metric), fmt))
            rows.append(row)
    doc.table(header, rows)


MAIN_METRICS = [
    ("sensitivity_HSIL", "Sensibilidade HSIL", pct),
    ("hsil_to_nilm_rate", "HSIL→NILM", pct),
    ("balanced_accuracy", "Acurácia balanceada", pct),
    ("f1_macro", "F1 macro", pct),
    ("accuracy", "Acurácia", pct),
]
AGREEMENT_METRICS = [
    ("kappa", "κ de Cohen", ratio),
    ("kappa_quadratic", "κ ponderado quadrático", ratio),
    ("mcc", "MCC", ratio),
    ("auroc_macro", "AUROC macro", ratio),
    ("auroc_HSIL", "AUROC HSIL", ratio),
]
CALIBRATION_METRICS = [
    ("brier", "Brier", ratio),
    ("ece_equal_width", "ECE (faixas iguais)", ratio),
    ("ece_equal_frequency", "ECE (frequência igual)", ratio),
    ("ece_equal_width_temperature_scaled", "ECE após temperatura", ratio),
]
BINARY_METRICS = [
    ("binary_sensitivity", "Sensibilidade anormal", pct),
    ("binary_specificity", "Especificidade anormal", pct),
    ("auroc_abnormal", "AUROC anormal", ratio),
    ("pabak", "PABAK", ratio),
    ("prevalence_index", "Índice de prevalência", ratio),
    ("bias_index", "Índice de viés", ratio),
]


def per_class_table(doc: Doc, L: Ledgers, ledger: str, dataset: str) -> None:
    """Tabela de métricas por classe num conjunto."""
    rows = []
    for clf in CLASSIFIERS:
        for label in CLASSES:
            if L.value(ledger, dataset, clf, f"sensitivity_{label}") is None:
                continue
            rows.append(
                [NAMES[clf], label]
                + [
                    with_ci(L.entry(ledger, dataset, clf, f"{m}_{label}"))
                    for m in ("sensitivity", "specificity", "ppv", "npv", "f1")
                ]
            )
    doc.table(["Classificador", "Classe", "Sensibilidade", "Especificidade", "VPP", "VPN", "F1"], rows)


def pair_table(doc: Doc, L: Ledgers, ledger: str, dataset: str, scope: str) -> None:
    """Comparações pareadas entre classificadores: McNemar, teste agrupado e correção de Holm."""
    rows = []
    for a, b in PAIR_ORDER:
        label = f"{a}-vs-{b}"
        exact = L.entry(ledger, dataset, label, f"mcnemar_exact_{scope}_p")
        if exact is None:
            continue
        diff_metric = "diff_sensitivity_HSIL" if scope == "hsil" else "diff_accuracy"
        rows.append(
            [
                f"{NAMES[a]} × {NAMES[b]}",
                with_ci(L.entry(ledger, dataset, label, diff_metric), pp),
                f"{count(exact['extra'].get('only_first'))} / {count(exact['extra'].get('only_second'))}",
                pvalue(exact["value"]),
                pvalue(L.value(ledger, dataset, label, f"mcnemar_exact_{scope}_p_holm")),
                pvalue(L.value(ledger, dataset, label, f"mcnemar_clustered_{scope}_p")),
                pvalue(L.value(ledger, dataset, label, f"mcnemar_clustered_{scope}_p_holm")),
            ]
        )
    doc.table(
        [
            "Par (primeiro × segundo)",
            "Diferença (primeiro − segundo)",
            "Só o primeiro acerta / só o segundo",
            "McNemar exato",
            "Exato, Holm",
            "McNemar agrupado",
            "Agrupado, Holm",
        ],
        rows,
    )


def evaluation_block(doc: Doc, L: Ledgers, ledger: str, datasets: list[str], label: str) -> None:
    """Bloco comum às avaliações interna e externa: desempenho, comparações e calibração."""
    doc.h(3, "Desempenho por classificador")
    metric_table(doc, L, ledger, datasets, MAIN_METRICS)
    doc.h(3, "Concordância e discriminação")
    metric_table(doc, L, ledger, datasets, AGREEMENT_METRICS)
    doc.h(3, "Métricas por classe")
    for dataset in datasets:
        doc.p(f"{ORIGIN_NAMES.get(dataset, dataset)}:")
        per_class_table(doc, L, ledger, dataset)
    doc.h(3, "Análise binária: anormal (LSIL ou HSIL) versus NILM")
    metric_table(doc, L, ledger, [d for d in datasets if d != "test:sipakmed"] or datasets, BINARY_METRICS)
    doc.h(3, "Calibração")
    metric_table(doc, L, ledger, datasets, CALIBRATION_METRICS)
    doc.h(3, "Concordância entre classificadores")
    dataset = datasets[-1]
    rows = []
    for a, b in PAIR_ORDER:
        e = L.entry(ledger, dataset, f"{a}~{b}", "kappa_between_classifiers")
        o = L.entry(ledger, dataset, f"{a}~{b}", "observed_agreement")
        if e:
            rows.append([f"{NAMES[a]} × {NAMES[b]}", with_ci(e, ratio), with_ci(o)])
    doc.table(["Par", "κ de Cohen", "Concordância observada"], rows)
    doc.p(
        f"κ de Fleiss entre os três modelos-base ({label}): {with_ci(L.entry(ledger, dataset, 'base_models', 'fleiss_kappa'), ratio)}."
    )
    doc.h(3, "Comparações pareadas")
    for dataset in [d for d in datasets if d != "test:sipakmed"]:
        doc.p(f"Acurácia por célula — {ORIGIN_NAMES.get(dataset, dataset)}:")
        pair_table(doc, L, ledger, dataset, "accuracy")
        doc.p(f"Sensibilidade para HSIL (restrito às células HSIL) — {ORIGIN_NAMES.get(dataset, dataset)}:")
        pair_table(doc, L, ledger, dataset, "hsil")
    doc.p(
        "A decisão usa o McNemar para dados agrupados com correção de Holm dentro de cada família de seis pares; "
        "o teste exato não agrupado aparece para comparação com a iniciação científica."
    )
    doc.source(ledger)


MODEL2_SETS = {"test:all": "Agregado", "test:sipakmed": "SIPaKMeD", "test:herlev": "Herlev", "test:cric": "CRIC"}
MODEL2_NAMES = {
    "model2": "Modelo 2",
    "model1_stacking": "Stacking (modelo 1)",
    "model1_efficientnet": "EfficientNet-B0 (modelo 1)",
}
MODEL2_METRICS = [
    ("sensitivity_HSIL", "Sensibilidade HSIL", pct),
    ("hsil_to_nilm_rate", "HSIL→NILM", pct),
    ("sensitivity_NILM", "Sensibilidade NILM", pct),
    ("balanced_accuracy", "Acurácia balanceada", pct),
    ("f1_macro", "F1 macro", pct),
    ("auprc_HSIL", "AUPRC HSIL", ratio),
    ("auprc_abnormal", "AUPRC anormal", ratio),
]
MODEL2_THRESHOLD_METRICS = [
    ("sensitivity_HSIL", "Sensibilidade HSIL", pct),
    ("hsil_to_nilm_rate", "HSIL→NILM", pct),
    ("sensitivity_NILM", "Sensibilidade NILM", pct),
    ("binary_sensitivity", "Sensibilidade anormal", pct),
    ("binary_specificity", "Especificidade anormal", pct),
]
MODEL2_DIFFS = [
    ("diff_sensitivity_HSIL", "Δ sensibilidade HSIL", pp),
    ("diff_hsil_to_nilm_rate", "Δ HSIL→NILM", pp),
    ("diff_balanced_accuracy", "Δ acurácia balanceada", pp),
    ("diff_auprc_HSIL", "Δ AUPRC HSIL", ratio),
    ("diff_auprc_abnormal", "Δ AUPRC anormal", ratio),
]
PROBE_PAIRS = {
    "val:lsil+nilm:herlev-vs-sipakmed": "Herlev × SIPaKMeD",
    "val:lsil+nilm:herlev-vs-cric": "Herlev × CRIC",
    "val:lsil+nilm:cric-vs-sipakmed": "CRIC × SIPaKMeD",
}
ARMS = {
    "A_manual": "A: recorte manual",
    "B1_yolo": "B1: YOLO e recortes",
    "B2_cellpose": "B2: Cellpose e recortes",
    "C_full": "C: campo inteiro",
}
CRIC_ARMS = {
    "A_cric_annotated_max": "A: núcleos anotados, máximo",
    "A_cric_annotated_mean": "A: núcleos anotados, média",
    "B_yolo_max": "B1: YOLO, máximo",
    "B_yolo_mean": "B1: YOLO, média",
    "B_cellpose_max": "B2: Cellpose, máximo",
    "B_cellpose_mean": "B2: Cellpose, média",
    "C_full": "C: campo inteiro",
}


def number(value: float | None) -> str:
    """Contagem inteira quando o valor é inteiro; senão, razão com três casas."""
    if value is None:
        return "—"
    return count(value) if float(value).is_integer() else ratio(value)


def model2_block(doc: Doc, L: Ledgers) -> None:
    """Seções do modelo 2: dados, treino, resultados e sonda de origem."""
    doc.h(3, "Modelo 2: dados")
    if L.has("model2_splits"):
        s = "model2_splits"
        rows = []
        for split, split_name in (("train", "Treino"), ("val", "Validação"), ("test", "Teste")):
            for origin, origin_name in (("sipakmed", "SIPaKMeD"), ("herlev", "Herlev"), ("cric", "CRIC")):
                cells = L.entry(s, split, origin, "n_cells")
                rows.append(
                    [split_name, origin_name, number(cells["value"] if cells else None)]
                    + [number(L.value(s, split, origin, f"n_cells_{c}")) for c in CLASSES]
                    + [number(cells.get("n_groups") if cells else None)]
                    + [number(L.value(s, split, origin, "n_groups_with_HSIL"))]
                )
        doc.table(
            ["Partição", "Base", "Células", "HSIL", "LSIL", "NILM", "Imagens de origem", "Imagens com HSIL"], rows
        )
        doc.p(
            "Grupos (imagens de origem) presentes em mais de uma partição: "
            f"{number(L.value(s, 'all', 'all', 'groups_in_more_than_one_split'))}, o do Herlev já registrado na auditoria. "
            "O CRIC foi dividido por imagem; nenhuma base informa a paciente."
        )
        doc.source(s)

    if L.has("model2_validation_selection"):
        v = "model2_validation_selection"
        rows = []
        for clf, dataset in (
            ("model2", "val"),
            ("model1_stacking", "val:canonical"),
            ("model1_efficientnet", "val:canonical"),
        ):
            rows.append(
                [
                    MODEL2_NAMES[clf],
                    ratio(L.value(v, dataset, clf, "temperature")),
                    ratio(L.value(v, dataset, clf, "hsil_threshold")),
                    pct(L.value(v, dataset, clf, "sensitivity_HSIL_at_threshold")),
                ]
            )
        doc.h(3, "Modelo 2: escolhas na validação")
        doc.table(["Classificador", "Temperatura", "Limiar de HSIL", "Sensibilidade HSIL na validação"], rows)
        doc.p(
            "O modelo 2 usa a validação das três bases; o modelo 1, a validação canônica (SIPaKMeD e Herlev). "
            "O limiar é o maior com sensibilidade para HSIL de pelo menos 90% na validação."
        )
        doc.source(v)

    if L.has("model2_test"):
        t = "model2_test"
        doc.h(3, "Modelo 2: teste por base de origem")
        header = ["Conjunto", "Classificador"] + [m[1] for m in MODEL2_METRICS]
        rows = []
        for dataset, dataset_name in MODEL2_SETS.items():
            for clf, clf_name in MODEL2_NAMES.items():
                rows.append(
                    [dataset_name, clf_name] + [with_ci(L.entry(t, dataset, clf, m), f) for m, _, f in MODEL2_METRICS]
                )
        doc.table(header, rows)
        doc.p(
            "Sugestão pela classe de maior probabilidade. O teste do CRIC é do mesmo domínio do treino do modelo 2 "
            "e externo para o modelo 1; a comparação entre os dois no CRIC não é entre avaliações equivalentes."
        )

        doc.h(3, "Modelo 2: com o limiar de HSIL escolhido na validação")
        header = ["Conjunto", "Classificador"] + [m[1] for m in MODEL2_THRESHOLD_METRICS]
        rows = []
        for dataset, dataset_name in MODEL2_SETS.items():
            if dataset == "test:sipakmed":
                continue
            for clf, clf_name in MODEL2_NAMES.items():
                rows.append(
                    [dataset_name, clf_name]
                    + [with_ci(L.entry(t, dataset, f"{clf}@threshold", m), f) for m, _, f in MODEL2_THRESHOLD_METRICS]
                )
        doc.table(header, rows)

        doc.h(3, "Modelo 2: diferenças pareadas")
        header = ["Conjunto", "Comparação"] + [m[1] for m in MODEL2_DIFFS]
        rows = []
        for dataset, dataset_name in MODEL2_SETS.items():
            for other in ("model1_stacking", "model1_efficientnet"):
                rows.append(
                    [dataset_name, f"Modelo 2 − {MODEL2_NAMES[other]}"]
                    + [with_ci(L.entry(t, dataset, f"model2-minus-{other}", m), f) for m, _, f in MODEL2_DIFFS]
                )
        doc.table(header, rows)
        doc.p("Diferenças pareadas nas mesmas células, com IC 95% por bootstrap agrupado por imagem de origem.")
        doc.source(t)

    if L.has("model2_origin_probe"):
        o = "model2_origin_probe"
        doc.h(3, "Modelo 2: teste de atalho de origem")
        rows = [
            [pair_name] + [with_ci(L.entry(o, pair, clf, "auroc_origin"), ratio) for clf in MODEL2_NAMES]
            for pair, pair_name in PROBE_PAIRS.items()
        ]
        doc.table(["Par de bases", *MODEL2_NAMES.values()], rows)
        doc.p(
            "AUROC de uma regressão logística que prevê a base a partir das probabilidades do classificador, "
            "nas células LSIL e NILM da validação, com validação cruzada agrupada. Acaso: 0,500."
        )
        doc.source(o)


def fullfield_block(doc: Doc, L: Ledgers) -> None:
    """Seções do campo inteiro: dados, resultados por braço e detecção."""
    if L.has("fullfield_data"):
        d = "fullfield_data"
        doc.h(3, "Campo inteiro: dados")
        rows = [
            [
                name,
                number(L.value(d, split, "sipakmed", "n_images")),
                number(L.value(d, split, "sipakmed", "n_images_abnormal")),
                number(L.value(d, split, "sipakmed", "n_annotated_cells")),
            ]
            for split, name in (("train", "Treino"), ("val", "Validação"), ("test", "Teste"))
        ]
        doc.table(["Partição do SIPaKMeD", "Imagens de campo", "Imagens anormais", "Células anotadas"], rows)
        doc.p(
            f"CRIC: {number(L.value(d, 'cric', 'cric', 'n_images'))} imagens, "
            f"{number(L.value(d, 'cric', 'cric', 'n_images_abnormal'))} com alguma célula não NILM e "
            f"{number(L.value(d, 'cric', 'cric', 'n_images_lsil_plus'))} com alguma célula LSIL, HSIL ou SCC."
        )
        doc.source(d)

    if L.has("fullfield_test"):
        t = "fullfield_test"
        doc.h(3, "Campo inteiro: teste do SIPaKMeD (anormal versus NILM por imagem de campo)")
        rows = []
        for agg, agg_name in (("test:max", "Máximo"), ("test:mean", "Média")):
            for arm, arm_name in ARMS.items():
                rows.append(
                    [
                        agg_name,
                        arm_name,
                        with_ci(L.entry(t, agg, arm, "auprc_field"), ratio),
                        with_ci(L.entry(t, agg, arm, "auroc_field"), ratio),
                        with_ci(L.entry(t, agg, arm, "sensitivity_field")),
                        with_ci(L.entry(t, agg, arm, "specificity_field")),
                        number(L.value(t, agg, arm, "fields_without_cells")),
                        number(L.value(t, agg, arm, "cells_per_field_median")),
                    ]
                )
        doc.table(
            [
                "Agregação",
                "Braço",
                "AUPRC",
                "AUROC",
                "Sensibilidade",
                "Especificidade",
                "Campos sem células",
                "Células por campo (mediana)",
            ],
            rows,
        )
        doc.p(
            "Sensibilidade e especificidade no limiar escolhido na validação (sensibilidade de pelo menos 90%). "
            "No braço C, a agregação não se aplica e o valor se repete."
        )
        rows = []
        for agg, agg_name in (("test:max", "Máximo"), ("test:mean", "Média")):
            for pair in (
                "B1_yolo-minus-A_manual",
                "B2_cellpose-minus-A_manual",
                "C_full-minus-A_manual",
                "C_full-minus-B1_yolo",
                "C_full-minus-B2_cellpose",
            ):
                a, b = pair.split("-minus-")
                rows.append(
                    [agg_name, f"{ARMS[a]} − {ARMS[b]}", with_ci(L.entry(t, agg, pair, "diff_auprc_field"), ratio)]
                )
        doc.table(["Agregação", "Comparação", "Δ AUPRC"], rows)
        rows = []
        for det, det_name in (("yolo", "YOLO"), ("cellpose", "Cellpose")):
            rows.append(
                [
                    det_name,
                    with_ci(L.entry(t, "test:cells", det, "detection_recall_iou50")),
                    number(L.value(t, "test:cells", det, "detections_total")),
                    ratio(L.value(t, f"test:cells_found_by_{det}", "manual", "auprc_cell")),
                    ratio(L.value(t, f"test:cells_found_by_{det}", det, "auprc_cell")),
                ]
            )
        doc.table(
            [
                "Detector",
                "Células anotadas encontradas (`IoU ≥ 0.5`)",
                "Detecções",
                "AUPRC por célula, recorte manual",
                "AUPRC por célula, recorte do detector",
            ],
            rows,
        )
        doc.p(
            "AUPRC por célula nas células anotadas que o detector encontrou. "
            f"AUPRC por célula em todos os recortes manuais: {ratio(L.value(t, 'test:cells', 'manual', 'auprc_cell'))}."
        )
        doc.source(t)

    if L.has("fullfield_cric"):
        c = "fullfield_cric"
        doc.h(3, "Campo inteiro: CRIC (exploratório)")
        rows = [
            [
                name,
                with_ci(L.entry(c, "cric:abnormal", arm, "auroc_field"), ratio),
                with_ci(L.entry(c, "cric:abnormal", arm, "auprc_field"), ratio),
                with_ci(L.entry(c, "cric:has_lsil_plus", arm, "auroc_field"), ratio),
                with_ci(L.entry(c, "cric:has_lsil_plus", arm, "auprc_field"), ratio),
            ]
            for arm, name in CRIC_ARMS.items()
        ]
        doc.table(["Braço", "AUROC anormal", "AUPRC anormal", "AUROC LSIL+", "AUPRC LSIL+"], rows)
        doc.p(
            "Anormal: alguma célula não NILM no campo; prevalência "
            f"{pct(L.value(c, 'cric:abnormal', 'all', 'prevalence'))}. LSIL+: alguma célula LSIL, HSIL ou SCC; "
            f"prevalência {pct(L.value(c, 'cric:has_lsil_plus', 'all', 'prevalence'))}. "
            "Nenhum modelo deste experimento usou o CRIC no treino."
        )
        rows = [
            [
                name,
                with_ci(L.entry(c, "cric:nuclei:all", det, "nucleus_coverage")),
                with_ci(L.entry(c, "cric:nuclei:abnormal", det, "nucleus_coverage")),
            ]
            for det, name in (("yolo", "YOLO"), ("cellpose", "Cellpose"))
        ]
        doc.table(["Detector", "Núcleos anotados cobertos", "Núcleos anormais cobertos"], rows)
        doc.source(c)


def build(L: Ledgers) -> str:
    """Monta o relatório completo com os registros disponíveis."""
    doc = Doc()
    proto = protocol()
    doc.lines += ["# Resultados do CervicalAssist", ""]
    doc.p(
        "Documento gerado a partir dos artefatos numéricos do projeto. Proporções em porcentagem com duas casas, "
        "κ e AUROC com três casas, p-valores com três casas. Intervalos de confiança de 95% por bootstrap agrupado "
        "por imagem de origem, salvo indicação."
    )

    doc.h(2, "Identificação da versão avaliada")
    sel = L.data.get("validation_selection", {})
    ext = L.data.get("external_cric", {})
    items = [
        "Geração canônica: `ic-1092`, reproduzida a partir dos checkpoints (ver auditoria).",
        "Versão do modelo: `ic-baseline-v1`.",
        f"Commit das escolhas na validação: `{sel.get('commit', '')[:12]}`.",
    ]
    if proto:
        items.append(
            f"Protocolo externo congelado em {_date(proto['frozen_on'])}, commit de código `{proto['code_commit'][:12]}`."
        )
        for path, digest in proto["artifacts"].items():
            items.append(f"`{path}`: `{digest[:12]}`")
    if ext:
        items.append(
            f"Commit da execução externa: `{ext.get('commit', '')[:12]}`; hash do protocolo `{(ext.get('protocol_sha256') or '')[:12]}`."
        )
    doc.bullets(items)

    doc.h(2, "Mudanças em relação ao pré-projeto")
    doc.bullets(
        [
            "Geração canônica verificada por reprodução das predições a partir dos pesos.",
            "Interface web com fila de trabalho, revisão humana registrada, relatório e auditoria, no lugar do Streamlit; "
            "API, persistência e contêiner deixaram de ser trabalhos futuros.",
            "Perfil de pré-processamento externo por padrão, sem a escolha da base de origem pelo usuário.",
            "Comparador da H1 escolhido na validação (maior sensibilidade para HSIL), e não no teste.",
            f"Margem de não inferioridade da H1 de {count((proto.get('hypotheses', {}).get('h1', {}).get('margin') or 0) * 100)} p.p., "
            "confirmada antes do congelamento.",
            "Regressão logística fixada como meta-modelo pelo requisito de explicação aditiva exata; alternativas como sensibilidade.",
            "Estatística agrupada por imagem, kappas, calibração, predição seletiva, política de triagem e explicabilidade quantitativa.",
        ]
    )

    doc.h(2, "Auditoria metodológica")
    shared = lambda pair, origin: count(L.value("audit_groups", pair, origin, "shared_groups"))  # noqa: E731
    doc.bullets(
        [
            "Reprodução: os checkpoints reproduziram as probabilidades salvas de validação e teste dentro da tolerância "
            f"em todas as células (reproduz: {'sim' if L.value('generation_reproduction', 'all', 'all', 'reproduced') else 'não'}), "
            f"sem troca de classe sugerida.",
            f"Grupos do Herlev compartilhados entre partições: treino × validação {shared('trainxval', 'herlev')}, "
            f"treino × teste {shared('trainxtest', 'herlev')}, validação × teste {shared('valxtest', 'herlev')}. "
            f"SIPaKMeD: {shared('trainxval', 'sipakmed')}, {shared('trainxtest', 'sipakmed')} e {shared('valxtest', 'sipakmed')}.",
            "Meta-modelo: não há registro do critério que levou à regressão logística na iniciação científica; as métricas "
            "de teste do stacking não são livres de seleção.",
            f"Comparador da H1 escolhido na validação: {NAMES.get(L.table('validation_selection', 'h1_comparator') or '', '—')}.",
            "Detalhes em reports/auditoria_metodologica.md e desvios em reports/desvios_de_protocolo.md.",
        ]
    )
    doc.h(3, "Reprodução da tabela da iniciação científica")
    rows = []
    for clf in CLASSIFIERS:
        g = lambda d, m: L.value("internal_ic_reproduction", d, clf, m)  # noqa: B023, E731
        rows.append(
            [
                NAMES[clf],
                pct(g("test", "accuracy")),
                pct(g("test:herlev", "accuracy")),
                pct(g("test:sipakmed", "accuracy")),
                pct(g("test", "sensitivity_HSIL")),
                count(g("test", "hsil_to_nilm_count")),
            ]
        )
    doc.table(
        ["Classificador", "Acurácia", "Acurácia Herlev", "Acurácia SIPaKMeD", "Sensibilidade HSIL", "HSIL→NILM"], rows
    )
    rows = []
    for a, b in (("resnet50", "efficientnet"), ("resnet50", "vit"), ("efficientnet", "vit")):
        label = f"{a}-vs-{b}"
        rows.append(
            [
                f"{NAMES[a]} × {NAMES[b]}",
                pvalue(L.value("internal_ic_reproduction", "test", label, "mcnemar_chi2_continuity_p")),
                pvalue(L.value("internal_ic_reproduction", "test", label, "mcnemar_exact_accuracy_p")),
            ]
        )
    doc.table(["Par", "McNemar qui-quadrado com correção de continuidade", "McNemar exato"], rows)
    doc.p(
        "Os valores coincidem com os do pré-projeto; os p-valores publicados correspondem ao teste qui-quadrado com correção de continuidade."
    )
    doc.source("internal_ic_reproduction", "audit_groups", "generation_reproduction", "validation_selection")

    doc.h(2, "Dados")
    rows = []
    for split in ("train", "val", "test"):
        for origin in ("sipakmed", "herlev"):
            g = lambda m: L.value("audit_groups", split, origin, m)  # noqa: B023, E731
            rows.append(
                [
                    {"train": "Treino", "val": "Validação", "test": "Teste"}[split],
                    ORIGIN_NAMES.get(f"test:{origin}", origin),
                    count(g("n_cells")),
                    count(g("n_cells_HSIL")),
                    count(g("n_cells_LSIL")),
                    count(g("n_cells_NILM")),
                    count(g("n_groups")),
                ]
            )
    doc.table(["Partição", "Origem", "Células", "HSIL", "LSIL", "NILM", "Grupos"], rows)
    if L.has("external_design"):
        rows = [
            [
                label,
                count(L.value("external_design", "cric", label, "n_cells")),
                count(L.value("external_design", "cric", label, "n_images_with_class")),
            ]
            for label in ("NILM", "ASC-US", "LSIL", "ASC-H", "HSIL", "SCC")
        ]
        doc.p(
            f"CRIC: {count(L.value('external_design', 'cric', 'all', 'n_cells'))} células em "
            f"{count(L.value('external_design', 'cric', 'all', 'n_images'))} imagens; mediana de "
            f"{count(L.value('external_design', 'cric', 'all', 'cells_per_image_median'))} células por imagem."
        )
        doc.table(["Classe Bethesda", "Células", "Imagens com a classe"], rows)
        windows = L.table("external_design", "crop_windows") or {}
        doc.p(
            f"Janela de recorte primária de {windows.get('primary')} px (sensibilidade: {windows.get('factor_0.75')} e "
            f"{windows.get('factor_1.5')} px), definida pela razão núcleo/recorte das células NILM do SIPaKMeD no treino "
            f"(mediana {ratio(L.value('external_design', 'train', 'sipakmed:NILM', 'nucleus_to_crop_ratio_median'))}) e pelo "
            f"diâmetro mediano de núcleo NILM medido no CRIC ({ratio(L.value('external_design', 'cric', 'NILM', 'nucleus_diameter_px_median'))} px). "
            f"Células com janela completada por reflexão: {count(L.value('external_design', 'cric', 'primary', 'cells_using_reflection'))}."
        )
        doc.p(
            "Planejamento antes da inferência: efeito de delineamento para HSIL no CRIC de "
            f"{ratio(L.value('external_design', 'cric:hsil', 'stacking', 'design_effect'))}, meia-amplitude esperada do IC "
            f"da sensibilidade para HSIL de {pp(L.value('external_design', 'cric:hsil', 'stacking', 'expected_ci_half_width_recall'))}; "
            "a diferença verdadeira mínima para poder convencional (oitenta por cento) de concluir não inferioridade foi de "
            f"{pp(_first_value(L, 'external_design', 'cric:hsil', 'min_true_difference_for_80_power'))}, ou seja, a H1 só tem poder "
            "adequado se o stacking for de fato melhor que o comparador."
        )
    if L.has("external_cric"):
        doc.p(f"Exclusões no CRIC: {count(L.value('external_cric', 'cric', 'all', 'n_excluded_cells'))} células.")
    doc.source("audit_groups", "external_design", "external_cric")

    doc.h(2, "Avaliação interna")
    doc.p(
        "Todo HSIL do teste interno vem do Herlev e o SIPaKMeD não tem HSIL. Os resultados agregados aparecem sempre ao lado "
        "dos resultados por origem."
    )
    evaluation_block(doc, L, "internal_test", ["test:sipakmed", "test:herlev", "test"], "teste interno")
    fig = confusion_figure(L, "internal_test", ["test:sipakmed", "test:herlev"], "matrizes_internas.png")
    if fig:
        doc.image("Matrizes de confusão do teste interno por origem", fig)
    fig = reliability_figure(L, "internal_test", "test", "confiabilidade_interna.png")
    if fig:
        doc.image("Diagrama de confiabilidade do teste interno", fig)
    doc.h(3, "Sensibilidade ao vazamento de grupos")
    doc.p(
        f"Células removidas por pertencerem a grupos presentes em outra partição: {count(L.value('internal_sensitivity', 'test', 'all', 'cells_removed_for_leakage'))}. "
        f"Sensibilidade para HSIL do stacking sem elas: {with_ci(L.entry('internal_sensitivity', 'test_without_leaked_groups', 'stacking', 'sensitivity_HSIL'))}; "
        f"acurácia: {with_ci(L.entry('internal_sensitivity', 'test_without_leaked_groups', 'stacking', 'accuracy'))}."
    )
    doc.h(3, "Teste de atalho de origem")
    doc.p(
        "AUROC de uma regressão logística que prevê a origem (SIPaKMeD ou Herlev) a partir das nove probabilidades dos "
        f"modelos-base, em LSIL e NILM da validação, com validação cruzada agrupada: "
        f"{with_ci(L.entry('internal_sensitivity', 'val:lsil+nilm', 'origin_probe', 'auroc_origin'), ratio)}. "
        "Valores acima do acaso indicam que as saídas carregam assinatura da base de origem, além da classe."
    )
    doc.h(3, "Meta-modelos alternativos (sensibilidade)")
    rows = []
    for dataset in ("test", "test:herlev"):
        for clf, label in (
            ("stacking", "Regressão logística"),
            ("stacking_random_forest", "RandomForest"),
            ("stacking_gradient_boosting", "GradientBoosting"),
        ):
            rows.append(
                [
                    ORIGIN_NAMES[dataset],
                    label,
                    with_ci(L.entry("internal_meta_model_sensitivity", dataset, clf, "sensitivity_HSIL")),
                    with_ci(L.entry("internal_meta_model_sensitivity", dataset, clf, "f1_macro")),
                ]
            )
    doc.table(["Conjunto", "Meta-modelo", "Sensibilidade HSIL", "F1 macro"], rows)
    doc.source("internal_test", "internal_sensitivity", "internal_meta_model_sensitivity")

    doc.h(2, "Avaliação externa no CRIC")
    if not L.has("external_cric"):
        doc.p("Avaliação externa pendente.")
    else:
        comparator = (proto.get("frozen_from_validation") or {}).get("h1_comparator", "resnet50")
        margin = float(proto["hypotheses"]["h1"]["margin"])
        doc.p("Métricas primárias apenas nas células NILM, LSIL e HSIL, com rótulos nativos.")
        evaluation_block(doc, L, "external_cric", ["cric"], "CRIC")
        fig = confusion_figure(L, "external_cric", ["cric"], "matrizes_cric.png")
        if fig:
            doc.image("Matrizes de confusão no CRIC", fig)
        fig = reliability_figure(L, "external_cric", "cric", "confiabilidade_cric.png")
        if fig:
            doc.image("Diagrama de confiabilidade no CRIC", fig)

        doc.h(3, "H1: não inferioridade do stacking em sensibilidade para HSIL")
        label = f"stacking-minus-{comparator}"
        diff = L.entry("external_cric", "cric", label, "h1_diff_sensitivity_HSIL")
        lower = L.value("external_cric", "cric", label, "h1_one_sided_lower_bound_95")
        doc.p(
            f"Comparador definido na validação: {NAMES[comparator]}. Diferença pareada (stacking − comparador): "
            f"{with_ci(diff, pp)} (IC bilateral de 90%). Limite inferior unilateral de 95%: {pp(lower)}; margem: "
            f"{pp(-margin)}"
        )
        doc.p(
            f"Decisão: H1 confirmada (não inferior): {yes_no(L, 'external_cric', 'cric', label, 'h1_non_inferior')}; "
            f"superioridade: {yes_no(L, 'external_cric', 'cric', label, 'h1_superior')}."
        )
        doc.p(
            "A decisão formal compara o stacking apenas com o comparador pré-especificado. Em valores absolutos, a "
            "sensibilidade para HSIL no CRIC foi: "
            + "; ".join(
                f"{NAMES[c]} {with_ci(L.entry('external_cric', 'cric', c, 'sensitivity_HSIL'))}" for c in CLASSIFIERS
            )
            + ". A confirmação da H1 não indica desempenho adequado para uso; ver H2 e as matrizes de confusão."
        )
        doc.p(
            "Sensibilidade para NILM no CRIC (proporção de células negativas reconhecidas como NILM): "
            + "; ".join(
                f"{NAMES[c]} {with_ci(L.entry('external_cric', 'cric', c, 'sensitivity_NILM'))}" for c in CLASSIFIERS
            )
            + ". As matrizes de confusão mostram que a maior parte das células foi sugerida como LSIL, o que caracteriza "
            "falha de generalização por mudança de domínio (esfregaço convencional, coloração e aquisição diferentes das "
            "bases de desenvolvimento)."
        )
        rows = [(f"Stacking − {NAMES[comparator]} (primária)", "stacking", diff)]
        for clf in ("resnet50", "efficientnet", "vit"):
            if clf != comparator:
                e = L.entry("external_cric", "cric", f"{clf}-vs-stacking", "diff_sensitivity_HSIL")
                if e:
                    e = {**e, "value": -e["value"], "ci_low": -e["ci_high"], "ci_high": -e["ci_low"]}
                rows.append((f"Stacking − {NAMES[clf]} (secundária, IC de 95%)", clf, e))
        for variant, name in (
            ("cric:clahe_1", "realce alternativo"),
            ("cric:window_factor_0.75", "janela menor"),
            ("cric:window_factor_1.5", "janela maior"),
            ("cric:no_reflection", "sem reflexão"),
        ):
            rows.append(
                (
                    f"Primária — sensibilidade: {name}",
                    "stacking",
                    L.entry("external_sensitivity", variant, label, "h1_diff_sensitivity_HSIL"),
                )
            )
        fig = interval_figure(
            rows, "Diferença de sensibilidade para HSIL no CRIC", "Diferença (p.p.)", "floresta_h1.png", margin
        )
        if fig:
            doc.image("Gráfico de floresta da H1", fig)

        doc.h(3, "H2: queda do teste interno para o CRIC")
        h2_metrics = proto["hypotheses"]["h2"]["metrics"]
        names = {
            "sensitivity_HSIL": "Sensibilidade HSIL",
            "f1_macro": "F1 macro",
            "balanced_accuracy": "Acurácia balanceada",
            "sensitivity_LSIL": "Sensibilidade LSIL",
            "sensitivity_NILM": "Sensibilidade NILM",
            "accuracy": "Acurácia",
        }
        for internal in ("test:herlev", "test"):
            rows = []
            for clf in CLASSIFIERS:
                for metric in (*h2_metrics, "sensitivity_LSIL", "sensitivity_NILM"):
                    e = L.entry("external_h2", f"{internal}-minus-cric", clf, f"h2_diff_{metric}")
                    if e is None:
                        continue
                    rows.append(
                        [
                            NAMES[clf],
                            names[metric],
                            pct(e["extra"]["internal_value"]),
                            pct(e["extra"]["external_value"]),
                            with_ci(e, pp),
                            yes_no(L, "external_h2", f"{internal}-minus-cric", clf, f"h2_confirmed_{metric}"),
                        ]
                    )
            doc.p(f"Interno: {ORIGIN_NAMES[internal]}.")
            doc.table(
                ["Classificador", "Métrica", "Interno", "CRIC", "Diferença (interno − CRIC)", "H2 confirmada"], rows
            )
        doc.p(
            "A H2 é avaliada apenas nas três métricas primárias; as sensibilidades de LSIL e NILM mostram se a queda de HSIL é maior que a das outras classes."
        )
        rows = []
        for clf in CLASSIFIERS:
            for metric in h2_metrics:
                e = L.entry("external_h2", "test:herlev-minus-cric", clf, f"h2_diff_{metric}")
                if e is not None and metric == "sensitivity_HSIL":
                    rows.append((NAMES[clf], clf, e))
        fig = interval_figure(
            rows, "Queda de sensibilidade para HSIL: Herlev (teste) − CRIC", "Diferença (p.p.)", "floresta_h2.png"
        )
        if fig:
            doc.image("Queda de sensibilidade para HSIL entre o teste interno e o CRIC", fig)

        doc.h(3, "Classes sem correspondência direta")
        rows = []
        for native, target in (("ASC-US", "LSIL"), ("ASC-H", "HSIL"), ("SCC", "HSIL")):
            for clf in CLASSIFIERS:
                rows.append(
                    [
                        native,
                        NAMES[clf],
                        with_ci(L.entry("external_secondary", f"cric:{native}", clf, f"fraction_predicted_{target}")),
                        with_ci(L.entry("external_secondary", f"cric:{native}", clf, "fraction_predicted_abnormal")),
                    ]
                )
        doc.table(
            [
                "Classe",
                "Classificador",
                "Proporção sugerida como LSIL (ASC-US) ou HSIL",
                "Proporção sugerida como anormal",
            ],
            rows,
        )

        doc.h(3, "Análise por imagem (exploratória)")
        rows = []
        for key, name in (("hsil_or_scc", "Alguma célula HSIL ou SCC"), ("any_abnormal", "Alguma célula anormal")):
            dataset = f"cric:image:{key}"
            rows.append(
                [
                    name,
                    count(L.value("external_secondary", dataset, "stacking", "n_images_positive")),
                    with_ci(L.entry("external_secondary", dataset, "stacking", "auroc"), ratio),
                    with_ci(L.entry("external_secondary", dataset, "stacking", "sensitivity_at_threshold")),
                    with_ci(L.entry("external_secondary", dataset, "stacking", "specificity_at_threshold")),
                ]
            )
        doc.table(
            [
                "Rótulo da imagem",
                "Imagens positivas",
                "AUROC do risco",
                "Sensibilidade no limiar de triagem",
                "Especificidade no limiar de triagem",
            ],
            rows,
        )
        doc.p(
            "O risco da imagem é o maior P(HSIL) do ensemble entre as células anotadas; análise exploratória, sem hipótese."
        )

        doc.h(3, "Análises de sensibilidade pré-registradas")
        rows = []
        for variant, name in (
            ("cric:clahe_1", "Realce de contraste alternativo"),
            ("cric:window_factor_0.75", "Janela reduzida"),
            ("cric:window_factor_1.5", "Janela ampliada"),
            ("cric:no_reflection", "Sem células com reflexão"),
        ):
            rows.append(
                [
                    name,
                    count(L.value("external_sensitivity", variant, "all", "n_cells")),
                    with_ci(L.entry("external_sensitivity", variant, "stacking", "sensitivity_HSIL")),
                    with_ci(L.entry("external_sensitivity", variant, comparator, "sensitivity_HSIL")),
                    yes_no(L, "external_sensitivity", variant, f"stacking-minus-{comparator}", "h1_non_inferior"),
                ]
            )
        doc.table(
            [
                "Variante",
                "Células",
                "Sensibilidade HSIL do stacking",
                f"Sensibilidade HSIL do {NAMES[comparator]}",
                "Não inferior",
            ],
            rows,
        )
        rows = []
        for clf, name in (
            ("stacking", "Regressão logística"),
            ("stacking_random_forest", "RandomForest"),
            ("stacking_gradient_boosting", "GradientBoosting"),
        ):
            rows.append(
                [
                    name,
                    with_ci(L.entry("external_sensitivity", "cric:meta_models", clf, "sensitivity_HSIL")),
                    with_ci(L.entry("external_sensitivity", "cric:meta_models", clf, "f1_macro")),
                ]
            )
        doc.table(["Meta-modelo", "Sensibilidade HSIL", "F1 macro"], rows)
        doc.source("external_cric", "external_h2", "external_secondary", "external_sensitivity")

    doc.h(2, "Incerteza e triagem")
    rows = []
    for ledger, dataset in (("internal_test", "test:herlev"), ("internal_test", "test"), ("external_cric", "cric")):
        if not L.has(ledger):
            continue
        g = lambda m: L.entry(ledger, dataset, "stacking", m)  # noqa: B023, E731
        rows.append(
            [
                ORIGIN_NAMES[dataset],
                with_ci(g("fraction_unanimous")),
                with_ci(g("accuracy_unanimous")),
                with_ci(g("accuracy_not_unanimous")),
                with_ci(g("sensitivity_HSIL_unanimous")),
                with_ci(g("sensitivity_HSIL_not_unanimous")),
                with_ci(g("aurc_entropy"), ratio),
            ]
        )
    doc.table(
        [
            "Conjunto",
            "Células com os três modelos concordando",
            "Acurácia (unanimidade)",
            "Acurácia (com discordância)",
            "Sensibilidade HSIL (unanimidade)",
            "Sensibilidade HSIL (com discordância)",
            "AURC (entropia)",
        ],
        rows,
    )
    rows = []
    for ledger, dataset in (("internal_test", "test:herlev"), ("internal_test", "test"), ("external_cric", "cric")):
        if not L.has(ledger):
            continue
        g = lambda m: L.entry(ledger, dataset, "stacking", m)  # noqa: B023, E731
        rows.append(
            [
                ORIGIN_NAMES[dataset],
                with_ci(g("triage_hsil_recall_in_priority")),
                with_ci(g("triage_abnormal_recall_in_priority")),
                with_ci(g("triage_fraction_priority")),
                with_ci(g("triage_fraction_inconclusive")),
            ]
        )
    doc.p(
        f"Política de triagem congelada na validação: limiar de P(HSIL) {ratio(L.value('validation_selection', 'val', 'stacking', 'triage_hsil_threshold'))} "
        f"(sensibilidade para HSIL na validação {pct(L.value('validation_selection', 'val', 'stacking', 'recall_hsil_at_threshold'))}) e limiar de entropia "
        f"{ratio(L.value('validation_selection', 'val', 'stacking', 'triage_entropy_threshold'))}."
    )
    doc.table(
        [
            "Conjunto",
            "HSIL na fila prioritária",
            "Anormais na fila prioritária",
            "Fração de células prioritárias",
            "Fração inconclusiva",
        ],
        rows,
    )
    fig = risk_coverage_figure(
        L, [("internal_test", "test", "Teste interno"), ("external_cric", "cric", "CRIC")], "cobertura_risco.png"
    )
    if fig:
        doc.image("Curvas de cobertura-risco", fig)
    doc.source("internal_test", "external_cric", "validation_selection")

    doc.h(2, "Explicabilidade")
    doc.p(
        "Todas as medidas desta seção são exploratórias. Concentração do mapa no núcleo não demonstra raciocínio morfológico."
    )
    if L.has("xai_quantitative"):
        x = "xai_quantitative"
        rows = []
        for clf in ("resnet50", "efficientnet", "vit"):
            stages = sorted(
                {
                    e["metric"]
                    for e in L.data[x]["entries"]
                    if e["classifier"] == clf and e["metric"].startswith("spearman_stage_")
                }
            )
            for metric in stages:
                e = L.entry(x, "test:sanity", clf, metric)
                rows.append(
                    [
                        NAMES[clf],
                        e["extra"].get("stage", ""),
                        with_ci(e, ratio),
                        with_ci(L.entry(x, "test:sanity", clf, metric.replace("spearman", "ssim")), ratio),
                    ]
                )
        doc.p(
            "Teste de sanidade por randomização cumulativa de camadas, do topo para a entrada (correlação entre o mapa original e o do modelo randomizado; valores próximos de zero indicam que o mapa depende dos pesos):"
        )
        doc.table(["Modelo", "Camadas randomizadas até", "Spearman", "SSIM"], rows)
        rows = []
        for clf, name in (
            ("resnet50", "ResNet50"),
            ("efficientnet", "EfficientNet-B0"),
            ("vit", "ViT-B/16 (sem suavização)"),
            ("vit_sigma6", "ViT-B/16 (suavização da interface)"),
            ("baseline_uniform", "Linha de base: mapa uniforme"),
            ("baseline_centered", "Linha de base: mapa centrado"),
        ):
            rows.append(
                [
                    name,
                    with_ci(L.entry(x, "test:sipakmed", clf, "energy_in_nucleus")),
                    with_ci(L.entry(x, "test:sipakmed", clf, "energy_in_cell")),
                    with_ci(L.entry(x, "test:sipakmed", clf, "pointing_game_nucleus")),
                ]
            )
        doc.p("Concentração no núcleo e na célula (SIPaKMeD, teste):")
        doc.table(["Mapa", "Energia no núcleo", "Energia na célula", "Pico no núcleo"], rows)
        rows = []
        for clf in ("resnet50", "efficientnet", "vit"):
            g = lambda m: L.entry(x, "test:removal", clf, m)  # noqa: B023, E731
            rows.append(
                [
                    NAMES[clf],
                    with_ci(g("deletion_auc"), ratio),
                    with_ci(g("deletion_random_auc"), ratio),
                    with_ci(g("insertion_auc"), ratio),
                    with_ci(g("insertion_random_auc"), ratio),
                ]
            )
        doc.p(
            "Fidelidade por remoção (área sob a curva da probabilidade da classe; deleção menor e inserção maior que a ordem aleatória indicam mapa informativo):"
        )
        doc.table(["Modelo", "Deleção (mapa)", "Deleção (aleatória)", "Inserção (mapa)", "Inserção (aleatória)"], rows)
        rows = []
        for clf in ("resnet50", "efficientnet", "vit"):
            rows.append(
                [NAMES[clf], with_ci(L.entry(x, "cric:xai_sample", clf, "peak_distance_to_nucleus_center"), ratio)]
            )
        doc.p(
            "No CRIC, distância do pico do mapa ao centro do núcleo, normalizada pelo lado da janela (o recorte é centrado no "
            "núcleo, então um mapa centrado teria distância "
            f"{ratio(L.value(x, 'cric:xai_sample', 'baseline_centered', 'peak_distance_to_nucleus_center'))}):"
        )
        doc.table(["Modelo", "Distância do pico ao núcleo"], rows)
        doc.p("Pranchas de casos selecionados por regra determinística em outputs/figures/xai/.")
        doc.source(*(n for n in L.data if n.startswith("xai_") and n != "xai_quantitative"))
    else:
        doc.p("Medidas quantitativas dos mapas pendentes.")
    rows = []
    for dataset, ledger in (("test", "internal_sensitivity"), ("cric", "external_cric")):
        if L.has(ledger):
            for clf in ("resnet50", "efficientnet", "vit"):
                rows.append(
                    [ORIGIN_NAMES[dataset], NAMES[clf]]
                    + [ratio(L.value(ledger, dataset, clf, f"mean_abs_contribution_to_{c}")) for c in CLASSES]
                )
    doc.p("Contribuição média absoluta de cada modelo-base para a pontuação de cada classe no stacking:")
    doc.table(["Conjunto", "Modelo-base", "HSIL", "LSIL", "NILM"], rows)
    doc.source("internal_sensitivity", "external_cric")

    if any(L.has(name) for name in ("model2_test", "fullfield_test")):
        doc.h(2, "Análises exploratórias registradas depois da avaliação externa")
        doc.p(
            "Duas emendas ao protocolo, registradas depois da avaliação externa e antes de qualquer treino, "
            "em `configs/protocol_model2.yaml` e `configs/protocol_fullfield.yaml`. Não alteram as hipóteses H1 e H2 "
            "nem o resultado principal. O modelo 2 é uma EfficientNet-B0 treinada em SIPaKMeD, Herlev e CRIC, com o "
            "mesmo realce de contraste para todas as bases, perda focal e amostragem que equilibra as classes dentro de "
            "cada base. O experimento de campo inteiro compara, no SIPaKMeD, o recorte manual, a detecção com YOLO e com "
            "Cellpose seguida do classificador de recortes e um classificador da imagem de campo inteira."
        )
        model2_block(doc, L)
        fullfield_block(doc, L)

    doc.h(2, "Engenharia")
    doc.p(
        "Arquitetura em camadas (núcleo de inferência, serviços, API e interface web), descrita em docs/arquitetura.md."
    )
    if L.has("engineering_quality"):
        q = "engineering_quality"
        doc.bullets(
            [
                f"Testes do backend: {count(L.value(q, 'backend', 'pytest', 'passed'))} aprovados, {count(L.value(q, 'backend', 'pytest', 'failed'))} com falha, {count(L.value(q, 'backend', 'pytest', 'skipped'))} ignorados.",
                f"Cobertura nos módulos novos: {pct(L.value(q, 'backend', 'coverage', 'line_rate'))}.",
                f"Testes de componentes do frontend: {count(L.value(q, 'frontend', 'vitest', 'passed'))} aprovados.",
                f"Testes ponta a ponta: {count(L.value(q, 'frontend', 'playwright', 'passed'))} aprovados; violações sérias ou críticas de acessibilidade somadas nas páginas verificadas: {count(L.value(q, 'frontend', 'axe', 'serious_or_critical'))}.",
            ]
        )
        doc.source(q)
    if L.has("performance_latency"):
        rows = []
        for e in L.data["performance_latency"]["entries"]:
            if e["metric"] == "total_ms_p50":
                ds, clf = e["dataset"], e["classifier"]
                rows.append(
                    [
                        {"cpu": "CPU", "cuda": "GPU"}.get(ds, ds),
                        {"sem_xai": "sem mapas", "com_xai": "com mapas"}.get(clf, clf),
                        ratio(e["value"]),
                        ratio(L.value("performance_latency", ds, clf, "total_ms_p95")),
                        ratio(L.value("performance_latency", ds, clf, "total_ms_max")),
                        ratio(L.value("performance_latency", ds, clf, "peak_memory_mb")),
                    ]
                )
        hw = L.table("performance_latency", "hardware") or {}
        doc.p(
            f"Latência por imagem (ms), {count(L.data['performance_latency']['parameters'].get('runs'))} execuções após {count(L.data['performance_latency']['parameters'].get('warmup'))} de aquecimento. Hardware: `{hw.get('cpu', '')}`, `{hw.get('gpu', '')}`."
        )
        doc.table(["Dispositivo", "Configuração", "p50", "p95", "Máximo", "Memória máxima (MB)"], rows)
        doc.p("Os tempos medem o processamento do sistema; não há alegação sobre o tempo de triagem do profissional.")
        doc.source("performance_latency")

    doc.h(2, "Limitações")
    doc.bullets(
        [
            "Avaliação de células isoladas, não de lâminas; a sugestão não substitui a leitura da lâmina.",
            "Bases públicas pequenas; todo HSIL do desenvolvimento vem do Herlev, o que confunde classe e base de origem.",
            "Rótulos harmonizados para Bethesda a partir das classes nativas de SIPaKMeD e Herlev.",
            "Métricas de teste do stacking não são livres de seleção do meta-modelo.",
            "O OOF usado para treinar o meta-modelo pode ser otimista no Herlev (células irmãs em dobras diferentes); não foi possível verificar.",
            "A H1 foi planejada com poder limitado: o cálculo prévio mostrou poder adequado apenas para diferenças verdadeiras favoráveis ao stacking.",
            "Recortes do CRIC feitos a partir do ponto do núcleo, com janela fixa, diferente dos recortes das bases de treino.",
            "Concentração dos mapas no núcleo medida só no SIPaKMeD (máscaras do Herlev indisponíveis).",
            "Sem estudo com profissionais e sem validação clínica; a usabilidade se apoia em avaliação heurística e em medidas automáticas.",
        ]
    )
    if L.has("model2_splits"):
        hsil_images = number(L.value("model2_splits", "test", "cric", "n_groups_with_HSIL"))
        doc.bullets(
            [
                "Modelo 2: o teste do CRIC é do mesmo domínio do treino, e não resta base externa para esse modelo.",
                f"Modelo 2: as células HSIL do teste do CRIC vêm de {hsil_images} imagens, e o intervalo de confiança depende desse número pequeno de grupos.",
                "Modelo 2: ASC-US e ASC-H ficaram fora do treino e do teste.",
                "Nenhuma base identifica a paciente; imagens da mesma paciente podem ter caído em partições diferentes do CRIC no modelo 2.",
                "Campo inteiro: tarefa binária por imagem de campo; no CRIC, com LSIL+ como rótulo, todos os braços ficaram próximos do acaso.",
            ]
        )

    doc.h(2, "Itens para a autora completar")
    doc.bullets(
        [
            "Avaliação heurística em reports/avaliacao_heuristica.md, com a orientação.",
            "Pendências de texto em reports/pendencias_texto_tcc.md.",
            "Confirmação do enquadramento ético da avaliação externa com a orientação (ver reports/desvios_de_protocolo.md).",
        ]
    )

    doc.lines += ["", "---", "", "Fontes dos números por seção (artefatos em outputs/metrics):", ""]
    for section, ledgers in doc.sources.items():
        available = sorted(lg for lg in ledgers if L.has(lg))
        if available:
            doc.lines.append(f"- {section}: " + ", ".join(f"`{lg}.json`" for lg in available))
    return "\n".join(doc.lines).strip() + "\n"


def _date(iso: str) -> str:
    year, month, day = iso.split("-")
    return f"{day}/{month}/{year}"


def _first_value(L: Ledgers, ledger: str, dataset: str, metric: str) -> float | None:
    for e in L.data.get(ledger, {}).get("entries", []):
        if e["dataset"] == dataset and e["metric"] == metric:
            value: float | None = e["value"]
            return value
    return None


def main() -> int:
    """Reúne os registros e grava o relatório."""
    ledgers = Ledgers()
    xai = [name for name in ledgers.data if name.startswith("xai_")]
    if xai:
        ledgers.data["xai_quantitative"] = {
            "entries": [e for name in xai for e in ledgers.data[name]["entries"]],
            "tables": {k: v for name in xai for k, v in ledgers.data[name].get("tables", {}).items()},
        }
    text = build(ledgers)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print("gerado:", REPORT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
