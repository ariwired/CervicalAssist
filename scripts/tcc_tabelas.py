"""Gera as tabelas LaTeX das análises exploratórias do TCC a partir dos registros em outputs/metrics.

Grava tcc/tabelas/*.tex, incluídas na monografia com \\input. Nenhum número é
digitado à mão: cada célula vem de um registro (ledger) e segue as regras de
arredondamento de reports/RESULTADOS_TCC.md (porcentagem com duas casas, razão
com três). Rodar de novo depois de qualquer reavaliação.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from cervicalassist.config.paths import REPO_ROOT
from cervicalassist.evaluation.reporting import Ledgers

OUT = REPO_ROOT / "tcc" / "tabelas"
LEFT = ">{\\raggedright\\arraybackslash}"
RIGHT = ">{\\raggedleft\\arraybackslash}"


def _comma(text: str) -> str:
    return text.replace(".", ",")


def pct(value: float | None) -> str:
    return "---" if value is None else _comma(f"{value * 100:.2f}")


def ratio(value: float | None) -> str:
    return "---" if value is None else _comma(f"{value:.3f}")


def with_ci(entry: dict[str, Any] | None, fmt: Any = pct) -> str:
    if entry is None or entry.get("value") is None:
        return "---"
    text = fmt(entry["value"])
    if entry.get("ci_low") is not None and entry.get("ci_high") is not None:
        text += f" ({fmt(entry['ci_low'])}--{fmt(entry['ci_high'])})"
    return text


def table(
    caption: str,
    label: str,
    colspec: str,
    header: list[str],
    rows: list[list[str]],
    colsep_pt: int | None = None,
) -> str:
    lines = [
        "% Gerado por scripts/tcc_tabelas.py a partir de outputs/metrics; não editar à mão.",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\scriptsize",
    ]
    if colsep_pt is not None:
        lines.append(f"\\setlength{{\\tabcolsep}}{{{colsep_pt}pt}}")
    lines += [
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabularx}}{{\\textwidth}}{{{colspec}}}",
        "\\toprule",
        " & ".join(f"\\textbf{{{h}}}" for h in header) + " \\\\",
        "\\midrule",
    ]
    lines += [" & ".join(r) + " \\\\" for r in rows]
    lines += ["\\bottomrule", "\\end{tabularx}", "\\fonte{Elaboração própria.}", "\\end{table}", ""]
    return "\n".join(lines)


STACKING = "Modelo 1 (\\textit{stacking})"
EFFNET_M1 = "EfficientNet-B0 do modelo 1"


def master(L: Ledgers) -> str:
    """Modelo 1 (stacking e a sua EfficientNet-B0) e modelo 2 em cada avaliação, com as duas regras de decisão.

    A EfficientNet-B0 do modelo 1 é o comparador de mesma arquitetura registrado na emenda do modelo 2.
    As linhas da classe de maior probabilidade no Herlev vêm do ledger do teste interno, para que o
    intervalo coincida com o da tabela do teste interno; a coluna com limiar vem do ledger do modelo 2.
    """
    groups: list[tuple[str, list[tuple[str, str, str, str, str | None]]]] = [
        (
            "Herlev, teste interno",
            [
                (STACKING, "internal_test", "test:herlev", "stacking", "model1_stacking@threshold"),
                (EFFNET_M1, "internal_test", "test:herlev", "efficientnet", "model1_efficientnet@threshold"),
                ("Modelo 2", "model2_test", "test:herlev", "model2", "model2@threshold"),
            ],
        ),
        (
            "CRIC, 400 imagens (externa para o modelo 1)",
            [
                (STACKING, "external_cric", "cric", "stacking", None),
                (EFFNET_M1, "external_cric", "cric", "efficientnet", None),
            ],
        ),
        (
            "CRIC, teste do modelo 2 (externa para o modelo 1; mesmo domínio do treino para o modelo 2)",
            [
                (STACKING, "model2_test", "test:cric", "model1_stacking", "model1_stacking@threshold"),
                (EFFNET_M1, "model2_test", "test:cric", "model1_efficientnet", "model1_efficientnet@threshold"),
                ("Modelo 2", "model2_test", "test:cric", "model2", "model2@threshold"),
            ],
        ),
    ]
    rows: list[list[str]] = []
    for g, (title, items) in enumerate(groups):
        prefix = "" if g == 0 else "\\addlinespace "
        rows.append([f"{prefix}\\multicolumn{{7}}{{l}}{{\\textit{{{title}}}}}"])
        for name, ledger, dataset, clf, clf_threshold in items:
            threshold = (
                "---"
                if clf_threshold is None
                else with_ci(L.entry("model2_test", dataset, clf_threshold, "sensitivity_HSIL"))
            )
            rows.append(
                [
                    name,
                    with_ci(L.entry(ledger, dataset, clf, "sensitivity_HSIL")),
                    threshold,
                    pct(L.value(ledger, dataset, clf, "hsil_to_nilm_rate")),
                    pct(L.value(ledger, dataset, clf, "sensitivity_NILM")),
                    pct(L.value(ledger, dataset, clf, "balanced_accuracy")),
                    ratio(L.value(ledger, dataset, clf, "auprc_HSIL")),
                ]
            )
    return table(
        "Modelo 1 (\\textit{stacking} e a sua EfficientNet-B0) e modelo 2 por conjunto de avaliação. "
        "Na coluna com limiar, a sugestão é HSIL quando a probabilidade de HSIL alcança o limiar escolhido na "
        "validação de cada modelo, o maior com sensibilidade para HSIL de pelo menos 90\\%; é a regra do "
        "desfecho principal registrado do modelo 2. Nas demais colunas, a sugestão é a classe de maior "
        "probabilidade. A regra com limiar não fez parte do protocolo da avaliação externa de 400 imagens (---). "
        "Valores em porcentagem, exceto a AUPRC, com IC 95\\% por \\textit{bootstrap} agrupado por imagem de origem. "
        "HSIL como NILM é a proporção das células HSIL sugeridas como NILM.",
        "tab:mestra",
        f"{LEFT}p{{2.6cm}} {RIGHT}X {RIGHT}X {RIGHT}p{{1.2cm}} {RIGHT}p{{1.8cm}} {RIGHT}p{{1.8cm}} {RIGHT}p{{1.0cm}}",
        [
            "Classificador",
            "Sensibilidade HSIL (maior probabilidade)",
            "Sensibilidade HSIL (limiar)",
            "HSIL como NILM",
            "Sensibilidade NILM",
            "Acurácia balanceada",
            "AUPRC HSIL",
        ],
        rows,
        colsep_pt=4,
    )


def origin_probe(L: Ledgers) -> str:
    pairs = (
        ("val:lsil+nilm:herlev-vs-sipakmed", "Herlev e SIPaKMeD"),
        ("val:lsil+nilm:herlev-vs-cric", "Herlev e CRIC"),
        ("val:lsil+nilm:cric-vs-sipakmed", "CRIC e SIPaKMeD"),
    )
    rows = [
        [name]
        + [
            with_ci(L.entry("model2_origin_probe", pair, clf, "auroc_origin"), ratio)
            for clf in ("model1_stacking", "model1_efficientnet", "model2")
        ]
        for pair, name in pairs
    ]
    return table(
        "Teste de atalho de origem: área sob a curva ROC de uma regressão logística que prevê a base de origem "
        "a partir das probabilidades do classificador, nas células LSIL e NILM da validação, com validação cruzada "
        "agrupada e IC 95\\%. O valor 0,500 corresponde ao acaso.",
        "tab:origem",
        f"{LEFT}X {RIGHT}p{{3.4cm}} {RIGHT}p{{3.4cm}} {RIGHT}p{{3.4cm}}",
        ["Par de bases", STACKING, EFFNET_M1, "Modelo 2"],
        rows,
    )


def fullfield(L: Ledgers) -> str:
    t, c = "fullfield_test", "fullfield_cric"
    arms = (
        ("A: recorte manual", "A_manual", "A_cric_annotated"),
        ("B1: YOLO e recortes", "B1_yolo", "B_yolo"),
        ("B2: Cellpose e recortes", "B2_cellpose", "B_cellpose"),
        ("C: campo inteiro", "C_full", None),
    )
    rows = []
    for name, sip, cric in arms:
        cric_max = "C_full" if cric is None else f"{cric}_max"
        cric_mean = "C_full" if cric is None else f"{cric}_mean"
        rows.append(
            [
                name,
                with_ci(L.entry(t, "test:max", sip, "auprc_field"), ratio),
                pct(L.value(t, "test:max", sip, "specificity_field")),
                with_ci(L.entry(c, "cric:abnormal", cric_max, "auroc_field"), ratio),
                with_ci(L.entry(c, "cric:abnormal", cric_mean, "auroc_field"), ratio),
                ratio(L.value(c, "cric:has_lsil_plus", cric_mean, "auroc_field")),
            ]
        )
    return table(
        "Experimento de campo inteiro: anormal contra NILM por imagem de campo. No SIPaKMeD, AUPRC com o maior "
        "escore entre as células e especificidade (\\%) no limiar escolhido na validação. No CRIC, área sob a curva "
        "ROC com o maior escore e com a média das células; LSIL+ é o campo com alguma célula LSIL, HSIL ou SCC. "
        "No CRIC, o braço A usa os núcleos anotados. IC 95\\% por \\textit{bootstrap} agrupado por imagem.",
        "tab:campo",
        f"{LEFT}p{{2.6cm}} {RIGHT}X {RIGHT}p{{1.6cm}} {RIGHT}X {RIGHT}X {RIGHT}p{{1.4cm}}",
        [
            "Braço",
            "SIPaKMeD: AUPRC",
            "SIPaKMeD: especificidade",
            "CRIC: AUROC (máximo)",
            "CRIC: AUROC (média)",
            "CRIC: AUROC LSIL+ (média)",
        ],
        rows,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    L = Ledgers()
    missing = [n for n in ("model2_test", "model2_origin_probe", "fullfield_test", "fullfield_cric") if not L.has(n)]
    if missing:
        print("faltam registros:", ", ".join(missing))
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    for name, text in (("mestra", master(L)), ("origem", origin_probe(L)), ("campo", fullfield(L))):
        path = args.out / f"{name}.tex"
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        print("gerado:", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
