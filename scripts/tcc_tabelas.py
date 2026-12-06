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


def table(caption: str, label: str, colspec: str, header: list[str], rows: list[list[str]]) -> str:
    lines = [
        "% Gerado por scripts/tcc_tabelas.py a partir de outputs/metrics; não editar à mão.",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\scriptsize",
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


def master(L: Ledgers) -> str:
    """Modelo 1 e modelo 2 em cada avaliação, com o tipo de cada avaliação."""
    items = [
        (
            "Modelo 1 (\\textit{stacking})",
            "Herlev, teste interno",
            "Interna",
            "internal_test",
            "test:herlev",
            "stacking",
        ),
        ("Modelo 1 (\\textit{stacking})", "CRIC, 400 imagens", "Externa", "external_cric", "cric", "stacking"),
        (
            "Modelo 1 (\\textit{stacking})",
            "CRIC, teste do modelo 2",
            "Externa",
            "model2_test",
            "test:cric",
            "model1_stacking",
        ),
        ("Modelo 2", "Herlev, teste interno", "Interna", "model2_test", "test:herlev", "model2"),
        ("Modelo 2", "CRIC, teste do modelo 2", "Mesmo domínio do treino", "model2_test", "test:cric", "model2"),
    ]
    rows = []
    for name, dataset_name, kind, ledger, dataset, clf in items:
        rows.append(
            [name, dataset_name, kind]
            + [
                with_ci(L.entry(ledger, dataset, clf, "sensitivity_HSIL")),
                pct(L.value(ledger, dataset, clf, "hsil_to_nilm_rate")),
                pct(L.value(ledger, dataset, clf, "sensitivity_NILM")),
                pct(L.value(ledger, dataset, clf, "balanced_accuracy")),
                ratio(L.value(ledger, dataset, clf, "auprc_HSIL")),
            ]
        )
    return table(
        "Modelo 1 e modelo 2 por conjunto de avaliação, com a classe de maior probabilidade como sugestão. "
        "Valores em porcentagem, exceto a AUPRC, com IC 95\\% por \\textit{bootstrap} agrupado por imagem de origem. "
        "O teste do CRIC é externo para o modelo 1 e do mesmo domínio do treino para o modelo 2.",
        "tab:mestra",
        ">{\\raggedright\\arraybackslash}p{2.1cm} >{\\raggedright\\arraybackslash}p{2.0cm} "
        ">{\\raggedright\\arraybackslash}p{1.6cm} >{\\raggedleft\\arraybackslash}X "
        ">{\\raggedleft\\arraybackslash}p{1.1cm} >{\\raggedleft\\arraybackslash}p{1.1cm} "
        ">{\\raggedleft\\arraybackslash}p{1.3cm} >{\\raggedleft\\arraybackslash}p{1.0cm}",
        [
            "Classificador",
            "Conjunto",
            "Avaliação",
            "Sensibilidade HSIL",
            "HSIL sugerida como NILM",
            "Sensibilidade NILM",
            "Acurácia balanceada",
            "AUPRC HSIL",
        ],
        rows,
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
            for clf in ("model1_stacking", "model2")
        ]
        for pair, name in pairs
    ]
    return table(
        "Teste de atalho de origem: área sob a curva ROC de uma regressão logística que prevê a base de origem "
        "a partir das probabilidades do classificador, nas células LSIL e NILM da validação, com validação cruzada "
        "agrupada e IC 95\\%. O valor 0,500 corresponde ao acaso.",
        "tab:origem",
        f"{LEFT}X {RIGHT}p{{4.0cm}} {RIGHT}p{{4.0cm}}",
        ["Par de bases", "Modelo 1 (\\textit{stacking})", "Modelo 2"],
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
