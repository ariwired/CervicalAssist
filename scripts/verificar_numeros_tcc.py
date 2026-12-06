"""Confere cada número da monografia (tcc/main.tex e as tabelas incluídas) contra os registros.

Para cada número do corpo do texto, procura uma representação igual nos
registros de outputs/metrics (porcentagem com duas casas, razão com três ou
inteiro). Números que só batem depois de arredondar (inteiro ou uma casa) são
listados à parte, para conferência. Números estruturais (tamanho de entrada,
versões, anos, parâmetros de protocolo) ficam em ESTRUTURAIS, cada um com o
motivo. Qualquer outro número sem correspondência faz o script falhar.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from cervicalassist.config.paths import REPO_ROOT
from cervicalassist.evaluation.reporting import Ledgers, ledger_candidates, numeric_leaves

TEX = REPO_ROOT / "tcc" / "main.tex"

# Números que não vêm de um registro de resultado. Cada um com o motivo.
ESTRUTURAIS: dict[str, str] = {
    "224": "tamanho de entrada das redes (224 x 224)",
    "16": "bloco da ViT-B/16 (16 x 16)",
    "12": "classes nativas de SIPaKMeD e Herlev somadas",
    "4049": "células do SIPaKMeD (artigo da base)",
    "917": "células do Herlev (artigo da base)",
    "4966": "células de SIPaKMeD e Herlev somadas",
    "11534": "células do CRIC (artigo da base)",
    "1692": "células ASC-US, ASC-H e SCC do CRIC (11.534 menos as 9.842 NILM, LSIL e HSIL)",
    "400": "imagens do CRIC",
    "32": "limite mínimo de dimensão aceito pela API (pixels)",
    "4096": "limite máximo de dimensão aceito pela API (pixels)",
    "10000": "reamostragens do bootstrap da avaliação principal",
    "2000": "reamostragens do bootstrap das análises exploratórias",
    "90": "percentil da entropia e sensibilidade-alvo de 90% das análises exploratórias",
    "95": "nível dos intervalos e sensibilidade-alvo da política de fila",
    "80": "poder convencional do cálculo de poder",
    "5": "margem de não inferioridade da H1, em p.p.",
    "-5": "margem de não inferioridade da H1, em p.p.",
    "200": "execuções da medida de latência",
    "20": "execuções de aquecimento da medida de latência",
    "1024": "largura de tela do teste ponta a ponta",
    "60": "partição de treino do CRIC no modelo 2 (60%)",
    "512": "tamanho de entrada do classificador de campo inteiro",
    "140": "janela de recorte do CRIC (pixels), protocolo",
    "105": "janela reduzida da análise de sensibilidade (pixels)",
    "210": "janela ampliada da análise de sensibilidade (pixels)",
    "2,0": "limite de contraste do CLAHE",
    "1,0": "limite de contraste do CLAHE do Herlev na iniciação científica",
    "0,01": "regularização C da regressão logística",
    "3": "número de classes ou de modelos-base",
    "1": "contagem ou índice estrutural",
    "2": "contagem ou índice estrutural",
    "0": "zero estrutural",
    "6": "GPU de 6 GB",
    "3050": "modelo da GPU (RTX 3050)",
    "2026": "ano do rodapé institucional",
    "2016": "Resolução CNS 510/2016",
    "2024": "ano da incorporação do teste de HPV e da Lei 14.874/2024",
    "2025": "ano das diretrizes de rastreamento",
    "2028": "triênio da estimativa do INCA (2026 a 2028)",
    "19": "estimativa do INCA (cerca de 19 mil casos)",
    "99": "acurácias acima de 99% relatadas na literatura",
    "99,70": "acurácia relatada por Bhatt et al.",
    "65": "porcentagem relatada em referência ou parâmetro",
}

LAW = re.compile(r"n[º°o]\s*\d[\d.]*/\d{4}")
VERSION = re.compile(r"\b\d+\.\d+(?:\.\d+)*\b(?!,)")
THOUSANDS = re.compile(r"(?<![\d.,])\d{1,3}(?:\.\d{3})+(?:,\d+)?(?![\d.])")
NUMBER = re.compile(r"(?<![\w-])-?\d+(?:,\d+)?")


def expand_inputs(text: str, base: Path) -> str:
    def repl(match: re.Match[str]) -> str:
        path = base / match.group(1)
        if path.suffix != ".tex":
            path = path.with_suffix(".tex")
        return path.read_text(encoding="utf-8") if path.is_file() else ""

    return re.sub(r"\\input\{([^}]+)\}", repl, text)


def english_to_portuguese(match: re.Match[str]) -> str:
    """No abstract, 1,092 é milhar e 73.47 é decimal; converte para o formato do resto do texto."""
    block = re.sub(r"(?<=\d),(?=\d{3}\b)", "", match.group(0))
    return re.sub(r"(?<=\d)\.(?=\d)", ",", block)


def body(tex: str) -> str:
    text = tex.split("\\begin{document}", 1)[-1]
    text = re.sub(r"\\selectlanguage\{english\}.*?\\selectlanguage\{brazil\}", english_to_portuguese, text, flags=re.S)
    text = text.replace("--", " a ")
    text = re.sub(r"(?<!\\)%.*", "", text)
    text = re.sub(
        r"\\(?:label|ref|eqref|citep|citet|cite|bibliography|bibliographystyle)\*?(?:\[[^]]*\])?\{[^}]*\}", " ", text
    )
    text = re.sub(r"\\includegraphics(?:\[[^]]*\])?\{[^}]*\}", " ", text)
    text = re.sub(r"\\(?:vspace|hspace)\*?\{[^}]*\}", " ", text)
    text = re.sub(r"\\fontsize\{[^}]*\}\{[^}]*\}", " ", text)
    text = re.sub(r"\\rule\{[^}]*\}\{[^}]*\}", " ", text)
    text = re.sub(r"\\begin\{minipage\}(?:\[[^]]*\])?\{[^}]*\}", " ", text)
    text = re.sub(r"\\begin\{tabularx\}\{[^}]*\}\{(?:[^{}]|\{[^{}]*\})*\}", " ", text)
    text = re.sub(r"\\multicolumn\{\d+\}\{[^}]*\}", " ", text)
    text = re.sub(r"\[\s*width=[^]]*\]|\[\s*height=[^]]*\]", " ", text)
    text = text.replace("$-$", "-").replace("\\%", "%").replace("~", " ")
    text = re.sub(r"\$[^$]*\$", " ", text)
    text = LAW.sub(" ", text)
    text = re.sub(r"\b(?:Python|PyTorch|CUDA|torchvision|scikit-learn|NumPy)\s+[\d.]+", " ", text)
    text = re.sub(
        r"\b(?:EfficientNet-B0|ViT-B/16|ResNet50|YOLO11s|cyto3|H[12]|N\d+|SHA-256"
        r"|CC BY 4\.0|CLAIM 2024|TRIPOD\+AI|NBR \d+)\b",
        " ",
        text,
    )
    text = THOUSANDS.sub(lambda m: m.group(0).replace(".", ""), text)
    text = VERSION.sub(" ", text)
    return text


def rounded_candidates(L: Ledgers) -> set[str]:
    out: set[str] = set()
    for data in L.data.values():
        for v in numeric_leaves({k: data[k] for k in ("entries", "tables", "parameters") if k in data}):
            m = abs(v)
            for x in (m, m * 100):
                out.add(f"{x:.0f}")
                out.add(f"{x:.1f}".replace(".", ","))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tex", type=Path, default=TEX)
    args = ap.parse_args()
    tex = expand_inputs(args.tex.read_text(encoding="utf-8"), args.tex.parent)
    text = body(tex)
    L = Ledgers()
    exact = ledger_candidates(L)
    rounded = rounded_candidates(L)

    found = [(m.group(0), m.start()) for m in NUMBER.finditer(text)]
    n_exact, approx, structural, missing = 0, [], [], []
    for number, pos in found:
        key = number.lstrip("-")
        context = " ".join(text[max(0, pos - 50) : pos + 30].split())
        if key in exact:
            n_exact += 1
        elif number in ESTRUTURAIS or key in ESTRUTURAIS:
            structural.append((number, ESTRUTURAIS.get(number, ESTRUTURAIS.get(key, ""))))
        elif key in rounded and ("," in key or int(key.split(",")[0]) >= 10):
            approx.append((number, context))
        else:
            missing.append((number, context))

    print(f"números no texto: {len(found)}; iguais a um registro: {n_exact}; estruturais: {len(structural)}")
    if approx:
        print(f"\narredondados ({len(approx)}), conferir à mão:")
        for number, context in approx:
            print(f"  {number:>8}  ...{context}...")
    if missing:
        print(f"\nsem correspondência ({len(missing)}):")
        for number, context in missing:
            print(f"  {number:>8}  ...{context}...")
        return 1
    print("\nnenhum número sem correspondência.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
