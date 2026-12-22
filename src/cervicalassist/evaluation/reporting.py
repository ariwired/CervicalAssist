"""Formatação dos números em português e conferência dos textos contra os registros."""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .ledger import METRICS_DIR, read_ledger

PERCENT_DECIMALS = 2
RATIO_DECIMALS = 3
P_THRESHOLD = 0.001
LITERAL_TOKENS = (
    "ResNet50",
    "EfficientNet-B0",
    "ViT-B/16",
    "DNA-HPV",
    "CLAIM 2024",
    "TRIPOD+AI",
    "WCAG 2.2",
    "CC BY 4.0",
    "Grad-CAM",
)
ALLOWED_CONSTANTS = frozenset({"0,001"})


def _comma(text: str) -> str:
    return text.replace(".", ",")


def pct(value: float | None) -> str:
    """Percentual com duas casas; travessão se o valor não existir."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    return _comma(f"{value * 100:.{PERCENT_DECIMALS}f}") + "%"


def pp(value: float | None) -> str:
    """Diferença em pontos percentuais."""
    if value is None:
        return "—"
    return _comma(f"{value * 100:.{PERCENT_DECIMALS}f}") + " p.p."


def ratio(value: float | None) -> str:
    """Razão com três casas."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    return _comma(f"{value:.{RATIO_DECIMALS}f}")


def pvalue(value: float | None) -> str:
    """Valor de p com três casas, ou "< 0,001"."""
    if value is None:
        return "—"
    return "< 0,001" if value < P_THRESHOLD else _comma(f"{value:.{RATIO_DECIMALS}f}")


def count(value: float | None) -> str:
    """Contagem inteira."""
    return "—" if value is None else str(int(round(value)))


class Ledgers:
    """Acesso de leitura a todos os registros de uma pasta."""

    def __init__(self, directory: Path = METRICS_DIR):
        self.directory = directory
        self.data: dict[str, dict[str, Any]] = {p.stem: read_ledger(p) for p in sorted(directory.glob("*.json"))}

    def has(self, name: str) -> bool:
        """Informa se o registro existe."""
        return name in self.data

    def entry(self, name: str, dataset: str, classifier: str, metric: str) -> dict[str, Any] | None:
        """Busca uma entrada; None se ela não existir."""
        for e in self.data.get(name, {}).get("entries", []):
            if e["dataset"] == dataset and e["classifier"] == classifier and e["metric"] == metric:
                found: dict[str, Any] = e
                return found
        return None

    def value(self, name: str, dataset: str, classifier: str, metric: str) -> float | None:
        """Valor de uma entrada; None se ela não existir."""
        e = self.entry(name, dataset, classifier, metric)
        return None if e is None else e["value"]

    def table(self, name: str, key: str) -> Any:
        """Tabela gravada no registro; None se ela não existir."""
        return self.data.get(name, {}).get("tables", {}).get(key)


def with_ci(entry: dict[str, Any] | None, fmt: Any = pct) -> str:
    """Valor formatado, seguido do intervalo entre parênteses."""
    if entry is None or entry.get("value") is None:
        return "—"
    text = fmt(entry["value"])
    if entry.get("ci_low") is not None and entry.get("ci_high") is not None:
        text += f" ({fmt(entry['ci_low'])} a {fmt(entry['ci_high'])})"
    return text


def numeric_leaves(obj: Any) -> Iterator[float]:
    """Percorre uma estrutura e devolve todos os números."""
    if isinstance(obj, bool):
        yield float(obj)
    elif isinstance(obj, int | float):
        if not math.isnan(float(obj)):
            yield float(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from numeric_leaves(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from numeric_leaves(v)


def candidate_strings(value: float) -> set[str]:
    """Representações aceitas para um valor do ledger, nas regras de arredondamento.

    Percentual com duas casas, razão com três casas e inteiros quando o valor
    (ou o valor em pontos percentuais) é inteiro. Sinal negativo incluído.
    """
    magnitude = abs(value)
    out = {_comma(f"{magnitude * 100:.{PERCENT_DECIMALS}f}"), _comma(f"{magnitude:.{RATIO_DECIMALS}f}")}
    if float(magnitude).is_integer():
        out.add(str(int(magnitude)))
    scaled = round(magnitude * 100, 9)
    if float(scaled).is_integer():
        out.add(str(int(scaled)))
    return out


def ledger_candidates(ledgers: Ledgers) -> set[str]:
    """Todas as formas de escrita aceitas para os números dos registros."""
    out: set[str] = set(ALLOWED_CONSTANTS)
    for data in ledgers.data.values():
        for v in numeric_leaves({k: data[k] for k in ("entries", "tables", "parameters") if k in data}):
            out |= candidate_strings(v)
    return out


NUMBER = re.compile(r"(?<![\w-])-?\d+(?:,\d+)?")


def strip_non_numeric_context(markdown: str) -> str:
    """Remove código, links, datas e nomes próprios com algarismos antes da busca por números."""
    text = re.sub(r"`[^`]*`", " ", markdown)
    text = re.sub(r"\]\([^)]*\)", "]", text)
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    text = re.sub(r"\b\d{2}/\d{2}/\d{4}\b", " ", text)
    for token in LITERAL_TOKENS:
        text = text.replace(token, " ")
    return text


def unmatched_numbers(markdown: str, candidates: set[str]) -> list[str]:
    """Números do texto que não correspondem a nenhum valor registrado."""
    text = strip_non_numeric_context(markdown)
    return [m.group(0) for m in NUMBER.finditer(text) if m.group(0).lstrip("-") not in candidates]
