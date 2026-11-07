"""Catálogo opcional de imagens de exemplo para a demonstração.

O catálogo é gerado por ``scripts/prepare_demo_samples.py`` em
``demo/samples/`` e não é versionado, porque as imagens pertencem aos
conjuntos SIPaKMeD e Herlev.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from ..config import SAMPLES_DIR

logger = logging.getLogger("cervicalassist.app")

CATALOG_NAME = "samples.json"


@dataclass(frozen=True)
class Sample:
    """Imagem de exemplo do conjunto de teste interno.

    Attributes:
        path: Arquivo da imagem original (sem CLAHE).
        title: Rótulo curto exibido no seletor.
        origin: Perfil de pré-processamento (``sipakmed`` ou ``herlev``).
        true_label: Rótulo Bethesda harmonizado.
        native_class: Classe nativa do conjunto de origem.
        note: Por que o exemplo foi incluído.
    """

    path: Path
    title: str
    origin: str
    true_label: str
    native_class: str
    note: str


def load_samples(directory: Path = SAMPLES_DIR) -> list[Sample]:
    """Lê o catálogo de exemplos, ignorando entradas cujo arquivo não existe.

    Args:
        directory: Pasta com ``samples.json`` e as imagens.

    Returns:
        Lista de exemplos; vazia se o catálogo não existir ou for ilegível.
    """
    catalog = directory / CATALOG_NAME
    if not catalog.is_file():
        return []
    try:
        entries = json.loads(catalog.read_text(encoding="utf-8"))["samples"]
        samples = [
            Sample(
                path=directory / e["file"],
                title=e["title"],
                origin=e["origin"],
                true_label=e["true_label"],
                native_class=e["native_class"],
                note=e.get("note", ""),
            )
            for e in entries
        ]
    except (OSError, ValueError, KeyError, TypeError):
        logger.exception("Catálogo de exemplos ilegível: %s", catalog)
        return []
    return [s for s in samples if s.path.is_file()]
