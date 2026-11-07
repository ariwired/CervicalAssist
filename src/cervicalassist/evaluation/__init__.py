"""Avaliação técnica: teste interno, base externa (CRIC) e análises de robustez.

Pacote lateral, como ``research``: consome o núcleo e nunca é importado por
ele. Cada execução grava em diretório novo de ``results/evaluation`` com um
``run.json`` que registra versão do código, *hashes* das entradas e
parâmetros.
"""

from .compare import bootstrap_table, descriptive_metrics, disagreement_summary, pairwise_mcnemar
from .stats import classification_metrics, grouped_bootstrap_ci, holm, mcnemar

__all__ = [
    "bootstrap_table",
    "classification_metrics",
    "descriptive_metrics",
    "disagreement_summary",
    "grouped_bootstrap_ci",
    "holm",
    "mcnemar",
    "pairwise_mcnemar",
]
