"""Regras de prioridade da fila e escolha do limiar de HSIL.

A avaliação e a API usam a mesma classe, de modo que a política medida é a que o
sistema executa.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ..config.integrity import sha256_file
from ..config.paths import REPO_ROOT
from ..evaluation.metrics import HSIL, IntArray
from ..evaluation.selective import agreement_level, normalized_entropy

DEFAULT_POLICY_PATH = REPO_ROOT / "configs" / "triage_policy.yaml"

PRIORITY = "prioritaria"
INCONCLUSIVE = "inconclusiva"
ROUTINE = "rotina"
PRIORITY_ORDER: tuple[str, str, str] = (PRIORITY, INCONCLUSIVE, ROUTINE)

RULE_HSIL_THRESHOLD = "hsil_threshold"
RULE_BASE_HSIL_DISAGREEMENT = "base_hsil_disagreement"
RULE_NO_AGREEMENT = "no_agreement"
RULE_HIGH_ENTROPY = "high_entropy"
RULE_NONE = "none"
RULES: tuple[str, ...] = (
    RULE_HSIL_THRESHOLD,
    RULE_BASE_HSIL_DISAGREEMENT,
    RULE_NO_AGREEMENT,
    RULE_HIGH_ENTROPY,
    RULE_NONE,
)

RULE_TEXT = {
    RULE_HSIL_THRESHOLD: "P(HSIL) acima do limiar de triagem",
    RULE_BASE_HSIL_DISAGREEMENT: "um modelo sugere HSIL e os modelos discordam",
    RULE_NO_AGREEMENT: "os três modelos discordam entre si",
    RULE_HIGH_ENTROPY: "incerteza elevada na sugestão",
    RULE_NONE: "sem sinal de alerta",
}


@dataclass(frozen=True)
class TriageDecision:
    """Prioridade de uma célula, com a regra que a definiu e os sinais usados."""

    priority: str
    rule: str
    reason: str
    hsil_probability: float
    entropy: float
    agreement: int


@dataclass(frozen=True)
class TriagePolicy:
    """Limiares da política, com a versão e o hash do arquivo de onde vieram."""

    hsil_threshold: float
    entropy_threshold: float
    version: str
    sha256: str = ""

    def classify(self, ensemble_probs: Any, base_predictions: Any) -> tuple[IntArray, IntArray]:
        """Aplica a política a um lote e devolve índices de prioridade e de regra.

        A fila prioritária tem precedência: entra nela a célula cujo P(HSIL) do
        ensemble atinge o limiar, ou em que algum modelo-base prevê HSIL sem
        unanimidade. Depois vêm as inconclusivas, quando os três modelos votam
        em classes distintas ou a entropia normalizada atinge o limiar.
        """
        probs = np.asarray(ensemble_probs, dtype=np.float64)
        votes = np.asarray(base_predictions, dtype=np.int64)
        agreement = agreement_level(votes)
        entropy = normalized_entropy(probs)
        above = probs[:, HSIL] >= self.hsil_threshold
        base_hsil = (votes == HSIL).any(axis=1) & (agreement < votes.shape[1])
        scattered = agreement == 1
        uncertain = entropy >= self.entropy_threshold

        rule = np.full(probs.shape[0], RULES.index(RULE_NONE), dtype=np.int64)
        for name, mask in (
            (RULE_HIGH_ENTROPY, uncertain),
            (RULE_NO_AGREEMENT, scattered),
            (RULE_BASE_HSIL_DISAGREEMENT, base_hsil),
            (RULE_HSIL_THRESHOLD, above),
        ):
            rule[mask] = RULES.index(name)
        priority = np.full(probs.shape[0], PRIORITY_ORDER.index(ROUTINE), dtype=np.int64)
        priority[scattered | uncertain] = PRIORITY_ORDER.index(INCONCLUSIVE)
        priority[above | base_hsil] = PRIORITY_ORDER.index(PRIORITY)
        return priority, rule

    def decide(self, ensemble_probs: Any, base_predictions: Any) -> TriageDecision:
        """Aplica a política a uma única célula."""
        probs = np.asarray(ensemble_probs, dtype=np.float64).reshape(1, -1)
        votes = np.asarray(base_predictions, dtype=np.int64).reshape(1, -1)
        priority, rule = self.classify(probs, votes)
        rule_name = RULES[int(rule[0])]
        return TriageDecision(
            PRIORITY_ORDER[int(priority[0])],
            rule_name,
            RULE_TEXT[rule_name],
            float(probs[0, HSIL]),
            float(normalized_entropy(probs)[0]),
            int(agreement_level(votes)[0]),
        )


def load_policy(path: Path | None = None) -> TriagePolicy:
    """Lê a política do caminho dado ou de configs/triage_policy.yaml."""
    p = Path(path or DEFAULT_POLICY_PATH)
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    return TriagePolicy(
        float(data["hsil_threshold"]),
        float(data["entropy_threshold"]),
        str(data["version"]),
        sha256_file(p),
    )


def select_hsil_threshold(hsil_scores_of_hsil_cells: Any, target_recall: float) -> float:
    """Maior limiar de P(HSIL) que mantém o recall de HSIL no alvo.

    Entre as células HSIL, ordena P(HSIL) de forma decrescente e devolve o
    valor na posição ceil(alvo vezes n); com a regra maior ou igual, pelo
    menos essa quantidade de células HSIL fica na fila prioritária.
    """
    scores = np.sort(np.asarray(hsil_scores_of_hsil_cells, dtype=np.float64))[::-1]
    if scores.size == 0:
        raise ValueError("no HSIL cells to select a threshold")
    needed = int(np.ceil(target_recall * scores.size - 1e-12))
    return float(scores[max(needed, 1) - 1])
