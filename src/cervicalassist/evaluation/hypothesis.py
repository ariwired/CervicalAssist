"""Testes pareados, ajuste de comparações múltiplas, intervalos exatos e não inferioridade."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import beta, chi2
from statsmodels.stats.contingency_tables import mcnemar as _sm_mcnemar
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

from .metrics import FloatArray
from .resampling import BootstrapResult, ClusterDesign


@dataclass(frozen=True)
class PairedCounts:
    """Acertos e erros conjuntos de dois classificadores nas mesmas células."""

    both_correct: int
    only_a: int
    only_b: int
    both_wrong: int

    @property
    def n(self) -> int:
        """Total de células."""
        return self.both_correct + self.only_a + self.only_b + self.both_wrong


def paired_counts(correct_a: Any, correct_b: Any) -> PairedCounts:
    """Conta acertos e erros conjuntos."""
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    return PairedCounts(int(np.sum(a & b)), int(np.sum(a & ~b)), int(np.sum(~a & b)), int(np.sum(~a & ~b)))


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Valor de p do teste de McNemar exato; vale 1 se não houver discordantes."""
    if only_a + only_b == 0:
        return 1.0
    table = [[0, only_a], [only_b, 0]]
    return float(_sm_mcnemar(table, exact=True).pvalue)


@dataclass(frozen=True)
class ClusteredMcNemar:
    """Estatística, valor de p e número de grupos do teste agrupado."""

    statistic: float
    p_value: float
    n_clusters: int
    n_informative: int


def mcnemar_clustered(correct_a: Any, correct_b: Any, design: ClusterDesign) -> ClusteredMcNemar:
    """McNemar para pares agrupados segundo Durkalski et al. (2003).

    Para cada grupo k com n_k pares, b_k e c_k contam os pares em que só o
    primeiro ou só o segundo classificador acerta. A estatística é o quadrado
    da soma de (b_k - c_k)/n_k dividido pela soma dos quadrados desses termos,
    comparada à qui-quadrado com um grau de liberdade.
    """
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    n_k = np.bincount(design.group_index, minlength=design.n_groups).astype(np.float64)
    b_k = np.bincount(design.group_index, weights=(a & ~b).astype(np.float64), minlength=design.n_groups)
    c_k = np.bincount(design.group_index, weights=(~a & b).astype(np.float64), minlength=design.n_groups)
    present = n_k > 0
    d = (b_k[present] - c_k[present]) / n_k[present]
    den = float(np.sum(d**2))
    informative = int(np.sum(d != 0))
    if den == 0.0:
        return ClusteredMcNemar(float("nan"), 1.0, int(present.sum()), informative)
    stat = float(np.sum(d) ** 2 / den)
    return ClusteredMcNemar(stat, float(chi2.sf(stat, 1)), int(present.sum()), informative)


def holm(p_values: Any) -> FloatArray:
    """Valores de p ajustados pelo método de Holm."""
    p = np.asarray(p_values, dtype=np.float64)
    if p.size == 0:
        return p
    return np.asarray(multipletests(p, method="holm")[1], dtype=np.float64)


def wilson_interval(successes: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Intervalo de Wilson para uma proporção."""
    if n == 0:
        return float("nan"), float("nan")
    low, high = proportion_confint(successes, n, alpha=1.0 - level, method="wilson")
    return float(low), float(high)


def clopper_pearson(successes: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Intervalo exato de Clopper-Pearson para uma proporção."""
    if n == 0:
        return float("nan"), float("nan")
    alpha = 1.0 - level
    low = 0.0 if successes == 0 else float(beta.ppf(alpha / 2, successes, n - successes + 1))
    high = 1.0 if successes == n else float(beta.ppf(1 - alpha / 2, successes + 1, n - successes))
    return low, high


@dataclass(frozen=True)
class DiscordantRatio:
    """Razão de discordantes com intervalo."""

    ratio: float
    low: float
    high: float


def discordant_ratio(only_a: int, only_b: int, level: float = 0.95) -> DiscordantRatio:
    """Razão entre discordantes (só A acerta sobre só B acerta) com IC exato.

    O intervalo vem do IC de Clopper-Pearson para a proporção de discordantes
    favoráveis a A, transformado para a escala de razão p/(1-p).
    """
    n = only_a + only_b
    if n == 0:
        return DiscordantRatio(float("nan"), float("nan"), float("nan"))
    low, high = clopper_pearson(only_a, n, level)
    ratio = float("inf") if only_b == 0 else only_a / only_b
    return DiscordantRatio(ratio, low / (1 - low), float("inf") if high >= 1.0 else high / (1 - high))


@dataclass(frozen=True)
class NonInferiority:
    """Resultado do teste de não inferioridade."""

    difference: float
    lower_bound: float
    margin: float
    non_inferior: bool
    superior: bool
    level: float


def non_inferiority(result: BootstrapResult, margin: float, level: float = 0.95) -> NonInferiority:
    """Decisão de não inferioridade pela diferença pareada (novo menos comparador).

    Usa o limite inferior unilateral, igual ao percentil 1 - level das
    réplicas. Não inferior se o limite fica acima de menos a margem; superior
    se fica acima de zero.
    """
    lower = result.lower_bound(level)
    return NonInferiority(
        result.estimate,
        lower,
        margin,
        bool(lower > -margin),
        bool(lower > 0.0),
        level,
    )
