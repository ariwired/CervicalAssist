"""Bootstrap agrupado por imagem, vetorizado, com intervalos percentil e BCa.

As células da mesma imagem não são independentes; por isso cada réplica sorteia
imagens inteiras, dentro de cada base de origem.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import norm

from .metrics import FloatArray, IntArray, safe_divide

Statistic = Callable[[FloatArray], FloatArray]

DEFAULT_B = 10_000
CHUNK = 500


@dataclass(frozen=True)
class ClusterDesign:
    """Grupo de cada célula e estrato de cada grupo."""

    group_index: IntArray
    group_labels: tuple[str, ...]
    stratum_of_group: IntArray
    stratum_labels: tuple[str, ...]

    @property
    def n_cells(self) -> int:
        """Número de células."""
        return int(self.group_index.shape[0])

    @property
    def n_groups(self) -> int:
        """Número de grupos."""
        return len(self.group_labels)

    @classmethod
    def from_labels(cls, groups: Sequence[str], strata: Sequence[str] | None = None) -> ClusterDesign:
        """Monta o desenho a partir dos rótulos; um grupo não pode ter dois estratos."""
        g = np.asarray(list(groups), dtype=object)
        labels, index = np.unique(g, return_inverse=True)
        if strata is None:
            return cls(index.astype(np.int64), tuple(map(str, labels)), np.zeros(len(labels), dtype=np.int64), ("all",))
        s = np.asarray(list(strata), dtype=object)
        s_labels, s_index = np.unique(s, return_inverse=True)
        stratum_of_group = np.full(len(labels), -1, dtype=np.int64)
        for gi, si in zip(index, s_index, strict=True):
            if stratum_of_group[gi] not in (-1, si):
                raise ValueError(f"group {labels[gi]!r} spans more than one stratum")
            stratum_of_group[gi] = si
        return cls(index.astype(np.int64), tuple(map(str, labels)), stratum_of_group, tuple(map(str, s_labels)))

    def subset(self, mask: Any) -> ClusterDesign:
        """Desenho só com as células da máscara e os grupos que restam."""
        m = np.asarray(mask, dtype=bool)
        groups = [self.group_labels[i] for i in self.group_index[m]]
        strata = [self.stratum_labels[self.stratum_of_group[i]] for i in self.group_index[m]]
        return ClusterDesign.from_labels(groups, strata)


def draw_group_indices(design: ClusterDesign, n_boot: int, seed: int) -> list[IntArray]:
    """Sorteia, por estrato, os grupos de cada réplica do bootstrap.

    Devolve uma matriz por estrato, com uma linha por réplica e tantas colunas
    quantos grupos o estrato tem. Os valores são índices globais de grupo.
    """
    rng = np.random.default_rng(seed)
    out: list[IntArray] = []
    for s in range(len(design.stratum_labels)):
        members = np.flatnonzero(design.stratum_of_group == s)
        picks = rng.integers(0, members.shape[0], size=(n_boot, members.shape[0]))
        out.append(members[picks].astype(np.int64))
    return out


def counts_from_indices(design: ClusterDesign, indices: list[IntArray]) -> FloatArray:
    """Quantas vezes cada grupo aparece em cada réplica."""
    n_boot = indices[0].shape[0]
    counts = np.zeros((n_boot, design.n_groups), dtype=np.float64)
    rows = np.arange(n_boot)[:, None]
    for idx in indices:
        np.add.at(counts, (np.broadcast_to(rows, idx.shape), idx), 1.0)
    return counts


def group_counts(design: ClusterDesign, n_boot: int = DEFAULT_B, seed: int = 0) -> FloatArray:
    """Sorteia as réplicas e devolve as multiplicidades dos grupos."""
    return counts_from_indices(design, draw_group_indices(design, n_boot, seed))


def aggregate_by_group(features: Any, design: ClusterDesign) -> FloatArray:
    """Soma os atributos das células de cada grupo."""
    f = np.asarray(features, dtype=np.float64)
    if f.ndim == 1:
        f = f[:, None]
    out = np.zeros((design.n_groups, f.shape[1]), dtype=np.float64)
    np.add.at(out, design.group_index, f)
    return out


def replicate_sums(group_features: FloatArray, counts: FloatArray) -> FloatArray:
    """Somas dos atributos em cada réplica."""
    return np.asarray(counts @ group_features, dtype=np.float64)


def jackknife_sums(group_features: FloatArray) -> FloatArray:
    """Somas dos atributos com um grupo retirado por vez."""
    return np.asarray(group_features.sum(axis=0)[None, :] - group_features, dtype=np.float64)


@dataclass(frozen=True)
class Interval:
    """Estimativa com limites, método, nível e número de réplicas indefinidas."""

    estimate: float
    low: float
    high: float
    method: str
    level: float
    n_boot: int
    n_undefined: int

    @property
    def unstable(self) -> bool:
        """Verdadeiro se mais de 1% das réplicas ficou indefinido."""
        return self.n_boot > 0 and self.n_undefined / self.n_boot > 0.01


def percentile_interval(estimate: float, replicates: Any, level: float = 0.95) -> Interval:
    """Intervalo percentil, sem as réplicas indefinidas."""
    r = np.asarray(replicates, dtype=np.float64)
    defined = r[~np.isnan(r)]
    alpha = 1.0 - level
    if defined.size == 0:
        return Interval(estimate, float("nan"), float("nan"), "percentile", level, int(r.size), int(r.size))
    low, high = np.quantile(defined, [alpha / 2, 1 - alpha / 2])
    return Interval(estimate, float(low), float(high), "percentile", level, int(r.size), int(r.size - defined.size))


def bca_interval(estimate: float, replicates: Any, jackknife: Any, level: float = 0.95) -> Interval:
    """Intervalo BCa com aceleração estimada por jackknife de grupos.

    O viés vem da fração de réplicas abaixo da estimativa pontual e a
    aceleração da assimetria dos valores obtidos ao retirar um grupo por vez.
    Devolve limites indefinidos quando a correção não pode ser calculada.
    """
    r = np.asarray(replicates, dtype=np.float64)
    defined = r[~np.isnan(r)]
    jack = np.asarray(jackknife, dtype=np.float64)
    jack = jack[~np.isnan(jack)]
    n_undefined = int(r.size - defined.size)
    nan_result = Interval(estimate, float("nan"), float("nan"), "bca", level, int(r.size), n_undefined)
    if defined.size == 0 or jack.size < 2 or np.isnan(estimate):
        return nan_result
    below = (np.sum(defined < estimate) + 0.5 * np.sum(defined == estimate)) / defined.size
    if below <= 0.0 or below >= 1.0:
        return nan_result
    z0 = norm.ppf(below)
    d = jack.mean() - jack
    den = 6.0 * (np.sum(d**2) ** 1.5)
    accel = float(np.sum(d**3) / den) if den > 0 else 0.0
    alpha = 1.0 - level
    limits = []
    for q in (alpha / 2, 1 - alpha / 2):
        z = norm.ppf(q)
        limits.append(norm.cdf(z0 + (z0 + z) / (1 - accel * (z0 + z))))
    low, high = np.quantile(defined, limits)
    return Interval(estimate, float(low), float(high), "bca", level, int(r.size), n_undefined)


@dataclass(frozen=True)
class BootstrapResult:
    """Estimativa, réplicas e os dois intervalos de uma estatística."""

    estimate: float
    replicates: FloatArray
    percentile: Interval
    bca: Interval

    def lower_bound(self, level: float = 0.95) -> float:
        """Limite inferior unilateral no nível dado."""
        defined = self.replicates[~np.isnan(self.replicates)]
        return float(np.quantile(defined, 1.0 - level)) if defined.size else float("nan")


def bootstrap_statistic(
    statistic: Statistic,
    group_features: FloatArray,
    counts: FloatArray,
    level: float = 0.95,
) -> BootstrapResult:
    """Bootstrap agrupado de uma estatística que depende só de somas por grupo.

    A estatística recebe as somas dos atributos (uma linha por réplica) e
    devolve um valor por linha. As réplicas vêm do produto da matriz de
    multiplicidades dos grupos pela matriz de atributos agregados por grupo.
    """
    estimate = float(statistic(group_features.sum(axis=0)[None, :])[0])
    reps = np.asarray(statistic(replicate_sums(group_features, counts)), dtype=np.float64)
    jack = np.asarray(statistic(jackknife_sums(group_features)), dtype=np.float64)
    return BootstrapResult(
        estimate,
        reps,
        percentile_interval(estimate, reps, level),
        bca_interval(estimate, reps, jack, level),
    )


def difference(stat_a: Statistic, stat_b: Statistic, width_a: int) -> Statistic:
    """Diferença entre duas estatísticas calculadas sobre blocos vizinhos de colunas."""

    def fn(sums: FloatArray) -> FloatArray:
        return np.asarray(stat_a(sums[..., :width_a]) - stat_b(sums[..., width_a:]), dtype=np.float64)

    return fn


def paired_difference(
    stat_a: Statistic,
    features_a: FloatArray,
    stat_b: Statistic,
    features_b: FloatArray,
    counts: FloatArray,
    level: float = 0.95,
) -> BootstrapResult:
    """Diferença entre dois classificadores nas mesmas réplicas."""
    joint = np.hstack([features_a, features_b])
    return bootstrap_statistic(difference(stat_a, stat_b, features_a.shape[1]), joint, counts, level)


def independent_difference(a: BootstrapResult, b: BootstrapResult, level: float = 0.95) -> BootstrapResult:
    """Diferença entre dois conjuntos sem células em comum, sem intervalo BCa."""
    estimate = a.estimate - b.estimate
    n = min(a.replicates.shape[0], b.replicates.shape[0])
    reps = a.replicates[:n] - b.replicates[:n]
    pct = percentile_interval(estimate, reps, level)
    nan_bca = Interval(estimate, float("nan"), float("nan"), "bca", level, n, pct.n_undefined)
    return BootstrapResult(estimate, reps, pct, nan_bca)


@dataclass(frozen=True)
class RankedLevels:
    """Atributos agregados por grupo e por nível distinto de escore.

    A matriz tem eixos grupo, nível e atributo, com os níveis em ordem
    crescente de escore. Serve para estatísticas de ordenação (AUROC, precisão
    média, cobertura-risco) sob reamostragem de grupos.
    """

    levels: FloatArray
    table: FloatArray


def ranked_levels(score: Any, features: Any, design: ClusterDesign) -> RankedLevels:
    """Agrega os atributos por grupo e por valor distinto do escore."""
    s = np.asarray(score, dtype=np.float64)
    f = np.asarray(features, dtype=np.float64)
    if f.ndim == 1:
        f = f[:, None]
    levels, inverse = np.unique(s, return_inverse=True)
    table = np.zeros((design.n_groups, levels.shape[0], f.shape[1]), dtype=np.float64)
    np.add.at(table, (design.group_index, inverse), f)
    return RankedLevels(levels, table)


def _level_sums(ranked: RankedLevels, weights: FloatArray) -> FloatArray:
    """Somas por nível em cada réplica, a partir dos pesos dos grupos."""
    return np.asarray(np.einsum("bg,guk->buk", weights, ranked.table), dtype=np.float64)


def auroc_from_levels(level_sums: FloatArray) -> FloatArray:
    """AUROC com empates contados pela metade."""
    pos = level_sums[..., 0]
    neg = level_sums[..., 1]
    below = np.cumsum(neg, axis=-1) - neg
    wins = (pos * (below + 0.5 * neg)).sum(axis=-1)
    return safe_divide(wins, pos.sum(axis=-1) * neg.sum(axis=-1))


def average_precision_from_levels(level_sums: FloatArray) -> FloatArray:
    """Precisão média, do maior ao menor escore."""
    pos = level_sums[..., ::-1, 0]
    neg = level_sums[..., ::-1, 1]
    cum_pos = np.cumsum(pos, axis=-1)
    precision = safe_divide(cum_pos, cum_pos + np.cumsum(neg, axis=-1))
    return safe_divide(np.nansum(pos * precision, axis=-1), pos.sum(axis=-1))


def aurc_from_levels(level_sums: FloatArray) -> FloatArray:
    """Área sob a curva cobertura-risco com níveis em ordem crescente de incerteza.

    Para cada nível, o risco é a taxa de erro acumulada entre as células com
    incerteza menor ou igual; a área é a média desse risco ponderada pelo
    número de células do nível. Sem empates, coincide com a média do risco em
    cada cobertura k/n.
    """
    weight = level_sums[..., 0]
    errors = level_sums[..., 1]
    risk = safe_divide(np.cumsum(errors, axis=-1), np.cumsum(weight, axis=-1))
    return safe_divide(np.nansum(weight * risk, axis=-1), weight.sum(axis=-1))


def bootstrap_ranked(
    statistic: Statistic,
    ranked: RankedLevels,
    counts: FloatArray,
    level: float = 0.95,
) -> BootstrapResult:
    """Bootstrap agrupado de uma estatística de ordenação, calculado em blocos de réplicas."""
    ones = np.ones((1, ranked.table.shape[0]), dtype=np.float64)
    estimate = float(statistic(_level_sums(ranked, ones))[0])
    reps = np.concatenate(
        [statistic(_level_sums(ranked, counts[i : i + CHUNK])) for i in range(0, counts.shape[0], CHUNK)]
    )
    n_groups = ranked.table.shape[0]
    leave_one_out = np.ones((n_groups, n_groups), dtype=np.float64) - np.eye(n_groups)
    jack = np.concatenate(
        [statistic(_level_sums(ranked, leave_one_out[i : i + CHUNK])) for i in range(0, n_groups, CHUNK)]
    )
    return BootstrapResult(
        estimate,
        reps,
        percentile_interval(estimate, reps, level),
        bca_interval(estimate, reps, jack, level),
    )


def seed_stability(first: Interval, second: Interval) -> float:
    """Maior mudança dos limites entre dois intervalos."""
    return float(max(abs(first.low - second.low), abs(first.high - second.high)))
