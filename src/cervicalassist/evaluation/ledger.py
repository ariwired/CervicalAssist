"""Registro dos resultados em JSON, com insumos, versões, semente e commit."""

from __future__ import annotations

import json
import math
import platform
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..config.integrity import sha256_file
from ..config.paths import REPO_ROOT
from .resampling import BootstrapResult, Interval

METRICS_DIR = REPO_ROOT / "outputs" / "metrics"


def git_commit(root: Path = REPO_ROOT) -> str:
    """Commit atual ou "unknown" se o git não estiver disponível."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return out.stdout.strip()


def git_dirty(root: Path = REPO_ROOT, paths: tuple[str, ...] = ("src", "configs", "models")) -> bool:
    """Informa se há alterações não commitadas nos caminhos dados; sem git, responde que sim."""
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain", "--", *paths],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return True
    return bool(out.stdout.strip())


def environment() -> dict[str, str]:
    """Versões do Python, do sistema e das bibliotecas numéricas."""
    import numpy
    import scipy
    import sklearn
    import statsmodels

    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "statsmodels": statsmodels.__version__,
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = str(torch.version.cuda) if torch.cuda.is_available() else "indisponível"
    except ImportError:
        info["torch"] = "ausente"
    return info


def _clean(value: Any) -> Any:
    """Converte tipos do NumPy e troca NaN e infinito por null."""
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    if hasattr(value, "item") and not hasattr(value, "__len__"):
        return _clean(value.item())
    if hasattr(value, "tolist"):
        return _clean(value.tolist())
    return value


@dataclass
class Entry:
    """Valor de uma métrica para um classificador num conjunto, com intervalo e tamanho da amostra."""

    dataset: str
    classifier: str
    metric: str
    value: float | None
    ci_low: float | None = None
    ci_high: float | None = None
    ci_method: str | None = None
    ci_level: float | None = None
    n_boot: int | None = None
    seed: int | None = None
    n_cells: int | None = None
    n_groups: int | None = None
    n_undefined: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> str:
        """Chave única da entrada no registro."""
        return f"{self.dataset}|{self.classifier}|{self.metric}"


@dataclass
class Ledger:
    """Registro de uma análise: insumos, parâmetros, métricas e tabelas."""

    analysis: str
    inputs: dict[str, str] = field(default_factory=dict)
    protocol_sha256: str | None = None
    parameters: dict[str, Any] = field(default_factory=dict)
    entries: list[Entry] = field(default_factory=list)
    tables: dict[str, Any] = field(default_factory=dict)

    def add_input(self, path: Path) -> None:
        """Registra o SHA-256 de um arquivo de entrada."""
        p = Path(path)
        name = p.resolve().relative_to(REPO_ROOT).as_posix() if p.resolve().is_relative_to(REPO_ROOT) else p.name
        self.inputs[name] = sha256_file(p)

    def add(self, entry: Entry) -> Entry:
        """Acrescenta uma entrada; chave repetida é erro."""
        if any(e.key == entry.key for e in self.entries):
            raise ValueError(f"duplicate ledger entry: {entry.key}")
        self.entries.append(entry)
        return entry

    def add_value(self, dataset: str, classifier: str, metric: str, value: float, **kwargs: Any) -> Entry:
        """Acrescenta um valor sem intervalo."""
        return self.add(Entry(dataset, classifier, metric, float(value), **kwargs))

    def add_interval(
        self,
        dataset: str,
        classifier: str,
        metric: str,
        interval: Interval,
        seed: int,
        n_cells: int,
        n_groups: int,
        **extra: Any,
    ) -> Entry:
        """Acrescenta um valor com intervalo por bootstrap agrupado."""
        return self.add(
            Entry(
                dataset,
                classifier,
                metric,
                interval.estimate,
                interval.low,
                interval.high,
                f"cluster-bootstrap-{interval.method}",
                interval.level,
                interval.n_boot,
                seed,
                n_cells,
                n_groups,
                interval.n_undefined,
                dict(extra),
            )
        )

    def add_bootstrap(
        self,
        dataset: str,
        classifier: str,
        metric: str,
        result: BootstrapResult,
        seed: int,
        n_cells: int,
        n_groups: int,
        **extra: Any,
    ) -> Entry:
        """Acrescenta o intervalo percentil e guarda o BCa como informação extra."""
        bca = result.bca
        extra = dict(extra)
        extra["bca_low"] = bca.low
        extra["bca_high"] = bca.high
        extra["unstable"] = result.percentile.unstable
        return self.add_interval(dataset, classifier, metric, result.percentile, seed, n_cells, n_groups, **extra)

    def to_dict(self) -> dict[str, Any]:
        """Conteúdo do registro, com data, commit e ambiente."""
        return _clean(
            {
                "analysis": self.analysis,
                "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                "commit": git_commit(),
                "environment": environment(),
                "inputs": self.inputs,
                "protocol_sha256": self.protocol_sha256,
                "parameters": self.parameters,
                "entries": [asdict(e) for e in self.entries],
                "tables": self.tables,
            }
        )

    def write(self, directory: Path = METRICS_DIR) -> Path:
        """Grava o registro em outputs/metrics com o nome da análise."""
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.analysis}.json"
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n")
        return path


def read_ledger(path: Path) -> dict[str, Any]:
    """Lê um registro."""
    data: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
    return data


def read_all(directory: Path = METRICS_DIR) -> dict[str, dict[str, Any]]:
    """Lê todos os registros de uma pasta, pelo nome do arquivo."""
    return {p.stem: read_ledger(p) for p in sorted(Path(directory).glob("*.json"))}


def find_entry(ledger: dict[str, Any], dataset: str, classifier: str, metric: str) -> dict[str, Any]:
    """Busca uma entrada; levanta KeyError se ela não existir."""
    for e in ledger["entries"]:
        if e["dataset"] == dataset and e["classifier"] == classifier and e["metric"] == metric:
            found: dict[str, Any] = e
            return found
    raise KeyError(f"{ledger['analysis']}: {dataset}|{classifier}|{metric}")
