from __future__ import annotations

import hashlib
import json
import math
import platform
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..config.paths import REPO_ROOT
from .resampling import BootstrapResult, Interval

METRICS_DIR = REPO_ROOT / "outputs" / "metrics"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit(root: Path = REPO_ROOT) -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return out.stdout.strip()


def git_dirty(root: Path = REPO_ROOT, paths: tuple[str, ...] = ("src", "configs", "models")) -> bool:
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
        return f"{self.dataset}|{self.classifier}|{self.metric}"


@dataclass
class Ledger:
    analysis: str
    inputs: dict[str, str] = field(default_factory=dict)
    protocol_sha256: str | None = None
    parameters: dict[str, Any] = field(default_factory=dict)
    entries: list[Entry] = field(default_factory=list)
    tables: dict[str, Any] = field(default_factory=dict)

    def add_input(self, path: Path) -> None:
        p = Path(path)
        name = p.resolve().relative_to(REPO_ROOT).as_posix() if p.resolve().is_relative_to(REPO_ROOT) else p.name
        self.inputs[name] = sha256_file(p)

    def add(self, entry: Entry) -> Entry:
        if any(e.key == entry.key for e in self.entries):
            raise ValueError(f"duplicate ledger entry: {entry.key}")
        self.entries.append(entry)
        return entry

    def add_value(self, dataset: str, classifier: str, metric: str, value: float, **kwargs: Any) -> Entry:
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
        bca = result.bca
        extra = dict(extra)
        extra["bca_low"] = bca.low
        extra["bca_high"] = bca.high
        extra["unstable"] = result.percentile.unstable
        return self.add_interval(dataset, classifier, metric, result.percentile, seed, n_cells, n_groups, **extra)

    def to_dict(self) -> dict[str, Any]:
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
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.analysis}.json"
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return path


def read_ledger(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
    return data


def read_all(directory: Path = METRICS_DIR) -> dict[str, dict[str, Any]]:
    return {p.stem: read_ledger(p) for p in sorted(Path(directory).glob("*.json"))}


def find_entry(ledger: dict[str, Any], dataset: str, classifier: str, metric: str) -> dict[str, Any]:
    for e in ledger["entries"]:
        if e["dataset"] == dataset and e["classifier"] == classifier and e["metric"] == metric:
            found: dict[str, Any] = e
            return found
    raise KeyError(f"{ledger['analysis']}: {dataset}|{classifier}|{metric}")
