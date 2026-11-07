"""Diretórios de saída e registro de execução das avaliações.

Cada execução grava em um diretório novo, carimbado com data e hora, e
inclui um ``run.json`` com a revisão do código, os SHA-256 de todos os
arquivos de entrada e os parâmetros usados. Assim nenhum resultado anterior
é sobrescrito e todo número reportado aponta para sua origem.
"""

from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

from .. import __version__
from ..config import EVALUATION_DIR, REPO_ROOT, git_revision, sha256_file


def new_run_dir(kind: str, base: Path = EVALUATION_DIR) -> Path:
    """Cria ``<base>/<kind>_<AAAAMMDD-HHMMSS>`` e o devolve.

    Raises:
        FileExistsError: Se o diretório já existir (duas execuções no mesmo
            segundo).
    """
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = base / f"{kind}_{stamp}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def file_hashes(paths: list[Path]) -> dict[str, str]:
    """SHA-256 de cada arquivo, indexado pelo caminho relativo à raiz quando possível."""
    out = {}
    for p in paths:
        p = Path(p)
        try:
            key = str(p.resolve().relative_to(REPO_ROOT))
        except ValueError:
            key = str(p)
        out[key] = sha256_file(p)
    return out


def write_run_record(out_dir: Path, kind: str, inputs: list[Path], parameters: dict, extra: dict | None = None) -> Path:
    """Grava ``run.json`` descrevendo a execução.

    Args:
        out_dir: Diretório da execução.
        kind: Tipo de avaliação (``internal``, ``cric``, ...).
        inputs: Arquivos lidos, cujos hashes são registrados.
        parameters: Parâmetros da execução (semente, réplicas etc.).
        extra: Campos adicionais.

    Returns:
        Caminho do ``run.json``.
    """
    import numpy
    import sklearn
    import torch

    record = {
        "kind": kind,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "package_version": __version__,
        "code_revision": git_revision(),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": numpy.__version__,
            "scikit-learn": sklearn.__version__,
            "torch": torch.__version__,
        },
        "inputs_sha256": file_hashes(inputs),
        "parameters": parameters,
        **(extra or {}),
    }
    path = out_dir / "run.json"
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return path


def write_json(path: Path, data) -> None:
    """Grava ``data`` como JSON UTF-8 indentado."""
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
