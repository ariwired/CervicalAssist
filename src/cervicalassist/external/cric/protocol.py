"""Leitura do protocolo congelado da avaliação externa."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from ...config.integrity import sha256_file
from ...config.paths import REPO_ROOT
from ...errors import IntegrityError
from ...evaluation.ledger import git_dirty

PROTOCOL_PATH = REPO_ROOT / "configs" / "protocol_cric.yaml"
PROTOCOL_HASH_PATH = REPO_ROOT / "configs" / "protocol_cric.sha256"
GUARDED_PATHS: tuple[str, ...] = ("src", "configs", "models", "scripts")


def recorded_hash(path: Path = PROTOCOL_HASH_PATH) -> str:
    """SHA-256 registrado no congelamento."""
    return path.read_text(encoding="utf-8").split()[0].strip().lower()


def load_frozen_protocol(
    path: Path = PROTOCOL_PATH,
    hash_path: Path = PROTOCOL_HASH_PATH,
    require_clean_tree: bool = True,
) -> tuple[dict[str, Any], str]:
    """Carrega o protocolo congelado, recusando qualquer divergência.

    Falha se o arquivo de hash não existir, se o SHA-256 do protocolo diferir
    do registrado, ou se houver alterações não commitadas em código,
    configurações ou modelos.
    """
    if not path.is_file() or not hash_path.is_file():
        raise IntegrityError("Protocolo da avaliação externa não está congelado.")
    actual = sha256_file(path)
    if actual != recorded_hash(hash_path):
        raise IntegrityError("O protocolo da avaliação externa difere do hash congelado.")
    if require_clean_tree and git_dirty(REPO_ROOT, GUARDED_PATHS):
        raise IntegrityError("Há alterações não commitadas em src, configs ou models.")
    data: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data, actual


def verify_artifacts(protocol: dict[str, Any], root: Path = REPO_ROOT) -> None:
    """Confere cada artefato listado no protocolo; levanta IntegrityError se algum diferir."""
    for relative, expected in protocol["artifacts"].items():
        if sha256_file(root / relative) != expected:
            raise IntegrityError(f"Artefato {relative} difere do registrado no protocolo.")
