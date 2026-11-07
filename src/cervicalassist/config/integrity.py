"""Verificação de integridade e identificação de versão dos artefatos.

Fornece o hash SHA-256 usado para conferir checkpoints e meta-modelo contra
os valores registrados no manifest, e a revisão do Git usada para carimbar
cada execução de avaliação.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

from ..errors import IntegrityError
from .paths import REPO_ROOT

_CHUNK_SIZE = 1 << 20


def sha256_file(path: str | Path) -> str:
    """Calcula o SHA-256 de um arquivo em blocos de 1 MiB.

    Args:
        path: Arquivo a ser lido.

    Returns:
        Hash em hexadecimal minúsculo.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(path: str | Path, expected: str | None) -> str:
    """Confere o SHA-256 de ``path`` contra o valor esperado.

    Args:
        path: Arquivo a verificar.
        expected: Hash registrado. ``None`` desativa a comparação, mas o hash
            continua sendo calculado e devolvido.

    Returns:
        O hash efetivamente calculado.

    Raises:
        IntegrityError: Se ``expected`` for informado e divergir do calculado.
    """
    actual = sha256_file(path)
    if expected and actual.lower() != expected.lower():
        name = Path(path).name
        raise IntegrityError(
            f"SHA-256 de {path} = {actual}; registrado no manifest = {expected}",
            user_message=(
                f"O arquivo {name} não corresponde à soma de verificação registrada no manifest. "
                "Use o artefato original da IC."
            ),
        )
    return actual


def git_revision(repo_root: Path = REPO_ROOT) -> dict:
    """Identifica a revisão de código em uso.

    Args:
        repo_root: Raiz do repositório Git.

    Returns:
        Dicionário com ``commit`` (hash completo ou ``None`` fora de um
        repositório Git) e ``dirty`` (``True`` se houver alterações não
        commitadas em arquivos rastreados).
    """
    def _git(*args: str) -> str | None:
        try:
            out = subprocess.run(
                ["git", *args], cwd=repo_root, capture_output=True, text=True, timeout=5, check=True
            )
            return out.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {"commit": commit, "dirty": bool(status) if status is not None else None}
