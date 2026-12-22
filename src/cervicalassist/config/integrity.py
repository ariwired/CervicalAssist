"""Verificação do SHA-256 dos artefatos antes do carregamento."""

from __future__ import annotations

import hashlib
from pathlib import Path

from ..errors import IntegrityError


def sha256_file(path: Path) -> str:
    """Calcula o SHA-256 do arquivo, lido em blocos de 1 MiB."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256(path: Path, expected: str | None, label: str) -> str:
    """Compara o arquivo com o hash esperado e devolve o hash calculado.

    Levanta IntegrityError se o manifesto não registra o hash ou se os dois diferem.
    """
    if not expected:
        raise IntegrityError(
            f"{label}: SHA-256 ausente no manifesto ({path}).",
            user_message=f"O manifesto não registra o hash de {label}; o artefato não pode ser verificado.",
        )
    actual = sha256_file(path)
    if actual != expected.lower():
        raise IntegrityError(
            f"{label}: SHA-256 {actual} difere do manifesto ({expected}) para {path}.",
            user_message=f"O arquivo de {label} não corresponde à versão registrada no manifesto.",
        )
    return actual
