"""Caminhos canônicos do repositório.

Todos os caminhos relativos declarados no manifest ou em scripts são
resolvidos a partir de ``REPO_ROOT``, e não do diretório corrente, para que
o comportamento não dependa de onde o processo foi iniciado.
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
MODELS_DIR = REPO_ROOT / "models"
PREDICTIONS_DIR = REPO_ROOT / "results" / "predictions"
EVALUATION_DIR = REPO_ROOT / "results" / "evaluation"
SPLITS_DIR = REPO_ROOT / "data" / "splits"
SAMPLES_DIR = REPO_ROOT / "demo" / "samples"
PROTOCOLS_DIR = REPO_ROOT / "protocols"
EXPERIMENT_CONFIGS_DIR = REPO_ROOT / "experiments" / "configs"


def resolve_repo_path(p: str | Path) -> Path:
    """Resolve ``p`` em relação à raiz do repositório.

    Args:
        p: Caminho absoluto ou relativo à raiz.

    Returns:
        ``p`` inalterado se já for absoluto; caso contrário, ``REPO_ROOT / p``.
    """
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def display_path(p: str | Path) -> str:
    """Representa ``p`` relativo à raiz do repositório, quando possível.

    Usado na interface para não expor caminhos absolutos da máquina local.

    Args:
        p: Caminho a exibir.

    Returns:
        Caminho relativo a ``REPO_ROOT`` ou, se ``p`` estiver fora dele, o
        próprio caminho como texto.
    """
    p = Path(p)
    try:
        return str(p.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(p)
