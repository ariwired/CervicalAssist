"""Linha de comando das avaliações.

Exemplos::

    python scripts/evaluate.py internal
    python scripts/evaluate.py profile-sensitivity --raw /home/ari/datasets/Sipakmed /home/ari/datasets/Herlev
    python scripts/evaluate.py cric check  --protocol protocols/cric_v1.json
    python scripts/evaluate.py cric freeze --protocol protocols/cric_v1.json
    python scripts/evaluate.py cric run    --protocol protocols/cric_v1.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from ..config import load_manifest
from ..errors import CervicalAssistError


def build_parser() -> argparse.ArgumentParser:
    """Define os subcomandos e argumentos."""
    ap = argparse.ArgumentParser(description="Avaliações técnicas do CervicalAssist.")
    sub = ap.add_subparsers(dest="command", required=True)

    internal = sub.add_parser("internal", help="Quatro classificadores no teste interno da IC.")
    internal.add_argument("--iterations", type=int, default=2000, help="Réplicas de bootstrap.")
    internal.add_argument("--seed", type=int, default=42, help="Semente do bootstrap.")

    sens = sub.add_parser("profile-sensitivity", help="Efeito de trocar o perfil de CLAHE (origem).")
    sens.add_argument("--raw", nargs="+", required=True, type=Path,
                      help="Raízes das bases originais, com o mesmo caminho usado na IC.")
    sens.add_argument("--cpu", action="store_true", help="Força CPU.")

    cric = sub.add_parser("cric", help="Avaliação externa na base CRIC.")
    cric.add_argument("action", choices=["check", "freeze", "run"])
    cric.add_argument("--protocol", type=Path, default=Path("protocols/cric_v1.json"))
    return ap


def main(argv: list[str] | None = None) -> int:
    """Executa o subcomando escolhido.

    Returns:
        0 em sucesso; 1 se um pré-requisito ou artefato falhar.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    try:
        if args.command == "internal":
            from .internal import run_internal_evaluation

            out = run_internal_evaluation(load_manifest(), n_iterations=args.iterations, seed=args.seed)
        elif args.command == "profile-sensitivity":
            from ..inference import InferenceEngine
            from .profile_sensitivity import run_profile_sensitivity

            engine = InferenceEngine(device="cpu" if args.cpu else None)
            out = run_profile_sensitivity(load_manifest(), args.raw, engine=engine)
        else:
            from . import cric

            if args.action == "check":
                print(json.dumps(cric.check_protocol(args.protocol), indent=2, ensure_ascii=False))
                return 0
            out = cric.freeze_protocol(args.protocol) if args.action == "freeze" else cric.run_cric_evaluation(args.protocol)
    except CervicalAssistError as exc:
        print(f"ERRO: {exc.user_message}", file=sys.stderr)
        return 1
    print(f"Saída: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
