"""Linha de comando que reconstrói o meta-modelo e o compara com as métricas registradas."""

from __future__ import annotations

import argparse
import json
import sys

import joblib

from ..config import load_manifest, resolve_repo_path
from ..errors import CervicalAssistError
from .rebuild import rebuild_meta_model, verify_against_recorded

META_CHOICES = ["GradientBoosting", "RandomForest", "LogisticRegression"]


def build_parser() -> argparse.ArgumentParser:
    """Argumentos aceitos pelo comando."""
    ap = argparse.ArgumentParser(
        description="Reconstrói e serializa o meta-modelo de stacking a partir dos OOF existentes."
    )
    ap.add_argument("--out", default=None, help="Saída .joblib (padrão: stacking.artifact_path do manifest).")
    ap.add_argument("--meta", default=None, choices=META_CHOICES, help="Override manual do tipo de meta-modelo.")
    ap.add_argument("--meta-params", default=None, help="JSON de hiperparâmetros para --meta.")
    ap.add_argument(
        "--from-json", action="store_true", help="Usa o campeão de experiments/configs/params_stacking.json."
    )
    ap.add_argument("--no-verify", action="store_true", help="Não comparar com stacking_metricas_dominio.csv.")
    ap.add_argument("--force", action="store_true", help="Sobrescrever artefato existente.")
    return ap


def _report_verification(verification: dict, is_variant: bool) -> None:
    if not verification["checked"]:
        print(f"[verificação ignorada] {verification['reason']}")
        return
    print(verification["table"].to_string(index=False))
    if verification["matches"]:
        print(f"\n[OK] Métricas por domínio idênticas às gravadas (max |dif| = {verification['max_abs_diff']:.2e}).")
        return
    print(
        f"\n[ATENÇÃO] Divergência vs. stacking_metricas_dominio.csv (max |dif| = {verification['max_abs_diff']:.4f})."
    )
    if is_variant:
        print("          Esperado: esta variante não é o meta-modelo que gerou as métricas gravadas.")
    else:
        print("          Verifique a versão do scikit-learn (pyproject fixa 1.7.2) e os OOF utilizados.")


def main(argv: list[str] | None = None) -> int:
    """Reconstrói, verifica e grava o meta-modelo com a sua proveniência.

    Devolve 0 em caso de sucesso, 1 se faltar um insumo e 2 se a saída já existir ou
    se uma variante for pedida sem caminho próprio.
    """
    args = build_parser().parse_args(argv)

    manifest = load_manifest()
    if (args.meta or args.from_json) and not args.out:
        print("ERRO: --meta/--from-json exigem --out para não sobrescrever o artefato do baseline.")
        return 2
    out = resolve_repo_path(args.out or manifest["stacking"]["artifact_path"])
    if out.exists() and not args.force:
        print(f"ERRO: {out} já existe. Use --force para sobrescrever.")
        return 2

    override_params = json.loads(args.meta_params) if args.meta_params else None
    try:
        estimator, provenance = rebuild_meta_model(
            manifest,
            override_name=args.meta,
            override_params=override_params,
            use_json_champion=args.from_json,
        )
    except CervicalAssistError as exc:
        print(exc.user_message)
        return 1

    if not args.no_verify:
        verification = verify_against_recorded(estimator, manifest)
        provenance["verification"] = {k: v for k, v in verification.items() if k != "table"}
        _report_verification(verification, is_variant=bool(args.meta or args.from_json))

    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(estimator, out)
    provenance_path = out.with_suffix(".provenance.json")
    provenance_path.write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSalvo: {out}\nProveniência: {provenance_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
