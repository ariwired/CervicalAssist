"""Copia exemplos do teste interno para ``demo/samples/`` e gera o catálogo.

Os exemplos são escolhidos por critério declarado, e não à mão: para cada
critério, entre os candidatos, toma-se o de probabilidade do ensemble
mediana. O catálogo inclui de propósito um erro do stacking (HSIL prevista
como NILM) e um caso de divergência entre os modelos-base.

As imagens copiadas são as **originais** (sem CLAHE). A pasta não é
versionada, pois as imagens pertencem ao SIPaKMeD e ao Herlev.

Uso::

    python scripts/prepare_demo_samples.py --raw /home/ari/datasets/Sipakmed /home/ari/datasets/Herlev
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

from cervicalassist.config import SAMPLES_DIR, load_manifest
from cervicalassist.evaluation.internal import build_test_table
from cervicalassist.evaluation.raw_images import index_raw_images, resolve_original

BASE = ("pred_resnet50", "pred_efficientnet", "pred_vit")


def _criteria(df: pd.DataFrame) -> list[tuple[str, str, pd.Series]]:
    unanimous = (df[list(BASE)].nunique(axis=1) == 1)
    correct = df["pred_stacking"] == df["y_true"]
    sip, her = df["origin"] == "sipakmed", df["origin"] == "herlev"
    return [
        ("SIPaKMeD · NILM", "Acerto com os três modelos-base de acordo.", sip & (df["y_true"] == "NILM") & correct & unanimous),
        ("SIPaKMeD · LSIL", "Acerto com os três modelos-base de acordo.", sip & (df["y_true"] == "LSIL") & correct & unanimous),
        ("Herlev · NILM", "Acerto do stacking em célula normal do Herlev.", her & (df["y_true"] == "NILM") & correct),
        ("Herlev · HSIL", "Acerto com os três modelos-base de acordo.", her & (df["y_true"] == "HSIL") & correct & unanimous),
        ("Herlev · HSIL → NILM", "Erro do stacking: lesão de alto grau classificada como negativa (falso negativo).",
         her & (df["y_true"] == "HSIL") & (df["pred_stacking"] == "NILM")),
        ("Herlev · divergência", "Os modelos-base discordam entre si; o alerta de divergência é exibido.",
         her & ~unanimous),
    ]


def main(argv: list[str] | None = None) -> int:
    """Gera ``demo/samples/samples.json`` e copia as imagens.

    Returns:
        0 em sucesso; 1 se algum critério não tiver candidato com imagem original.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", nargs="+", required=True, type=Path, help="Raízes do SIPaKMeD e do Herlev.")
    ap.add_argument("--out", type=Path, default=SAMPLES_DIR)
    args = ap.parse_args(argv)

    df, _ = build_test_table(load_manifest())
    df["p_ensemble"] = df[[c for c in df.columns if c.startswith("prob_stacking_")]].max(axis=1)
    index = index_raw_images(args.raw)
    args.out.mkdir(parents=True, exist_ok=True)

    entries = []
    for title, note, mask in _criteria(df):
        candidates = df[mask].copy()
        candidates["original"] = [resolve_original(p, index) for p in candidates["filepath"]]
        candidates = candidates[candidates["original"].notna()]
        if candidates.empty:
            print(f"Sem candidato para: {title}", file=sys.stderr)
            return 1
        median = candidates["p_ensemble"].median()
        row = candidates.loc[(candidates["p_ensemble"] - median).abs().sort_values(kind="stable").index[0]]
        target = args.out / f"{len(entries) + 1:02d}_{row['original'].name}"
        shutil.copy2(row["original"], target)
        entries.append({
            "file": target.name,
            "title": title,
            "origin": row["origin"],
            "true_label": row["y_true"],
            "native_class": row["native_class"],
            "note": note,
            "source_filepath": row["filepath"],
            "selection": f"probabilidade do ensemble mais próxima da mediana entre {len(candidates)} candidatos",
        })

    catalog = {"description": "Exemplos do teste interno da IC para a demonstração.", "samples": entries}
    (args.out / "samples.json").write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(entries)} exemplos gravados em {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
