"""Constrói os splits do modelo 2 (SIPaKMeD e Herlev canônicos + CRIC separado por imagem).

Grava data/splits_model2/{train,val,test}.csv e outputs/metrics/model2_splits.json.
Ver configs/protocol_model2.yaml.
"""

from __future__ import annotations

import argparse
import sys

import yaml

from cervicalassist.config.paths import REPO_ROOT, SPLITS_DIR
from cervicalassist.evaluation.ledger import Ledger
from cervicalassist.research.model2.data import CLASS_NAMES, ORIGINS, SPLITS, build_splits, summary

PROTOCOL = REPO_ROOT / "configs" / "protocol_model2.yaml"
CRIC_MANIFEST = REPO_ROOT / "outputs" / "cric" / "manifest_140.csv"
OUT_DIR = REPO_ROOT / "data" / "splits_model2"


def main() -> int:
    """Grava as partições, confere os grupos e registra as contagens."""
    argparse.ArgumentParser(description=__doc__).parse_args()
    protocol = yaml.safe_load(PROTOCOL.read_text(encoding="utf-8"))
    cric = protocol["data"]["cric_split"]
    fractions = (cric["fractions"]["train"], cric["fractions"]["val"], cric["fractions"]["test"])
    df = build_splits(SPLITS_DIR, CRIC_MANIFEST, fractions, int(cric["seed"]))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ledger = Ledger("model2_splits")
    ledger.add_input(PROTOCOL)
    ledger.add_input(CRIC_MANIFEST)
    for s in SPLITS:
        ledger.add_input(SPLITS_DIR / f"{s}_split.csv")
    ledger.parameters = {"fractions": list(fractions), "seed": int(cric["seed"])}

    for s in SPLITS:
        path = OUT_DIR / f"{s}.csv"
        df[df["split"] == s].to_csv(path, index=False, lineterminator="\n")
        ledger.add_input(path)
        for origin in ORIGINS:
            part = df[(df["split"] == s) & (df["origin"] == origin)]
            ledger.add_value(s, origin, "n_cells", len(part), n_groups=int(part["group"].nunique()))
            for label in CLASS_NAMES:
                ledger.add_value(s, origin, f"n_cells_{label}", int((part["target_class"] == label).sum()))
                with_label = part.loc[part["target_class"] == label, "group"].nunique()
                ledger.add_value(s, origin, f"n_groups_with_{label}", int(with_label))
    per_group = df.groupby("group")["split"].nunique()
    ledger.add_value("all", "all", "groups_in_more_than_one_split", int((per_group > 1).sum()))
    ledger.tables["summary"] = summary(df).reset_index().to_dict(orient="records")
    out = ledger.write()

    print(summary(df).to_string())
    print(f"\nGrupos em mais de uma partição: {int((per_group > 1).sum())} (o do Herlev já registrado na auditoria)")
    print(f"Splits em {OUT_DIR}; registro em {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
