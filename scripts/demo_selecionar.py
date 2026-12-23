"""Escolhe, por regra fixa, as imagens da demonstração da defesa.

Roda o mesmo motor de inferência da API, com o perfil padrão da interface
("external"), e percorre as células na ordem do identificador:

- caso interno: as 3 primeiras células NILM do teste do SIPaKMeD sugeridas como
  NILM e as 2 primeiras células HSIL do teste do Herlev sugeridas como HSIL;
- caso externo: a primeira imagem do CRIC (menor identificador) com uma célula
  HSIL sugerida como NILM; entram a primeira dessas células, as duas primeiras
  outras HSIL da imagem e as primeiras NILM da mesma imagem, até 5 células.

Nenhuma escolha é manual. As imagens são copiadas para a pasta de saída com
nomes neutros (sem a classe), e a seleção é gravada em selecao.json.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

from cervicalassist.config.paths import REPO_ROOT, SPLITS_DIR
from cervicalassist.evaluation.batch_inference import datasets_root
from cervicalassist.inference import InferenceEngine
from cervicalassist.triage.policy import load_policy

CRIC = REPO_ROOT / "outputs" / "cric"
OUT = REPO_ROOT / "tcc" / "defesa" / "demo"
PROFILE = "external"


def suggest(engine: InferenceEngine, policy, path: Path) -> dict:
    """Sugestão, probabilidades e prioridade de uma imagem, sem mapas."""
    result = engine.predict(path, PROFILE, generate_xai=False, explain_stacking=False)
    order = result["metadata"]["class_order"]
    probs = [result["ensemble"]["probabilities"][c] for c in order]
    votes = [order.index(m["predicted_class"]) for m in result["base_models"].values()]
    decision = policy.decide(probs, votes)
    return {
        "sugestao": result["predicted_class"],
        "probabilidades": {c: round(p, 4) for c, p in zip(order, probs, strict=True)},
        "prioridade": decision.priority,
    }


def first_matching(engine, policy, rows: pd.DataFrame, root: Path, wanted: str, n: int) -> list[dict]:
    """Primeiras n células, na ordem dada, cuja sugestão é a classe pedida."""
    chosen = []
    for row in rows.itertuples():
        path = root / row.relative_path
        out = suggest(engine, policy, path)
        if out["sugestao"] == wanted:
            cell = {"id": row.cell_id, "origem": row.origin, "referencia": row.target_class, "path": path}
            chosen.append({**cell, **out})
            if len(chosen) == n:
                break
    return chosen


def cric_case(engine, policy) -> list[dict]:
    """Células da primeira imagem do CRIC com uma HSIL sugerida como NILM."""
    manifest = pd.read_csv(CRIC / "manifest_140.csv").sort_values(["image_id", "cell_id"])
    for image_id, cells in manifest.groupby("image_id", sort=True):
        hsil = cells[cells["bethesda"] == "HSIL"]
        if hsil.empty:
            continue
        outs = {r.cell_key: suggest(engine, policy, CRIC / r.crop_path) for r in hsil.itertuples()}
        if not any(o["sugestao"] == "NILM" for o in outs.values()):
            continue
        miss = next(r for r in hsil.itertuples() if outs[r.cell_key]["sugestao"] == "NILM")
        rows = [miss] + [r for r in hsil.itertuples() if r.cell_key != miss.cell_key][:2]
        nilm = cells[cells["bethesda"] == "NILM"]
        rows += list(nilm.itertuples())[: 5 - len(rows)]
        rows.sort(key=lambda r: r.cell_id)
        chosen = []
        for r in rows:
            out = outs.get(r.cell_key) or suggest(engine, policy, CRIC / r.crop_path)
            chosen.append(
                {"id": r.cell_key, "origem": "cric", "referencia": r.bethesda, "path": CRIC / r.crop_path, **out}
            )
        print(f"CRIC: imagem {image_id}")
        return chosen
    raise SystemExit("nenhuma imagem do CRIC atende à regra")


def main() -> int:
    """Escolhe os dois casos, copia as imagens e grava a seleção."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    engine = InferenceEngine()
    policy = load_policy()
    test = pd.read_csv(SPLITS_DIR / "test_split.csv").sort_values("cell_id")
    root = datasets_root()
    sipakmed_nilm = test[(test["origin"] == "sipakmed") & (test["target_class"] == "NILM")]
    herlev_hsil = test[(test["origin"] == "herlev") & (test["target_class"] == "HSIL")]

    cases = {
        "caso_interno": first_matching(engine, policy, sipakmed_nilm, root, "NILM", 3)
        + first_matching(engine, policy, herlev_hsil, root, "HSIL", 2),
        "caso_cric": cric_case(engine, policy),
    }

    selection = {}
    for case, cells in cases.items():
        folder = args.out / case
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
        selection[case] = []
        for i, cell in enumerate(cells, start=1):
            source = Path(cell.pop("path"))
            name = f"celula_{i:02d}{source.suffix.lower()}"
            shutil.copyfile(source, folder / name)
            selection[case].append({"arquivo": name, **cell})
    (args.out / "selecao.json").write_text(json.dumps(selection, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(selection, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
