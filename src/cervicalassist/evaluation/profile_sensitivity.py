"""Sensibilidade das predições ao perfil de CLAHE escolhido como "origem".

Na interface, o usuário informa a origem da imagem, e isso define o
``clipLimit`` (SIPaKMeD 2,0; Herlev 1,0). Como toda HSIL do treino veio do
Herlev, o perfil de pré-processamento está correlacionado com a classe. Este
experimento mede quanto as predições mudam quando cada imagem do teste
interno é processada com o perfil trocado. Não ajusta nada: é uma análise
de robustez do sistema congelado.

A mesma execução verifica a reprodução: com o perfil correto, as
probabilidades obtidas a partir da imagem original (CLAHE online) devem
coincidir com as salvas pela IC (CLAHE offline).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import SPLITS_DIR
from ..errors import CervicalAssistError
from .internal import build_test_table
from .raw_images import index_raw_images, resolve_original
from .records import new_run_dir, write_json, write_run_record

SWAP = {"sipakmed": "herlev", "herlev": "sipakmed"}
ENSEMBLE = "stacking"


def _predict_row(engine, image_path: Path, profile: str) -> dict:
    result = engine.predict(image_path, profile, generate_xai=False, explain_stacking=False)
    out = {ENSEMBLE: result["predicted_class"]}
    for key, info in result["base_models"].items():
        prefix = engine.manifest["base_models"][key]["feature_prefix"]
        out[prefix] = info["predicted_class"]
        for c, p in info["probabilities"].items():
            out[f"p_{prefix}_{c}"] = p
    return out


def _summarize(df: pd.DataFrame, classifiers: list[str], classes: list[str]) -> dict:
    summary = {"n": len(df), "reproduction": {}, "swap": {}}
    for clf in classifiers:
        own, swapped, saved = df[f"own_{clf}"], df[f"swap_{clf}"], df[f"pred_{clf}"]
        entry = {"label_agreement_with_saved": float((own == saved).mean())}
        if clf != ENSEMBLE:
            diffs = np.abs(np.stack([df[f"own_p_{clf}_{c}"] - df[f"prob_{clf}_{c}"] for c in classes]))
            entry["max_abs_prob_diff"] = float(diffs.max())
        summary["reproduction"][clf] = entry
        per_origin = {}
        for origin, g in df.groupby("origin"):
            changed = g[f"own_{clf}"] != g[f"swap_{clf}"]
            per_origin[origin] = {
                "n": len(g),
                "fraction_changed": float(changed.mean()),
                "accuracy_own_profile": float((g[f"own_{clf}"] == g["y_true"]).mean()),
                "accuracy_swapped_profile": float((g[f"swap_{clf}"] == g["y_true"]).mean()),
                "predicted_HSIL_own": int((g[f"own_{clf}"] == "HSIL").sum()),
                "predicted_HSIL_swapped": int((g[f"swap_{clf}"] == "HSIL").sum()),
                "transitions": pd.crosstab(g[f"own_{clf}"], g[f"swap_{clf}"]).to_dict(),
            }
        summary["swap"][clf] = {"fraction_changed": float((own != swapped).mean()), "by_origin": per_origin}
    return summary


def run_profile_sensitivity(manifest: dict, raw_roots: list[Path], engine=None, out_dir: Path | None = None) -> Path:
    """Executa o experimento sobre o conjunto de teste interno.

    Args:
        manifest: Manifest carregado.
        raw_roots: Raízes das bases originais (mesmo caminho usado na IC).
        engine: ``InferenceEngine`` carregado; padrão: um novo.
        out_dir: Diretório de saída; padrão: novo em ``results/evaluation``.

    Returns:
        O diretório da execução, com ``predictions.csv``, ``summary.json``,
        ``missing_images.csv`` e ``run.json``.
    """
    from ..inference import InferenceEngine

    engine = engine or InferenceEngine()
    table, inputs = build_test_table(manifest)
    index = index_raw_images(raw_roots)
    classes = list(manifest["class_order"])
    classifiers = [cfg["feature_prefix"] for cfg in manifest["base_models"].values()] + [ENSEMBLE]

    rows, missing = [], []
    for _, rec in table.iterrows():
        original = resolve_original(rec["filepath"], index)
        if original is None:
            missing.append({"filepath": rec["filepath"], "reason": "imagem original não encontrada"})
            continue
        try:
            own = _predict_row(engine, original, rec["origin"])
            swapped = _predict_row(engine, original, SWAP[rec["origin"]])
        except CervicalAssistError as exc:
            missing.append({"filepath": rec["filepath"], "reason": exc.user_message})
            continue
        rows.append({
            **rec.to_dict(),
            **{f"own_{k}": v for k, v in own.items()},
            **{f"swap_{k}": v for k, v in swapped.items() if not k.startswith("p_")},
        })

    out_dir = out_dir or new_run_dir("profile_sensitivity")
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "predictions.csv", index=False)
    pd.DataFrame(missing, columns=["filepath", "reason"]).to_csv(out_dir / "missing_images.csv", index=False)
    write_json(out_dir / "summary.json", _summarize(df, classifiers, classes) if not df.empty else {"n": 0})
    write_run_record(
        out_dir,
        "profile_sensitivity",
        inputs + [SPLITS_DIR / "test_split_clahe.csv"],
        {"raw_roots": [str(r) for r in raw_roots], "swap": SWAP},
        {"n_evaluated": len(df), "n_missing": len(missing), "device": engine.device.type},
    )
    return out_dir
