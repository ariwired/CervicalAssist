"""Reconstrução do meta-modelo a partir das predições fora da dobra (OOF) das três redes."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ..config import REPO_ROOT, expected_feature_order
from ..errors import MetaModelError, MissingArtifactError

RANDOM_STATE = 42


@dataclass(frozen=True)
class EstimatorSpec:
    """Tipo, hiperparâmetros e origem da configuração do meta-modelo."""

    name: str
    params: dict
    origin: str


def sha256_file(path: Path) -> str:
    """Calcula o SHA-256 do arquivo, lido em blocos de 1 MiB."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_estimator(name: str, params: dict):
    """Cria o estimador pelo nome, com semente fixa."""
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression

    if name == "GradientBoosting":
        return GradientBoostingClassifier(random_state=RANDOM_STATE, **params)
    if name == "RandomForest":
        return RandomForestClassifier(random_state=RANDOM_STATE, **params)
    if name == "LogisticRegression":
        return LogisticRegression(random_state=RANDOM_STATE, max_iter=2000, **params)
    raise MetaModelError(f"Meta-modelo desconhecido: {name!r}")


def _load_recorded_params(repo_root: Path, required: bool) -> dict:
    params_path = repo_root / "experiments" / "configs" / "params_stacking.json"
    recorded = json.loads(params_path.read_text(encoding="utf-8")) if params_path.is_file() else {}
    if required and not recorded:
        raise MissingArtifactError([str(params_path)])
    return recorded


def _load_oof_matrix(manifest: dict, repo_root: Path) -> tuple[np.ndarray, np.ndarray, list[Path]]:
    """Empilha as probabilidades OOF das redes e confere se os rótulos estão na mesma ordem."""
    prefixes = [cfg["feature_prefix"] for cfg in manifest["base_models"].values()]
    oof_files = [repo_root / "results" / "predictions" / f"{p}_previsoes_oof.json" for p in prefixes]
    missing = [str(p) for p in oof_files if not p.is_file()]
    if missing:
        raise MissingArtifactError(missing)

    blocks, labels_ref = [], None
    for prefix, file in zip(prefixes, oof_files, strict=False):
        data = json.loads(file.read_text(encoding="utf-8"))
        blocks.append(np.array([d["all_probs"] for d in data], dtype=np.float64))
        labels = [d["true_label"] for d in data]
        if labels_ref is None:
            labels_ref = labels
        elif labels != labels_ref:
            raise MetaModelError(f"OOF de {prefix} tem rótulos/ordem diferentes dos demais — não é possível empilhar.")
    X = np.hstack(blocks)
    expected = len(expected_feature_order(manifest))
    if X.shape[1] != expected:
        raise MetaModelError(f"X_oof com {X.shape[1]} colunas; esperado {expected}.")
    return X, np.array(labels_ref), oof_files


def _resolve_spec(
    manifest: dict,
    recorded: dict,
    override_name: str | None,
    override_params: dict | None,
    use_json_champion: bool,
) -> EstimatorSpec:
    """Escolhe a configuração: a pedida, a campeã registrada ou a do manifesto, nessa ordem."""
    if override_name:
        return EstimatorSpec(override_name, dict(override_params or {}), "override-manual")
    if use_json_champion:
        return EstimatorSpec(
            recorded["modelo_campeao"],
            dict(recorded["hiperparametros_campeao"]),
            "experiments/configs/params_stacking.json",
        )
    base = manifest["stacking"]["meta_model_baseline"]
    return EstimatorSpec(base["type"], dict(base["hyperparameters"]), base["source"])


def _build_provenance(
    estimator,
    spec: EstimatorSpec,
    recorded: dict,
    manifest: dict,
    X: np.ndarray,
    oof_files: list[Path],
    repo_root: Path,
) -> dict:
    import sklearn

    scalar = (int, float, str, bool, type(None))
    return {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "estimator": type(estimator).__name__,
        "params_origin": spec.origin,
        "estimator_params": {k: (v if isinstance(v, scalar) else str(v)) for k, v in estimator.get_params().items()},
        "params_stacking_json": {
            "name": recorded.get("modelo_campeao"),
            "hyperparameters": recorded.get("hiperparametros_campeao"),
            "f1_macro_oof_cv": recorded.get("metricas_validacao_cruzada", {}).get("f1_macro_oof"),
            "competitors_f1": recorded.get("historico_competidores_f1"),
        },
        "classes": [str(c) for c in estimator.classes_],
        "feature_order": expected_feature_order(manifest),
        "n_samples": int(X.shape[0]),
        "oof_files": {str(f.relative_to(repo_root)): sha256_file(f) for f in oof_files},
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
    }


def rebuild_meta_model(
    manifest: dict,
    repo_root: Path = REPO_ROOT,
    override_name: str | None = None,
    override_params: dict | None = None,
    use_json_champion: bool = False,
):
    """Ajusta o meta-modelo nas predições OOF e devolve o estimador e a sua proveniência."""
    recorded = _load_recorded_params(repo_root, required=use_json_champion)
    X, y, oof_files = _load_oof_matrix(manifest, repo_root)
    spec = _resolve_spec(manifest, recorded, override_name, override_params, use_json_champion)
    estimator = make_estimator(spec.name, spec.params).fit(X, y)
    provenance = _build_provenance(estimator, spec, recorded, manifest, X, oof_files, repo_root)
    return estimator, provenance


def verify_against_recorded(estimator, manifest: dict, repo_root: Path = REPO_ROOT, tol: float = 1e-9) -> dict:
    """Compara as métricas do teste interno, por base e classe, com as gravadas.

    Devolve checked=False, com o motivo, se faltar algum arquivo.
    """
    import pandas as pd
    from sklearn.metrics import classification_report

    pred_dir = repo_root / "results" / "predictions"
    csv_rec = pred_dir / "stacking_metricas_dominio.csv"
    csv_test = repo_root / "data" / "splits" / "test_split_clahe.csv"
    prefixes = [cfg["feature_prefix"] for cfg in manifest["base_models"].values()]
    needed = [csv_rec, csv_test] + [pred_dir / f"{p}_previsoes_test.json" for p in prefixes]
    missing = [str(p) for p in needed if not p.is_file()]
    if missing:
        return {"checked": False, "reason": f"arquivos ausentes: {missing}"}

    data = {p: json.loads((pred_dir / f"{p}_previsoes_test.json").read_text(encoding="utf-8")) for p in prefixes}
    X = np.hstack([np.array([d["all_probs"] for d in data[p]], dtype=np.float64) for p in prefixes])
    y_true = np.array([d["true_label"] for d in data[prefixes[0]]])
    dominio = pd.read_csv(csv_test)["dataset"].values
    if len(dominio) != len(y_true):
        return {"checked": False, "reason": "test_split_clahe.csv e previsões de teste têm tamanhos diferentes"}

    y_pred = estimator.predict(X)
    classes = list(manifest["class_order"])
    rows = []
    for origem in sorted(set(dominio)):
        mask = dominio == origem
        report = classification_report(
            y_true[mask], y_pred[mask], labels=classes, target_names=classes, output_dict=True, zero_division=0
        )
        for c in classes:
            rows.append(
                {
                    "dataset_origem": origem,
                    "classe": c,
                    "precision": report[c]["precision"],
                    "recall": report[c]["recall"],
                    "f1": report[c]["f1-score"],
                }
            )
    new = pd.DataFrame(rows)
    rec = pd.read_csv(csv_rec)
    merged = rec.merge(new, on=["dataset_origem", "classe"], suffixes=("_gravado", "_reconstruido"))
    for metric in ("precision", "recall", "f1"):
        merged[f"dif_{metric}"] = (merged[f"{metric}_gravado"] - merged[f"{metric}_reconstruido"]).abs()
    max_diff = float(merged[["dif_precision", "dif_recall", "dif_f1"]].to_numpy().max())
    return {"checked": True, "matches": bool(max_diff <= tol), "max_abs_diff": max_diff, "table": merged}
