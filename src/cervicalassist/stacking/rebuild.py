"""Reconstrução do meta-modelo a partir das predições fora da dobra (OOF) da IC.

A IC não serializou o meta-modelo. Ele é reconstruído ajustando o estimador
de referência sobre as 9 probabilidades OOF preservadas em
``results/predictions/*_previsoes_oof.json`` e verificado contra as métricas
por origem registradas em ``stacking_metricas_dominio.csv``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..config import REPO_ROOT, expected_feature_order, sha256_file
from ..errors import MetaModelError, MissingArtifactError

RANDOM_STATE = 42


@dataclass(frozen=True)
class EstimatorSpec:
    """Especificação do estimador a reconstruir.

    Attributes:
        name: ``LogisticRegression``, ``RandomForest`` ou ``GradientBoosting``.
        params: Hiperparâmetros passados ao construtor.
        origin: De onde os hiperparâmetros vieram, para a proveniência.
    """

    name: str
    params: dict
    origin: str


def make_estimator(name: str, params: dict):
    """Instancia um estimador do scikit-learn com ``random_state`` fixo.

    Args:
        name: Nome do estimador.
        params: Hiperparâmetros adicionais.

    Returns:
        Estimador não treinado.

    Raises:
        MetaModelError: Para nome desconhecido.
    """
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


def load_prediction_matrix(manifest: dict, split: str, repo_root: Path = REPO_ROOT) -> tuple[np.ndarray, list[dict]]:
    """Empilha as probabilidades salvas dos modelos-base para um *split*.

    Args:
        manifest: Manifest carregado.
        split: ``oof``, ``val`` ou ``test``.
        repo_root: Raiz do repositório.

    Returns:
        ``(X, registros)``: matriz ``(n, 9)`` na ordem de
        ``feature_order`` e os registros do primeiro modelo (com
        ``filepath`` e ``true_label``), que definem a ordem das linhas.

    Raises:
        MissingArtifactError: Se algum arquivo de predição faltar.
        MetaModelError: Se os arquivos tiverem linhas em ordens diferentes.
    """
    prefixes = [cfg["feature_prefix"] for cfg in manifest["base_models"].values()]
    files = [repo_root / "results" / "predictions" / f"{p}_previsoes_{split}.json" for p in prefixes]
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        raise MissingArtifactError(missing)

    blocks, reference = [], None
    for prefix, file in zip(prefixes, files):
        data = json.loads(file.read_text(encoding="utf-8"))
        blocks.append(np.array([d["all_probs"] for d in data], dtype=np.float64))
        if reference is None:
            reference = data
        elif [d["true_label"] for d in data] != [d["true_label"] for d in reference] or [
            d.get("filepath") for d in data
        ] != [d.get("filepath") for d in reference]:
            raise MetaModelError(f"Predições de {prefix} ({split}) estão em ordem diferente das demais.")
    X = np.hstack(blocks)
    expected = len(expected_feature_order(manifest))
    if X.shape[1] != expected:
        raise MetaModelError(f"Matriz {split} com {X.shape[1]} colunas; esperado {expected}.")
    return X, reference


def _load_oof_matrix(manifest: dict, repo_root: Path) -> tuple[np.ndarray, np.ndarray, list[Path]]:
    X, records = load_prediction_matrix(manifest, "oof", repo_root)
    prefixes = [cfg["feature_prefix"] for cfg in manifest["base_models"].values()]
    oof_files = [repo_root / "results" / "predictions" / f"{p}_previsoes_oof.json" for p in prefixes]
    return X, np.array([r["true_label"] for r in records]), oof_files


def _resolve_spec(
    manifest: dict,
    recorded: dict,
    override_name: str | None,
    override_params: dict | None,
    use_json_champion: bool,
) -> EstimatorSpec:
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
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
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
    """Ajusta o meta-modelo sobre os OOF e monta sua proveniência.

    Sem argumentos opcionais, usa ``stacking.meta_model_baseline`` do
    manifest (LogisticRegression, C=0,01, ``class_weight="balanced"``).

    Args:
        manifest: Manifest carregado.
        repo_root: Raiz do repositório.
        override_name: Estimador alternativo, para variantes.
        override_params: Hiperparâmetros do estimador alternativo.
        use_json_champion: Usa o campeão de ``params_stacking.json``, registro
            de execução anterior que não reproduz as métricas da IC.

    Returns:
        ``(estimador treinado, dicionário de proveniência)``.
    """
    recorded = _load_recorded_params(repo_root, required=use_json_champion)
    X, y, oof_files = _load_oof_matrix(manifest, repo_root)
    spec = _resolve_spec(manifest, recorded, override_name, override_params, use_json_champion)
    estimator = make_estimator(spec.name, spec.params).fit(X, y)
    provenance = _build_provenance(estimator, spec, recorded, manifest, X, oof_files, repo_root)
    return estimator, provenance


def verify_against_recorded(estimator, manifest: dict, repo_root: Path = REPO_ROOT, tol: float = 1e-9) -> dict:
    """Compara as métricas por origem do estimador com as gravadas pela IC.

    Args:
        estimator: Meta-modelo treinado.
        manifest: Manifest carregado.
        repo_root: Raiz do repositório.
        tol: Diferença absoluta máxima aceita.

    Returns:
        ``{"checked": False, "reason": ...}`` se faltarem arquivos; senão
        ``checked``, ``matches``, ``max_abs_diff`` e ``table`` (DataFrame com
        os valores gravados, reconstruídos e as diferenças).
    """
    import pandas as pd
    from sklearn.metrics import classification_report

    pred_dir = repo_root / "results" / "predictions"
    csv_rec = pred_dir / "stacking_metricas_dominio.csv"
    csv_test = repo_root / "data" / "splits" / "test_split_clahe.csv"
    if not csv_rec.is_file() or not csv_test.is_file():
        return {"checked": False, "reason": f"arquivos ausentes: {[str(p) for p in (csv_rec, csv_test) if not p.is_file()]}"}
    try:
        X, records = load_prediction_matrix(manifest, "test", repo_root)
    except MissingArtifactError as exc:
        return {"checked": False, "reason": f"arquivos ausentes: {exc.artifacts}"}

    y_true = np.array([r["true_label"] for r in records])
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
            rows.append({
                "dataset_origem": origem,
                "classe": c,
                "precision": report[c]["precision"],
                "recall": report[c]["recall"],
                "f1": report[c]["f1-score"],
            })
    new = pd.DataFrame(rows)
    rec = pd.read_csv(csv_rec)
    merged = rec.merge(new, on=["dataset_origem", "classe"], suffixes=("_gravado", "_reconstruido"))
    for metric in ("precision", "recall", "f1"):
        merged[f"dif_{metric}"] = (merged[f"{metric}_gravado"] - merged[f"{metric}_reconstruido"]).abs()
    max_diff = float(merged[["dif_precision", "dif_recall", "dif_f1"]].to_numpy().max())
    return {"checked": True, "matches": bool(max_diff <= tol), "max_abs_diff": max_diff, "table": merged}
