"""Avaliação interna: os quatro classificadores no conjunto de teste da IC.

Lê as probabilidades históricas dos modelos-base (sem reexecutá-los), aplica
o meta-modelo versionado e compara os quatro classificadores nas mesmas
1.092 células. O agrupamento do bootstrap usa ``patient_id`` do split
canônico: imagem-mãe no SIPaKMeD e imagem-fonte no Herlev.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..config import REPO_ROOT, SPLITS_DIR, resolve_repo_path
from ..errors import MetaModelError, MissingArtifactError
from ..stacking import load_meta_model, load_prediction_matrix
from .compare import PRED_PREFIX, bootstrap_table, descriptive_metrics, disagreement_summary, pairwise_mcnemar
from .records import new_run_dir, write_json, write_run_record

ENSEMBLE = "stacking"


def build_test_table(manifest: dict, repo_root: Path = REPO_ROOT, split_csv: Path | None = None) -> tuple[pd.DataFrame, list[Path]]:
    """Monta a tabela de predições do teste interno para os quatro classificadores.

    Args:
        manifest: Manifest carregado.
        repo_root: Raiz do repositório.
        split_csv: CSV do split de teste (padrão: ``data/splits/test_split_clahe.csv``).

    Returns:
        ``(tabela, arquivos lidos)``. A tabela tem ``filepath``, ``y_true``,
        ``origin``, ``group``, ``native_class``, ``pred_<modelo>`` e
        ``prob_<modelo>_<classe>``.

    Raises:
        MissingArtifactError: Se faltar o split ou alguma predição.
        MetaModelError: Se o split e as predições não estiverem alinhados.
    """
    split_csv = split_csv or SPLITS_DIR / "test_split_clahe.csv"
    if not split_csv.is_file():
        raise MissingArtifactError([str(split_csv)])
    split = pd.read_csv(split_csv, dtype={"patient_id": str})
    X, records = load_prediction_matrix(manifest, "test", repo_root)
    if list(split["filepath"]) != [r["filepath"] for r in records]:
        raise MetaModelError("O split de teste e as predições salvas não estão na mesma ordem.")

    meta_path = resolve_repo_path(manifest["stacking"]["artifact_path"])
    meta = load_meta_model(meta_path, manifest, expected_sha256=manifest["stacking"].get("artifact_sha256"))
    classes = list(manifest["class_order"])
    n = len(classes)

    df = pd.DataFrame({
        "filepath": split["filepath"],
        "y_true": [r["true_label"] for r in records],
        "origin": split["dataset"],
        "group": split["dataset"] + ":" + split["patient_id"],
        "native_class": split["original_class"],
    })
    for i, (key, cfg) in enumerate(manifest["base_models"].items()):
        block = X[:, i * n:(i + 1) * n]
        df[PRED_PREFIX + cfg["feature_prefix"]] = [classes[j] for j in block.argmax(axis=1)]
        for j, c in enumerate(classes):
            df[f"prob_{cfg['feature_prefix']}_{c}"] = block[:, j]
    labels, proba = meta.predict_batch(X)
    df[PRED_PREFIX + ENSEMBLE] = labels
    for j, c in enumerate(classes):
        df[f"prob_{ENSEMBLE}_{c}"] = proba[:, j]

    prefixes = [cfg["feature_prefix"] for cfg in manifest["base_models"].values()]
    inputs = [split_csv, meta_path] + [
        repo_root / "results" / "predictions" / f"{p}_previsoes_test.json" for p in prefixes
    ]
    return df, inputs


def run_internal_evaluation(manifest: dict, n_iterations: int = 2000, seed: int = 42, out_dir: Path | None = None) -> Path:
    """Executa a avaliação interna completa e grava os resultados.

    Arquivos gravados no diretório da execução:

    - ``predictions_test.csv``: predições e probabilidades por célula,
      incluindo as do stacking, que a IC não salvou;
    - ``metrics.json``: métricas descritivas, global e por origem;
    - ``bootstrap_ci.csv``: IC95% por bootstrap agrupado;
    - ``mcnemar.csv``: seis pares com p bruto e ajustado por Holm;
    - ``disagreement.json``: desempenho do stacking com e sem consenso;
    - ``run.json``: versão do código, hashes das entradas e parâmetros.

    Args:
        manifest: Manifest carregado.
        n_iterations: Réplicas de bootstrap.
        seed: Semente do bootstrap.
        out_dir: Diretório de saída; padrão: novo diretório em
            ``results/evaluation``.

    Returns:
        O diretório da execução.
    """
    df, inputs = build_test_table(manifest)
    classes = list(manifest["class_order"])
    out_dir = out_dir or new_run_dir("internal")
    base = [cfg["feature_prefix"] for cfg in manifest["base_models"].values()]

    df.to_csv(out_dir / "predictions_test.csv", index=False)
    write_json(out_dir / "metrics.json", descriptive_metrics(df, classes, by="origin"))
    bootstrap_table(df, classes, n_iterations, seed).to_csv(out_dir / "bootstrap_ci.csv", index=False)
    pairwise_mcnemar(df).to_csv(out_dir / "mcnemar.csv", index=False)
    write_json(out_dir / "disagreement.json", disagreement_summary(df, base, ENSEMBLE))
    write_run_record(
        out_dir,
        "internal",
        inputs,
        {
            "bootstrap_iterations": n_iterations,
            "bootstrap_seed": seed,
            "bootstrap_unit": "patient_id do split (imagem-mãe no SIPaKMeD, imagem-fonte no Herlev)",
            "mcnemar": "qui-quadrado com correção de continuidade; Holm sobre os 6 pares",
        },
        {"n_samples": len(df), "n_groups": int(df["group"].nunique())},
    )
    return out_dir
