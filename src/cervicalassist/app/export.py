"""Serialização do resultado de uma análise para registro rastreável."""

from __future__ import annotations

import json


def result_to_record(result: dict, input_sha256: str | None, input_name: str | None, ground_truth: dict | None) -> dict:
    """Extrai do resultado tudo o que é registrável, sem as imagens.

    O registro identifica a entrada (SHA-256 do arquivo), a versão do código
    e dos artefatos, as probabilidades de todos os classificadores e a
    explicação do stacking, permitindo reproduzir e auditar a análise.

    Args:
        result: Saída de ``InferenceEngine.predict``.
        input_sha256: Hash do arquivo analisado.
        input_name: Nome do arquivo analisado.
        ground_truth: Rótulo de referência, para exemplos do teste interno.

    Returns:
        Dicionário serializável em JSON.
    """
    explanation = result.get("stacking_explanation")
    return {
        "input": {"file_name": input_name, "sha256": input_sha256},
        "ground_truth": ground_truth,
        "predicted_class": result["predicted_class"],
        "ensemble_probabilities": result["ensemble"]["probabilities"],
        "base_models": {
            key: {k: info[k] for k in ("display_name", "predicted_class", "probabilities")}
            for key, info in result["base_models"].items()
        },
        "agreement": result.get("agreement"),
        "stacking_features": result["stacking_features"],
        "stacking_explanation": explanation,
        "gradcam": {
            key: {k: x.get(k) for k in ("method", "target_layers", "target_class", "error")}
            for key, x in result["xai"].items()
        },
        "metadata": result["metadata"],
        "disclaimer": "Resultado experimental de pesquisa; não constitui diagnóstico médico.",
    }


def record_to_json(record: dict) -> str:
    """Serializa o registro em JSON legível (UTF-8, indentado)."""
    return json.dumps(record, indent=2, ensure_ascii=False, default=str)
