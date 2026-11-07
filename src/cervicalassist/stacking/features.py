"""Montagem do vetor de entrada do meta-modelo."""

from __future__ import annotations

import numpy as np

from ..errors import MetaModelError


def assemble_features(base_probs: dict[str, dict[str, float]], manifest: dict) -> tuple[np.ndarray, list[str]]:
    """Concatena as probabilidades dos modelos-base na ordem do manifest.

    A ordem obtida é conferida contra ``stacking.feature_order``. Essa é a
    segunda das duas verificações de ordem (a primeira ocorre em
    ``load_manifest``); uma troca silenciosa de colunas invalidaria o
    meta-modelo sem gerar erro.

    Args:
        base_probs: ``{chave do modelo: {classe: probabilidade}}``.
        manifest: Manifest carregado.

    Returns:
        ``(X, nomes)``: matriz ``(1, n_modelos * n_classes)`` em ``float64`` e
        os nomes das colunas.

    Raises:
        MetaModelError: Se faltar algum modelo, a ordem divergir ou houver
            valores não finitos.
    """
    classes = manifest["class_order"]
    names, values = [], []
    for key, cfg in manifest["base_models"].items():
        if key not in base_probs:
            raise MetaModelError(f"Probabilidades ausentes para o modelo-base {key!r}.")
        for c in classes:
            names.append(f"{cfg['feature_prefix']}_{c}")
            values.append(float(base_probs[key][c]))

    expected = manifest["stacking"]["feature_order"]
    if names != expected:
        raise MetaModelError(f"Ordem de features divergente.\nobtida:   {names}\nesperada: {expected}")
    X = np.asarray(values, dtype=np.float64).reshape(1, -1)
    if X.shape != (1, len(expected)):
        raise MetaModelError(f"Shape de features inesperado: {X.shape} (esperado (1, {len(expected)})).")
    if not np.isfinite(X).all():
        raise MetaModelError("Features do stacking contêm valores não finitos.")
    return X, names
