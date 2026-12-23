"""Carregamento, predição e explicação do meta-modelo."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import numpy as np

from ..config.integrity import verify_sha256
from ..errors import MetaModelError, MissingArtifactError

logger = logging.getLogger("cervicalassist.stacking")

REBUILD_HINT = "gere com: python scripts/rebuild_stacking_meta.py"


def _explain_linear(est, names: list[str], classes: list[str], X: np.ndarray, target_class: str) -> dict | None:
    """Contribuição de cada entrada para a pontuação da classe: coeficiente vezes valor.

    A soma das contribuições com o termo constante é o logit da classe.
    """
    coef = np.asarray(est.coef_)
    if coef.ndim != 2 or coef.shape[0] != len(classes):
        return None
    ci = classes.index(target_class)
    contrib = coef[ci] * X[0]
    intercept = float(np.asarray(est.intercept_)[ci]) if hasattr(est, "intercept_") else 0.0
    return {
        "kind": "linear_local",
        "target_class": target_class,
        "intercept": intercept,
        "items": [
            {
                "feature": n,
                "value": float(X[0][i]),
                "coef": float(coef[ci][i]),
                "contribution": float(contrib[i]),
            }
            for i, n in enumerate(names)
        ],
    }


def _explain_importances(est, names: list[str], X: np.ndarray, target_class: str) -> dict:
    """Importâncias globais dos modelos de árvore, que não explicam o caso individual."""
    imp = np.asarray(est.feature_importances_)
    return {
        "kind": "global_importance",
        "target_class": target_class,
        "intercept": None,
        "items": [{"feature": n, "value": float(X[0][i]), "importance": float(imp[i])} for i, n in enumerate(names)],
    }


class MetaModel:
    """Estimador do scikit-learn com as classes reordenadas para a ordem do manifesto."""

    def __init__(self, estimator, class_order: list[str], feature_names: list[str], path: Path | None = None):
        self.estimator = estimator
        self.class_order = list(class_order)
        self.feature_names = list(feature_names)
        self.path = path

        n_in = getattr(estimator, "n_features_in_", None)
        if n_in is not None and int(n_in) != len(feature_names):
            raise MetaModelError(f"Meta-modelo espera {n_in} features; pipeline gera {len(feature_names)}.")
        classes = [str(c) for c in estimator.classes_]
        if set(classes) != set(self.class_order):
            raise MetaModelError(f"classes_ do meta-modelo {classes} != class_order {self.class_order}.")
        self._classes = classes
        self._col = [classes.index(c) for c in self.class_order]
        if classes != self.class_order:
            logger.warning("classes_ do meta-modelo em ordem distinta (%s); probabilidades serão reordenadas.", classes)

    @property
    def type_name(self) -> str:
        """Nome da classe do estimador."""
        return type(self.estimator).__name__

    def predict(self, X: np.ndarray) -> tuple[str, dict[str, float]]:
        """Devolve a classe sugerida e a probabilidade de cada classe."""
        proba = self.estimator.predict_proba(X)[0]
        probs = {c: float(proba[self._col[i]]) for i, c in enumerate(self.class_order)}
        if len(probs) != len(self.class_order) or not np.isfinite(list(probs.values())).all():
            raise MetaModelError("Probabilidades do meta-modelo inválidas.")
        label = str(self.estimator.predict(X)[0])
        if label != max(probs, key=probs.get):
            logger.warning("predict() (%s) difere do argmax de predict_proba (%s).", label, max(probs, key=probs.get))
        return label, probs

    def explain(self, X: np.ndarray, target_class: str) -> dict | None:
        """Explica a pontuação da classe dada ou devolve None se o estimador não permitir."""
        if hasattr(self.estimator, "coef_"):
            return _explain_linear(self.estimator, self.feature_names, self._classes, X, target_class)
        if hasattr(self.estimator, "feature_importances_"):
            return _explain_importances(self.estimator, self.feature_names, X, target_class)
        return None


def _warn_on_sklearn_mismatch(path: Path) -> None:
    """Avisa no log se o meta-modelo foi gerado com outra versão do scikit-learn."""
    provenance = Path(path).with_suffix(".provenance.json")
    if not provenance.is_file():
        return
    try:
        import sklearn

        built_with = json.loads(provenance.read_text(encoding="utf-8")).get("sklearn_version")
        if built_with and built_with != sklearn.__version__:
            logger.warning(
                "Meta-modelo gerado com scikit-learn %s; ambiente atual: %s.", built_with, sklearn.__version__
            )
    except Exception:
        pass


def load_meta_model(path: Path, manifest: dict) -> MetaModel:
    """Confere o hash e só então abre o arquivo, que usa pickle."""
    if not Path(path).is_file():
        raise MissingArtifactError([f"{path}  ({REBUILD_HINT})"])
    verify_sha256(Path(path), manifest["stacking"].get("meta_model_sha256"), "meta-modelo")
    try:
        estimator = joblib.load(path)
    except Exception as exc:
        raise MetaModelError(
            f"Falha ao carregar meta-modelo {path}: {exc}",
            user_message=f"Meta-modelo ilegível ({Path(path).name}). Reconstrua com scripts/rebuild_stacking_meta.py.",
        ) from exc
    _warn_on_sklearn_mismatch(path)
    return MetaModel(estimator, manifest["class_order"], manifest["stacking"]["feature_order"], Path(path))
