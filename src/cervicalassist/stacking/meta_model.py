"""Carga, predição e explicação local do meta-modelo de stacking."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import numpy as np

from ..config import verify_sha256
from ..errors import MetaModelError, MissingArtifactError

logger = logging.getLogger("cervicalassist.stacking")

REBUILD_HINT = "gere com: python scripts/rebuild_stacking_meta.py"


def _explain_linear(est, names: list[str], classes: list[str], X: np.ndarray, target_class: str) -> dict | None:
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
    imp = np.asarray(est.feature_importances_)
    return {
        "kind": "global_importance",
        "target_class": target_class,
        "intercept": None,
        "items": [
            {"feature": n, "value": float(X[0][i]), "importance": float(imp[i])}
            for i, n in enumerate(names)
        ],
    }


class MetaModel:
    """Envoltório do estimador scikit-learn que combina os modelos-base.

    Valida, na construção, o número de features e o conjunto de classes, e
    reordena as probabilidades de ``estimator.classes_`` para
    ``class_order`` quando necessário.

    Args:
        estimator: Estimador já treinado, com ``predict_proba``.
        class_order: Ordem canônica das classes.
        feature_names: Ordem das features de entrada.
        path: Arquivo de origem, para registro.
        sha256: Hash do arquivo de origem, para registro.

    Raises:
        MetaModelError: Se o estimador esperar outro número de features ou
            conhecer outras classes.
    """

    def __init__(
        self,
        estimator,
        class_order: list[str],
        feature_names: list[str],
        path: Path | None = None,
        sha256: str | None = None,
    ):
        self.estimator = estimator
        self.class_order = list(class_order)
        self.feature_names = list(feature_names)
        self.path = path
        self.sha256 = sha256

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
        """Nome da classe do estimador (por exemplo ``LogisticRegression``)."""
        return type(self.estimator).__name__

    def predict(self, X: np.ndarray) -> tuple[str, dict[str, float]]:
        """Classifica uma amostra.

        Args:
            X: Matriz ``(1, n_features)`` montada por ``assemble_features``.

        Returns:
            ``(classe prevista, {classe: probabilidade})`` na ordem canônica.

        Raises:
            MetaModelError: Se as probabilidades não forem finitas.
        """
        proba = self.estimator.predict_proba(X)[0]
        probs = {c: float(proba[self._col[i]]) for i, c in enumerate(self.class_order)}
        if len(probs) != len(self.class_order) or not np.isfinite(list(probs.values())).all():
            raise MetaModelError("Probabilidades do meta-modelo inválidas.")
        label = str(self.estimator.predict(X)[0])
        if label != max(probs, key=probs.get):
            logger.warning("predict() (%s) difere do argmax de predict_proba (%s).", label, max(probs, key=probs.get))
        return label, probs

    def predict_batch(self, X: np.ndarray) -> tuple[list[str], np.ndarray]:
        """Classifica várias amostras de uma vez.

        Args:
            X: Matriz ``(n, n_features)``.

        Returns:
            ``(rótulos, probabilidades)``, com probabilidades ``(n, n_classes)``
            na ordem canônica.
        """
        proba = np.asarray(self.estimator.predict_proba(X))[:, self._col]
        labels = [str(c) for c in self.estimator.predict(X)]
        return labels, proba

    def explain(self, X: np.ndarray, target_class: str) -> dict | None:
        """Explica a decisão para ``target_class``.

        Para estimadores lineares, devolve a contribuição local de cada
        feature (coeficiente × valor), que somada ao intercepto dá o logit da
        classe. Para modelos de árvore, devolve apenas a importância global,
        que não é específica da amostra.

        Args:
            X: Matriz ``(1, n_features)``.
            target_class: Classe explicada.

        Returns:
            Dicionário com ``kind`` (``linear_local`` ou
            ``global_importance``), ``target_class``, ``intercept`` e
            ``items``; ``None`` se o estimador não suportar explicação.
        """
        if hasattr(self.estimator, "coef_"):
            return _explain_linear(self.estimator, self.feature_names, self._classes, X, target_class)
        if hasattr(self.estimator, "feature_importances_"):
            return _explain_importances(self.estimator, self.feature_names, X, target_class)
        return None


def _warn_on_sklearn_mismatch(path: Path) -> None:
    provenance = Path(path).with_suffix(".provenance.json")
    if not provenance.is_file():
        return
    try:
        import sklearn

        built_with = json.loads(provenance.read_text(encoding="utf-8")).get("sklearn_version")
    except (OSError, ValueError, ImportError):
        logger.debug("Proveniência do meta-modelo ilegível: %s", provenance)
        return
    if built_with and built_with != sklearn.__version__:
        logger.warning("Meta-modelo gerado com scikit-learn %s; ambiente atual: %s.", built_with, sklearn.__version__)


def load_meta_model(path: Path, manifest: dict, expected_sha256: str | None = None) -> MetaModel:
    """Carrega o meta-modelo serializado.

    O SHA-256 é conferido **antes** do ``joblib.load``, pois o formato é
    *pickle* e pode executar código ao ser lido.

    Args:
        path: Arquivo ``.joblib``.
        manifest: Manifest carregado, fonte de ``class_order`` e
            ``feature_order``.
        expected_sha256: Hash registrado. ``None`` dispensa a verificação
            (registrada como aviso).

    Returns:
        O ``MetaModel`` validado.

    Raises:
        MissingArtifactError: Se o arquivo não existir.
        IntegrityError: Se o hash divergir de ``expected_sha256``.
        MetaModelError: Se o arquivo for ilegível ou incompatível.
    """
    if not Path(path).is_file():
        raise MissingArtifactError([f"{path}  ({REBUILD_HINT})"])
    digest = verify_sha256(path, expected_sha256)
    if not expected_sha256:
        logger.warning("Meta-modelo %s carregado sem SHA-256 de referência.", path)
    try:
        estimator = joblib.load(path)
    except Exception as exc:
        raise MetaModelError(
            f"Falha ao carregar meta-modelo {path}: {exc}",
            user_message=f"Meta-modelo ilegível ({Path(path).name}). Reconstrua com scripts/rebuild_stacking_meta.py.",
        ) from exc
    _warn_on_sklearn_mismatch(path)
    return MetaModel(
        estimator, manifest["class_order"], manifest["stacking"]["feature_order"], Path(path), sha256=digest
    )
