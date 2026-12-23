"""Métricas de classificação calculadas a partir da matriz de confusão.

As funções aceitam matrizes nos dois últimos eixos, de modo que a mesma conta serve
para a estimativa e para todas as réplicas do bootstrap.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import average_precision_score, roc_auc_score

IntArray = NDArray[np.int64]
FloatArray = NDArray[np.float64]

HSIL = 0
LSIL = 1
NILM = 2
CLASS_NAMES: tuple[str, str, str] = ("HSIL", "LSIL", "NILM")
N_CLASSES = 3


def safe_divide(num: Any, den: Any) -> FloatArray:
    """Divisão que devolve NaN onde o denominador é zero."""
    num_arr = np.asarray(num, dtype=np.float64)
    den_arr = np.asarray(den, dtype=np.float64)
    shape = np.broadcast(num_arr, den_arr).shape
    out = np.full(shape, np.nan, dtype=np.float64)
    np.divide(num_arr, den_arr, out=out, where=den_arr != 0)
    return out


def confusion_matrix(y_true: Any, y_pred: Any, n_classes: int = N_CLASSES) -> IntArray:
    """Matriz de confusão com a classe verdadeira nas linhas."""
    t = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_pred, dtype=np.int64)
    if t.shape != p.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (t, p), 1)
    return cm


def pair_features(y_true: Any, y_pred: Any, n_classes: int = N_CLASSES) -> FloatArray:
    """Uma coluna por par de classe verdadeira e prevista, com 1 no par da célula."""
    t = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_pred, dtype=np.int64)
    out = np.zeros((t.shape[0], n_classes * n_classes), dtype=np.float64)
    out[np.arange(t.shape[0]), t * n_classes + p] = 1.0
    return out


def as_matrix(sums: Any, n_classes: int = N_CLASSES) -> FloatArray:
    """Reorganiza as somas de pair_features em matrizes de confusão."""
    arr = np.asarray(sums, dtype=np.float64)
    return arr.reshape(*arr.shape[:-1], n_classes, n_classes)


def one_vs_rest_counts(cm: Any) -> dict[str, FloatArray]:
    """Verdadeiros e falsos positivos e negativos de cada classe contra as demais."""
    m = np.asarray(cm, dtype=np.float64)
    tp = np.diagonal(m, axis1=-2, axis2=-1)
    support = m.sum(axis=-1)
    predicted = m.sum(axis=-2)
    total = m.sum(axis=(-2, -1))[..., None]
    fn = support - tp
    fp = predicted - tp
    tn = total - tp - fn - fp
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "support": support, "predicted": predicted}


def per_class_metrics(cm: Any) -> dict[str, FloatArray]:
    """Sensibilidade, especificidade, valores preditivos e F1 de cada classe."""
    c = one_vs_rest_counts(cm)
    return {
        "sensitivity": safe_divide(c["tp"], c["tp"] + c["fn"]),
        "specificity": safe_divide(c["tn"], c["tn"] + c["fp"]),
        "ppv": safe_divide(c["tp"], c["tp"] + c["fp"]),
        "npv": safe_divide(c["tn"], c["tn"] + c["fn"]),
        "f1": safe_divide(2 * c["tp"], 2 * c["tp"] + c["fp"] + c["fn"]),
    }


def accuracy(cm: Any) -> FloatArray:
    """Proporção de acertos."""
    m = np.asarray(cm, dtype=np.float64)
    return safe_divide(np.trace(m, axis1=-2, axis2=-1), m.sum(axis=(-2, -1)))


def _mean_over_supported(values: FloatArray, support: FloatArray) -> FloatArray:
    """Média sobre as classes que têm células verdadeiras no conjunto."""
    mask = support > 0
    total = np.where(mask, np.nan_to_num(values), 0.0).sum(axis=-1)
    return safe_divide(total, mask.sum(axis=-1))


def balanced_accuracy(cm: Any) -> FloatArray:
    """Média da sensibilidade sobre as classes presentes."""
    c = one_vs_rest_counts(cm)
    return _mean_over_supported(per_class_metrics(cm)["sensitivity"], c["support"])


def f1_macro(cm: Any) -> FloatArray:
    """Média do F1 sobre as classes com suporte verdadeiro maior que zero.

    Classes ausentes do conjunto (por exemplo HSIL no SIPaKMeD) não entram
    na média, o que equivale a chamar o scikit-learn com labels restrito às
    classes presentes.
    """
    c = one_vs_rest_counts(cm)
    return _mean_over_supported(per_class_metrics(cm)["f1"], c["support"])


def f1_weighted(cm: Any) -> FloatArray:
    """Média do F1 ponderada pelo número de células de cada classe."""
    c = one_vs_rest_counts(cm)
    f1 = np.nan_to_num(per_class_metrics(cm)["f1"])
    return safe_divide((f1 * c["support"]).sum(axis=-1), c["support"].sum(axis=-1))


def mcc(cm: Any) -> FloatArray:
    """Coeficiente de correlação de Matthews multiclasse."""
    m = np.asarray(cm, dtype=np.float64)
    t = m.sum(axis=-1)
    p = m.sum(axis=-2)
    correct = np.trace(m, axis1=-2, axis2=-1)
    s = m.sum(axis=(-2, -1))
    num = correct * s - (t * p).sum(axis=-1)
    den = np.sqrt((s**2 - (p**2).sum(axis=-1)) * (s**2 - (t**2).sum(axis=-1)))
    return safe_divide(num, den)


def critical_error_rate(cm: Any) -> FloatArray:
    """Proporção das células HSIL classificadas como NILM."""
    m = np.asarray(cm, dtype=np.float64)
    return safe_divide(m[..., HSIL, NILM], m[..., HSIL, :].sum(axis=-1))


def binary_table(cm: Any) -> dict[str, FloatArray]:
    """Tabela de anormal (HSIL ou LSIL) contra NILM."""
    m = np.asarray(cm, dtype=np.float64)
    tp = m[..., :NILM, :NILM].sum(axis=(-2, -1))
    fn = m[..., :NILM, NILM].sum(axis=-1)
    fp = m[..., NILM, :NILM].sum(axis=-1)
    tn = m[..., NILM, NILM]
    return {"tp": tp, "fn": fn, "fp": fp, "tn": tn}


def binary_sensitivity(cm: Any) -> FloatArray:
    """Sensibilidade para célula anormal."""
    b = binary_table(cm)
    return safe_divide(b["tp"], b["tp"] + b["fn"])


def binary_specificity(cm: Any) -> FloatArray:
    """Especificidade para célula anormal."""
    b = binary_table(cm)
    return safe_divide(b["tn"], b["tn"] + b["fp"])


def recall_of(class_index: int) -> Any:
    """Estatística que devolve a sensibilidade de uma classe."""

    def fn(cm: Any) -> FloatArray:
        return per_class_metrics(cm)["sensitivity"][..., class_index]

    return fn


def class_metric(name: str, class_index: int) -> Any:
    """Estatística que devolve uma métrica de uma classe."""

    def fn(cm: Any) -> FloatArray:
        return per_class_metrics(cm)[name][..., class_index]

    return fn


def auroc_binary(positive: Any, score: Any) -> float:
    """AUROC pelo scikit-learn; NaN se só houver uma classe."""
    pos = np.asarray(positive, dtype=bool)
    if pos.all() or not pos.any():
        return float("nan")
    return float(roc_auc_score(pos, np.asarray(score, dtype=np.float64)))


def auprc_binary(positive: Any, score: Any) -> float:
    """Precisão média pelo scikit-learn; NaN se não houver positivos."""
    pos = np.asarray(positive, dtype=bool)
    if not pos.any():
        return float("nan")
    return float(average_precision_score(pos, np.asarray(score, dtype=np.float64)))


def auroc_one_vs_rest(y_true: Any, probs: Any) -> dict[str, float]:
    """AUROC de cada classe contra as demais e a média das definidas."""
    t = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    out = {name: auroc_binary(t == k, p[:, k]) for k, name in enumerate(CLASS_NAMES)}
    defined = [v for v in out.values() if not np.isnan(v)]
    out["macro"] = float(np.mean(defined)) if defined else float("nan")
    return out


def auroc_abnormal(y_true: Any, probs: Any) -> float:
    """AUROC de anormal contra NILM, com o escore 1 - P(NILM)."""
    t = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    return auroc_binary(t != NILM, 1.0 - p[:, NILM])


def predicted_labels(probs: Any) -> IntArray:
    """Classe mais provável de cada célula."""
    return np.asarray(np.argmax(np.asarray(probs, dtype=np.float64), axis=1), dtype=np.int64)
