"""Metric helpers shared by training (validation) and evaluation (test)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from src import config

N_CLASSES = len(config.CLASSES)


def macro_f1(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, average="macro", labels=range(N_CLASSES)))


def per_class_report(y_true, y_pred) -> dict:
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=range(N_CLASSES), zero_division=0)
    return {
        name: {"precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
               "f1": round(float(f[i]), 4), "support": int(s[i])}
        for i, name in enumerate(config.CLASSES)
    }


def summary(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {
        "accuracy": round(float((y_true == y_pred).mean()), 4),
        "macro_f1": round(macro_f1(y_true, y_pred), 4),
        "per_class": per_class_report(y_true, y_pred),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=range(N_CLASSES)).tolist(),
    }


def _f1_from_confusion(cm: np.ndarray) -> np.ndarray:
    tp = np.diag(cm).astype(float)
    precision = np.divide(tp, cm.sum(axis=0), out=np.zeros_like(tp), where=cm.sum(axis=0) > 0)
    recall = np.divide(tp, cm.sum(axis=1), out=np.zeros_like(tp), where=cm.sum(axis=1) > 0)
    denom = precision + recall
    return np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)


def bootstrap_ci(y_true, y_pred, n_boot: int = 1000, seed: int = config.SEED) -> dict:
    """95% bootstrap confidence intervals for macro-F1 and each class F1.

    Resamples test rows with replacement. Tells the jury how much the
    number could move with a different test sample of the same size.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    per_class = np.empty((n_boot, N_CLASSES))
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        cm = np.bincount(y_true[idx] * N_CLASSES + y_pred[idx],
                         minlength=N_CLASSES ** 2).reshape(N_CLASSES, N_CLASSES)
        per_class[b] = _f1_from_confusion(cm)
    macro = per_class.mean(axis=1)

    def ci(values):
        lo, hi = np.percentile(values, [2.5, 97.5])
        return [round(float(lo), 4), round(float(hi), 4)]

    return {"macro_f1_95ci": ci(macro),
            **{f"{name}_f1_95ci": ci(per_class[:, i]) for i, name in enumerate(config.CLASSES)}}
