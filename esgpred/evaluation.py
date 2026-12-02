"""Metrics: Accuracy, macro Precision/Recall/F1, QWK and MAE; class-wise metrics and confusion matrices."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix,
                             precision_recall_fscore_support)

import config as C

METRICS = ["accuracy", "precision", "recall", "f1", "qwk", "mae"]


def metrics(y_true, y_pred):
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred), "precision": p, "recall": r, "f1": f1,
            "qwk": cohen_kappa_score(y_true, y_pred, weights="quadratic"),
            "mae": float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))}


def per_fold_table(preds):
    """Mean and sample standard deviation (ddof=1) over the folds, one row per run."""
    rows = []
    for run, d in preds.groupby("run"):
        folds = pd.DataFrame([metrics(g.y_true, g.y_pred) for _, g in d.groupby("fold")])
        row = {"run": run, "folds": len(folds)}
        for m in METRICS:
            row[m] = f"{folds[m].mean():.3f} ± {folds[m].std(ddof=1):.3f}"
        rows.append(row)
    return pd.DataFrame(rows)


def classwise_table(preds):
    """Class-wise precision, recall and F1 on the pooled out-of-fold predictions."""
    rows = []
    for run, d in preds.groupby("run"):
        p, r, f1, n = precision_recall_fscore_support(d.y_true, d.y_pred, labels=range(len(C.CLASSES)),
                                                      zero_division=0)
        row = {"run": run}
        for i, c in enumerate(C.CLASSES):
            row.update({f"{c}_P": round(p[i], 3), f"{c}_R": round(r[i], 3), f"{c}_F1": round(f1[i], 3), f"{c}_n": n[i]})
        row["macro_F1"] = round(float(np.mean(f1)), 3)
        rows.append(row)
    return pd.DataFrame(rows)


def confusion_table(preds):
    """Confusion matrices on the pooled out-of-fold predictions (row %, counts in parentheses)."""
    rows = []
    for run, d in preds.groupby("run"):
        cm = confusion_matrix(d.y_true, d.y_pred, labels=range(len(C.CLASSES)))
        for i, c in enumerate(C.CLASSES):
            tot = max(cm[i].sum(), 1)
            rows.append({"run": run, "actual": c,
                         **{f"pred_{p}": f"{100 * cm[i, j] / tot:.1f} ({cm[i, j]})" for j, p in enumerate(C.CLASSES)}})
    return pd.DataFrame(rows)
