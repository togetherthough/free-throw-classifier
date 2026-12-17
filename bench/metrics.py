"""Classification metrics with a bootstrap confidence interval."""
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score


def evaluate(y_true, prob_made, n_boot=2000, seed=0):
    """y_true: 0/1 labels. prob_made: P(label == 1). Returns a dict of metrics."""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(prob_made, dtype=float)
    pred = (p >= 0.5).astype(int)
    rng = np.random.default_rng(seed)
    correct = (pred == y).astype(float)
    boots = [correct[rng.integers(0, len(y), len(y))].mean() for _ in range(n_boot)]
    out = {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "acc_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "f1_made": float(f1_score(y, pred, zero_division=0)),
    }
    # counts, with Made as the positive class: tp = made called made, fp = missed called made
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out["confusion"] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    out["roc_auc"] = float(roc_auc_score(y, p)) if len(set(y)) == 2 else float("nan")
    return out
