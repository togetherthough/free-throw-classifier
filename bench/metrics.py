"""Classification metrics with a bootstrap confidence interval, and calibration."""
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, log_loss,
                             roc_auc_score)

ECE_BINS = 5  # equal-width bins over P(made); few, because a test set is only 60 clips


def calibration(y_true, prob_made, n_bins=ECE_BINS):
    """How far P(made) can be read as a probability. Returns a dict:

    brier            mean squared error of P(made) against the 0/1 label (0 is perfect, 0.25 is always 0.5)
    log_loss         mean negative log-likelihood of the true label
    ece              expected calibration error: the clip-weighted mean, over equal-width bins of P(made),
                     of |fraction made - mean P(made)|
    mean_confidence  mean of max(p, 1 - p), the "confidence" the GUI shows; compare it with accuracy
    reliability      the reliability-curve points, one per non-empty bin:
                     {"lo", "hi", "n", "mean_p", "frac_made"}
    """
    y = np.asarray(y_true).astype(int)
    p = np.asarray(prob_made, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # bin i holds edges[i] <= p < edges[i+1]; p == 1 goes in the last bin
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    points, ece = [], 0.0
    for i in range(n_bins):
        m = idx == i
        if not m.any():
            continue
        mean_p, frac = float(p[m].mean()), float(y[m].mean())
        ece += m.sum() / len(y) * abs(frac - mean_p)
        points.append({"lo": float(edges[i]), "hi": float(edges[i + 1]), "n": int(m.sum()),
                       "mean_p": mean_p, "frac_made": frac})
    return {
        "brier": float(np.mean((p - y) ** 2)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-15, 1 - 1e-15), labels=[0, 1])),
        "ece": float(ece),
        "mean_confidence": float(np.mean(np.maximum(p, 1 - p))),
        "reliability": points,
    }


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
    out.update(calibration(y, p))
    return out
