"""Linear probes on frozen features."""
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bench.metrics import evaluate

POOLINGS = ("mean", "seg4")


def pool(feat, how):
    """(D,) passes through. (T, D) -> mean over time, or 4 temporal segment means concatenated."""
    feat = np.asarray(feat)
    if feat.ndim == 1:
        return feat
    if how == "mean":
        return feat.mean(0)
    if how == "seg4":
        return np.concatenate([s.mean(0) for s in np.array_split(feat, 4)])
    raise ValueError(how)


def make_probe(seed=0, scoring="accuracy"):
    """Standardise, then logistic regression with C chosen by inner 5-fold CV on `scoring`.

    "accuracy" (the benchmark rows) ignores probability quality and tends to pick a weakly regularised,
    over-confident probe; "neg_log_loss" picks C for calibrated probabilities (see make_calibrated_probe).
    """
    return make_pipeline(
        StandardScaler(),
        LogisticRegressionCV(Cs=np.logspace(-4, 2, 13), cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                             max_iter=5000, scoring=scoring),
    )


def make_calibrated_probe(seed=0):
    """make_probe with Platt scaling: a sigmoid on its scores, fitted on inner 5-fold out-of-fold predictions.

    The C-by-accuracy probe is over-confident out of fold. Sigmoid, not isotonic: 200 clips are too few for
    isotonic. It predicts with the mean of the 5 inner probes, each with its own calibrator. Choosing C by
    log loss instead also calibrated, but cost about 2 points of out-of-fold accuracy on every fold seed tried.
    """
    return CalibratedClassifierCV(make_probe(seed), method="sigmoid",
                                  cv=StratifiedKFold(5, shuffle=True, random_state=seed))


def run_probe(features, splits, how="mean", seed=0, make=make_probe):
    """features: {clip_path: array}. splits: {split: [Clip]}. make(seed) builds the estimator:
    make_probe or make_calibrated_probe. C and any calibrator are fitted inside each outer fold, so the
    "cv5" probabilities are nested out-of-fold.

    Trains on train+val (C chosen by inner CV), reports held-out test metrics and
    5-fold CV accuracy over all clips. "p_made" holds the per-clip probabilities behind
    them: "test" in splits["test"] order, "cv5" in train + val + test order.
    """
    def xy(clips):
        return (np.stack([pool(features[c.path], how) for c in clips]),
                np.array([c.label for c in clips]))

    x_tr, y_tr = xy(splits["train"] + splits["val"])
    x_te, y_te = xy(splits["test"])
    clf = make(seed).fit(x_tr, y_tr)
    test_prob = clf.predict_proba(x_te)[:, 1]
    test = evaluate(y_te, test_prob)

    x_all, y_all = xy(splits["train"] + splits["val"] + splits["test"])
    cv_prob = cross_val_predict(make(seed), x_all, y_all,
                                cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                                method="predict_proba")[:, 1]
    cv = evaluate(y_all, cv_prob)
    return {"test": test, "cv5": {"accuracy": cv["accuracy"], "roc_auc": cv["roc_auc"]},
            "p_made": {"test": test_prob, "cv5": cv_prob}}
