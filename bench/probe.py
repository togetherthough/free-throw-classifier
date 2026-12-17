"""Linear probes on frozen features."""
import numpy as np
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


def make_probe(seed=0):
    return make_pipeline(
        StandardScaler(),
        LogisticRegressionCV(Cs=np.logspace(-4, 2, 13), cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                             max_iter=5000, scoring="accuracy"),
    )


def run_probe(features, splits, how="mean", seed=0):
    """features: {clip_path: array}. splits: {split: [Clip]}.

    Trains on train+val (C chosen by inner CV), reports held-out test metrics and
    5-fold CV accuracy over all clips. "p_made" holds the per-clip probabilities behind
    them: "test" in splits["test"] order, "cv5" in train + val + test order.
    """
    def xy(clips):
        return (np.stack([pool(features[c.path], how) for c in clips]),
                np.array([c.label for c in clips]))

    x_tr, y_tr = xy(splits["train"] + splits["val"])
    x_te, y_te = xy(splits["test"])
    clf = make_probe(seed).fit(x_tr, y_tr)
    test_prob = clf.predict_proba(x_te)[:, 1]
    test = evaluate(y_te, test_prob)

    x_all, y_all = xy(splits["train"] + splits["val"] + splits["test"])
    cv_prob = cross_val_predict(make_probe(seed), x_all, y_all,
                                cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                                method="predict_proba")[:, 1]
    cv = evaluate(y_all, cv_prob)
    return {"test": test, "cv5": {"accuracy": cv["accuracy"], "roc_auc": cv["roc_auc"]},
            "p_made": {"test": test_prob, "cv5": cv_prob}}
