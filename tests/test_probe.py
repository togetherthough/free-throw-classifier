import numpy as np
import pytest

from bench import data
from bench.metrics import evaluate
from bench.probe import pool, run_probe


def test_evaluate_perfect_and_inverted():
    y = [0, 0, 1, 1]
    good = evaluate(y, [0.1, 0.2, 0.8, 0.9])
    assert good["accuracy"] == 1.0 and good["roc_auc"] == 1.0 and good["f1_made"] == 1.0
    bad = evaluate(y, [0.9, 0.8, 0.2, 0.1])
    assert bad["accuracy"] == 0.0 and bad["roc_auc"] == 0.0


def test_evaluate_confusion_counts():
    m = evaluate([1, 1, 1, 0, 0], [0.9, 0.7, 0.2, 0.6, 0.1])
    assert m["confusion"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 2}
    assert evaluate([0, 0], [0.1, 0.2])["confusion"] == {"tn": 2, "fp": 0, "fn": 0, "tp": 0}


def test_evaluate_ci_contains_accuracy():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 60)
    m = evaluate(y, rng.random(60))
    lo, hi = m["acc_ci95"]
    assert lo <= m["accuracy"] <= hi


def test_pool_shapes():
    assert pool(np.ones(5), "mean").shape == (5,)
    t = np.arange(16 * 3, dtype=float).reshape(16, 3)
    assert pool(t, "mean").shape == (3,)
    seg = pool(t, "seg4")
    assert seg.shape == (12,)
    np.testing.assert_allclose(seg[:3], t[:4].mean(0))
    with pytest.raises(ValueError):
        pool(t, "max")


def _splits_and_features(signal, temporal=False, seed=0):
    rng = np.random.default_rng(seed)
    clips = ([data.Clip(f"Made/{i}.mp4", 1) for i in range(40)]
             + [data.Clip(f"Missed/{i}.mp4", 0) for i in range(40)])
    sp = data.make_splits(clips)
    by_path = {c.path: c for c in clips}
    splits = {k: [by_path[p] for p in v] for k, v in sp.items()}
    feats = {}
    for c in clips:
        if temporal:
            f = rng.normal(size=(16, 8))
            f[12:, 0] += signal * (2 * c.label - 1)   # label only visible at the end
        else:
            f = rng.normal(size=8)
            f[0] += signal * (2 * c.label - 1)
        feats[c.path] = f
    return feats, splits


def test_probe_learns_separable_features():
    feats, splits = _splits_and_features(signal=3.0)
    r = run_probe(feats, splits)
    assert r["test"]["accuracy"] > 0.9
    assert r["cv5"]["accuracy"] > 0.9


def test_probe_is_near_chance_on_noise():
    feats, splits = _splits_and_features(signal=0.0)
    r = run_probe(feats, splits)
    assert r["cv5"]["accuracy"] < 0.75


def test_seg4_pooling_keeps_temporal_signal():
    feats, splits = _splits_and_features(signal=3.0, temporal=True)
    seg = run_probe(feats, splits, how="seg4")["cv5"]["accuracy"]
    assert seg > 0.9
