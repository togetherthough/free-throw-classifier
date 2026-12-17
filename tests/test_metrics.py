import numpy as np
import pytest

from bench.metrics import calibration, evaluate


def _calibrated(n=20000, seed=0):
    """Labels drawn with exactly the stated probability."""
    rng = np.random.default_rng(seed)
    p = rng.uniform(0, 1, n)
    return (rng.uniform(0, 1, n) < p).astype(int), p


def test_calibrated_probabilities_have_near_zero_ece():
    y, p = _calibrated()
    c = calibration(y, p)
    assert c["ece"] < 0.02
    assert abs(c["brier"] - 1 / 6) < 0.01          # E[p(1-p)] for p ~ U(0, 1)
    for pt in c["reliability"]:
        assert abs(pt["frac_made"] - pt["mean_p"]) < 0.03


def test_overconfident_probabilities_are_caught():
    y, p = _calibrated()
    shown = np.where(p >= 0.5, 0.99, 0.01)         # same calls, but always "99% sure"
    honest, over = calibration(y, p), calibration(y, shown)
    assert over["ece"] > 0.2 > honest["ece"]
    assert over["brier"] > honest["brier"]
    assert over["log_loss"] > honest["log_loss"]
    assert over["mean_confidence"] == pytest.approx(0.99)
    # all clips land in the two outer bins, whose empirical rates are far from 0.01 / 0.99
    assert [(pt["lo"], pt["hi"]) for pt in over["reliability"]] == [(0.0, 0.2), (0.8, 1.0)]


def test_ece_by_hand():
    y = [0, 1, 1, 1]
    p = [0.1, 0.1, 0.9, 1.0]                       # bin [0, .2): mean p .1, 1/2 made; bin [.8, 1]: .95, 2/2
    c = calibration(y, p)
    assert c["ece"] == pytest.approx(0.5 * 0.4 + 0.5 * 0.05)
    assert [pt["n"] for pt in c["reliability"]] == [2, 2]
    assert c["brier"] == pytest.approx((0.01 + 0.81 + 0.01 + 0) / 4)


def test_evaluate_keeps_old_keys_and_adds_calibration():
    y, p = _calibrated(n=200)
    m = evaluate(y, p, n_boot=10)
    for k in ("n", "accuracy", "acc_ci95", "balanced_accuracy", "f1_made", "confusion", "roc_auc",
              "brier", "log_loss", "ece", "mean_confidence", "reliability"):
        assert k in m
    assert sum(pt["n"] for pt in m["reliability"]) == 200
