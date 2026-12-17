import numpy as np

from bench import calibration, predictions
from bench.report import render, render_calibration

SHIPPED = calibration.SHIPPED


def _write(pred_dir, tag, labels, p_made, split="test"):
    rows = [{"clip": f"c{i}.mp4", "split": split, "label": int(y), "p_made": float(p),
             "pred": int(p >= 0.5), "correct": int((p >= 0.5) == y)} for i, (y, p) in enumerate(zip(labels, p_made))]
    predictions.write(tag, rows, str(pred_dir))


def _calibrated(n, seed):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0, 1, n)
    return (rng.uniform(0, 1, n) < p).astype(int), p


def _fixture(tmp_path):
    """The shipped probe, honest on test but over-confident out of fold, and a finetune with no cv5 file."""
    y, p = _calibrated(60, 0)
    _write(tmp_path, SHIPPED, y, p)
    y, p = _calibrated(200, 1)
    _write(tmp_path, SHIPPED + predictions.CV_SUFFIX, y, np.where(p >= 0.5, 0.99, 0.01), split="train")
    y, p = _calibrated(60, 2)
    _write(tmp_path, "videomae-s-k400_finetune-all-blocks", y, p)
    return tmp_path


def test_load_pairs_test_and_cv_files(tmp_path):
    cal = calibration.load(str(_fixture(tmp_path)))
    assert set(cal) == {SHIPPED, "videomae-s-k400_finetune-all-blocks"}
    assert cal[SHIPPED]["test"]["n"] == 60 and cal[SHIPPED]["cv5"]["n"] == 200
    assert cal["videomae-s-k400_finetune-all-blocks"]["cv5"] is None
    # the over-confident out-of-fold file is the one that shows it
    assert cal[SHIPPED]["cv5"]["ece"] > 0.2 > cal[SHIPPED]["test"]["ece"]


def test_load_without_a_predictions_dir(tmp_path):
    assert calibration.load(str(tmp_path / "missing")) == {}


def test_render_reports_the_shipped_method_from_out_of_fold(tmp_path):
    cal = calibration.load(str(_fixture(tmp_path)))
    text = calibration.render(cal, [SHIPPED], {SHIPPED: "clip-b32 linear probe (mean)"})
    assert "5-fold out-of-fold" in text and "over-confident" in text
    assert "99.0%" in text                          # mean shown confidence
    lines = [l for l in text.splitlines() if l.startswith("| ")]
    assert lines[1].startswith("| clip-b32 linear probe (mean) |")
    assert lines[2].startswith("| videomae-s-k400_finetune-all-blocks |") and lines[2].endswith("|  |  |  |  |")


def test_report_gets_brier_and_ece_columns_and_figures(tmp_path):
    cal = calibration.load(str(_fixture(tmp_path)))
    test = {"n": 60, "accuracy": 0.7, "acc_ci95": [0.6, 0.8], "f1_made": 0.7, "roc_auc": 0.8}
    rows = [{"model": "clip-b32", "method": "linear probe (mean, calibrated)", "test": test,
             "cv5": {"accuracy": 0.7}},
            {"model": "xclip-b32", "method": "zero-shot (text prompts)", "test": {**test, "accuracy": 0.5}}]
    table = render(rows, cal).splitlines()
    assert "| Brier | ECE |" in table[0]
    assert f"| {cal[SHIPPED]['test']['brier']:.3f} | {cal[SHIPPED]['test']['ece']:.3f} |" in table[2]
    assert "| 0.800 |  |  | 0.700 |" in table[3]    # no predictions: blank calibration cells

    section = render_calibration(rows, cal, fig_dir=str(tmp_path / "figures"))
    assert f"reliability_{SHIPPED}.png" in section and "reliability_top_cv5.png" in section
    for name in (f"reliability_{SHIPPED}.png", "reliability_top_cv5.png"):
        assert (tmp_path / "figures" / name).stat().st_size > 0


def test_before_after_figure_and_sentence_when_the_uncalibrated_probe_is_there(tmp_path):
    pred_dir = _fixture(tmp_path / "pred")
    y, p = _calibrated(200, 3)
    _write(pred_dir, calibration.UNCALIBRATED + predictions.CV_SUFFIX, y, np.where(p >= 0.5, 0.999, 0.001))
    _write(pred_dir, calibration.UNCALIBRATED, y[:60], p[:60])
    cal = calibration.load(str(pred_dir))
    names = {SHIPPED: "shipped", calibration.UNCALIBRATED: "before"}
    figs = calibration.write_figures(cal, [SHIPPED, calibration.UNCALIBRATED], names, str(tmp_path / "fig"))
    assert (tmp_path / "fig" / "reliability_shipped_before_after.png").exists()
    assert figs["before_after"].endswith("reliability_shipped_before_after.png")
    text = calibration.render(cal, [SHIPPED, calibration.UNCALIBRATED], names)
    assert "Before Platt scaling, before showed" in text
