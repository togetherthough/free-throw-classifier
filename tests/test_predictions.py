import numpy as np
import pytest

from bench import data, predictions
from bench.probe import run_probe


def test_method_tag():
    assert predictions.method_tag("clip-b32", "linear probe (mean)") == "clip-b32_linear-probe-mean"
    assert (predictions.method_tag("videomae-b-k400", "finetune (last 2 blocks + head)")
            == "videomae-b-k400_finetune-last-2-blocks-head")
    assert predictions.method_tag("xclip-b32", "zero-shot (text prompts)") == "xclip-b32_zero-shot-text-prompts"


def test_rows_and_csv_roundtrip(tmp_path):
    clips = [data.Clip("Made/1.mp4", 1), data.Clip("Missed/2.mp4", 0), data.Clip("Made/3.mp4", 1)]
    rows = predictions.rows_for(clips, [0.9, 0.7, 0.5], "test")
    assert [(r["pred"], r["correct"]) for r in rows] == [(1, 1), (1, 0), (1, 1)]  # 0.5 counts as Made
    path = predictions.write("m_x", rows, str(tmp_path))
    back = predictions.read(path)
    assert [r["clip"] for r in back] == ["Made/1.mp4", "Missed/2.mp4", "Made/3.mp4"]
    assert back[1] == {"clip": "Missed/2.mp4", "split": "test", "label": 0, "p_made": 0.7, "pred": 1, "correct": 0}

    by_split = predictions.rows_for(clips, [0.1, 0.2, 0.3], {"Made/1.mp4": "train", "Missed/2.mp4": "val",
                                                            "Made/3.mp4": "test"})
    assert [r["split"] for r in by_split] == ["train", "val", "test"]
    with pytest.raises(ValueError):
        predictions.rows_for(clips, [0.1], "test")


def test_load_test_skips_cv_files(tmp_path):
    clips = [data.Clip("Made/1.mp4", 1)]
    predictions.write("a_probe", predictions.rows_for(clips, [0.8], "test"), str(tmp_path))
    predictions.write("a_probe_cv5", predictions.rows_for(clips, [0.8], "train"), str(tmp_path))
    predictions.write("b_zs", predictions.rows_for(clips, [0.2], "test"), str(tmp_path))
    loaded = predictions.load_test(str(tmp_path))
    assert sorted(loaded) == ["a_probe", "b_zs"]
    assert loaded["b_zs"]["Made/1.mp4"]["correct"] == 0
    assert predictions.load_test(str(tmp_path / "missing")) == {}


def test_probe_probabilities_match_its_metrics():
    rng = np.random.default_rng(0)
    clips = ([data.Clip(f"Made/{i}.mp4", 1) for i in range(40)]
             + [data.Clip(f"Missed/{i}.mp4", 0) for i in range(40)])
    by_path = {c.path: c for c in clips}
    splits = {k: [by_path[p] for p in v] for k, v in data.make_splits(clips).items()}
    feats = {c.path: rng.normal(size=8) + (2 * c.label - 1) for c in clips}
    r = run_probe(feats, splits)
    test_rows = predictions.rows_for(splits["test"], r["p_made"]["test"], "test")
    assert np.mean([row["correct"] for row in test_rows]) == pytest.approx(r["test"]["accuracy"])
    all_clips = splits["train"] + splits["val"] + splits["test"]
    cv_rows = predictions.rows_for(all_clips, r["p_made"]["cv5"], predictions.split_index(splits))
    assert len(cv_rows) == 80 and {row["split"] for row in cv_rows} == {"train", "val", "test"}
    assert np.mean([row["correct"] for row in cv_rows]) == pytest.approx(r["cv5"]["accuracy"])
