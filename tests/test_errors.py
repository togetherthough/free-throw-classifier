import math

import pytest

from bench import data, errors, predictions
from bench.report import render_hard_clips

CLIPS = [data.Clip("Made/1.mp4", 1), data.Clip("Made/2.mp4", 1),
         data.Clip("Missed/3.mp4", 0), data.Clip("Missed/4.mp4", 0)]


def _method(*p_made):
    return {r["clip"]: r for r in predictions.rows_for(CLIPS, p_made, "test")}


@pytest.fixture
def preds():
    # Made/2 fools everyone; Missed/3 fools two of three; a and b always agree, c is all "Made"
    return {"a": _method(0.9, 0.2, 0.7, 0.1),
            "b": _method(0.8, 0.3, 0.6, 0.2),
            "c": _method(0.6, 0.4, 0.3, 0.6)}


def test_hard_clips_are_the_ones_most_methods_miss(preds):
    hard = errors.hard_clips(preds)
    assert [h["clip"] for h in hard] == ["Made/2.mp4", "Missed/3.mp4"]
    assert hard[0]["n_wrong"] == 3 and hard[0]["n_methods"] == 3 and hard[0]["label"] == 1
    assert hard[0]["mean_p_made"] == pytest.approx(0.3)
    assert hard[1]["wrong_by"] == ["a", "b"]
    assert [h["clip"] for h in errors.hard_clips(preds, min_frac=1.0)] == ["Made/2.mp4"]


def test_only_clips_every_method_predicted_count(preds):
    preds["d"] = {k: v for k, v in _method(0.1, 0.1, 0.1, 0.1).items() if k != "Made/2.mp4"}
    assert errors.common_clips(preds) == ["Made/1.mp4", "Missed/3.mp4", "Missed/4.mp4"]


def test_agreement(preds):
    pairs = errors.agreement(preds)
    assert set(pairs) == {("a", "b"), ("a", "c"), ("b", "c")}
    ab = pairs[("a", "b")]
    assert ab["kappa"] == pytest.approx(1.0) and ab["same_call"] == 1.0
    assert ab["shared_errors"] == 2 and ab["error_overlap"] == 1.0
    ac = pairs[("a", "c")]
    assert ac["same_call"] == 0.5 and ac["shared_errors"] == 1 and ac["error_overlap"] == pytest.approx(1 / 3)


def test_kappa_is_nan_when_undefined():
    assert math.isnan(errors.kappa([1, 1, 1], [1, 1, 1]))
    assert errors.kappa([0, 1, 0, 1], [0, 1, 0, 1]) == pytest.approx(1.0)


def test_method_summary(preds):
    hard = errors.hard_clips(preds)
    s = errors.method_summary(preds, hard, errors.agreement(preds))
    assert s["a"]["errors"] == 2 and s["a"]["hard_errors"] == 2 and s["a"]["closest"] == "b"
    assert s["c"]["errors"] == 2 and s["c"]["hard_errors"] == 1


def test_a_method_that_always_says_one_thing_has_no_closest_method(preds):
    preds["const"] = _method(0.9, 0.9, 0.9, 0.9)
    s = errors.method_summary(preds, errors.hard_clips(preds), errors.agreement(preds))
    assert s["const"]["closest"] is None and s["const"]["mean_kappa"] == pytest.approx(0.0)


def test_render(preds):
    text = errors.render(preds, {"a": "model-a probe"})
    assert "2 of the 4 test clips are called wrong by at least half of the 3 methods" in text
    assert "1 are wrong for every method" in text and "1 are right for every method" in text
    assert "| `Made/2.mp4` | Made | 3/3 | 0.30 |" in text
    assert "| model-a probe | 2 | 2 |" in text
    assert "not enough" in errors.render({"a": preds["a"]}).lower()


def test_report_names_methods_without_predictions(preds):
    rows = [{"model": "m", "method": "linear probe (mean)"}, {"model": "f", "method": "finetune (all blocks)"}]
    tagged = {predictions.method_tag("m", "linear probe (mean)"): preds["a"], "other": preds["b"]}
    text = render_hard_clips(rows, tagged)
    assert "| m linear probe (mean) |" in text
    assert "Not included yet" in text and "f finetune (all blocks)" in text
