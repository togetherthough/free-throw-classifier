"""The GUI's logic, tested without opening a window."""
import threading

import pytest

import interface
from bench.classifier import Prediction
from interface import (CALL_COLORS, Classification, call_for, clip_fps, clock, fit_size, frame_at,
                       knob_x, time_text)


def test_clock_and_time_text():
    assert clock(0) == "0:00"
    assert clock(59.9) == "0:59"
    assert clock(61) == "1:01"
    assert time_text(45, 300, 30.0) == "0:01 / 0:10"


@pytest.mark.parametrize("reported, used", [(25.0, 25.0), (59.94, 59.94), (0.0, 30.0), (1000.0, 30.0),
                                            (-1.0, 30.0)])
def test_clip_fps_falls_back_to_30(reported, used):
    assert clip_fps(reported) == used


def test_knob_runs_from_one_end_of_the_bar_to_the_other():
    assert knob_x(0, 101, 220, 10) == 10
    assert knob_x(50, 101, 220, 10) == 110
    assert knob_x(100, 101, 220, 10) == 210
    assert knob_x(500, 101, 220, 10) == 210  # past the reported end stays at the end


def test_frame_at_is_the_inverse_of_knob_x_and_clamps():
    for pos in (0, 1, 37, 99, 100):
        assert frame_at(knob_x(pos, 101, 220, 10), 220, 101, 10) == pos
    assert frame_at(-50, 220, 101, 10) == 0
    assert frame_at(1000, 220, 101, 10) == 100
    assert frame_at(5, 4, 101, 10) in range(101)  # a bar narrower than the knob does not divide by zero


def test_fit_size_keeps_aspect_ratio():
    assert fit_size(454, 256, 908, 1000) == (908, 512)  # width-limited
    assert fit_size(454, 256, 2000, 128) == (227, 128)  # height-limited
    w, h = fit_size(454, 256, 640, 480)
    assert w <= 640 and h <= 480 and abs(w / h - 454 / 256) < 0.01
    assert fit_size(454, 256, 1, 480) is None   # not laid out yet
    assert min(fit_size(4000, 10, 100, 100)) >= 1


def test_call_for_a_prediction_and_an_error():
    assert call_for(Prediction(0.91), None) == ("Made", "91% sure", CALL_COLORS["Made"])
    assert call_for(Prediction(0.25), None) == ("Missed", "75% sure", CALL_COLORS["Missed"])
    text, sure, color = call_for(None, ValueError("bad clip"))
    assert text == "Couldn't classify this clip: bad clip" and sure == "" and color is None


class FakeClassifier:
    def __init__(self, p_made=0.8, gate=None, fail=False):
        self.p_made, self.gate, self.fail, self.seen = p_made, gate, fail, []

    def predict(self, path):
        self.seen.append(path)
        if self.gate is not None:
            self.gate.wait(5)
        if self.fail:
            raise ValueError("unreadable")
        return Prediction(self.p_made)


@pytest.fixture
def model_file(tmp_path):
    path = tmp_path / "probe.joblib"
    path.write_bytes(b"")
    return str(path)


def test_classification_loads_the_model_once_and_returns_the_result(model_file):
    loads = []
    fake = FakeClassifier(0.8)
    c = Classification(model_file, load=lambda p: loads.append(p) or fake)
    assert not c.loaded
    c.submit("a.mp4").join(5)
    (pred, err), = c.results()
    assert err is None and pred.label == "Made" and pred.p_made == 0.8
    c.submit("b.mp4").join(5)
    assert len(c.results()) == 1
    assert c.loaded and loads == [model_file] and fake.seen == ["a.mp4", "b.mp4"]
    assert c.results() == []  # nothing left once read


def test_classification_drops_results_for_replaced_clips(model_file):
    gate = threading.Event()
    slow = FakeClassifier(0.1, gate=gate)
    c = Classification(model_file, load=lambda p: slow)
    first = c.submit("old.mp4")
    for _ in range(100):  # wait until the first clip is being predicted
        if slow.seen:
            break
        threading.Event().wait(0.01)
    second = c.submit("new.mp4")
    gate.set()
    first.join(5), second.join(5)
    results = c.results()
    assert len(results) == 1 and results[0][1] is None  # only the newer clip's result
    assert slow.seen == ["old.mp4", "new.mp4"]


def test_classification_reports_a_missing_model(tmp_path):
    c = Classification(str(tmp_path / "nope.joblib"), load=lambda p: pytest.fail("should not load"))
    c.submit("a.mp4").join(5)
    (pred, err), = c.results()
    assert pred is None and isinstance(err, FileNotFoundError) and "bench.classifier" in str(err)
    assert not c.loaded


def test_classification_reports_a_failed_prediction(model_file):
    c = Classification(model_file, load=lambda p: FakeClassifier(fail=True))
    c.submit("broken.mp4").join(5)
    (pred, err), = c.results()
    assert pred is None and isinstance(err, ValueError)
    assert call_for(pred, err)[0] == "Couldn't classify this clip: unreadable"


def test_px_scales_with_the_display():
    old = interface.UI_SCALE
    try:
        interface.UI_SCALE = 1.5
        assert interface.px(24) == 36
    finally:
        interface.UI_SCALE = old
