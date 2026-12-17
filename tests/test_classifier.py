import logging

import joblib
import numpy as np
import pytest
import sklearn
from sklearn.calibration import CalibratedClassifierCV

from bench import calibration, data, predictions
from bench.classifier import BUNDLE_FORMAT, METHOD, MODEL_NAME, POOLING, Classifier, Prediction, train
from bench.probe import make_probe, pool


def _features(seed=0):
    rng = np.random.default_rng(seed)
    clips = ([data.Clip(f"Made/{i}.mp4", 1) for i in range(30)]
             + [data.Clip(f"Missed/{i}.mp4", 0) for i in range(30)])
    feats = {}
    for c in clips:
        f = rng.normal(size=(16, 8))      # image-model shape (T, D)
        f[:, 0] += 3.0 if c.label else -3.0
        feats[c.path] = f
    return clips, feats


def test_prediction_label_and_confidence():
    assert Prediction(0.8).label == "Made"
    assert Prediction(0.2).label == "Missed"
    assert Prediction(0.2).confidence == pytest.approx(0.8)


def test_trained_classifier_separates_classes():
    clips, feats = _features()
    clf = Classifier(train(feats, clips))
    made = np.full((16, 8), 0.0); made[:, 0] = 3.0
    missed = np.full((16, 8), 0.0); missed[:, 0] = -3.0
    assert clf.predict_features(made).label == "Made"
    assert clf.predict_features(missed).label == "Missed"


def test_save_load_roundtrip(tmp_path):
    clips, feats = _features()
    clf = Classifier(train(feats, clips))
    path = tmp_path / "probe.joblib"
    clf.save(str(path))
    loaded = Classifier.from_file(str(path))
    f = feats[clips[0].path]
    assert loaded.predict_features(f).p_made == pytest.approx(clf.predict_features(f).p_made)
    assert loaded.bundle["n_train"] == 60


def test_predict_uses_clip_embedding(monkeypatch):
    clips, feats = _features()
    clf = Classifier(train(feats, clips))
    monkeypatch.setattr(clf, "embed_clip", lambda path: feats[path])
    assert clf.predict(clips[0].path).label == "Made"
    assert clf.predict(clips[-1].path).label == "Missed"


def test_trained_bundle_is_calibrated_format():
    clips, feats = _features()
    bundle = train(feats, clips)
    assert bundle["format"] == BUNDLE_FORMAT == 2 and bundle["calibration"] == "sigmoid"
    assert isinstance(bundle["probe"], CalibratedClassifierCV)
    assert Classifier(bundle).calibrated


def _old_bundle(clips, feats):
    """A format-1 bundle as saved before calibration: no "format" key, an uncalibrated pipeline."""
    x = np.stack([pool(feats[c.path], POOLING) for c in clips])
    y = np.array([c.label for c in clips])
    return {"model": MODEL_NAME, "pooling": POOLING, "probe": make_probe().fit(x, y), "n_train": len(clips),
            "sklearn": sklearn.__version__}


def test_old_uncalibrated_bundle_still_loads_with_a_warning(tmp_path, caplog):
    clips, feats = _features()
    path = tmp_path / "old.joblib"
    joblib.dump(_old_bundle(clips, feats), path)
    with caplog.at_level(logging.WARNING, logger="bench.classifier"):
        clf = Classifier.from_file(str(path))
    assert not clf.calibrated
    assert "uncalibrated" in caplog.text
    assert clf.predict_features(feats[clips[0].path]).label == "Made"


def test_newer_bundle_format_is_refused(tmp_path):
    clips, feats = _features()
    path = tmp_path / "future.joblib"
    joblib.dump({**train(feats, clips), "format": BUNDLE_FORMAT + 1}, path)
    with pytest.raises(ValueError, match="newer"):
        Classifier.from_file(str(path))


def test_shipped_tag_matches_the_classifier():
    assert calibration.SHIPPED == predictions.method_tag(MODEL_NAME, METHOD)
