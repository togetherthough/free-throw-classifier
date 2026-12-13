import numpy as np
import pytest

from bench import data
from bench.classifier import Classifier, Prediction, train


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
