"""Made/missed classifier for single clips: frozen CLIP-B/32 features + linear probe.

This is the best method in results/BENCHMARK.md. Train and save it with
    python -m bench.classifier
which needs the cached features from `python -m bench.extract clip-b32`.
"""
import argparse
import logging
import os
from dataclasses import dataclass

import joblib
import numpy as np
import sklearn

from bench import data, log as bench_log
from bench.models import SPECS, embed, load_backbone
from bench.probe import make_probe, pool
from bench.provenance import run_metadata

logger = logging.getLogger("bench.classifier")  # not __name__: it is __main__ under -m

MODEL_NAME = "clip-b32"
POOLING = "mean"
DEFAULT_PATH = os.path.join(data.ROOT, "models", f"{MODEL_NAME}-probe.joblib")


@dataclass(frozen=True)
class Prediction:
    p_made: float

    @property
    def label(self):
        return data.CLASS_NAMES[int(self.p_made >= 0.5)]

    @property
    def confidence(self):
        return max(self.p_made, 1.0 - self.p_made)


def train(features, clips, name=MODEL_NAME, how=POOLING, seed=0, revision=None):
    """Fit a probe on {clip_path: feature} for the given clips. Returns a saveable bundle.

    revision: commit of the backbone checkpoint the features came from, recorded in bundle["meta"].
    """
    x = np.stack([pool(features[c.path], how) for c in clips])
    y = np.array([c.label for c in clips])
    return {"model": name, "pooling": how, "probe": make_probe(seed).fit(x, y),
            "n_train": len(clips), "sklearn": sklearn.__version__,
            "meta": run_metadata("classifier.train", args={"pooling": how}, seed=seed, clips=clips,
                                 models={name: revision})}


class Classifier:
    def __init__(self, bundle):
        self.bundle = bundle
        self.spec = SPECS[bundle["model"]]
        self._backbone = None

    @classmethod
    def from_file(cls, path=DEFAULT_PATH):
        bundle = joblib.load(path)
        if bundle.get("sklearn") != sklearn.__version__:
            logger.warning("%s was saved with scikit-learn %s but %s is installed; predictions may differ. "
                           "Retrain with python -m bench.classifier.", path, bundle.get("sklearn"),
                           sklearn.__version__)
        return cls(bundle)

    def save(self, path=DEFAULT_PATH):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.bundle, path)

    def predict_features(self, feat):
        x = pool(feat, self.bundle["pooling"])[None]
        return Prediction(float(self.bundle["probe"].predict_proba(x)[0, 1]))

    def embed_clip(self, video_path):
        """Backbone features for one video file. Loads the backbone on first use."""
        if self._backbone is None:
            logger.info("loading %s backbone", self.spec.hf_id)
            self._backbone = load_backbone(self.spec)
        frames = data.read_frames(video_path, self.spec.n_frames)
        return embed(self.spec, self._backbone, frames)

    def predict(self, video_path):
        return self.predict_features(self.embed_clip(video_path))


def main():
    import json

    from bench.extract import FEAT_DIR, load_features

    ap = argparse.ArgumentParser(description="Train and save the shipped probe.")
    bench_log.add_verbosity_args(ap)
    args = ap.parse_args()
    bench_log.setup("classifier", args.verbosity)
    splits = data.load_splits()
    clips = splits["train"] + splits["val"] + splits["test"]
    with open(os.path.join(FEAT_DIR, f"{MODEL_NAME}.json")) as f:
        revision = json.load(f).get("meta", {}).get("models", {}).get(MODEL_NAME)
    clf = Classifier(train(load_features(MODEL_NAME), clips, revision=revision))
    clf.save()
    logger.info("Trained %s (%s) probe on %d clips -> %s", MODEL_NAME, POOLING, len(clips), DEFAULT_PATH)


if __name__ == "__main__":
    main()
