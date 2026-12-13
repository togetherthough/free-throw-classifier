"""Extract and cache frozen features: python -m bench.extract [model ...]"""
import argparse
import json
import logging
import os
import time

import numpy as np
import torch

from bench import data, log as bench_log
from bench.models import SPECS, embed, load_backbone
from bench.provenance import hf_revision, run_metadata

logger = logging.getLogger("bench.extract")  # not __name__: it is __main__ under -m

FEAT_DIR = os.path.join(data.ROOT, "results", "features")


def feature_path(name):
    return os.path.join(FEAT_DIR, f"{name}.npz")


def load_features(name):
    z = np.load(feature_path(name))
    return dict(zip(z["paths"].tolist(), z["feats"]))


def extract(name, clips, log=None):
    log = log or logger.info
    spec = SPECS[name]
    model = load_backbone(spec)
    paths, feats, t0 = [], [], time.time()
    for i, c in enumerate(clips):
        frames = data.read_frames(os.path.join(data.VIDEO_DIR, c.path), spec.n_frames)
        feats.append(embed(spec, model, frames))
        paths.append(c.path)
        if (i + 1) % 25 == 0:
            log(f"  {name}: {i + 1}/{len(clips)}")
    sec = (time.time() - t0) / len(clips)
    os.makedirs(FEAT_DIR, exist_ok=True)
    np.savez_compressed(feature_path(name), paths=np.array(paths), feats=np.stack(feats))
    with open(os.path.join(FEAT_DIR, f"{name}.json"), "w") as f:
        meta = run_metadata("extract", started=t0, clips=clips, models={name: hf_revision(model)})
        json.dump({"model": name, "sec_per_clip": round(sec, 3), "shape": list(feats[0].shape),
                   "meta": meta}, f, indent=1)
    log(f"{name}: {sec:.2f}s/clip, feature shape {feats[0].shape}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", default=list(SPECS))
    ap.add_argument("--force", action="store_true")
    bench_log.add_verbosity_args(ap)
    args = ap.parse_args()
    bench_log.setup("extract", args.verbosity)
    torch.set_num_threads(os.cpu_count())
    splits = data.load_splits()
    clips = splits["train"] + splits["val"] + splits["test"]
    for name in args.models:
        if os.path.exists(feature_path(name)) and not args.force:
            logger.info("%s: cached", name)
            continue
        extract(name, clips)


if __name__ == "__main__":
    main()
