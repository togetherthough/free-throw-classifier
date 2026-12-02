"""Clip listing, fixed train/val/test splits and frame sampling."""
import json
import os
import random
from dataclasses import dataclass

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIDEO_DIR = os.path.join(ROOT, "data", "videos")
SPLITS_PATH = os.path.join(ROOT, "data", "splits.json")
CLASS_NAMES = ["Missed", "Made"]  # index == label


@dataclass(frozen=True)
class Clip:
    path: str   # relative to VIDEO_DIR, e.g. "Made/12_resize.mp4"
    label: int


def list_clips(video_dir=VIDEO_DIR):
    clips = []
    for label, name in enumerate(CLASS_NAMES):
        folder = os.path.join(video_dir, name)
        for f in sorted(os.listdir(folder)):
            if f.lower().endswith((".mp4", ".avi", ".mov")):
                clips.append(Clip(f"{name}/{f}", label))
    return clips


def make_splits(clips, val_frac=0.15, test_frac=0.3, seed=0):
    """Stratified split. Returns {"train": [...], "val": [...], "test": [...]} of paths."""
    rng = random.Random(seed)
    out = {"train": [], "val": [], "test": []}
    for label in sorted({c.label for c in clips}):
        paths = sorted(c.path for c in clips if c.label == label)
        rng.shuffle(paths)
        n_test = round(len(paths) * test_frac)
        n_val = round(len(paths) * val_frac)
        out["test"] += paths[:n_test]
        out["val"] += paths[n_test:n_test + n_val]
        out["train"] += paths[n_test + n_val:]
    return {k: sorted(v) for k, v in out.items()}


def load_splits(path=SPLITS_PATH):
    """Returns {split: [Clip, ...]} from the committed splits file."""
    with open(path) as f:
        splits = json.load(f)
    return {k: [Clip(p, CLASS_NAMES.index(p.split("/")[0])) for p in v]
            for k, v in splits.items()}


def sample_indices(n_total, n_frames):
    """Evenly spaced frame indices covering the whole clip (repeats if short)."""
    if n_total <= 0:
        raise ValueError("clip has no frames")
    return np.linspace(0, n_total - 1, n_frames).round().astype(int)


def read_frames(path, n_frames, size=None):
    """Read n_frames evenly spaced RGB frames as uint8 array (T, H, W, 3)."""
    cap = cv2.VideoCapture(path)
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()
    if not frames:
        raise ValueError(f"could not read frames from {path}")
    out = []
    for i in sample_indices(len(frames), n_frames):
        f = cv2.cvtColor(frames[i], cv2.COLOR_BGR2RGB)
        if size is not None:
            f = cv2.resize(f, (size, size), interpolation=cv2.INTER_AREA)
        out.append(f)
    return np.stack(out)
