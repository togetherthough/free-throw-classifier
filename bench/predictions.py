"""Per-clip predictions: one CSV per method in results/predictions/.

<tag>.csv       the held-out test clips, comparable across every method
<tag>_cv5.csv   5-fold out-of-fold predictions over all clips (linear probes only)

Columns: clip, split, label, p_made, pred, correct (label and pred are 1 = Made, 0 = Missed).
"""
import csv
import os
import re

from bench import data

PRED_DIR = os.path.join(data.ROOT, "results", "predictions")
COLUMNS = ("clip", "split", "label", "p_made", "pred", "correct")
CV_SUFFIX = "_cv5"


def method_tag(model, method):
    """'clip-b32', 'linear probe (mean)' -> 'clip-b32_linear-probe-mean'."""
    return f"{model}_{re.sub(r'[^a-z0-9]+', '-', method.lower()).strip('-')}"


def rows_for(clips, p_made, split_of):
    """One row per clip. split_of: a split name for every clip, or a {clip_path: split} dict."""
    if len(clips) != len(p_made):
        raise ValueError(f"{len(clips)} clips but {len(p_made)} predictions")
    rows = []
    for c, p in zip(clips, p_made):
        pred = int(p >= 0.5)
        rows.append({"clip": c.path, "split": split_of if isinstance(split_of, str) else split_of[c.path],
                     "label": int(c.label), "p_made": float(p), "pred": pred, "correct": int(pred == c.label)})
    return rows


def split_index(splits):
    """{clip_path: split name} for a load_splits() result."""
    return {c.path: name for name, clips in splits.items() for c in clips}


def write(tag, rows, pred_dir=PRED_DIR):
    os.makedirs(pred_dir, exist_ok=True)
    path = os.path.join(pred_dir, f"{tag}.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({**r, "p_made": f"{r['p_made']:.6f}"})
    return path


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return [{"clip": r["clip"], "split": r["split"], "label": int(r["label"]), "p_made": float(r["p_made"]),
                 "pred": int(r["pred"]), "correct": int(r["correct"])} for r in csv.DictReader(f)]


def load_test(pred_dir=PRED_DIR):
    """{tag: {clip_path: row}} for every method's test-set file (not the CV files)."""
    if not os.path.isdir(pred_dir):
        return {}
    out = {}
    for name in sorted(os.listdir(pred_dir)):
        if name.endswith(".csv") and not name.endswith(f"{CV_SUFFIX}.csv"):
            out[name[:-4]] = {r["clip"]: r for r in read(os.path.join(pred_dir, name))}
    return out
