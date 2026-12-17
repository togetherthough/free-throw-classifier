import json
import logging
import time
from types import SimpleNamespace

import joblib

from bench import data, provenance
from bench.classifier import Classifier, train
from bench.provenance import check_consistent, clips_sha256, hf_revision, run_metadata, splits_sha256


def test_run_metadata_has_everything(tmp_path):
    clips = [data.Clip("Made/1.mp4", 1), data.Clip("Missed/2.mp4", 0)]
    meta = run_metadata("demo", started=time.time() - 2, args={"lr": 0.1}, seed=3, clips=clips,
                        models={"clip-b32": "abc123"})
    assert meta["command"] == "demo" and meta["seed"] == 3 and meta["args"] == {"lr": 0.1}
    assert meta["models"] == {"clip-b32": "abc123"}
    assert meta["n_clips"] == 2 and len(meta["clips_sha256"]) == 64
    assert meta["splits_sha256"] == splits_sha256()
    assert meta["duration_sec"] >= 2 and meta["started_at"] and meta["finished_at"]
    assert {"python", "numpy", "sklearn"} <= set(meta["versions"])
    assert meta["host"]["cpu_count"]
    json.dumps(meta)   # must be JSON-safe


def test_run_metadata_accepts_argparse_namespace():
    import argparse
    meta = run_metadata("x", args=argparse.Namespace(epochs=8))
    assert meta["args"] == {"epochs": 8}


def test_git_info_in_this_checkout_and_outside_one(tmp_path):
    here = provenance.git_info()
    assert here["commit"] is None or len(here["commit"]) == 40
    assert provenance.git_info(str(tmp_path)) == {"commit": None, "dirty": None}
    meta = run_metadata("x", root=str(tmp_path), splits_path=None)
    assert meta["git"]["commit"] is None and meta["splits_sha256"] is None


def test_dirty_ignores_bench_outputs(tmp_path):
    import subprocess

    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)
    git("init", "-q")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    for rel in ("bench/x.py", "results/probes.json", "models/probe.joblib"):
        (tmp_path / rel).parent.mkdir(exist_ok=True)
        (tmp_path / rel).write_text("a")
    git("add", ".")
    git("commit", "-q", "-m", "init")
    assert provenance.git_info(str(tmp_path))["dirty"] is False
    (tmp_path / "results" / "probes.json").write_text("b")   # a bench step rewrote its output
    (tmp_path / "models" / "probe.joblib").write_text("b")
    (tmp_path / "results" / "new.csv").write_text("b")      # untracked output
    assert provenance.git_info(str(tmp_path))["dirty"] is False
    (tmp_path / "bench" / "x.py").write_text("b")           # a code change
    assert provenance.git_info(str(tmp_path))["dirty"] is True


def test_splits_hash_ignores_formatting(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text('{"train": ["x"], "test": ["y"]}')
    b.write_text('{\r\n  "test": ["y"],\r\n  "train": ["x"]\r\n}')
    assert splits_sha256(str(a)) == splits_sha256(str(b))
    b.write_text('{"train": ["y"], "test": ["x"]}')
    assert splits_sha256(str(a)) != splits_sha256(str(b))


def test_clips_hash_ignores_order_but_not_labels():
    c1, c2 = data.Clip("Made/1.mp4", 1), data.Clip("Missed/2.mp4", 0)
    assert clips_sha256([c1, c2]) == clips_sha256([c2, c1])
    assert clips_sha256([c1]) != clips_sha256([data.Clip("Made/1.mp4", 0)])


def test_hf_revision_from_model_config_and_unknown_id():
    model = SimpleNamespace(config=SimpleNamespace(_commit_hash="deadbeef"))
    assert hf_revision(model) == "deadbeef"
    assert hf_revision(SimpleNamespace()) is None
    assert hf_revision("no-such-org/no-such-model-xyz") is None


def test_check_consistent():
    def row(commit, split="s", dirty=False):
        return {"model": "m", "method": "p", "meta": {"git": {"commit": commit, "dirty": dirty},
                                                     "splits_sha256": split}}
    assert check_consistent([row("a"), row("a")]) == []
    assert any("no provenance" in w for w in check_consistent([row("a"), {"model": "old", "method": "x"}]))
    assert any("different git commits" in w for w in check_consistent([row("a"), row("b")]))
    assert any("different train/val/test splits" in w for w in check_consistent([row("a"), row("a", "t")]))
    assert any("uncommitted" in w for w in check_consistent([row("a", dirty=True)]))


def _toy():
    import numpy as np
    rng = np.random.default_rng(0)
    clips = [data.Clip(f"Made/{i}.mp4", 1) for i in range(20)] + [data.Clip(f"Missed/{i}.mp4", 0) for i in range(20)]
    feats = {c.path: rng.normal(size=(4, 3)) + (2.0 if c.label else -2.0) for c in clips}
    return clips, feats


def test_bundle_carries_meta():
    clips, feats = _toy()
    bundle = train(feats, clips, revision="rev1")
    assert bundle["meta"]["models"] == {"clip-b32": "rev1"}
    assert bundle["meta"]["n_clips"] == 40 and bundle["meta"]["seed"] == 0


def test_from_file_warns_on_sklearn_mismatch(tmp_path, caplog):
    clips, feats = _toy()
    bundle = train(feats, clips)
    path = tmp_path / "probe.joblib"
    joblib.dump(bundle, path)
    with caplog.at_level(logging.WARNING, logger="bench.classifier"):
        Classifier.from_file(str(path))
    assert not caplog.records
    bundle["sklearn"] = "0.0.1"
    joblib.dump(bundle, path)
    with caplog.at_level(logging.WARNING, logger="bench.classifier"):
        Classifier.from_file(str(path))
    assert "scikit-learn 0.0.1" in caplog.text
