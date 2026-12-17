"""Run provenance: where a result came from.

run_metadata() returns a JSON-safe dict that every results file and the probe
bundle store under "meta": git commit, library versions, checkpoint revisions,
seed, args, hashes of the split and the clips used, timing and host.
"""
import hashlib
import json
import logging
import os
import platform
import subprocess
import time
from importlib import metadata

from bench import data

logger = logging.getLogger(__name__)

# distribution name -> key in the output
PACKAGES = {"torch": "torch", "transformers": "transformers", "scikit-learn": "sklearn", "numpy": "numpy",
            "opencv-python-headless": "opencv", "opencv-python": "opencv", "huggingface-hub": "huggingface_hub"}


# Where the bench writes its outputs. Changes there are not code changes, so they do not make a
# checkout dirty: otherwise every step after the first in a pipeline run would be flagged.
OUTPUT_DIRS = ("results", "models")


def git_info(root=data.ROOT):
    """{"commit": sha, "dirty": bool}; both None when root is not a git checkout or git is missing.

    dirty means tracked files outside OUTPUT_DIRS have uncommitted changes."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True,
                              timeout=10).stdout.strip()
    try:
        commit = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain", "--untracked-files=no", "--", ".",
                         *(f":(exclude){d}" for d in OUTPUT_DIRS)))
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": dirty}


def package_versions():
    out = {"python": platform.python_version()}
    for dist, key in PACKAGES.items():
        if key in out:
            continue
        try:
            out[key] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            pass
    return out


def splits_sha256(path=data.SPLITS_PATH):
    """Hash of the split's content, independent of key order, whitespace and line endings."""
    with open(path) as f:
        splits = json.load(f)
    return _sha256(json.dumps(splits, sort_keys=True))


def clips_sha256(clips):
    """Order-independent hash of the (path, label) pairs a run used."""
    return _sha256("\n".join(sorted(f"{c.path}\t{c.label}" for c in clips)))


def _sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def hf_revision(model_or_id):
    """Commit hash of a Hugging Face checkpoint.

    Pass a loaded model (reads config._commit_hash, set by from_pretrained) or a repo id
    (looks it up in the local cache, no network). Returns None when unknown.
    """
    if not isinstance(model_or_id, str):
        return getattr(getattr(model_or_id, "config", None), "_commit_hash", None)
    try:
        from huggingface_hub import try_to_load_from_cache
        path = try_to_load_from_cache(model_or_id, "config.json")
    except Exception:  # noqa: BLE001 - provenance must never break a run
        return None
    if not isinstance(path, str):
        return None
    return os.path.basename(os.path.dirname(path))  # .../snapshots/<commit>/config.json


def host_info():
    info = {"platform": platform.platform(), "machine": platform.machine(), "cpu_count": os.cpu_count()}
    try:
        import torch
        info["torch_threads"] = torch.get_num_threads()
    except ImportError:
        pass
    return info


def run_metadata(command, *, started=None, args=None, seed=None, clips=None, models=None, root=data.ROOT,
                 splits_path=data.SPLITS_PATH):
    """Everything needed to tell whether two results came from the same code, data and models.

    started: time.time() when the run began (duration is measured to now).
    args: argparse.Namespace or dict. models: {model name: checkpoint revision or None}.
    """
    now = time.time()
    meta = {
        "command": command,
        "git": git_info(root),
        "versions": package_versions(),
        "host": host_info(),
        "seed": seed,
        "args": vars(args) if args is not None and not isinstance(args, dict) else args,
        "models": models or {},
        "splits_sha256": splits_sha256(splits_path) if splits_path and os.path.exists(splits_path) else None,
        "finished_at": _iso(now),
    }
    if clips is not None:
        meta["clips_sha256"] = clips_sha256(clips)
        meta["n_clips"] = len(clips)
    if started is not None:
        meta["started_at"] = _iso(started)
        meta["duration_sec"] = round(now - started, 1)
    return meta


def _iso(t):
    return time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(t))


def check_consistent(rows):
    """Warnings for rows that cannot be compared fairly: no provenance, or different commits / splits."""
    warnings = []
    missing = [r.get("model", "?") + " / " + r.get("method", "?") for r in rows if "meta" not in r]
    if missing:
        warnings.append(f"{len(missing)} row(s) have no provenance (produced before it was recorded): "
                        + ", ".join(missing))
    metas = [r["meta"] for r in rows if "meta" in r]
    commits = {m.get("git", {}).get("commit") for m in metas}
    if len(commits) > 1:
        warnings.append("rows come from different git commits: " + ", ".join(sorted(str(c)[:8] for c in commits)))
    if any(m.get("git", {}).get("dirty") for m in metas):
        warnings.append("some rows come from a checkout with uncommitted changes")
    split_hashes = {m.get("splits_sha256") for m in metas}
    if len(split_hashes) > 1:
        warnings.append("rows use different train/val/test splits")
    return warnings
