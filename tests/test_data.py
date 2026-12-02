import os

import cv2
import numpy as np
import pytest

from bench import data


def _fake_clips(n_made=94, n_missed=106):
    return ([data.Clip(f"Made/{i}.mp4", 1) for i in range(n_made)]
            + [data.Clip(f"Missed/{i}.mp4", 0) for i in range(n_missed)])


def test_splits_are_disjoint_and_complete():
    clips = _fake_clips()
    s = data.make_splits(clips)
    all_paths = s["train"] + s["val"] + s["test"]
    assert len(all_paths) == len(set(all_paths)) == len(clips)


def test_splits_are_stratified():
    s = data.make_splits(_fake_clips())
    for name in ("train", "val", "test"):
        made = sum(p.startswith("Made/") for p in s[name])
        frac = made / len(s[name])
        assert 0.4 < frac < 0.55, (name, frac)


def test_splits_are_deterministic():
    clips = _fake_clips()
    assert data.make_splits(clips, seed=0) == data.make_splits(list(reversed(clips)), seed=0)
    assert data.make_splits(clips, seed=0) != data.make_splits(clips, seed=1)


@pytest.mark.parametrize("n_total,n_frames", [(250, 16), (16, 16), (5, 16), (1, 8)])
def test_sample_indices_cover_clip(n_total, n_frames):
    idx = data.sample_indices(n_total, n_frames)
    assert len(idx) == n_frames
    assert idx[0] == 0 and idx[-1] == n_total - 1
    assert np.all(np.diff(idx) >= 0)


def test_sample_indices_rejects_empty():
    with pytest.raises(ValueError):
        data.sample_indices(0, 8)


def _write_video(path, n=60, size=32):
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 30, (size, size))
    for i in range(n):
        w.write(np.full((size, size, 3), (i * 4) % 256, np.uint8))
    w.release()


def test_read_frames_samples_whole_clip(tmp_path):
    p = str(tmp_path / "v.avi")
    _write_video(p, n=60)
    frames = data.read_frames(p, 8, size=24)
    assert frames.shape == (8, 24, 24, 3) and frames.dtype == np.uint8
    # first and last frames should be from the start and end of the clip
    assert abs(int(frames[0].mean()) - 0) <= 3
    assert abs(int(frames[-1].mean()) - (59 * 4) % 256) <= 3


def test_read_frames_missing_file_raises(tmp_path):
    with pytest.raises(ValueError):
        data.read_frames(str(tmp_path / "nope.mp4"), 8)


@pytest.mark.skipif(not os.path.exists(data.SPLITS_PATH), reason="no splits file")
def test_committed_splits_match_dataset():
    splits = data.load_splits()
    labels = {c.path: c.label for v in splits.values() for c in v}
    assert len(labels) == 200
    assert sum(labels.values()) == 94  # Made clips
