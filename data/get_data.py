"""Download the basketball free-throw dataset and sort it into class folders.

Source: https://huggingface.co/datasets/yerx/bb (~200 clips, ~400 MB).
Result:
    data/videos/Made/*.mp4
    data/videos/Missed/*.mp4
"""
import csv
import io
import os
import shutil
import urllib.request
import zipfile

BASE_URL = "https://huggingface.co/datasets/yerx/bb/resolve/main/"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "videos")
LABELS = {"1": "Made", "0": "Missed"}


def clip_id(path):
    # "/dataset/01_resize.mp4" and "videos/1_resize.mp4" both -> 1
    return int(os.path.basename(path).split("_")[0])


def main():
    with urllib.request.urlopen(BASE_URL + "train.csv") as resp:
        rows = csv.DictReader(io.StringIO(resp.read().decode("utf-8-sig")))
        labels = {clip_id(r["VideoPath"]): LABELS[r["Label"]] for r in rows}

    zip_path = os.path.join(HERE, "videos.zip")
    if not os.path.exists(zip_path):
        print("Downloading videos.zip (~400 MB)...")
        urllib.request.urlretrieve(BASE_URL + "videos.zip", zip_path)

    for name in LABELS.values():
        os.makedirs(os.path.join(OUT_DIR, name), exist_ok=True)

    counts = {name: 0 for name in LABELS.values()}
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            if not member.endswith(".mp4") or member.startswith("__MACOSX"):
                continue
            label = labels.get(clip_id(member))
            if label is None:
                continue
            target = os.path.join(OUT_DIR, label, os.path.basename(member))
            with zf.open(member) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            counts[label] += 1

    os.remove(zip_path)
    print(f"Done: {counts} -> {OUT_DIR}")


if __name__ == "__main__":
    main()
