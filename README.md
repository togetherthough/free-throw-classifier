# Basketball Free-Throw Classifier

Classify short video clips of basketball free throws as **Made** or **Missed**,
and benchmark how well pretrained foundation models handle the task on a
CPU-only machine.

> This repository started as a violence detector. It was repurposed to a less
> grim task; the old Keras pipeline is still in the git history.

## Dataset

200 labelled free-throw clips (94 made, 106 missed, 454×256 @ 30 fps, 1–16 s)
from the public Hugging Face dataset [`yerx/bb`](https://huggingface.co/datasets/yerx/bb).

```bash
python data/get_data.py        # ~400 MB, sorts clips into data/videos/{Made,Missed}/
```

A fixed stratified split is committed in [`data/splits.json`](data/splits.json):
110 train / 30 validation / 60 test (seed 0). Every method is scored on the same
60 test clips.

## Models

| Name | Hugging Face checkpoint | Input |
|---|---|---|
| `videomae-s-k400` | MCG-NJU/videomae-small-finetuned-kinetics | 16 frames, 224 px |
| `videomae-b-k400` | MCG-NJU/videomae-base-finetuned-kinetics | 16 frames, 224 px |
| `timesformer-b-k400` | facebook/timesformer-base-finetuned-k400 | 8 frames, 224 px |
| `xclip-b32` | microsoft/xclip-base-patch32 | 8 frames, 224 px |
| `vjepa2-l` | facebook/vjepa2-vitl-fpc64-256 | 16 frames, 256 px |
| `clip-b32` | openai/clip-vit-base-patch32 | 16 frames, per-frame |
| `siglip-b16` | google/siglip-base-patch16-224 | 16 frames, per-frame |
| `dinov2-s` | facebook/dinov2-small | 16 frames, per-frame |

Frames are sampled evenly across the whole clip, so the moment the ball reaches
the rim is always included.

Three ways of using them are compared:

- **Linear probe**: frozen backbone, logistic regression on its features.
  Image models are pooled over time either as a plain mean or as four
  temporal segment means (`seg4`), which keeps the order of events.
- **Finetuning**: the video classifier trained end to end, or only its last
  N transformer blocks plus the head; the best epoch is picked on validation.
- **Zero-shot**: no training, just text prompts like "a made basketball free
  throw" scored by X-CLIP or CLIP.

## Results

See [`results/BENCHMARK.md`](results/BENCHMARK.md) for the full table,
including 95% bootstrap confidence intervals. With only 60 test clips, those
intervals are wide (roughly ±12 points), so treat small differences as noise.
Its Calibration section checks whether the predicted probabilities (and the GUI's
"% sure") can be taken at face value, with reliability diagrams in
`results/figures/`.

## Usage

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python data/get_data.py                          # download the clips
python -m bench.extract                          # cache frozen features (all models)
python -m bench.run_probes                       # linear probes -> results/probes.json
python -m bench.zeroshot                         # zero-shot     -> results/zeroshot.json
python -m bench.run_finetune videomae-s-k400     # full finetune -> results/finetune/
python -m bench.run_finetune videomae-b-k400 --blocks 2
python -m bench.report                           # -> results/BENCHMARK.md, results/figures/
```

`python -m bench.extract videomae-s-k400 clip-b32` runs a subset; features are
cached in `results/features/` and reused unless you pass `--force`.

Every command logs to the console and to a timestamped file in `results/logs/`
(debug detail, warnings and any crash traceback). Pass `-v` for debug output on
the console or `-q` for warnings and errors only. The GUI writes `gui.log` to
`%LOCALAPPDATA%\free-throw-classifier\` (`~/.free-throw-classifier/` elsewhere).

Each result row, feature file and the shipped probe carry a `meta` block: git
commit (and whether the checkout had uncommitted code changes; edits under
`results/` and `models/` are outputs and do not count), library versions,
checkpoint revision, seed, arguments, hashes of the split and the clips used,
and timing. `bench.report` warns when the rows it combines came from different
commits or splits, or have no `meta` yet.

## Classifier GUI

```bash
python interface.py
```

Drop a clip on the window (or use **Open clip** or **File > Open clip**, Ctrl+O) and it labels the clip
**Made** or **Missed** with a confidence score; a bar runs on the result plate while it works. Space plays and
pauses, and the bar under the video shows the time; click or drag it to seek. It uses the best
benchmark method: frozen CLIP-B/32 frame features, averaged over 16 frames, and
a logistic-regression probe with Platt scaling, so its confidence is calibrated
(see the benchmark's Calibration section). The trained probe is committed at
`models/clip-b32-probe.joblib`. The first clip takes a few seconds while CLIP
loads, and each clip after that takes about 1–2 s on CPU.

The shipped probe is trained on all 200 clips, so it has already seen every
clip in `data/videos/`. On those clips it is almost always right, even when it
says it is only 60% sure; on new free throws expect about 75% accuracy (see the
benchmark). Bundles saved before calibration still load, with a warning. To retrain it:

```bash
python -m bench.extract clip-b32
python -m bench.classifier       # -> models/clip-b32-probe.joblib
```

## Tests

```bash
python -m pytest
```

The tests run offline: model wiring and finetuning are checked against tiny
randomly initialised transformers, and probes against synthetic features.
GitHub Actions runs them on every pull request and every push to `main`
([`.github/workflows/tests.yml`](.github/workflows/tests.yml)).

## Layout

```
bench/
  data.py          clip listing, splits, frame sampling
  models.py        model registry, preprocessing, feature extraction
  probe.py         linear probes;  metrics.py  accuracy, AUC, F1, bootstrap CI
  finetune.py      training loop, layer freezing
  extract.py, run_probes.py, run_finetune.py, zeroshot.py, report.py   CLIs
data/
  get_data.py      dataset download
  splits.json      fixed train/val/test split
results/           benchmark outputs
tests/             pytest suite
interface.py       video player GUI
```

## Licenses

Code in this repo has no license file yet. The VideoMAE and TimeSformer
weights are CC BY-NC 4.0 (non-commercial); X-CLIP and V-JEPA 2 are MIT, DINOv2
and SigLIP are Apache 2.0. The `yerx/bb` dataset does not state a license.
