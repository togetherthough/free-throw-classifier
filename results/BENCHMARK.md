# Benchmark: made vs missed free throws

200 clips (94 made, 106 missed), fixed split of 110 train / 30 val / 60 test.
All numbers are measured on the same **60 test clips**. Always answering
"Missed" would score about 53%.

| Model | Input | Method | Test acc (95% CI) | ROC-AUC | F1 (made) | 5-fold CV acc | Cost (CPU) |
|---|---|---|---|---|---|---|---|
| clip-b32 | image | linear probe (mean) | **0.783** (0.67–0.88) | 0.864 | 0.772 | 0.735 | 2.29 s/clip |
| siglip-b16 | image | linear probe (seg4) | **0.733** (0.62–0.83) | 0.772 | 0.704 | 0.670 | 1.78 s/clip |
| siglip-b16 | image | linear probe (mean) | **0.717** (0.60–0.83) | 0.795 | 0.691 | 0.675 | 1.78 s/clip |
| dinov2-s | image | linear probe (mean) | **0.717** (0.60–0.82) | 0.786 | 0.691 | 0.695 | 1.78 s/clip |
| videomae-s-k400 | video | finetune (all blocks) | **0.717** (0.60–0.83) | 0.761 | 0.712 |  | 8.0 min/epoch |
| clip-b32 | image | linear probe (seg4) | **0.700** (0.58–0.82) | 0.771 | 0.654 | 0.735 | 2.29 s/clip |
| timesformer-b-k400 | video | linear probe (clip) | **0.667** (0.55–0.78) | 0.733 | 0.643 | 0.665 | 1.78 s/clip |
| videomae-b-k400 | video | finetune (last 2 blocks + head) | **0.667** (0.55–0.78) | 0.721 | 0.615 |  | 12.8 min/epoch |
| videomae-b-k400 | video | linear probe (clip) | **0.650** (0.53–0.77) | 0.731 | 0.618 | 0.635 | 1.35 s/clip |
| vjepa2-l | video | linear probe (clip) | **0.650** (0.53–0.77) | 0.718 | 0.588 | 0.665 | 9.06 s/clip |
| xclip-b32 | video | linear probe (clip) | **0.650** (0.53–0.77) | 0.690 | 0.488 | 0.615 | 0.30 s/clip |
| videomae-s-k400 | video | linear probe (clip) | **0.650** (0.53–0.77) | 0.665 | 0.604 | 0.565 | 0.64 s/clip |
| dinov2-s | image | linear probe (seg4) | **0.617** (0.50–0.73) | 0.721 | 0.610 | 0.680 | 1.78 s/clip |
| clip-b32 | image | zero-shot (text prompts) | **0.583** (0.47–0.70) | 0.526 | 0.194 |  |  |
| xclip-b32 | video | zero-shot (text prompts) | **0.467** (0.35–0.60) | 0.467 | 0.636 |  |  |

*Test acc* has a 95% bootstrap confidence interval. *5-fold CV acc* is over all
200 clips and is less noisy than the 60-clip test score. *Cost*: seconds per clip
for frozen feature extraction (CPU, i7-13700H), or median minutes per training
epoch for finetuning. Total training time is not reported because the PC went to
sleep during some epochs.

## What the numbers say

- **Everything is within noise of everything else.** The intervals are about
  ±12 points wide, so most rows overlap. The only firm conclusions are that the
  best methods beat chance and that text prompts alone do not work.
- **CLIP with frame-mean pooling is the top result** (0.783 test, 0.864 AUC) and
  also leads on cross-validation (0.735), so it is not just a lucky split. Its
  interval still overlaps SigLIP, DINOv2 and finetuned VideoMAE-S.
- **Frozen video models are the weakest probes** (all about 0.65). Their features
  were trained for Kinetics action recognition, where shooting a basketball is one
  class. A plausible explanation (not tested here) is that they encode *that a
  shot happened* but not *whether it went in*.
- **Finetuning helps a video model, but not enough to win.** VideoMAE-S goes from
  0.650 (frozen) to 0.717 when trained end to end. It overfits fast: training loss
  is near zero by epoch 6 while validation loss rises after epoch 3.
- **Finetuning VideoMAE-B's last 2 blocks did not help** (0.667 against 0.650
  frozen). Validation accuracy reached 0.833, but with 30 validation clips that
  was selection noise, not signal.
- **Zero-shot fails.** X-CLIP (0.467) and CLIP (0.583) with prompts like "a made
  basketball free throw" are at chance. Made versus missed depends on a fraction
  of a second near the rim, which these models do not describe in text.
- **Temporal pooling did not help image models.** Concatenating four segment means
  (`seg4`) was worse than a plain mean for CLIP and DINOv2 and about equal for
  SigLIP, probably because it quadruples the feature size with only 140 training
  clips.
- **V-JEPA 2-L is the most expensive and no better** than the small models
  (9.06 s/clip against 0.64 for VideoMAE-S).

## Hard clips

Which test clips the methods get wrong, from the per-clip predictions in
`results/predictions/`.

16 of the 60 test clips are called wrong by at least half of the 13 methods with per-clip predictions (9 made, 7 missed); 0 are wrong for every method and 0 are right for every method.

| Clip | Truth | Wrong by | Mean P(made) |
|---|---|---|---|
| `Made/28_resize.mp4` | Made | 12/13 | 0.28 |
| `Made/172_resize.mp4` | Made | 10/13 | 0.43 |
| `Missed/140_resize.mp4` | Missed | 10/13 | 0.65 |
| `Made/143_resize.mp4` | Made | 9/13 | 0.37 |
| `Made/24_resize.mp4` | Made | 9/13 | 0.36 |
| `Missed/159_resize.mp4` | Missed | 9/13 | 0.53 |
| `Made/105_resize.mp4` | Made | 8/13 | 0.55 |
| `Made/175_resize.mp4` | Made | 8/13 | 0.44 |
| `Made/198_resize.mp4` | Made | 8/13 | 0.56 |
| `Made/88_resize.mp4` | Made | 8/13 | 0.44 |
| `Missed/10_resize.mp4` | Missed | 8/13 | 0.55 |
| `Made/99_resize.mp4` | Made | 7/13 | 0.49 |
| `Missed/06_resize.mp4` | Missed | 7/13 | 0.58 |
| `Missed/135_resize.mp4` | Missed | 7/13 | 0.57 |
| `Missed/50_resize.mp4` | Missed | 7/13 | 0.49 |
| `Missed/98_resize.mp4` | Missed | 7/13 | 0.45 |

How each method's errors relate to the others. *On hard clips*: how many of its errors are on the clips above. *Mean κ*: average Cohen's kappa between its calls and each other method's (1 = always the same call, 0 = agreement no better than chance).

| Method | Errors | On hard clips | Mean κ | Most similar |
|---|---|---|---|---|
| clip-b32 linear probe (mean) | 13 | 10 | 0.31 | clip-b32 linear probe (seg4) |
| siglip-b16 linear probe (seg4) | 16 | 11 | 0.35 | siglip-b16 linear probe (mean) |
| dinov2-s linear probe (mean) | 17 | 10 | 0.31 | dinov2-s linear probe (seg4) |
| siglip-b16 linear probe (mean) | 17 | 13 | 0.37 | siglip-b16 linear probe (seg4) |
| clip-b32 linear probe (seg4) | 18 | 12 | 0.29 | clip-b32 linear probe (mean) |
| timesformer-b-k400 linear probe (clip) | 20 | 10 | 0.26 | dinov2-s linear probe (seg4) |
| videomae-b-k400 linear probe (clip) | 21 | 8 | 0.17 | dinov2-s linear probe (mean) |
| videomae-s-k400 linear probe (clip) | 21 | 11 | 0.25 | siglip-b16 linear probe (mean) |
| vjepa2-l linear probe (clip) | 21 | 11 | 0.25 | dinov2-s linear probe (mean) |
| xclip-b32 linear probe (clip) | 21 | 11 | 0.27 | siglip-b16 linear probe (seg4) |
| dinov2-s linear probe (seg4) | 23 | 11 | 0.23 | dinov2-s linear probe (mean) |
| clip-b32 zero-shot (text prompts) | 25 | 9 | 0.06 | xclip-b32 linear probe (clip) |
| xclip-b32 zero-shot (text prompts) | 32 | 7 | 0.00 | – |

Not included yet, because they were run before per-clip predictions were saved: videomae-b-k400 finetune (last 2 blocks + head), videomae-s-k400 finetune (all blocks).

## Caveats

- 200 clips is a very small dataset. A larger one would be needed to separate the
  top methods.
- Hyperparameters were not tuned. Finetuning ran once per model with one seed.
- Only VideoMAE-S (all blocks) and VideoMAE-B (last 2 blocks) were finetuned.
  TimeSformer, X-CLIP and V-JEPA 2 appear only as frozen probes.
- Clips were trimmed around the shot by the dataset authors and the camera is
  mostly fixed, so results may not transfer to other footage.

## Reproduce

See the README. Raw results are in `results/probes.json`, `results/zeroshot.json`
and `results/finetune/*.json` (including per-epoch history). Per-clip predictions
are in `results/predictions/`: `<model>_<method>.csv` for the test clips, and
`<model>_<method>_cv5.csv` with 5-fold out-of-fold predictions over all clips
for the linear probes.
