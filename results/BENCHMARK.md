# Benchmark: made vs missed free throws

200 clips (94 made, 106 missed), fixed split of 110 train / 30 val / 60 test.
All numbers are measured on the same **60 test clips**. Always answering
"Missed" would score about 53%.

| Model | Input | Method | Test acc (95% CI) | ROC-AUC | Brier | ECE | F1 (made) | 5-fold CV acc | Cost (CPU) |
|---|---|---|---|---|---|---|---|---|---|
| clip-b32 | image | linear probe (mean) | **0.783** (0.67–0.88) | 0.864 | 0.149 | 0.040 | 0.772 | 0.735 | 2.29 s/clip |
| clip-b32 | image | linear probe (mean, calibrated) | **0.767** (0.65–0.87) | 0.844 | 0.178 | 0.126 | 0.759 | 0.735 | 2.29 s/clip |
| siglip-b16 | image | linear probe (seg4) | **0.733** (0.62–0.83) | 0.772 | 0.201 | 0.063 | 0.704 | 0.670 | 1.78 s/clip |
| siglip-b16 | image | linear probe (mean) | **0.717** (0.60–0.83) | 0.795 | 0.196 | 0.092 | 0.691 | 0.675 | 1.78 s/clip |
| dinov2-s | image | linear probe (mean) | **0.717** (0.60–0.82) | 0.786 | 0.211 | 0.164 | 0.691 | 0.695 | 1.78 s/clip |
| videomae-s-k400 | video | finetune (all blocks) | **0.717** (0.60–0.83) | 0.761 |  |  | 0.712 |  | 8.0 min/epoch |
| clip-b32 | image | linear probe (seg4) | **0.700** (0.58–0.82) | 0.771 | 0.219 | 0.082 | 0.654 | 0.735 | 2.29 s/clip |
| timesformer-b-k400 | video | linear probe (clip) | **0.667** (0.55–0.78) | 0.733 | 0.265 | 0.280 | 0.643 | 0.665 | 1.78 s/clip |
| videomae-b-k400 | video | finetune (last 2 blocks + head) | **0.667** (0.55–0.78) | 0.721 |  |  | 0.615 |  | 12.8 min/epoch |
| videomae-b-k400 | video | linear probe (clip) | **0.650** (0.53–0.77) | 0.731 | 0.249 | 0.208 | 0.618 | 0.635 | 1.35 s/clip |
| vjepa2-l | video | linear probe (clip) | **0.650** (0.53–0.77) | 0.718 | 0.317 | 0.306 | 0.588 | 0.665 | 9.06 s/clip |
| xclip-b32 | video | linear probe (clip) | **0.650** (0.53–0.77) | 0.690 | 0.239 | 0.007 | 0.488 | 0.615 | 0.30 s/clip |
| videomae-s-k400 | video | linear probe (clip) | **0.650** (0.53–0.77) | 0.665 | 0.249 | 0.120 | 0.604 | 0.565 | 0.64 s/clip |
| dinov2-s | image | linear probe (seg4) | **0.617** (0.50–0.73) | 0.721 | 0.212 | 0.109 | 0.610 | 0.680 | 1.78 s/clip |
| clip-b32 | image | zero-shot (text prompts) | **0.583** (0.47–0.70) | 0.526 | 0.258 | 0.092 | 0.194 |  |  |
| xclip-b32 | video | zero-shot (text prompts) | **0.467** (0.35–0.60) | 0.467 | 0.296 | 0.241 | 0.636 |  |  |

*Test acc* has a 95% bootstrap confidence interval. *Brier* and *ECE* measure on
the test clips how far P(made) can be read as a probability (lower is better; see
Calibration). *5-fold CV acc* is over all 200 clips and is less noisy than the
60-clip test score. *Cost*: seconds per clip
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

17 of the 60 test clips are called wrong by at least half of the 14 methods with per-clip predictions (10 made, 7 missed); 0 are wrong for every method and 0 are right for every method.

| Clip | Truth | Wrong by | Mean P(made) |
|---|---|---|---|
| `Made/28_resize.mp4` | Made | 13/14 | 0.29 |
| `Missed/140_resize.mp4` | Missed | 11/14 | 0.64 |
| `Made/143_resize.mp4` | Made | 10/14 | 0.37 |
| `Made/172_resize.mp4` | Made | 10/14 | 0.44 |
| `Missed/159_resize.mp4` | Missed | 10/14 | 0.53 |
| `Made/175_resize.mp4` | Made | 9/14 | 0.44 |
| `Made/198_resize.mp4` | Made | 9/14 | 0.55 |
| `Made/24_resize.mp4` | Made | 9/14 | 0.37 |
| `Made/88_resize.mp4` | Made | 9/14 | 0.44 |
| `Missed/10_resize.mp4` | Missed | 9/14 | 0.55 |
| `Made/105_resize.mp4` | Made | 8/14 | 0.56 |
| `Missed/135_resize.mp4` | Missed | 8/14 | 0.58 |
| `Missed/50_resize.mp4` | Missed | 8/14 | 0.51 |
| `Made/68_resize.mp4` | Made | 7/14 | 0.63 |
| `Made/99_resize.mp4` | Made | 7/14 | 0.50 |
| `Missed/06_resize.mp4` | Missed | 7/14 | 0.57 |
| `Missed/98_resize.mp4` | Missed | 7/14 | 0.46 |

How each method's errors relate to the others. *On hard clips*: how many of its errors are on the clips above. *Mean κ*: average Cohen's kappa between its calls and each other method's (1 = always the same call, 0 = agreement no better than chance).

| Method | Errors | On hard clips | Mean κ | Most similar |
|---|---|---|---|---|
| clip-b32 linear probe (mean) | 13 | 11 | 0.35 | clip-b32 linear probe (mean, calibrated) |
| clip-b32 linear probe (mean, calibrated) | 14 | 11 | 0.38 | clip-b32 linear probe (mean) |
| siglip-b16 linear probe (seg4) | 16 | 12 | 0.37 | siglip-b16 linear probe (mean) |
| dinov2-s linear probe (mean) | 17 | 10 | 0.31 | dinov2-s linear probe (seg4) |
| siglip-b16 linear probe (mean) | 17 | 14 | 0.38 | siglip-b16 linear probe (seg4) |
| clip-b32 linear probe (seg4) | 18 | 13 | 0.32 | clip-b32 linear probe (mean, calibrated) |
| timesformer-b-k400 linear probe (clip) | 20 | 10 | 0.27 | dinov2-s linear probe (seg4) |
| videomae-b-k400 linear probe (clip) | 21 | 8 | 0.18 | dinov2-s linear probe (mean) |
| videomae-s-k400 linear probe (clip) | 21 | 11 | 0.26 | siglip-b16 linear probe (mean) |
| vjepa2-l linear probe (clip) | 21 | 11 | 0.26 | dinov2-s linear probe (mean) |
| xclip-b32 linear probe (clip) | 21 | 12 | 0.28 | siglip-b16 linear probe (seg4) |
| dinov2-s linear probe (seg4) | 23 | 11 | 0.22 | dinov2-s linear probe (mean) |
| clip-b32 zero-shot (text prompts) | 25 | 10 | 0.07 | xclip-b32 linear probe (clip) |
| xclip-b32 zero-shot (text prompts) | 32 | 7 | 0.00 | – |

Not included yet, because they were run before per-clip predictions were saved: videomae-b-k400 finetune (last 2 blocks + head), videomae-s-k400 finetune (all blocks).

## Calibration

Whether P(made) means what it says: of the clips a method gives 80%, about 80%
should be made. The GUI shows `max(p, 1 - p)` as "% sure", so this is what that
number is worth. *Brier* is the mean squared error of P(made) (0.25 for always
saying 50%). *ECE* (expected calibration error) is the average gap between
predicted and actual rates over 5 equal-width bins of P(made), weighted by clips.
*Log loss* above 0.693 is worse than always saying 50%. The 5-fold numbers use
out-of-fold predictions over all 200 clips and are less noisy than the test ones;
only the linear probes have them. In the diagrams, a point's area grows with the
number of clips in its bin.

![Reliability diagram of the shipped method](figures/reliability_clip-b32_linear-probe-mean-calibrated.png)

The shipped GUI model, clip-b32 linear probe (mean, calibrated), is trained on all 200 clips, so its calibration is measured on its 5-fold out-of-fold predictions. There its mean shown confidence is 67.1% against an accuracy of 73.5% (under-confident by 6.4 points), with ECE 0.080, Brier 0.189 and log loss 0.563. Before Platt scaling, clip-b32 linear probe (mean) showed 84.2% confidence for 73.5% accuracy, with ECE 0.130, Brier 0.204 and log loss 1.088.

| Method | Brier (test) | ECE (test) | Brier (5-fold) | ECE (5-fold) | Log loss (5-fold) | Mean confidence vs accuracy (5-fold) |
|---|---|---|---|---|---|---|
| clip-b32 linear probe (mean) | 0.149 | 0.040 | 0.204 | 0.130 | 1.088 | 0.84 vs 0.73 |
| clip-b32 linear probe (mean, calibrated) | 0.178 | 0.126 | 0.189 | 0.080 | 0.563 | 0.67 vs 0.73 |
| siglip-b16 linear probe (seg4) | 0.201 | 0.063 | 0.242 | 0.197 | 1.000 | 0.86 vs 0.67 |
| siglip-b16 linear probe (mean) | 0.196 | 0.092 | 0.242 | 0.178 | 1.039 | 0.83 vs 0.68 |
| dinov2-s linear probe (mean) | 0.211 | 0.164 | 0.214 | 0.163 | 0.897 | 0.86 vs 0.69 |
| clip-b32 linear probe (seg4) | 0.219 | 0.082 | 0.202 | 0.109 | 0.737 | 0.84 vs 0.73 |
| timesformer-b-k400 linear probe (clip) | 0.265 | 0.280 | 0.243 | 0.147 | 0.902 | 0.82 vs 0.67 |
| videomae-b-k400 linear probe (clip) | 0.249 | 0.208 | 0.274 | 0.186 | 1.382 | 0.81 vs 0.64 |
| vjepa2-l linear probe (clip) | 0.317 | 0.306 | 0.241 | 0.144 | 1.065 | 0.80 vs 0.67 |
| xclip-b32 linear probe (clip) | 0.239 | 0.007 | 0.251 | 0.116 | 0.808 | 0.74 vs 0.61 |
| videomae-s-k400 linear probe (clip) | 0.249 | 0.120 | 0.290 | 0.172 | 1.429 | 0.76 vs 0.56 |
| dinov2-s linear probe (seg4) | 0.212 | 0.109 | 0.256 | 0.214 | 1.120 | 0.89 vs 0.68 |
| clip-b32 zero-shot (text prompts) | 0.258 | 0.092 |  |  |  |  |
| xclip-b32 zero-shot (text prompts) | 0.296 | 0.241 |  |  |  |  |

The shipped probe before and after Platt scaling, out of fold:

![Reliability diagram of the shipped probe before and after calibration](figures/reliability_shipped_before_after.png)

The top methods with out-of-fold predictions, side by side:

![Reliability diagram of the top methods](figures/reliability_top_cv5.png)

**The shipped CLIP probe is now Platt-calibrated.** Without calibration it was
over-confident out of fold: its 60 test clips happened to look well calibrated,
but over 200 out-of-fold clips it claimed 84% confidence for 73.5% accuracy, and
its log loss (1.09) was worse than always saying 50%, because a few confident
calls were badly wrong. Every other probe is over-confident out of fold too,
which is typical of logistic regression on a few hundred high-dimensional
examples. The shipped probe now fits a sigmoid on its scores from an inner
5-fold split (`CalibratedClassifierCV`, sigmoid). It is evaluated nested, so no
calibrator ever saw the clips it is scored on. Out of fold, ECE falls from
0.130 to 0.080 and log loss from 1.09 to 0.56, with the same accuracy (0.735)
and a slightly higher AUC (0.795 against 0.776). It now leans slightly
under-confident, and on the 60 test clips its ECE (0.126) is worse than the
uncalibrated probe's lucky 0.040, with one more test clip wrong and AUC 0.844
against 0.864, both within noise. Choosing `C` by log loss instead of accuracy
also calibrated the probe (ECE about 0.04), but it cost about 2 points of
out-of-fold accuracy on each of 5 fold seeds tried, so it was not shipped. The
GUI's "% sure" can now be read roughly as a probability: about 70% on average,
for about 73% accuracy on new clips.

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
for the linear probes. Calibration is computed from those files; the reliability
diagrams are in `results/figures/`.
