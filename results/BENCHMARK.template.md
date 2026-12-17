# Benchmark: made vs missed free throws

200 clips (94 made, 106 missed), fixed split of 110 train / 30 val / 60 test.
All numbers are measured on the same **{{N_TEST}} test clips**. Always answering
"Missed" would score about 53%.

{{TABLE}}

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

{{HARD_CLIPS}}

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

{{CALIBRATION}}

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
