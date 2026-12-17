# Benchmark: made vs missed free throws

200 clips (94 made, 106 missed), fixed split of 110 train / 30 val / 60 test.
All numbers are measured on the same **{{N_TEST}} test clips**. Always answering
"Missed" would score about 53%.

{{TABLE}}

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

{{HARD_CLIPS}}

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
