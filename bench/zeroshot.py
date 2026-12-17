"""Zero-shot text-prompt baselines (X-CLIP on video, CLIP on frames): python -m bench.zeroshot"""
import argparse
import json
import logging
import os
import time

import numpy as np
import torch

from bench import data, log as bench_log, predictions
from bench.metrics import evaluate
from bench.models import SPECS, preprocess
from bench.provenance import hf_revision, run_metadata

logger = logging.getLogger("bench.zeroshot")  # not __name__: it is __main__ under -m

OUT = os.path.join(data.ROOT, "results", "zeroshot.json")

PROMPTS = {
    0: ["a missed basketball free throw", "the basketball bounces off the rim and misses",
        "a free throw that does not go in the hoop"],
    1: ["a made basketball free throw", "the basketball goes through the hoop",
        "a free throw that goes in the basket"],
}


def prompt_probs(sims):
    """sims: (n_clips, n_prompts_missed + n_prompts_made) similarities ordered as PROMPTS.
    Averages similarity per class, then softmax -> P(made)."""
    k = len(PROMPTS[0])
    s = np.stack([sims[:, :k].mean(1), sims[:, k:].mean(1)], 1) * 100.0
    s = s - s.max(1, keepdims=True)
    e = np.exp(s)
    return e[:, 1] / e.sum(1)


def _tensor(out):
    return out if torch.is_tensor(out) else out.pooler_output   # transformers>=5


@torch.no_grad()
def clip_scores(spec, clips):
    import transformers as tf
    texts = PROMPTS[0] + PROMPTS[1]
    if spec.family == "xclip":
        model = tf.XCLIPModel.from_pretrained(spec.hf_id).eval()
        tok = tf.AutoTokenizer.from_pretrained(spec.hf_id)
    else:
        model = tf.CLIPModel.from_pretrained(spec.hf_id).eval()
        tok = tf.AutoTokenizer.from_pretrained(spec.hf_id)
    t_in = tok(texts, padding=True, return_tensors="pt")
    sims = []
    for c in clips:
        frames = data.read_frames(os.path.join(data.VIDEO_DIR, c.path), spec.n_frames)
        x = preprocess(frames, spec.size, spec.mean, spec.std)
        if spec.family == "xclip":
            out = model(input_ids=t_in["input_ids"], attention_mask=t_in["attention_mask"], pixel_values=x[None])
            sims.append(out.logits_per_video[0].numpy() / model.logit_scale.exp().item())
        else:
            img = _tensor(model.get_image_features(pixel_values=x))
            img = torch.nn.functional.normalize(img, dim=-1).mean(0)
            txt = torch.nn.functional.normalize(_tensor(model.get_text_features(**t_in)), dim=-1)
            sims.append((txt @ torch.nn.functional.normalize(img, dim=0)).numpy())
    return np.stack(sims)


def main():
    ap = argparse.ArgumentParser(description="Zero-shot text-prompt baselines.")
    bench_log.add_verbosity_args(ap)
    args = ap.parse_args()
    bench_log.setup("zeroshot", args.verbosity)
    test = data.load_splits()["test"]
    y = [c.label for c in test]
    results = []
    for name in ("xclip-b32", "clip-b32"):
        t0 = time.time()
        p = prompt_probs(clip_scores(SPECS[name], test))
        m = evaluate(y, p)
        meta = run_metadata("zeroshot", started=t0, args={"prompts": PROMPTS}, clips=test,
                            models={name: hf_revision(SPECS[name].hf_id)})
        method = "zero-shot (text prompts)"
        predictions.write(predictions.method_tag(name, method), predictions.rows_for(test, p, "test"))
        results.append({"model": name, "method": method, "test": m, "meta": meta})
        logger.info("%s: acc %.3f auc %.3f", name, m["accuracy"], m["roc_auc"])
    with open(OUT, "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
