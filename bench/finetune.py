"""End-to-end (or partial) finetuning of video transformers on CPU."""
import copy
import logging
import time

import numpy as np
import torch
import torch.nn.functional as F

from bench.metrics import evaluate
from bench.models import preprocess

logger = logging.getLogger(__name__)


def load_classifier(spec, num_labels=2):
    import transformers as tf
    return tf.AutoModelForVideoClassification.from_pretrained(
        spec.hf_id, num_labels=num_labels, ignore_mismatched_sizes=True,
        id2label={0: "Missed", 1: "Made"}, label2id={"Missed": 0, "Made": 1})


def _blocks(model):
    base = getattr(model, model.base_model_prefix)
    enc = base.encoder
    return enc.layer if hasattr(enc, "layer") else enc.layers


def freeze_except_last(model, n_blocks):
    """Freeze everything except the last n_blocks encoder blocks and the classifier head.

    n_blocks < 0 trains everything. Returns number of trainable parameters.
    """
    if n_blocks < 0:
        for p in model.parameters():
            p.requires_grad = True
    else:
        for p in model.parameters():
            p.requires_grad = False
        blocks = _blocks(model)
        for b in list(blocks)[len(blocks) - n_blocks:] if n_blocks else []:
            for p in b.parameters():
                p.requires_grad = True
        for name, p in model.named_parameters():
            if not name.startswith(model.base_model_prefix + ".") or "fc_norm" in name:
                p.requires_grad = True   # head (+ final norm)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def to_tensor(frames, spec):
    return preprocess(frames, spec.size, spec.mean, spec.std)


def _augment(x, gen):
    """x: (T, 3, H, W). Random horizontal flip and small brightness jitter."""
    if torch.rand(1, generator=gen).item() < 0.5:
        x = x.flip(-1)
    return x + (torch.rand(1, generator=gen).item() - 0.5) * 0.2


def _input_key(model):
    return "pixel_values_videos" if model.config.model_type == "vjepa2" else "pixel_values"


@torch.no_grad()
def predict(model, xs, batch_size=4):
    model.eval()
    key, probs = _input_key(model), []
    for i in range(0, len(xs), batch_size):
        logits = model(**{key: torch.stack(xs[i:i + batch_size])}).logits
        probs.append(F.softmax(logits, -1)[:, 1])
    return torch.cat(probs).numpy()


def train(model, train_xy, val_xy, epochs=8, lr=5e-5, batch_size=4, weight_decay=0.05, seed=0, log=None):
    """train_xy / val_xy: (list of (T,3,H,W) tensors, list of int labels).

    Keeps the weights of the epoch with the best val accuracy (ties -> lower val loss).
    log: callable that receives each epoch's history dict; defaults to this module's logger.
    Returns (model, history).
    """
    log = log or logger.info
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    xs, ys = train_xy
    vx, vy = val_xy
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    steps = epochs * int(np.ceil(len(xs) / batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    key = _input_key(model)
    best, best_key, history = None, (-1.0, float("inf")), []
    for ep in range(epochs):
        model.train()
        t0, losses = time.time(), []
        order = torch.randperm(len(xs), generator=gen).tolist()
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            batch = torch.stack([_augment(xs[j], gen) for j in idx])
            labels = torch.tensor([ys[j] for j in idx])
            loss = F.cross_entropy(model(**{key: batch}).logits, labels)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
        vp = predict(model, vx)
        vy_t = np.array(vy)
        val_loss = float(-np.mean(np.log(np.where(vy_t == 1, vp, 1 - vp) + 1e-8)))
        val_acc = float(((vp >= 0.5) == vy_t).mean())
        history.append({"epoch": ep + 1, "train_loss": float(np.mean(losses)), "val_loss": val_loss,
                        "val_acc": val_acc, "sec": round(time.time() - t0, 1)})
        log(history[-1])
        if (val_acc, -val_loss) > (best_key[0], -best_key[1]):
            best_key, best = (val_acc, val_loss), copy.deepcopy(model.state_dict())
    if best is not None:
        model.load_state_dict(best)
    return model, history


def evaluate_model(model, test_xy):
    xs, ys = test_xy
    return evaluate(ys, predict(model, xs))
