"""Finetune a video model: python -m bench.run_finetune videomae-s-k400 --blocks -1"""
import argparse
import json
import logging
import os
import time

import torch

from bench import data, log as bench_log, predictions
from bench.finetune import freeze_except_last, load_classifier, predict, to_tensor, train
from bench.metrics import evaluate
from bench.models import SPECS
from bench.provenance import hf_revision, run_metadata

logger = logging.getLogger("bench.run_finetune")  # not __name__: it is __main__ under -m

OUT_DIR = os.path.join(data.ROOT, "results", "finetune")


def load_xy(clips, spec):
    xs = [to_tensor(data.read_frames(os.path.join(data.VIDEO_DIR, c.path), spec.n_frames), spec) for c in clips]
    return xs, [c.label for c in clips]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=[n for n, s in SPECS.items() if s.kind == "video"])
    ap.add_argument("--blocks", type=int, default=-1, help="last N blocks to train; -1 = all")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--save", action="store_true", help="save the finetuned model")
    bench_log.add_verbosity_args(ap)
    args = ap.parse_args()
    bench_log.setup("run_finetune", args.verbosity)
    started = time.time()

    torch.set_num_threads(os.cpu_count())
    spec = SPECS[args.model]
    splits = data.load_splits()
    model = load_classifier(spec)
    n_train = freeze_except_last(model, args.blocks)
    tag = f"{args.model}_{'full' if args.blocks < 0 else f'last{args.blocks}'}"
    logger.info("%s: %.1fM trainable params", tag, n_train / 1e6)

    tr, va, te = (load_xy(splits[k], spec) for k in ("train", "val", "test"))
    t0 = time.time()
    model, hist = train(model, tr, va, epochs=args.epochs, lr=args.lr, batch_size=args.batch_size)
    p_test = predict(model, te[0])
    metrics = evaluate(te[1], p_test)
    logger.info("%s: test acc %.3f auc %.3f", tag, metrics["accuracy"], metrics["roc_auc"])

    method = "finetune (all blocks)" if args.blocks < 0 else f"finetune (last {args.blocks} blocks + head)"
    predictions.write(predictions.method_tag(args.model, method),
                      predictions.rows_for(splits["test"], p_test, "test"))
    os.makedirs(OUT_DIR, exist_ok=True)
    result = {"model": args.model, "method": method, "trainable_params_m": round(n_train / 1e6, 2),
              "args": vars(args), "train_minutes": round((time.time() - t0) / 60, 1),
              "history": hist, "test": metrics,
              "meta": run_metadata("run_finetune", started=started, args=args, seed=0,
                                   clips=splits["train"] + splits["val"] + splits["test"],
                                   models={args.model: hf_revision(model)})}
    with open(os.path.join(OUT_DIR, f"{tag}.json"), "w") as f:
        json.dump(result, f, indent=1)
    if args.save:
        model.save_pretrained(os.path.join(data.ROOT, "checkpoints", tag))


if __name__ == "__main__":
    main()
