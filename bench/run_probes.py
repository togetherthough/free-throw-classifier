"""Linear probes on cached features: python -m bench.run_probes [model ...]"""
import argparse
import json
import logging
import os
import time

from bench import classifier, data, log as bench_log, predictions
from bench.extract import FEAT_DIR, feature_path, load_features
from bench.models import SPECS
from bench.probe import POOLINGS, make_calibrated_probe, make_probe, run_probe
from bench.provenance import run_metadata

logger = logging.getLogger("bench.run_probes")  # not __name__: it is __main__ under -m

OUT = os.path.join(data.ROOT, "results", "probes.json")


def variants(name, how):
    """[(method, make)] for one model and pooling: the plain probe, plus the calibrated one bench.classifier
    ships, for the shipped model and pooling only."""
    out = [(f"linear probe ({how})", make_probe)]
    if name == classifier.MODEL_NAME and how == classifier.POOLING:
        out.append((classifier.METHOD, make_calibrated_probe))
    return out


def merge(old, new, models):
    """old rows for models not re-run, then the new rows."""
    return [r for r in old if r["model"] not in models] + new


def main():
    ap = argparse.ArgumentParser(description="Linear probes on cached features.")
    ap.add_argument("models", nargs="*", default=list(SPECS),
                    help="models to re-run (default: all); other models' rows in probes.json are kept")
    bench_log.add_verbosity_args(ap)
    args = ap.parse_args()
    bench_log.setup("run_probes", args.verbosity)
    splits = data.load_splits()
    all_clips = splits["train"] + splits["val"] + splits["test"]
    split_of = predictions.split_index(splits)
    results, ran = [], set()
    for name in args.models:
        spec = SPECS[name]
        if not os.path.exists(feature_path(name)):
            logger.warning("%s: no features, skipping", name)
            continue
        feats = load_features(name)
        ran.add(name)
        with open(os.path.join(FEAT_DIR, f"{name}.json")) as f:
            meta = json.load(f)
        # the checkpoint revision is whatever extract recorded when it made these features
        revision = meta.get("meta", {}).get("models", {}).get(name)
        for how in (POOLINGS if spec.kind == "image" else ("clip",)):
            for method, make in variants(name, how):
                t0 = time.time()
                r = run_probe(feats, splits, how="mean" if how == "clip" else how, seed=0, make=make)
                p_made = r.pop("p_made")
                tag = predictions.method_tag(name, method)
                predictions.write(tag, predictions.rows_for(splits["test"], p_made["test"], "test"))
                predictions.write(tag + predictions.CV_SUFFIX,
                                  predictions.rows_for(all_clips, p_made["cv5"], split_of))
                results.append({"model": name, "method": method, **r,
                                "sec_per_clip": meta["sec_per_clip"],
                                "meta": run_metadata("run_probes", started=t0,
                                                     args={"pooling": how, "method": method}, seed=0,
                                                     clips=all_clips, models={name: revision})})
                logger.info("%-20s %-32s test acc %.3f auc %.3f | cv5 acc %.3f", name, method,
                            r["test"]["accuracy"], r["test"]["roc_auc"], r["cv5"]["accuracy"])
    old = []
    if set(args.models) != set(SPECS) and os.path.exists(OUT):
        with open(OUT) as f:
            old = json.load(f)
    with open(OUT, "w") as f:
        json.dump(merge(old, results, ran), f, indent=1)


if __name__ == "__main__":
    main()
