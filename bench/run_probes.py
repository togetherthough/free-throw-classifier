"""Linear probes on cached features: python -m bench.run_probes"""
import argparse
import json
import logging
import os

from bench import data, log as bench_log
from bench.extract import FEAT_DIR, feature_path, load_features
from bench.models import SPECS
from bench.probe import POOLINGS, run_probe

logger = logging.getLogger("bench.run_probes")  # not __name__: it is __main__ under -m

OUT = os.path.join(data.ROOT, "results", "probes.json")


def main():
    ap = argparse.ArgumentParser(description="Linear probes on cached features.")
    bench_log.add_verbosity_args(ap)
    args = ap.parse_args()
    bench_log.setup("run_probes", args.verbosity)
    splits = data.load_splits()
    results = []
    for name, spec in SPECS.items():
        if not os.path.exists(feature_path(name)):
            logger.warning("%s: no features, skipping", name)
            continue
        feats = load_features(name)
        with open(os.path.join(FEAT_DIR, f"{name}.json")) as f:
            meta = json.load(f)
        for how in (POOLINGS if spec.kind == "image" else ("clip",)):
            r = run_probe(feats, splits, how="mean" if how == "clip" else how)
            results.append({"model": name, "method": f"linear probe ({how})", **r,
                            "sec_per_clip": meta["sec_per_clip"]})
            logger.info("%-20s %-5s test acc %.3f auc %.3f | cv5 acc %.3f", name, how,
                        r["test"]["accuracy"], r["test"]["roc_auc"], r["cv5"]["accuracy"])
    with open(OUT, "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
