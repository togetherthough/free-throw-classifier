"""Linear probes on cached features: python -m bench.run_probes"""
import json
import os

from bench import data
from bench.extract import FEAT_DIR, feature_path, load_features
from bench.models import SPECS
from bench.probe import POOLINGS, run_probe

OUT = os.path.join(data.ROOT, "results", "probes.json")


def main():
    splits = data.load_splits()
    results = []
    for name, spec in SPECS.items():
        if not os.path.exists(feature_path(name)):
            print(f"{name}: no features, skipping")
            continue
        feats = load_features(name)
        with open(os.path.join(FEAT_DIR, f"{name}.json")) as f:
            meta = json.load(f)
        for how in (POOLINGS if spec.kind == "image" else ("clip",)):
            r = run_probe(feats, splits, how="mean" if how == "clip" else how)
            results.append({"model": name, "method": f"linear probe ({how})", **r,
                            "sec_per_clip": meta["sec_per_clip"]})
            print(f"{name:20s} {how:5s} test acc {r['test']['accuracy']:.3f} "
                  f"auc {r['test']['roc_auc']:.3f} | cv5 acc {r['cv5']['accuracy']:.3f}")
    with open(OUT, "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
