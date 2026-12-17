"""Collect results/*.json into results/BENCHMARK.md: python -m bench.report"""
import glob
import argparse
import json
import logging
import os

from bench import calibration, data, errors, log as bench_log, predictions
from bench.models import SPECS
from bench.provenance import check_consistent

logger = logging.getLogger("bench.report")  # not __name__: it is __main__ under -m

RES = os.path.join(data.ROOT, "results")


def load_rows(res_dir=RES):
    rows = []
    for name in ("probes.json", "zeroshot.json"):
        p = os.path.join(res_dir, name)
        if os.path.exists(p):
            with open(p) as f:
                rows += json.load(f)
    for p in sorted(glob.glob(os.path.join(res_dir, "finetune", "*.json"))):
        with open(p) as f:
            rows.append(json.load(f))
    return rows


def fmt_row(r, cal=None):
    """cal: calibration.load() output; Brier and ECE come from the row's test CSV, else from its JSON."""
    t = r["test"]
    c = (cal or {}).get(predictions.method_tag(r["model"], r["method"]), {}).get("test") or t
    brier, ece = c.get("brier"), c.get("ece")
    lo, hi = t["acc_ci95"]
    spec = SPECS.get(r["model"])
    cv = r.get("cv5", {}).get("accuracy")
    cost = ""
    if "sec_per_clip" in r:
        cost = f"{r['sec_per_clip']:.2f} s/clip"
    elif r.get("history"):
        # median, not total: wall-clock totals include time the PC spent asleep
        secs = sorted(h["sec"] for h in r["history"])
        cost = f"{secs[len(secs) // 2] / 60:.1f} min/epoch"
    return (f"| {r['model']} | {spec.kind if spec else ''} | {r['method']} | **{t['accuracy']:.3f}** "
            f"({lo:.2f}–{hi:.2f}) | {t['roc_auc']:.3f} | {'' if brier is None else f'{brier:.3f}'} | "
            f"{'' if ece is None else f'{ece:.3f}'} | {t['f1_made']:.3f} | "
            f"{'' if cv is None else f'{cv:.3f}'} | {cost} |")


def sort_rows(rows):
    return sorted(rows, key=lambda r: (-r["test"]["accuracy"], -r["test"]["roc_auc"]))


def render(rows, cal=None):
    lines = [
        "| Model | Input | Method | Test acc (95% CI) | ROC-AUC | Brier | ECE | F1 (made) | 5-fold CV acc "
        "| Cost (CPU) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ] + [fmt_row(r, cal) for r in sort_rows(rows)]
    return "\n".join(lines)


def render_hard_clips(rows, preds):
    """The Hard clips section: errors.render over the methods that have per-clip predictions,
    plus a note naming the table's methods that do not have them yet."""
    names = {predictions.method_tag(r["model"], r["method"]): f"{r['model']} {r['method']}" for r in rows}
    text = errors.render(preds, names)
    missing = sorted(name for tag, name in names.items() if tag not in preds)
    if missing:
        text += ("\n\nNot included yet, because they were run before per-clip predictions were saved: "
                 + ", ".join(missing) + ".")
    return text


def render_calibration(rows, cal, fig_dir=calibration.FIG_DIR):
    """The Calibration section: reliability diagrams written to fig_dir, then calibration.render."""
    order = [predictions.method_tag(r["model"], r["method"]) for r in sort_rows(rows)]
    names = {predictions.method_tag(r["model"], r["method"]): f"{r['model']} {r['method']}" for r in rows}
    figs = calibration.write_figures(cal, order, names, fig_dir)
    rel = {k: os.path.relpath(v, RES).replace(os.sep, "/") for k, v in figs.items()}
    parts = []
    if "shipped" in rel:
        parts.append(f"![Reliability diagram of the shipped method]({rel['shipped']})")
    parts.append(calibration.render(cal, order, names))
    if "before_after" in rel:
        parts.append("The shipped probe before and after Platt scaling, out of fold:\n\n"
                     f"![Reliability diagram of the shipped probe before and after calibration]"
                     f"({rel['before_after']})")
    if "top" in rel:
        parts.append("The top methods with out-of-fold predictions, side by side:\n\n"
                     f"![Reliability diagram of the top methods]({rel['top']})")
    return "\n\n".join(parts)


def main():
    ap = argparse.ArgumentParser(description="Write results/BENCHMARK.md.")
    bench_log.add_verbosity_args(ap)
    args = ap.parse_args()
    bench_log.setup("report", args.verbosity)
    rows = load_rows()
    for w in check_consistent(rows):
        logger.warning("provenance: %s", w)
    n_test = len(data.load_splits()["test"])
    cal = calibration.load()
    table = render(rows, cal)
    tmpl_path = os.path.join(RES, "BENCHMARK.template.md")
    with open(tmpl_path, encoding="utf-8") as f:
        text = (f.read().replace("{{TABLE}}", table).replace("{{N_TEST}}", str(n_test))
                .replace("{{HARD_CLIPS}}", render_hard_clips(rows, predictions.load_test()))
                .replace("{{CALIBRATION}}", render_calibration(rows, cal)))
    with open(os.path.join(RES, "BENCHMARK.md"), "w", encoding="utf-8") as f:
        f.write(text)
    logger.debug("wrote %d rows to %s", len(rows), os.path.join(RES, "BENCHMARK.md"))
    print(table)  # the table is the command's output


if __name__ == "__main__":
    main()
