"""Calibration of every method, from its per-clip predictions (bench.predictions).

Nothing is re-run: each method's test CSV gives calibration on the 60 test clips, and its _cv5 CSV
(linear probes only) on all 200 clips from out-of-fold predictions. New methods are picked up as
soon as their CSVs appear.

The shipped GUI probe is fit on all 200 clips, so the only honest measure of its calibration is
its _cv5 file: every probability there comes from a probe that did not see that clip.
"""
import os

from bench import data, predictions
from bench.metrics import calibration

FIG_DIR = os.path.join(data.ROOT, "results", "figures")
# bench.classifier's MODEL_NAME and METHOD (not imported: bench.classifier loads torch), and the uncalibrated
# probe it shipped before (bundle format 1)
SHIPPED = predictions.method_tag("clip-b32", "linear probe (mean, calibrated)")
UNCALIBRATED = predictions.method_tag("clip-b32", "linear probe (mean)")
TOP_N = 3

# validated categorical slots 1-3 (blue, orange, aqua) and text inks, light mode
SERIES = ("#257de0", "#f47230", "#00b894")
INK, INK_2, GRID = "#191919", "#666666", "#d9d9d9"


def _accuracy(rows):
    return sum(r["correct"] for r in rows) / len(rows)


def load(pred_dir=predictions.PRED_DIR):
    """{tag: {"test": metrics, "cv5": metrics or None}}; metrics is metrics.calibration plus n and accuracy."""
    if not os.path.isdir(pred_dir):
        return {}
    files = {n[:-4] for n in os.listdir(pred_dir) if n.endswith(".csv")}
    out = {}
    for tag in sorted(t for t in files if not t.endswith(predictions.CV_SUFFIX)):
        out[tag] = {}
        for kind, name in (("test", tag), ("cv5", tag + predictions.CV_SUFFIX)):
            if name not in files:
                out[tag][kind] = None
                continue
            rows = predictions.read(os.path.join(pred_dir, name + ".csv"))
            out[tag][kind] = {"n": len(rows), "accuracy": _accuracy(rows),
                              **calibration([r["label"] for r in rows], [r["p_made"] for r in rows])}
    return out


def top_tags(cal, order, n=TOP_N, kind="cv5"):
    """The first n tags of order (best first) that have kind metrics."""
    return [t for t in order if t in cal and cal[t][kind]][:n]


def _plot(title, curves, path):
    """A reliability diagram. curves: [(metrics, color, legend label)]; marker area grows with clips per bin."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    ax.plot([0, 1], [0, 1], color=INK_2, lw=1, ls=(0, (4, 3)), zorder=1)
    handles = []
    for m, color, label in curves:
        pts = m["reliability"]
        xs, ys = [p["mean_p"] for p in pts], [p["frac_made"] for p in pts]
        ax.plot(xs, ys, color=color, lw=2, zorder=3)
        ax.scatter(xs, ys, s=[18 + 2 * p["n"] for p in pts], color=color, edgecolor="white", lw=1.5, zorder=4)
        handles.append(Line2D([], [], color=color, lw=2, marker="o", ms=6, mec="white", label=label))
    handles.append(Line2D([], [], color=INK_2, lw=1, ls=(0, (4, 3)), label="perfectly calibrated"))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ticks = [0, 0.2, 0.4, 0.6, 0.8, 1]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.set_xlabel("Predicted P(made), binned", color=INK, fontsize=9)
    ax.set_ylabel("Fraction actually made", color=INK, fontsize=9)
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    leg = ax.legend(handles=handles, loc="upper left", fontsize=8, frameon=False)
    for t in leg.get_texts():
        t.set_color(INK)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white", metadata={"Software": None})
    plt.close(fig)
    return path


def plot_method(m_test, m_cv, title, path):
    """Reliability diagram for one method: its out-of-fold and test curves."""
    curves = [(m, color, f"{what} (n={m['n']}): ECE {m['ece']:.3f}, Brier {m['brier']:.3f}")
              for m, color, what in ((m_cv, SERIES[0], "5-fold out-of-fold"), (m_test, SERIES[1], "test")) if m]
    return _plot(title, curves, path)


def plot_top(cal, tags, names, path, kind="cv5"):
    """One reliability curve per method (at most three), all from the same kind of predictions."""
    n = cal[tags[0]][kind]["n"] if tags else 0
    curves = [(cal[t][kind], color, f"{names.get(t, t)}: ECE {cal[t][kind]['ece']:.3f}")
              for t, color in zip(tags, SERIES)]
    return _plot(f"Top methods, {'5-fold out-of-fold' if kind == 'cv5' else 'test'} (n={n})", curves, path)


def plot_before_after(cal, names, path):
    """Out-of-fold reliability of the shipped probe without and with Platt scaling."""
    curves = [(cal[t]["cv5"], color, f"{names.get(t, t)}: ECE {cal[t]['cv5']['ece']:.3f}, "
                                     f"log loss {cal[t]['cv5']['log_loss']:.3f}")
              for t, color in ((UNCALIBRATED, SERIES[1]), (SHIPPED, SERIES[0]))]
    return _plot(f"Shipped probe, 5-fold out-of-fold (n={cal[SHIPPED]['cv5']['n']})", curves, path)


def write_figures(cal, order, names, fig_dir=FIG_DIR):
    """The shipped method's diagram and the top methods' out-of-fold diagram. Returns {name: path}."""
    out = {}
    if SHIPPED in cal:
        out["shipped"] = plot_method(cal[SHIPPED]["test"], cal[SHIPPED]["cv5"],
                                     f"{names.get(SHIPPED, SHIPPED)}, shipped in the GUI",
                                     os.path.join(fig_dir, f"reliability_{SHIPPED}.png"))
    if SHIPPED in cal and UNCALIBRATED in cal and cal[SHIPPED]["cv5"] and cal[UNCALIBRATED]["cv5"]:
        out["before_after"] = plot_before_after(cal, names,
                                                os.path.join(fig_dir, "reliability_shipped_before_after.png"))
    top = top_tags(cal, order)
    if top:
        out["top"] = plot_top(cal, top, names, os.path.join(fig_dir, "reliability_top_cv5.png"))
    return out


def _cell(m, key):
    return "" if not m else f"{m[key]:.3f}"


def render(cal, order, names):
    """Markdown: a sentence on the shipped method, then a table of every method with predictions."""
    lines = []
    s = cal.get(SHIPPED, {}).get("cv5")
    if s:
        gap = s["mean_confidence"] - s["accuracy"]
        lines.append(
            f"The shipped GUI model, {names.get(SHIPPED, SHIPPED)}, is trained on all 200 clips, so its "
            f"calibration is measured on its 5-fold out-of-fold predictions. There its mean shown confidence "
            f"is {s['mean_confidence']:.1%} against an accuracy of {s['accuracy']:.1%} "
            f"({'over' if gap > 0 else 'under'}-confident by {abs(gap) * 100:.1f} points), "
            f"with ECE {s['ece']:.3f}, Brier {s['brier']:.3f} and log loss {s['log_loss']:.3f}.")
        u = cal.get(UNCALIBRATED, {}).get("cv5")
        if u:
            lines[-1] += (f" Before Platt scaling, {names.get(UNCALIBRATED, UNCALIBRATED)} showed "
                          f"{u['mean_confidence']:.1%} confidence for {u['accuracy']:.1%} accuracy, with ECE "
                          f"{u['ece']:.3f}, Brier {u['brier']:.3f} and log loss {u['log_loss']:.3f}.")
        lines.append("")
    lines += [
        "| Method | Brier (test) | ECE (test) | Brier (5-fold) | ECE (5-fold) | Log loss (5-fold) "
        "| Mean confidence vs accuracy (5-fold) |",
        "|---|---|---|---|---|---|---|",
    ]
    for tag in [t for t in order if t in cal] + sorted(set(cal) - set(order)):
        t, c = cal[tag]["test"], cal[tag]["cv5"]
        conf = "" if not c else f"{c['mean_confidence']:.2f} vs {c['accuracy']:.2f}"
        lines.append(f"| {names.get(tag, tag)} | {_cell(t, 'brier')} | {_cell(t, 'ece')} | {_cell(c, 'brier')} "
                     f"| {_cell(c, 'ece')} | {_cell(c, 'log_loss')} | {conf} |")
    return "\n".join(lines)
