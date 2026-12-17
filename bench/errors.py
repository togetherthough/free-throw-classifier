"""Error analysis across methods, from their per-clip test predictions (bench.predictions).

preds is {method_tag: {clip_path: row}}, as predictions.load_test() returns it.
"""
import warnings
from itertools import combinations

import numpy as np
from sklearn.metrics import cohen_kappa_score


def common_clips(preds):
    """Clips every method has a prediction for, sorted."""
    sets = [set(rows) for rows in preds.values()]
    return sorted(set.intersection(*sets)) if sets else []


def hard_clips(preds, min_frac=0.5):
    """Clips that at least min_frac of the methods get wrong, most-missed first.

    Each item: clip, label, n_wrong, n_methods, mean_p_made (averaged over methods), wrong_by (tags).
    """
    tags, out = sorted(preds), []
    for clip in common_clips(preds):
        wrong_by = [t for t in tags if not preds[t][clip]["correct"]]
        if tags and len(wrong_by) >= min_frac * len(tags):
            out.append({"clip": clip, "label": preds[tags[0]][clip]["label"], "n_wrong": len(wrong_by),
                        "n_methods": len(tags), "wrong_by": wrong_by,
                        "mean_p_made": float(np.mean([preds[t][clip]["p_made"] for t in tags]))})
    return sorted(out, key=lambda h: (-h["n_wrong"], h["clip"]))


def kappa(a, b):
    """Cohen's kappa between two lists of calls; nan when it is undefined (both say one thing throughout)."""
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore")
        k = cohen_kappa_score(a, b)
    return float(k)


def agreement(preds):
    """Pairwise agreement on the common clips: {(tag_a, tag_b): {...}} for tag_a < tag_b.

    kappa: Cohen's kappa between the two methods' calls. same_call: fraction of clips with the same call.
    shared_errors: clips both get wrong. error_overlap: shared errors over clips either gets wrong (Jaccard).
    """
    clips, out = common_clips(preds), {}
    for a, b in combinations(sorted(preds), 2):
        pa = [preds[a][c]["pred"] for c in clips]
        pb = [preds[b][c]["pred"] for c in clips]
        wa = {c for c in clips if not preds[a][c]["correct"]}
        wb = {c for c in clips if not preds[b][c]["correct"]}
        out[(a, b)] = {"kappa": kappa(pa, pb), "same_call": float(np.mean(np.equal(pa, pb))) if clips else 0.0,
                       "shared_errors": len(wa & wb),
                       "error_overlap": len(wa & wb) / len(wa | wb) if wa | wb else 0.0}
    return out


def method_summary(preds, hard, pairs):
    """Per method: errors, how many of them are hard clips, mean kappa with the others, and the closest
    method (None when it agrees with none of them better than chance)."""
    clips, hard_set, out = common_clips(preds), {h["clip"] for h in hard}, {}
    for t in sorted(preds):
        errors = [c for c in clips if not preds[t][c]["correct"]]
        ks = {(b if a == t else a): v["kappa"] for (a, b), v in pairs.items() if t in (a, b)}
        defined = {o: k for o, k in ks.items() if not np.isnan(k)}
        closest = max(defined, key=defined.get) if defined else None
        out[t] = {"errors": len(errors), "hard_errors": sum(c in hard_set for c in errors),
                  "mean_kappa": float(np.mean(list(defined.values()))) if defined else float("nan"),
                  "closest": closest if closest is not None and defined[closest] > 0 else None}
    return out


def _label(v):
    return "Made" if v else "Missed"


def render(preds, names=None, min_frac=0.5):
    """Markdown for the report's Hard clips section. names: {tag: display name}; defaults to the tag."""
    names = names or {}
    show = lambda t: names.get(t, t)  # noqa: E731
    if len(preds) < 2:
        return "_Not enough methods with per-clip predictions to compare yet._"
    clips = common_clips(preds)
    hard = hard_clips(preds, min_frac)
    pairs = agreement(preds)
    summary = method_summary(preds, hard, pairs)
    n = len(preds)
    all_wrong = sum(h["n_wrong"] == n for h in hard)
    all_right = sum(all(preds[t][c]["correct"] for t in preds) for c in clips)
    made_hard = sum(h["label"] == 1 for h in hard)
    lines = [
        f"{len(hard)} of the {len(clips)} test clips are called wrong by at least half of the {n} methods "
        f"with per-clip predictions ({made_hard} made, {len(hard) - made_hard} missed); {all_wrong} are wrong "
        f"for every method and {all_right} are right for every method.",
        "",
        "| Clip | Truth | Wrong by | Mean P(made) |",
        "|---|---|---|---|",
    ] + [f"| `{h['clip']}` | {_label(h['label'])} | {h['n_wrong']}/{h['n_methods']} | {h['mean_p_made']:.2f} |"
         for h in hard]
    lines += [
        "",
        "How each method's errors relate to the others. *On hard clips*: how many of its errors are on the clips "
        "above. *Mean κ*: average Cohen's kappa between its calls and each other method's (1 = always the same "
        "call, 0 = agreement no better than chance).",
        "",
        "| Method | Errors | On hard clips | Mean κ | Most similar |",
        "|---|---|---|---|---|",
    ]
    order = sorted(summary, key=lambda t: (summary[t]["errors"], t))
    for t in order:
        s = summary[t]
        k = "–" if np.isnan(s["mean_kappa"]) else f"{s['mean_kappa']:.2f}"
        lines.append(f"| {show(t)} | {s['errors']} | {s['hard_errors']} | {k} | "
                     f"{show(s['closest']) if s['closest'] else '–'} |")
    return "\n".join(lines)
