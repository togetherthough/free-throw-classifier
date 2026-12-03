import json

from bench.report import load_rows, render


def _test_metrics(acc, auc=0.7):
    return {"n": 60, "accuracy": acc, "acc_ci95": [acc - 0.1, acc + 0.1],
            "balanced_accuracy": acc, "f1_made": acc, "roc_auc": auc}


def test_render_sorts_by_accuracy_and_formats_costs():
    rows = [
        {"model": "clip-b32", "method": "linear probe (mean)", "test": _test_metrics(0.6),
         "cv5": {"accuracy": 0.61, "roc_auc": 0.6}, "sec_per_clip": 0.5},
        {"model": "videomae-s-k400", "method": "finetune (all blocks)", "test": _test_metrics(0.8),
         "history": [{"sec": 300.0}, {"sec": 360.0}, {"sec": 9000.0}]},   # outlier = PC asleep
        {"model": "xclip-b32", "method": "zero-shot (text prompts)", "test": _test_metrics(0.5)},
    ]
    lines = render(rows).splitlines()
    assert len(lines) == 2 + 3
    assert "videomae-s-k400" in lines[2] and "6.0 min/epoch" in lines[2]
    assert "clip-b32" in lines[3] and "0.50 s/clip" in lines[3] and "0.610" in lines[3]
    assert "xclip-b32" in lines[4]


def test_load_rows_reads_all_sources(tmp_path):
    (tmp_path / "finetune").mkdir()
    (tmp_path / "probes.json").write_text(json.dumps([{"model": "a", "test": _test_metrics(0.5)}]))
    (tmp_path / "zeroshot.json").write_text(json.dumps([{"model": "b", "test": _test_metrics(0.5)}]))
    (tmp_path / "finetune" / "c.json").write_text(json.dumps({"model": "c", "test": _test_metrics(0.5)}))
    assert [r["model"] for r in load_rows(str(tmp_path))] == ["a", "b", "c"]
