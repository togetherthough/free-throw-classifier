from bench import classifier
from bench.probe import make_calibrated_probe, make_probe
from bench.run_probes import merge, variants


def test_only_the_shipped_model_and_pooling_get_a_calibrated_variant():
    assert variants(classifier.MODEL_NAME, classifier.POOLING) == [
        ("linear probe (mean)", make_probe), (classifier.METHOD, make_calibrated_probe)]
    assert variants(classifier.MODEL_NAME, "seg4") == [("linear probe (seg4)", make_probe)]
    assert variants("dinov2-s", "mean") == [("linear probe (mean)", make_probe)]


def test_merge_replaces_only_the_models_that_ran():
    old = [{"model": "a", "method": "x"}, {"model": "b", "method": "x"}]
    new = [{"model": "a", "method": "x", "new": True}, {"model": "a", "method": "y", "new": True}]
    assert merge(old, new, {"a"}) == [{"model": "b", "method": "x"}] + new
