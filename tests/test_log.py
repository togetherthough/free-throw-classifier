import argparse
import logging
import sys

import pytest

from bench import log as bench_log


@pytest.fixture(autouse=True)
def restore_logging():
    root = logging.getLogger()
    handlers, level, hook = list(root.handlers), root.level, sys.excepthook
    yield
    for h in list(root.handlers):
        if h not in handlers:
            root.removeHandler(h)
            h.close()
    root.setLevel(level)
    sys.excepthook = hook
    logging.captureWarnings(False)


def _ours():
    return [h for h in logging.getLogger().handlers if getattr(h, bench_log._HANDLER_TAG, False)]


def test_importing_bench_does_not_configure_logging():
    import bench.classifier, bench.run_probes  # noqa: F401
    assert _ours() == []


def test_setup_writes_timestamped_file(tmp_path):
    path = bench_log.setup("demo", log_dir=str(tmp_path), console=False)
    logging.getLogger("bench.demo").debug("hello %d", 42)
    for h in _ours():
        h.flush()
    text = open(path, encoding="utf-8").read()
    assert path.startswith(str(tmp_path)) and "demo-" in path
    assert "DEBUG" in text and "bench.demo: hello 42" in text


def test_setup_twice_does_not_duplicate_handlers(tmp_path):
    bench_log.setup("a", log_dir=str(tmp_path))
    bench_log.setup("b", log_dir=str(tmp_path))
    assert len(_ours()) == 2   # one file + one console


def test_fixed_filename(tmp_path):
    path = bench_log.setup("gui", log_dir=str(tmp_path), console=False, filename="gui.log")
    assert path == str(tmp_path / "gui.log")


@pytest.mark.parametrize("flags, level", [([], logging.INFO), (["-v"], logging.DEBUG), (["-q"], logging.WARNING)])
def test_verbosity_flags(tmp_path, flags, level):
    args = bench_log.add_verbosity_args(argparse.ArgumentParser()).parse_args(flags)
    bench_log.setup("x", args.verbosity, log_dir=str(tmp_path))
    console = [h for h in _ours() if not isinstance(h, logging.FileHandler)]
    assert console[0].level == level


def test_verbose_and_quiet_are_exclusive():
    with pytest.raises(SystemExit):
        bench_log.add_verbosity_args(argparse.ArgumentParser()).parse_args(["-v", "-q"])


def test_uncaught_exception_is_logged_with_traceback(tmp_path):
    path = bench_log.setup("crash", log_dir=str(tmp_path), console=False)
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        sys.excepthook(*sys.exc_info())
    for h in _ours():
        h.flush()
    text = open(path, encoding="utf-8").read()
    assert "CRITICAL" in text and "Traceback" in text and "RuntimeError: boom" in text


def test_user_log_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert bench_log.user_log_dir() == str(tmp_path / bench_log.APP_NAME)
    monkeypatch.delenv("LOCALAPPDATA")
    assert bench_log.user_log_dir().endswith(".free-throw-classifier")


def test_warnings_go_to_the_log_file(tmp_path):
    import warnings
    path = bench_log.setup("warn", log_dir=str(tmp_path), console=False)
    warnings.warn("careful", UserWarning)
    for h in _ours():
        h.flush()
    assert "UserWarning: careful" in open(path, encoding="utf-8").read()
