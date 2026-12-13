"""Logging setup shared by the bench CLIs and the GUI.

Modules only call logging.getLogger(__name__); nothing is configured on import,
so the tests stay quiet. Entry points call setup() once:

    logger_path = setup("run_probes", verbosity)

which logs to the console (plain messages) and to a timestamped file under
results/logs/ (full detail, DEBUG and up), and sends uncaught exceptions to
both with their traceback.
"""
import logging
import os
import sys
import time
from logging.handlers import RotatingFileHandler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_DIR = os.path.join(ROOT, "results", "logs")
FILE_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
APP_NAME = "free-throw-classifier"

_HANDLER_TAG = "_bench_handler"


def add_verbosity_args(parser):
    """Add -v/--verbose and -q/--quiet to an argparse parser (stored as args.verbosity)."""
    g = parser.add_mutually_exclusive_group()
    g.add_argument("-v", "--verbose", dest="verbosity", action="store_const", const=1, default=0,
                   help="show debug messages")
    g.add_argument("-q", "--quiet", dest="verbosity", action="store_const", const=-1,
                   help="show only warnings and errors")
    return parser


def console_level(verbosity):
    return logging.DEBUG if verbosity > 0 else logging.WARNING if verbosity < 0 else logging.INFO


def setup(command, verbosity=0, log_dir=LOG_DIR, console=True, filename=None):
    """Configure the root logger for one command. Returns the log file path.

    The file is <command>-<timestamp>.log unless filename is given (the GUI keeps one
    rotating gui.log).

    Calling it again replaces the handlers it added before, so it never duplicates output.
    """
    root = logging.getLogger()
    for h in [h for h in root.handlers if getattr(h, _HANDLER_TAG, False)]:
        root.removeHandler(h)
        h.close()
    root.setLevel(logging.DEBUG)

    os.makedirs(log_dir, exist_ok=True)
    path = os.path.join(log_dir, filename or f"{command}-{time.strftime('%Y%m%d-%H%M%S')}.log")
    fh = RotatingFileHandler(path, maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(FILE_FORMAT))
    handlers = [fh]
    if console:
        ch = logging.StreamHandler(sys.stderr)
        ch.setLevel(console_level(verbosity))
        ch.setFormatter(logging.Formatter("%(message)s"))
        handlers.append(ch)
    for h in handlers:
        setattr(h, _HANDLER_TAG, True)
        root.addHandler(h)

    # Libraries are chatty at DEBUG; keep them at WARNING in the file too.
    for name in ("urllib3", "filelock", "huggingface_hub", "PIL", "matplotlib"):
        logging.getLogger(name).setLevel(logging.WARNING)

    logging.captureWarnings(True)   # warnings.warn(...) -> the py.warnings logger, so they land in the file too
    sys.excepthook = _log_uncaught
    logging.getLogger(__name__).debug("logging to %s", path)
    return path


def _log_uncaught(exc_type, exc, tb):
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc, tb)
        return
    logging.getLogger("uncaught").critical("Uncaught exception", exc_info=(exc_type, exc, tb))


def user_log_dir():
    """Per-user folder for the GUI's log: %LOCALAPPDATA%\\free-throw-classifier on Windows,
    ~/.free-throw-classifier elsewhere."""
    base = os.environ.get("LOCALAPPDATA")
    return os.path.join(base, APP_NAME) if base else os.path.join(os.path.expanduser("~"), f".{APP_NAME}")
