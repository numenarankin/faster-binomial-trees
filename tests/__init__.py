"""Unit, accuracy, parity, and regression test suites for faster-binomial-trees."""

from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent.parent
_ENGINES = _ROOT / "engines"
for _p in (str(_ENGINES), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
