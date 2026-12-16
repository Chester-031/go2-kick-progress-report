"""Opt-in wall-clock timing of training stages (``ROBOT_SOCCER_TIMING=1``).

Each ``section(name)`` synchronizes CUDA before and after, so GPU work is
charged to the section that launched it; nested sections are included in
their parents.  Off by default: a section is then a no-op context manager.
``take()`` returns and clears the seconds accumulated per section.
"""

from __future__ import annotations

import contextlib
import os
import time
from typing import Iterator

ENABLED = os.environ.get("ROBOT_SOCCER_TIMING", "") not in ("", "0")
_totals: dict[str, float] = {}
_counts: dict[str, int] = {}


def _sync() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


@contextlib.contextmanager
def section(name: str) -> Iterator[None]:
    if not ENABLED:
        yield
        return
    _sync()
    started = time.perf_counter()
    try:
        yield
    finally:
        _sync()
        _totals[name] = _totals.get(name, 0.0) + time.perf_counter() - started
        _counts[name] = _counts.get(name, 0) + 1


def take() -> dict[str, float]:
    out = {name: round(seconds, 4) for name, seconds in sorted(_totals.items())}
    out.update({f"{name}#calls": count for name, count in sorted(_counts.items())})
    _totals.clear()
    _counts.clear()
    return out
