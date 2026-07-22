"""Progress + timing helpers used by every pipeline stage.

The whole logging surface is four functions:

  ``info(msg)``       one-line informational log.  Always shown.
  ``warn(msg)``       one-line warning log.  Always shown.
  ``stage(name)``     context manager: ``>>> name starting`` on enter,
                      ``<<< name done in Ts`` on exit.  Use for any
                      block of work that the user wants to see start
                      and finish.
  ``progress(it, label, total=None, every=1)``
                      wraps an iterable; emits a rate / ETA line every
                      ``every`` items (and on the last item).  Use for
                      loops that take long enough to be worth watching.

``set_quiet(True)`` silences ``progress`` lines (but not ``info`` /
``warn`` / ``stage``).  ``cmd_normalize`` etc. wire ``--quiet`` to this.

Output goes to stdout so it interleaves with pipeline.py output and
ends up in any tee'd log file.
"""
from __future__ import annotations

import sys
import time
from contextlib import contextmanager
from typing import Iterable, Iterator, Optional


_QUIET = False


def set_quiet(quiet: bool) -> None:
    """Enable (True) or disable (False) progress line output."""
    global _QUIET
    _QUIET = quiet


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def _fmt_dur(seconds: float) -> str:
    if seconds < 1:
        return f"{seconds * 1000:.0f}ms"
    if seconds < 60:
        return f"{seconds:.2f}s"
    if seconds < 3600:
        m, s = divmod(seconds, 60)
        return f"{int(m)}m{s:04.1f}s"
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h)}h{int(m):02d}m{int(s):02d}s"


def _emit(msg: str) -> None:
    print(msg, flush=True)


@contextmanager
def stage(name: str):
    """Context manager: log start, end, and elapsed wall time of a stage."""
    _emit(f"[{_ts()}] >>> {name} starting")
    t0 = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - t0
        _emit(f"[{_ts()}] <<< {name} done in {_fmt_dur(elapsed)}")


def progress(
    iterable: Iterable,
    label: str,
    total: Optional[int] = None,
    every: int = 1,
) -> Iterator:
    """Wrap an iterable and emit periodic progress lines.

    Yields each item from `iterable`. After every `every` iterations (and on
    the final item) it prints `label N/total (X%) <rate> ETA <ETA>`.
    Rate is rolling over the most recent window.
    """
    if total is None:
        try:
            total = len(iterable)  # type: ignore[arg-type]
        except TypeError:
            total = -1

    t0 = time.perf_counter()
    last_t = t0
    last_n = 0
    for i, item in enumerate(iterable, start=1):
        yield item
        if _QUIET:
            continue
        is_last = total > 0 and i == total
        if i % every != 0 and not is_last:
            continue
        now = time.perf_counter()
        window = now - last_t
        n_in_window = i - last_n
        rate = window / max(n_in_window, 1)  # seconds per item
        last_t = now
        last_n = i
        if total > 0:
            pct = 100.0 * i / total
            remaining = (total - i) * rate
            _emit(
                f"[{_ts()}]     {label} {i}/{total} ({pct:.1f}%)  "
                f"{rate:.2f}s/it  ETA {_fmt_dur(remaining)}"
            )
        else:
            _emit(f"[{_ts()}]     {label} {i}  {rate:.2f}s/it")


def info(msg: str) -> None:
    """One-line informational log (always shown, ignores quiet)."""
    _emit(f"[{_ts()}]     {msg}")


def warn(msg: str) -> None:
    """One-line warning log (always shown, ignores quiet)."""
    _emit(f"[{_ts()}] !!! WARNING: {msg}")
