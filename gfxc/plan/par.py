"""Parallel evaluation of independent, pure planner work.

The planner's oracle-free searches (the restricted solves of the seeds, _set_plans; the CPU-only references; the rank
siblings) are deterministic functions of their arguments: the same model gives HiGHS the same input, and HiGHS's
node-limited branch and bound is deterministic for a given input (MILP_LIMIT "nodes"). Running them at the
same time in worker threads (scipy's HiGHS call releases the GIL) therefore returns exactly the results of the serial
loop, in the same order; only the wall clock changes. The accuracy-loop searches (shared oracle, cuts, verdict order)
stay serial.

Workers: env GFXC_PLAN_WORKERS (default: min(8, CPUs available to this process); 1 = serial, the behaviour before
). A call from inside a worker runs serially (no nested pools).
"""
from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Iterable, TypeVar

T = TypeVar("T")
R = TypeVar("R")

_local = threading.local()
_lock = threading.Lock()
_pool: list = [None, 0, 0]       # (executor, its worker count, pid that made it: a forked child makes its own)


def workers() -> int:
    """Worker threads for pure planner work: GFXC_PLAN_WORKERS, else min(8, usable CPUs)."""
    v = os.environ.get("GFXC_PLAN_WORKERS", "").strip()
    if v:
        return max(1, int(v))
    try:
        n = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n = os.cpu_count() or 1
    return max(1, min(8, n))


def _executor(n: int) -> ThreadPoolExecutor:
    with _lock:
        if _pool[0] is None or _pool[1] != n or _pool[2] != os.getpid():
            if _pool[0] is not None and _pool[2] == os.getpid():
                _pool[0].shutdown(wait=False)
            _pool[:] = [ThreadPoolExecutor(max_workers=n, thread_name_prefix="gfxc-plan"), n, os.getpid()]
        return _pool[0]


def _run(fn, x):
    _local.inside = True
    try:
        return fn(x)
    finally:
        _local.inside = False


def pmap(fn: Callable[[T], R], items: Iterable[T]) -> list[R]:
    """[fn(x) for x in items], evaluated by worker threads when there is more than one item; same order, same
    results (fn must be a pure function of x); exceptions propagate as in the loop (the first failing item's)."""
    items = list(items)
    n = workers()
    if n <= 1 or len(items) <= 1 or getattr(_local, "inside", False):
        return [fn(x) for x in items]
    ex = _executor(n)
    futs = [ex.submit(_run, fn, x) for x in items]
    return [f.result() for f in futs]
