"""Objectives: the DP key (a lexicographic tuple of linear functions of the additive label vector) and the matching key
on whole-plan Metrics. Primary term first, tie-break second.

label vector: t (latency), e (energy, shifted by a per-run constant), cpu (CPU-busy seconds).
Default objectives: energy, cpu_free; latency and edp are opt-in. edp has a metric key but no DP key: E * t is a product, solved by gfxc.plan.edp.
"""
from __future__ import annotations

import math

from .timeline import Metrics


def _q(x: float) -> float:
    """Quantise to 12 significant digits so that plans whose metric is mathematically equal (e.g. the same wakes in
    different places) compare equal despite floating-point summation order; otherwise a 1e-17 s latency difference
    would decide a lexicographic tie and the DP could prune the plan that wins on the secondary term."""
    if x == 0 or not math.isfinite(x):
        return x
    return round(x, 11 - int(math.floor(math.log10(abs(x)))))


def _wrap(f):
    return lambda *a: tuple(_q(v) for v in f(*a))

# (user): the default set is energy and CPU-free time (every compile plans these); latency and edp
# are opt-in only
OBJECTIVES = ("energy", "cpu_free")
# opt-in objectives: accepted when requested (e.g. --objective latency,energy), never planned by default, unchanged in
# behaviour when requested. edp = energy-delay product E * latency, not a sum over steps: solved by
# gfxc.plan.edp.edp_search (epsilon-constraint over latency), not by a DP / MILP key
EXTRA_OBJECTIVES = ("latency", "edp")
KNOWN_OBJECTIVES = OBJECTIVES + EXTRA_OBJECTIVES

# primary metric per objective, all minimised. cpu_free is scored by CPU-busy seconds, the quantity the objective
# minimises (dp_key / metric_key / the MILP guard row); cpu_free_s = period - CPU busy is a report field only (with
# frames back to back it is latency - CPU busy and can disagree)
PRIMARY = {"latency": "latency_s", "energy": "energy_J", "cpu_free": "cpu_busy_s", "edp": "edp_Js"}


def dp_key(objective: str):
    """Key on (t, e, cpu)."""
    return _wrap(_dp_key(objective))


def _dp_key(objective):
    if objective == "latency":
        return lambda t, e, c: (t, e)
    if objective == "energy":
        return lambda t, e, c: (e, t)
    if objective == "cpu_free":
        return lambda t, e, c: (c, e)
    if objective == "edp":
        raise ValueError("edp (E * latency) has no additive DP key: it is solved by gfxc.plan.edp.edp_search")
    raise ValueError(f"unknown objective {objective!r}; known {KNOWN_OBJECTIVES}")


def metric_key(objective: str):
    return _wrap(_metric_key(objective))


def _metric_key(objective):
    if objective == "latency":
        return lambda m: (m.latency_s, m.energy_J)
    if objective == "energy":
        return lambda m: (m.energy_J, m.latency_s)
    if objective == "cpu_free":
        return lambda m: (m.cpu_busy_s, m.energy_J)
    if objective == "edp":
        return lambda m: (m.edp_Js, m.latency_s)
    raise ValueError(f"unknown objective {objective!r}; known {KNOWN_OBJECTIVES}")


def primary(objective: str, m: Metrics) -> float:
    return getattr(m, PRIMARY[objective])


def worse_than(objective: str, m: Metrics, ref: Metrics, rel_tol: float = 1e-9) -> bool:
    """True if m is strictly worse than ref on the objective's primary metric (rejection test)."""
    a, b = primary(objective, m), primary(objective, ref)
    return a > b + rel_tol * max(abs(a), abs(b), 1e-30)
