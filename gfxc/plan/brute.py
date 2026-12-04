"""Brute-force enumerator: ground truth for the DP on small chains.

power="full": every variant assignment x every placement x every GPU power value for every step that does not need the GPU x both
between-frame states. Exponential; use for <= ~8 steps.
power="runs": all non-GPU steps in a maximal run between GPU steps share one power value. Without in-flight (async)
GPU work this loses no optimum (gating later in a run only adds idle time; waking early only adds idle time), so it
gives the true top-1 for longer chains; it does not enumerate dominated plans, so compare top-1 only.
"""
from __future__ import annotations

from itertools import product
from typing import Sequence

from .dp import pareto_filter, pareto_vec
from .model import Problem
from .objectives import metric_key
from .timeline import Metrics, Plan, evaluate


def _power_vectors(problem: Problem, choice, mode: str):
    n = len(choice)
    need = [problem.steps[i].variants[choice[i]].uses_gpu for i in range(n)]
    if mode == "full":
        opts = [(True,) if need[i] else (False, True) for i in range(n)]
        yield from product(*opts)
        return
    runs, i = [], 0
    while i < n:
        if need[i]:
            i += 1
            continue
        j = i
        while j < n and not need[j]:
            j += 1
        runs.append((i, j))
        i = j
    for vals in product((False, True), repeat=len(runs)):
        vec = list(need)
        for (a, z), val in zip(runs, vals):
            for q in range(a, z):
                vec[q] = val
        yield tuple(vec)


def enumerate_plans(problem: Problem, allowed: Sequence[Sequence[int]] | None = None, *, power: str = "full",
                    err_budget: float | None = None, levels: str | None = None) -> list[tuple[Plan, Metrics]]:
    """levels: Plan.levels of the enumerated plans (whose low-power choice evaluate() applies)."""
    if allowed is None:
        allowed = [range(len(s.variants)) for s in problem.steps]
    out = []
    for choice in product(*allowed):
        places = product(*[problem.steps[i].variants[j].placements for i, j in enumerate(choice)])
        for mem in places:
          for vec in _power_vectors(problem, choice, power):
            for s0 in (False, True):
              for gt in ((False, True) if problem.board.mem_gate else (False,)):   # gated plans
                p = Plan(tuple(choice), vec, s0, tuple(mem), levels, gt)
                m = evaluate(problem, p)
                if not m.feasible:
                    continue
                if err_budget is not None and m.err_sum > err_budget + 1e-12:
                    continue
                out.append((p, m))
    return out


def topk(items, objective: str, k: int):
    mk = metric_key(objective)
    return sorted(items, key=lambda pm: mk(pm[1]))[:k]


def pareto(items, with_err: bool = False):
    return pareto_filter(items, pareto_vec(with_err))
