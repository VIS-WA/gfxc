"""Exact search over the ordered step chain (label-setting dynamic programming).

Each step branches over (variant, placement) pairs (placement = memory of the step's working buffers and
output tensor). DP state between steps = (GPU powered?, layout of the live tensor, memory of the live tensor, in-flight GPU seconds,
steps left before that work must be waited for). Each state keeps labels = partial plans with an additive vector
(t, e, cpu, err) and a back-pointer.

Plan-global terms are made additive by an outer enumeration:
* memory sets (A, R), R ⊆ A: A = memories powered during the frame (placements, extra memories, problem I/O),
  R = memories retained between frames (extra memories, placements holding static bytes). Each run restricts
  (variant, placement) options to A/R and charges their power; a plan using (A', R') ⊂ (A, R) is over-charged in run
  (A, R) but charged exactly in run (A', R'), so the minimum (and the top-k, after re-evaluation and
  de-duplication) over runs is exact;
* between-frame GPU power s0 (frames repeat, so the frame starts in s0 and must end in s0);
* frame period T: energy = sum(e) + p_between*(T - latency) = sum(e - p_between*dt) + p_between*T, so each edge
  carries e - p_between*dt and the constant is added at the end.

Pruning inside one state (exact): a label is dropped when at least k other labels have a key <= its key and are no
worse on every constraint dimension (summed error under a budget; latency under a frame period), because the same
suffix extends each of them to a feasible plan at least as good. k-best mode keeps k such labels; Pareto mode keeps
the non-dominated set on (t, e, cpu[, err]).
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from itertools import combinations
from typing import Sequence

from .model import Problem
from .objectives import _q, dp_key, metric_key
from .timeline import (Delta, Metrics, Plan, advance, between_power, evaluate, finish, io_in_delta, io_in_share,
                       mem_active_power, start_state)

_EPS = 1e-12


def _subsets(items, required):
    free = [m for m in items if m not in required]
    for r in range(len(free) + 1):
        for c in combinations(free, r):
            yield tuple(sorted(set(required) | set(c)))


def _unwind(back):
    out = []
    while back is not None:
        back, step = back
        out.append(step)
    out.reverse()
    return out


def _prune_kbest(labs, key, k, use_err, use_t):
    labs.sort(key=lambda L: key(L[0], L[1], L[2]))
    if not (use_err or use_t):
        return labs[:k]
    kept = []
    for L in labs:
        cnt = 0
        for K in kept:
            if (not use_err or K[3] <= L[3]) and (not use_t or K[0] <= L[0]):
                cnt += 1
                if cnt >= k:
                    break
        if cnt < k:
            kept.append(L)
    return kept


def _nondominated(items, vec):
    """Items whose vec (minimise every component) is not dominated (<= in all) by an earlier-sorted item; equal
    vectors keep the first. 3-D: after sorting, dominance only needs the last two components, answered by a 2-D
    staircase (sorted by component 2, component 3 strictly decreasing) in O(log n) per item. Other sizes: pairwise."""
    items = sorted(items, key=vec)
    if not items:
        return items
    if len(vec(items[0])) != 3:
        out, vs = [], []
        for it in items:
            v = vec(it)
            if any(all(a <= b for a, b in zip(w, v)) for w in vs):
                continue
            out.append(it)
            vs.append(v)
        return out
    out, se, sc = [], [], []  # staircase: se ascending, sc strictly descending
    for it in items:
        _, e, c = vec(it)
        k = bisect_right(se, e) - 1
        if k >= 0 and sc[k] <= c:
            continue  # an earlier item has t <= , e <= and c <=
        out.append(it)
        # insert (e, c); drop staircase points it dominates in (e, c): e' >= e and c' >= c
        k2 = bisect_left(se, e)
        k3 = k2
        while k3 < len(se) and sc[k3] >= c:
            k3 += 1
        se[k2:k3] = [e]
        sc[k2:k3] = [c]
    return out


def _prune_pareto(labs, use_err):
    dims = (lambda L: (L[0], L[1], L[2], L[3])) if use_err else (lambda L: (L[0], L[1], L[2]))
    return _nondominated(labs, dims)


def pareto_vec(with_err: bool):
    """Pareto coordinates of a (plan, metrics) item, quantised like the objective keys so that mathematically equal
    vectors (different summation order) count as equal."""
    if with_err:
        return lambda pm: (_q(pm[1].latency_s), _q(pm[1].energy_J), _q(pm[1].cpu_busy_s), _q(pm[1].err_sum))
    return lambda pm: (_q(pm[1].latency_s), _q(pm[1].energy_J), _q(pm[1].cpu_busy_s))


def pareto_filter(items, vec):
    """Non-dominated items by vec(item) (minimise every component); equal vectors keep the first."""
    return _nondominated(items, vec)


def search(problem: Problem, allowed: Sequence[Sequence[int]] | None = None, *, objective: str = "energy",
           k: int = 1, err_budget: float | None = None, pareto: bool = False,
           stats: dict | None = None, t_cap: float | None = None) -> list[tuple[Plan, Metrics]]:
    """Top-k plans for `objective` (or the Pareto set on latency/energy/CPU-busy[/error]) over variants `allowed`.
    t_cap: latency upper bound (s), a pure constraint (the epsilon row of gfxc.plan.edp); unlike the frame period it
    adds no between-frame idle energy.

    Returns [(plan, metrics)] sorted by the objective's metric key (Pareto: by latency), metrics from evaluate().
    """
    if problem.edges is not None or problem.board.mem_capacity:
        raise ValueError("chain DP handles chains without bank capacity; use milp.milp_search (explicit edges/DAG "
                         "or mem_capacity)")
    n = len(problem.steps)
    if allowed is None:
        allowed = [list(range(len(s.variants))) for s in problem.steps]
    allowed = [list(a) for a in allowed]
    if any(not a for a in allowed):
        return []
    T = problem.frame_period_s
    use_err = err_budget is not None
    use_t = T is not None
    cap = min(x for x in (T, t_cap) if x is not None) if (use_t or t_cap is not None) else None
    key = dp_key(objective)
    b = problem.board

    # options per step: (variant, placement, resolved variant)
    opts = [[(j, mem, problem.steps[i].variants[j].at(mem)) for j in allowed[i]
             for mem in problem.steps[i].variants[j].placements] for i in range(n)]
    required = {problem.input_memory, problem.output_memory} - {None}
    act_all = {m for o in opts for (_, _, rv) in o for m in rv.memories} | required
    ret_all = {m for o in opts for (_, _, rv) in o for m in rv.retained}
    mems = sorted(act_all - {None})

    cands: dict = {}
    n_labels = 0
    runs = [(A, R) for A in _subsets(mems, required) for R in _subsets(sorted(ret_all & set(A)), ())]
    for A, R in runs:
        As, Rs = set(A), set(R)
        opts_M = [[o for o in opts[i] if set(o[2].memories) <= As and set(o[2].retained) <= Rs] for i in range(n)]
        if any(not o for o in opts_M):
            continue
        present_a = {m for o in opts_M for (_, _, rv) in o for m in rv.memories} | required
        present_r = {m for o in opts_M for (_, _, rv) in o for m in rv.retained}
        if not (As <= present_a and Rs <= present_r):  # covered by a smaller (A, R)
            continue
        p_act = mem_active_power(problem, A)
        p_int = b.idle_interaction(A)     # memory x GPU-idle interaction, per second of GPU idle with the CPU running
        for s0 in (False, True):
            p_btw = between_power(problem, R, s0) if use_t else 0.0
            w = p_act - p_btw  # per-second adjustment folded into every edge
            d0 = io_in_delta(problem, s0)        # run_io: the run() input copy before step 0
            labels = {start_state(problem, s0): [(d0.t, d0.e + w * d0.t + p_int * d0.gpu_idle, d0.cpu_busy, 0.0, None)]}
            for i in range(n):
                nxt: dict = {}
                for st, labs in labels.items():
                    for j, mem, v in opts_M[i]:
                        # follow-up: a step-0 option outside input_memory takes the input straight from the
                        # caller (a chain's graph inputs are read by step 0 only): its part of the copy is not made
                        sh = io_in_share(problem, False, lambda r, v=v: v.memory if r == 0 else None) if i == 0 \
                            else 1.0
                        if sh != 1.0:
                            ds = io_in_delta(problem, s0, share=sh) if sh > 0 else Delta()
                            labs_v = [(ds.t, ds.e + w * ds.t + p_int * ds.gpu_idle, ds.cpu_busy, 0.0, None)]
                        else:
                            labs_v = labs
                        for on in ((True,) if v.uses_gpu else (False, True)):
                            res = advance(problem, st, i, j, on, mem)
                            if res is None:
                                continue
                            st2, d = res
                            de = d.e + w * d.t + p_int * d.gpu_idle
                            bucket = nxt.setdefault(st2, [])
                            for (t, e, c, er, back) in labs_v:
                                t2, er2 = t + d.t, er + d.err
                                if cap is not None and t2 > cap * (1 + _EPS):
                                    continue
                                if use_err and er2 > err_budget + _EPS:
                                    continue
                                bucket.append((t2, e + de, c + d.cpu_busy, er2, (back, (j, on, mem))))
                labels = {}
                for st2, labs in nxt.items():
                    if not labs:
                        continue
                    labels[st2] = (_prune_pareto(labs, use_err) if pareto
                                   else _prune_kbest(labs, key, k, use_err, cap is not None))
                    n_labels += len(labels[st2])
                if not labels:
                    break
            else:
                for st, labs in labels.items():
                    d = finish(problem, st, s0)
                    if d is None:
                        continue
                    for (t, e, c, er, back) in labs:
                        t2 = t + d.t
                        if cap is not None and t2 > cap * (1 + _EPS):
                            continue
                        steps = _unwind(back)
                        # keep a plan only from the run whose memory sets are its own: there the label vector is
                        # exact; in a larger run it is over-charged, and if it was pruned in its own run it is
                        # dominated by (or not among the k best) plans that survive there
                        rvs = [problem.steps[i].variants[j].at(mm) for i, (j, _, mm) in enumerate(steps)]
                        act = {x for rv in rvs for x in rv.memories} | required
                        ret = {x for rv in rvs for x in rv.retained}
                        if act != As or ret != Rs:
                            continue
                        plan = Plan(tuple(j for j, _, _ in steps), tuple(on for _, on, _ in steps), s0,
                                    tuple(mm for _, _, mm in steps))
                        en = e + d.e + w * d.t + p_int * d.gpu_idle + (p_btw * T if use_t else 0.0)
                        lite = Metrics(True, latency_s=t2, energy_J=en, avg_power_W=en / (T if use_t else t2),
                                       cpu_busy_s=c + d.cpu_busy, err_sum=er + d.err)
                        cands[plan.ident()] = (plan, lite)
    if stats is not None:
        stats["labels"] = n_labels
        stats["candidates"] = len(cands)
    items = list(cands.values())
    if pareto:
        keep = pareto_filter(items, pareto_vec(use_err))
    else:
        mk = metric_key(objective)
        items.sort(key=lambda pm: mk(pm[1]))
        keep = items[:k]
    out = []
    for p, _ in keep:  # full metrics from the reference evaluator (the label vector already ranked them exactly)
        m = evaluate(problem, p)
        if m.feasible and not (use_err and m.err_sum > err_budget + _EPS):
            out.append((p, m))
    return out
