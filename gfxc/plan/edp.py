"""Energy-delay product objective (opt-in "edp"): minimise energy_J * latency_s of one frame.

E * t is a product of two sums over the steps, so neither the DP (no additive label key) nor the MILP (bilinear) can
minimise it directly. It is solved by the epsilon-constraint method over latency:

  t_min = min latency                                   (one latency solve: the bound's denominator)
  tau = none
  repeat: (E, t) = min energy subject to latency <= tau  (one energy solve with a latency cap row, t_cap)
          record the plan (re-evaluated with the edp low-power level choice)
          stop if E * t_min >= best E*t so far           (every plan not yet seen has energy >= E, latency >= t_min)
          tau = just below t

Each solve returns a point of the (latency, energy) Pareto front, walked from the slowest / least-energy plan
towards the fastest; E * t is increasing in both, so its minimum is on that front and top-1 is exact (the bound
usually stops the walk long before the fastest plan). A Dinkelbach-style iteration on E + lam * t with lam = E / t
of the last plan is not exact here: E * t along the front can have several local minima, and the iteration stops
at the first fixed point (from the least-energy plan (10, 1), front (4, 2), (2, 4.5), (1, 6): lam = 0.1 keeps
(10, 1), E * t 10, while (1, 6) has 6). Ranks 2..k are the next visited front points by E * t (best-effort: a plan
off the front can rank second).

With a frame period, energy_J includes the idle energy up to the period, as for every other objective.
"""
from __future__ import annotations

from typing import Sequence

from .model import Problem
from .objectives import metric_key
from .timeline import Metrics, Plan, evaluate

# next latency cap: below the last front point's latency by TAU_REL (relative). Front points closer than this in
# latency are not separated (their E * t differ by < TAU_REL relative). The step is at the MILP's feasibility
# tolerance (HiGHS mip_feasibility_tolerance 1e-6 on the scaled latency row), so a solve can return the same plan
# over its cap: the step then widens tenfold (up to 1e-3, then the walk stops unproven, hit "cap_tolerance").
TAU_REL = 1e-6
# run limit of one walk: front points visited (one energy solve each). A front has at most one point per distinct
# latency, and the bound stops the walk early (Apollo4 Plus bounded eval-zoo compiles of the gaze, pd, vww and yolov5n
# pipelines: at most 16 points per walk), so this only caps degenerate fronts: the walk then stops with status
# best_found, hit "point_limit" and the bound below. A pure walk (no accuracy oracle) has no other run limit; with
# the oracle the planner's `work` (candidates, deadline) covers the whole walk.
MAX_POINTS = 256
# chord bound (MILP only, boards without low-power levels): once the walk has visited CHORD_AFTER front points
# (then every CHORD_EVERY), one extra solve tries to prove that no plan left under the cap beats the best E * t. On
# [t_min, t_i] (t_i the last point's latency) the chord L(t) of h(t) = best / t lies above h (h is convex), so if
# every plan under the cap has E >= L(t), i.e. min(E + w t) >= best / t_min + w t_min with w = -slope(L) > 0, then
# E * t >= best for all of them: top-1 is proven and the walk stops. The solve drops the accuracy cuts, guards and the
# error budget (a superset of the walk's plans, so the proof stays valid) and accepts the HiGHS dual bound when a
# limit stops it. Walks that end within CHORD_AFTER points are unchanged (and so are their ranks 2..k). Needed when
# many front points lie within (t_i / t_min - 1) of the best energy: SSRAM-gated plans that differ by one closed
# power gap (YOLOv5n Apollo4: 20+ points, the work limit, without it).
CHORD_AFTER = 8
CHORD_EVERY = 4
CHORD_TOL = 1e-6


def _chord_proof(problem: Problem, allowed, gate: bool, tau: float, t_min: float, t_i: float, best: float) -> bool:
    """True if no plan with latency <= tau has energy * latency < best * (1 - CHORD_TOL) (see CHORD_AFTER)."""
    from .milp import _build
    from .timeline import has_levels
    if has_levels(problem.board) or not (0.0 < t_min < t_i) or not (best < float("inf")):
        return False
    al = allowed if allowed is not None else [list(range(len(st.variants))) for st in problem.steps]
    bt = _build(problem, al, None, None, tau, gate=gate and bool(problem.board.mem_gate))
    if bt is None:
        return True                                    # no plan under the cap
    w = (best / t_min - best / t_i) / (t_i - t_min)    # -slope of the chord, > 0
    c = best / t_min + w * t_min
    xs = bt.m.solve([(bt.E, 1.0), (bt.T, w * bt.es / bt.ts)], proof=False)
    st = bt.m.last_status
    if st == 2:
        return True                                    # infeasible: no plan under the cap
    if st == 0 and xs is not None:
        v = xs[bt.E] / bt.es + w * xs[bt.T] / bt.ts
        if bt.m.last_bound is not None:
            v = min(v, bt.m.last_bound / bt.es)
    elif bt.m.last_bound is not None:
        v = bt.m.last_bound / bt.es                    # a limit stopped it: its dual bound is still a lower bound
    else:
        return False
    return v >= c * (1 - CHORD_TOL)


def edp_search(problem: Problem, allowed: Sequence[Sequence[int]] | None = None, *, solver: str = "milp", k: int = 1,
               err_budget: float | None = None, guard: dict | None = None, accuracy_check=None,
               stats: dict | None = None, work=None, gate: bool = False) -> list[tuple[Plan, Metrics]]:
    """Top-k plans by energy-delay product (top-1 exact under the model, ranks 2..k best-effort).

    solver "milp" or "dp". guard ({objective: CPU-only Metrics}, MILP only): the linear the other
    objectives are kept in every inner solve; the edp guard itself (E * t <= ref, not linear) is left to the
    planner's post-filter. accuracy_check (MILP only): every inner energy solve returns the best plan the oracle
    accepts under its cap; one `work` (milp.Work) run limit covers the whole walk.
    stats (filled): status "optimal" | "best_found", bound (lower bound on E * t of every plan not returned, J*s),
    hit (why a best_found walk stopped: the inner search's limit or the shared `work`'s, "point_limit" = MAX_POINTS
    front points, "cap_tolerance" = the solver kept returning plans over the latency cap), points (front points
    visited), solves, candidates, accuracy_rejections, topk_proven."""
    if solver not in ("milp", "dp"):
        raise ValueError(f"edp_search: solver must be milp or dp, not {solver!r}")
    inner_guard = {o: r for o, r in (guard or {}).items() if o != "edp"} or None
    mk = metric_key("edp")
    if solver == "milp":
        from .milp import AccuracyOracle, Work, milp_search
        work = work if work is not None else Work()
        orc = accuracy_check
        if orc is not None and not isinstance(orc, AccuracyOracle):
            orc = AccuracyOracle(accuracy_check, problem, screen=False)
        r0 = len(orc.rejected) if orc is not None else 0
        c0, s0 = work.candidates, work.solves

        def solve(objective, cap, oracle):
            st: dict = {}
            res = milp_search(problem, allowed, objective=objective, k=1, err_budget=err_budget,
                              guard=inner_guard, accuracy_check=oracle, stats=st, work=work, t_cap=cap, gate=gate)
            return res, st
    else:
        from .dp import search
        orc, work = None, None
        n_solves = [0]

        def solve(objective, cap, oracle):
            n_solves[0] += 1
            return search(problem, allowed, objective=objective, k=1, err_budget=err_budget, t_cap=cap), {}

    # bound denominator: the fastest plan over every plan (no oracle, no guard: a valid lower bound on the latency
    # of every candidate)
    fast, fst = solve("latency", None, None)
    if not fast:
        _fill(stats, "optimal", None, True, None, 0, work, solver, orc, locals())
        return []
    # lower bound on the latency of every plan: the latency optimum, or the stopped solve's own bound (its plan's
    # latency is then only an upper bound)
    t_min = fast[0][1].latency_s if fst.get("status", "optimal") == "optimal" else (fst.get("bound") or 0.0)

    seen: dict = {}
    best = float("inf")
    tau = None
    proven = fst.get("status", "optimal") == "optimal"
    e_lb = None             # lower bound on the energy of every plan not visited (under the current cap)
    e_last = None           # energy of the last proven front point: a lower bound under every later (tighter) cap
    hit = None              # why an unproven walk stopped (stats "hit"), when not the inner search's / work's limit
    points = 0
    chord = None            # front point after which the chord bound proved top-1 (None: not used)
    step = None
    while True:             # ends: each pass visits a point, or widens the cap step (at most 3 times per point)
        if points >= MAX_POINTS:
            proven, e_lb, hit = False, e_last, "point_limit"
            break
        if work is not None and orc is not None and work.exhausted():
            proven, e_lb = False, e_last        # every earlier solve was proven (an unproven one ends the walk)
            break
        res, st = solve("energy", tau, orc)
        inner_ok = st.get("status", "optimal") == "optimal"
        if not inner_ok:
            proven = False
            e_lb = st.get("bound")              # SI energy bound of the plans the stopped search did not examine
        if not res:
            if proven:
                e_lb = float("inf")             # no plan under the cap: the front is exhausted
            break
        p, m = res[0]
        # the solve's own latency of the plan (MILP: with the low-power levels it chose under the cap; evaluate()
        # re-chooses the levels for minimum energy, which can be slower than the cap on boards with gate / wait
        # levels); the cap and the next tau follow this one
        t_p = (st.get("t_model") or {}).get(p.ident(), m.latency_s)
        if tau is not None and t_p > tau * (1 + 1e-12):     # within the solver tolerance of the cap
            step = (step or TAU_REL) * 10
            if step > 1e-3:
                proven, e_lb, hit = False, e_last, "cap_tolerance"
                break
            tau = tau * (1 - step)
            continue
        step = None
        points += 1
        # the plan runs with the edp low-power level choice (gfxc.plan.levels ranks the level options by E * t, so
        # it is no worse than the energy choice the solve priced it with)
        pe = p.with_levels("edp")
        me = evaluate(problem, pe)
        if me.feasible:
            seen[pe.ident()] = (pe, me)
            best = min(best, me.edp_Js)
        if not proven:
            if inner_ok:                        # only the latency solve was unproven: this energy is the minimum
                e_lb = m.energy_J
            break
        if m.energy_J * t_min >= best:          # nothing left can beat the best: done
            e_lb = m.energy_J
            break
        e_last = m.energy_J
        nxt = t_p * (1 - TAU_REL)
        if tau is not None and nxt >= tau:      # the cap must strictly tighten (tolerance guard)
            nxt = tau * (1 - TAU_REL)
        tau = nxt
        if solver == "milp" and points >= CHORD_AFTER and (points - CHORD_AFTER) % CHORD_EVERY == 0 \
                and _chord_proof(problem, allowed, gate, tau, t_min, t_p, best):
            e_lb, chord = float("inf"), points  # proven: no plan under the cap beats best
            break
    out = sorted(seen.values(), key=lambda pm: mk(pm[1]))[:k]
    bound = None
    if out:
        if proven:
            bound = mk(out[0][1])[0]
        elif e_lb is not None:
            bound = min(mk(out[0][1])[0], e_lb * t_min)
    _fill(stats, "optimal" if proven else "best_found", bound, proven and k == 1, hit, points, work, solver, orc,
          locals())
    if stats is not None:
        stats["accepted_plans"] = list(seen.values())     # archive: every visited front point (verified)
    return out


def _fill(stats, status, bound, topk, hit, points, work, solver, orc, loc):
    if stats is None:
        return
    if solver == "milp":
        stats.update(status=status, bound=bound, topk_proven=topk,
                     hit=None if status == "optimal" else (work.hit or hit),
                     points=points, candidates=work.candidates - loc["c0"], solves=work.solves - loc["s0"],
                     accuracy_rejections=(len(orc.rejected) - loc["r0"]) if orc is not None else 0,
                     rejected_plans=orc.rejected[loc["r0"]:] if orc is not None else [], first_plan=None,
                     shared_cuts=0)
    else:
        stats.update(status=status, bound=bound, topk_proven=topk, hit=hit, points=points,
                     solves=loc["n_solves"][0])
