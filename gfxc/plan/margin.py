"""Cost-model margin for plans whose gain rests on extrapolated costs.

The cost table measures CPU kernels and the engine variants' CPU stages (pack, combine, plane conversions) at a set
of shapes; other shapes are extrapolated (nearest row scaled, the fallback fit, or another op's row as proxy).
A plan that differs from the CPU-only plan on a step whose cost (in either plan) is extrapolated has a predicted gain
that is only as good as that extrapolation: board runs showed such plans slower or costlier than CPU-only (Apollo4
vww2 energy, RA8P1 vww2 latency). Such a plan is chosen only if its predicted gain on the objective's primary metric
exceeds the margin; plans whose differing steps are all measured keep the plain rule (any gain).

Problem.margin selects the rule:
* "kind" (default since, env GFXC_MARGIN=kind): the margin is the error of the plan's own estimated parts.
  Every estimated part carries its kind's leave-one-out error (CPU kernel kinds: the table's fallback record; engine
  stages: leave-one-out over the stage's rows), so a variant has est_err_s = sum over its estimated parts of error x
  seconds. Over the steps where the plans differ, U = sum of est_err_s of both sides; the gain must exceed U as a
  fraction of the CPU-only value of the primary metric (energy: U x the variant's CPU power; power with frames back to
  back: the energy and the latency fractions added).
* "table" (GFXC_MARGIN=table): one fraction (Problem.min_gain, the table's mean CPU-kernel fallback error),
  steps flagged Variant.estimated (CPU kernels only).
* "fixed" (an explicit --min-gain / GFXC_MIN_GAIN): Problem.min_gain as one fraction, steps with any estimated part.
"""
from __future__ import annotations

from .model import Problem
from .objectives import primary
from .timeline import Metrics, Plan


def _differing(problem: Problem, plan: Plan, ref: Plan):
    for i, (j, r) in enumerate(zip(plan.choices, ref.choices)):
        mp, mr = plan.placement(problem, i), ref.placement(problem, i)
        if (j, mp) != (r, mr):
            yield i, problem.steps[i].variants[j].at(mp), problem.steps[i].variants[r].at(mr)


def extrapolated_steps(problem: Problem, plan: Plan, ref: Plan) -> list[int]:
    """Steps where plan and ref differ (variant or placement) and either side's cost is estimated (the parts the
    problem's margin rule counts: Variant.estimated for "table", est_err_s > 0 otherwise)."""
    if problem.margin == "table":
        return [i for i, vp, vr in _differing(problem, plan, ref) if vp.estimated or vr.estimated]
    return [i for i, vp, vr in _differing(problem, plan, ref) if vp.est_err_s > 0 or vr.est_err_s > 0]


def gain(objective: str, m: Metrics, ref: Metrics) -> float:
    """Predicted saving of m over ref on the objective's primary metric, as a fraction of ref (0 if ref is 0)."""
    b = primary(objective, ref)
    return (b - primary(objective, m)) / b if b else 0.0


def required(problem: Problem, objective: str, plan: Plan, ref: Plan, ref_m: Metrics) -> float:
    """Margin "kind": the propagated cost-model error of the differing steps' estimated parts as a fraction of the
    CPU-only value of the objective's primary metric."""
    b = problem.board
    u_t = u_e = 0.0
    # at a fixed frame period a time error moves energy between the active state and the sleep floor
    rel = b.p_cpu_sleep if (b.margin_frame_relative and problem.frame_period_s is not None) else 0.0
    for _, vp, vr in _differing(problem, plan, ref):
        for v in (vp, vr):
            if v.est_err_s > 0:
                u_t += v.est_err_s
                u_e += v.est_err_s * max(0.0, (v.p_cpu_active if v.p_cpu_active is not None else b.p_cpu_active) - rel)
    if u_t <= 0:
        return 0.0
    frac = lambda u, x: u / x if x > 0 else float("inf")         # noqa: E731
    if objective == "latency":
        return frac(u_t, ref_m.latency_s)
    if objective == "cpu_free":
        return frac(u_t, ref_m.cpu_busy_s)
    if objective == "energy":
        return frac(u_e, ref_m.energy_J)
    if objective == "edp":      # E * t: relative errors of the factors add (first order)
        return frac(u_e, ref_m.energy_J) + frac(u_t, ref_m.latency_s)
    raise ValueError(f"unknown objective {objective!r}")


POWER_OBJECTIVES = ("energy", "edp")


def power_steps(problem: Problem, objective: str, plan: Plan, ref: Plan) -> list[int]:
    """: for the energy objectives, the steps where plan and ref differ and either side has parts priced
    with a proxy power class (Variant.e_unc_J > 0; only boards whose energy profile has class bounds, STM32N6)."""
    if objective not in POWER_OBJECTIVES:
        return []
    return [i for i, vp, vr in _differing(problem, plan, ref) if vp.e_unc_J > 0 or vr.e_unc_J > 0]


def power_required(problem: Problem, objective: str, plan: Plan, ref: Plan, ref_m: Metrics) -> float:
    """: the power-class spread of the differing steps (Variant.e_unc_J of both sides: the energy between
    the low and high bounds of the proxy classes) as a fraction of the reference's frame energy (edp: the energy
    factor's relative error)."""
    u = sum(vp.e_unc_J + vr.e_unc_J for _, vp, vr in _differing(problem, plan, ref))
    return u / ref_m.energy_J if ref_m.energy_J > 0 else float("inf")


def floor_required(problem: Problem, objective: str, m: Metrics, ref_m: Metrics) -> float:
    """(sleep runtime): the measured sleep floor's half spread (BoardModel.p_sleep_unc) over the difference in
    the two plans' time at the floor (engine waits and, with a frame period, the gap to it: frame time minus CPU-busy
    time), as a fraction of the reference's frame energy; 0 on boards without it and for the time objectives."""
    u = problem.board.p_sleep_unc
    if u <= 0 or objective not in POWER_OBJECTIVES or ref_m.energy_J <= 0:
        return 0.0
    T = problem.frame_period_s
    fl = lambda x: (T if T is not None else x.latency_s) - x.cpu_busy_s       # noqa: E731
    return u * abs(fl(m) - fl(ref_m)) / ref_m.energy_J


def check(problem: Problem, objective: str, plan: Plan, m: Metrics, ref: Plan, ref_m: Metrics) -> tuple[bool, dict]:
    """(passes, info): passes unless the plan's gain over ref depends on estimated costs and does not exceed the
    margin (info: gain, required margin, the steps it rests on). for energy / edp, a gain that rests on parts
    priced with proxy power classes must also exceed their spread (power_required, added to the cost margin)."""
    if problem.min_gain <= 0:
        return True, {}
    steps = extrapolated_steps(problem, plan, ref)
    g = gain(objective, m, ref_m)
    need = required(problem, objective, plan, ref, ref_m) if problem.margin == "kind" else problem.min_gain
    psteps = power_steps(problem, objective, plan, ref)
    need_f = floor_required(problem, objective, m, ref_m) if plan.choices != ref.choices else 0.0
    if psteps or need_f > 0:
        need_p = (power_required(problem, objective, plan, ref, ref_m) if psteps else 0.0) + need_f
        tot = (need if steps else 0.0) + need_p
        names = [problem.steps[i].name for i in sorted(set(steps) | set(psteps))]
        return g > tot, {"gain": g, "min_gain": tot, "margin": problem.margin + "+power", "cost_margin": need if steps
                         else 0.0, "power_margin": need_p, "extrapolated_steps": names,
                         "power_steps": [problem.steps[i].name for i in psteps],
                         **({"floor_margin": need_f} if need_f > 0 else {})}
    ok = not steps or g > need
    return ok, {"gain": g, "min_gain": need, "margin": problem.margin,
                "extrapolated_steps": [problem.steps[i].name for i in steps]}
