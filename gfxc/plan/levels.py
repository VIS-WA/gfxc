"""Low-power level choice per objective: gate level per gated interval (gfxc.plan.gating), list-wait level
per GPU step and idle state between frames (gfxc.plan.lowpower), for boards whose runtime has them (RA8P1).

A fully specified plan leaves these choices open; the code generator emits whatever the planner picks, so each
objective's plan runs with the choice that is best for THAT objective (Plan.levels names it; None = energy). Before
every choice minimised energy whatever the objective: latency plans slept in CPU Deep Sleep while waiting for
lists (each wait + t_wake).

The choice is exact for the evaluated accounting:
* every site (gated interval, GPU step with sleeping waits) has a few options, each a change vs the base accounting
  (dt latency, dc CPU busy, de energy inside the frame, pb power over the between-frames gap);
* the plan's metrics for any assignment follow exactly (assemble()): latency, CPU busy and in-frame energy add up,
  memory-active power is charged over the final latency, and the between-frames energy is the cheapest idle state
  over the final gap T - latency (Software Standby only with the GPU gated at level 1 between frames, or with no GPU);
* with the idle state (regime) and the between-frames interval's option fixed, every objective is separable over the
  sites (latency / cpu_free: lexicographic per site; energy (and edp): energy with the time price of the regime), so
  each (between option, regime) pair is solved per
  site and assembled exactly, and the best assembly by the objective's metric key wins. The all-base assignment (the
  search model before) is always a candidate, so the result is never worse than the base accounting.
gfxc.plan.milp models the same options and terms, so the search's model equals this accounting (status "optimal"
is true for the evaluated metrics)."""
from __future__ import annotations

from dataclasses import dataclass, field

from .gating import Interval, Opt, Site, sites as gate_sites

# True while planner.plan runs its level fallback: evaluate() uses the accounting before
# (gfxc.plan.legacy) and the MILP carries no level terms, so the search runs exactly as it did before
LEGACY = [False]


@dataclass
class LevelResult:
    latency_s: float
    cpu_busy_s: float
    e_active_J: float
    e_btw_J: float | None       # None without a frame period
    idle_state: int
    intervals: list = field(default_factory=list)      # gating.Interval, chosen options
    waits: list = field(default_factory=list)          # (level, dt, de) per step
    n_skip: int = 0
    feasible: bool = True


def wait_sites(board, per: list, n: int) -> list[tuple]:
    """Options per step: level 0 (base wait) first, then each wait level (dt = n_wait t_wake, de = dp wait_s +
    n_wait e_wake, dc = n_wait x the level's CPU-awake seconds: board.wait_awake_s at level 0, WaitLevel.c_awake)."""
    from .lowpower import step_waits
    out = []
    a0 = getattr(board, "wait_awake_s", 0.0)
    for w, k in step_waits(per, n):
        o = [Opt(0, 0.0, k * a0, 0.0)]          # CPU-awake seconds of the sleeping waits (busy only)
        if k:
            for L in board.wait_levels:
                dt, de = L.delta(w, k)
                o.append(Opt(L.level, dt, k * L.c_awake, de))
        out.append(tuple(o))
    return out


def _gap_energy(board, G: float, pB: float, btw_level, uses_gpu: bool, lat: float, T: float):
    """(idle state, energy) of the cheapest idle state over the between-frames gap G; pB = power over the gap in the
    base state (p_cpu_sleep + retained memories + GPU powered / gated at a shallow level)."""
    best = (0, pB * G)
    L1 = next((L for L in board.gate_levels if L.level == 1), None)
    for s in board.idle_states:
        if s.gpu_off:
            if uses_gpu:
                if btw_level != 1 or L1 is None:     # Software Standby needs the GPU gated at level 1 there
                    continue
                e = s.energy(G, pB - board.p_cpu_sleep - L1.p_gated)   # its p includes the level-1 gated power
            else:                                   # no GPU: the domain stays on (level-1 state) over the frame
                e = s.energy(G, pB - board.p_cpu_sleep)
                if e is not None and L1 is not None:
                    e += L1.p_gated * lat
        else:
            e = s.energy(G, pB - board.p_cpu_sleep)
        if e is not None and e < best[1] - 1e-15:
            best = (s.state, e)
    return best


def solve(problem, plan, base=None) -> LevelResult | None:
    """The plan's low-power choices for plan.levels (None = energy) and the resulting accounting. base: the base
    accounting from timeline._base (computed here when None). None if the plan is infeasible in the base accounting."""
    from .objectives import metric_key
    from .timeline import _base
    if base is None:
        base = _base(problem, plan, per=True)
        if base is None or base.get("metrics") is not None:
            return None
    b = problem.board
    T = problem.frame_period_s
    n = len(problem.steps)
    tot, pm, p_btw = base["tot"], base["pm"], base["p_btw"]
    obj = plan.levels or "energy"
    gs = gate_sites(problem, plan, pm) if b.gate_levels else []
    ws = wait_sites(b, base["per"], n) if b.wait_levels else [(Opt(0, 0.0, 0.0, 0.0),)] * n
    uses_gpu = plan.between_on or any(plan.gpu_on) or bool(gs)
    sites = [s.opts for s in gs] + list(ws)
    ib = next((k for k, s in enumerate(gs) if s.between), None)
    from .gating import base_level
    bL = base_level(b)
    bl = bL.level if bL is not None else None

    def assemble(pick):
        lat, cpu, e = tot.t, tot.cpu_busy, tot.e
        pb = 0.0
        for o, j in zip(sites, pick):
            x = o[j]
            lat += x.dt; cpu += x.dc; e += x.de; pb += x.pb
        e += pm * lat
        if T is None:
            return lat, cpu, e, None, 0, e, (e / lat if lat > 0 else 0.0)
        if lat > T * (1 + 1e-12):
            return None
        btw_level = sites[ib][pick[ib]].level if ib is not None else None
        idle, eb = _gap_energy(b, T - lat, p_btw + pb, btw_level, uses_gpu, lat, T)
        return lat, cpu, e, eb, idle, e + eb, (e + eb) / T

    def mkey(a):
        from .timeline import Metrics
        return metric_key(obj)(Metrics(True, latency_s=a[0], cpu_busy_s=a[1], e_active_J=a[2], energy_J=a[5],
                                       avg_power_W=a[6]))

    best = None

    def consider(pick):
        nonlocal best
        a = assemble(pick)
        if a is not None:
            k = mkey(a)
            if best is None or k < best[0]:
                best = (k, list(pick), a)

    # the base assignment (gate options at the base level, waits at level 0) first: the result is never worse
    base_pick = []
    for k, o in enumerate(sites):
        j = 0
        if k < len(gs):
            j = next((q for q, x in enumerate(o) if x.level == bl), 0) if bl is not None else 0
        base_pick.append(j)
    consider(base_pick)
    if sites:
        slopes = [0.0] + [s.p - b.p_cpu_sleep for s in b.idle_states]
        L1 = next((L for L in b.gate_levels if L.level == 1), None)
        if L1 is not None:
            slopes += [s.p - b.p_cpu_sleep - L1.p_gated for s in b.idle_states if s.gpu_off]
        bopts = range(len(sites[ib])) if ib is not None else [None]
        for jb in bopts:
            pbb = sites[ib][jb].pb if ib is not None else 0.0
            for sl in (slopes if T is not None else [None]):
                pi = pm - (p_btw + pbb + sl) if T is not None else pm

                def per_site(keyf):
                    pk = []
                    for k, o in enumerate(sites):
                        if k == ib:
                            pk.append(jb)
                        else:
                            pk.append(min(range(len(o)), key=lambda q: keyf(o[q])))
                    return pk
                if obj == "latency":
                    consider(per_site(lambda x: (x.dt, x.de + pi * x.dt)))
                elif obj == "cpu_free":
                    consider(per_site(lambda x: (x.dc, x.de + pi * x.dt)))
                else:
                    consider(per_site(lambda x: (x.de + pi * x.dt, x.dt)))
    if best is None:
        return LevelResult(float("inf"), float("inf"), float("inf"), None, 0, feasible=False)
    pick, a = best[1], best[2]
    ivs = []
    G = (T - a[0]) if T is not None else 0.0
    for s, j in zip(gs, pick):
        x = s.opts[j]
        ivs.append(Interval(s.gate_owner, s.wake_owner, s.slots, s.gap_s + (G if s.between else 0.0), x.level, x.dt,
                            x.de, s.between and a[4] != 0 and any(st.gpu_off and st.state == a[4]
                                                                  for st in b.idle_states), 0.0, x.dc))
    wl = [(o[j].level, o[j].dt, o[j].de) for o, j in zip(sites[len(gs):], pick[len(gs):])]
    return LevelResult(a[0], a[1], a[2], a[3], a[4], ivs, wl, sum(iv.level == 0 for iv in ivs))
