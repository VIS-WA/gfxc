"""Gate level per gated interval (boards whose runtime gates the GPU at several depths: RA8P1 D/AVE).

The base accounting (timeline._run_chain/_run_dag, the DP) costs every gate+wake pair with the board's base parameters
(the deepest level, whose gated power is the floor). For a fully specified plan the gated intervals are known: each
is a maximal circular run of GPU-gated slots (steps with gpu_on False, plus the between-frames slot when the GPU is
gated between frames; a run that crosses the frame edge is one interval). sites() lists every interval with its
options vs the base accounting: level 0 = no gate (the GPU idles powered over the gap; exact: the plan with those
slots powered), and every gate level L (its transition pair instead of the base pair, plus its gated power over the
in-frame gap; over the between-frames gap its gated power is a power term `pb` priced at the final gap length).
Which option an interval runs with is chosen per objective by gfxc.plan.levels (before: least energy for
every objective); nothing is hard-coded, the choice follows from the profile values. The gap is the time the GPU is
really off inside the frame (slots plus the neighbouring GPU steps' pre/post work), from the base per-step times;
sub-step placement of the gate and the wake is not modelled (their offsets inside a step are the GPU step's post /
pre work, well below the break-even gaps). The search (milp) models the same options exactly.
evaluate() adds the chosen option's time and energy vs the base, and the code generator emits the level at each gate
(plan_to_dict rows gate_level)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Opt:
    """One low-power option of a site vs the base accounting: seconds of latency, seconds of CPU busy, joules inside
    the frame, and pb = power over the between-frames gap (W, charged on the final gap)."""
    level: int
    dt: float
    dc: float
    de: float
    pb: float = 0.0


@dataclass(frozen=True)
class Site:
    gate_owner: object        # step index whose end gates the GPU, or "between" (the gate at the frame start)
    wake_owner: object        # step index woken before it, or "between" (woken for the next frame / by init)
    slots: tuple              # gated slots: step indices and/or "between"
    gap_s: float              # in-frame seconds the GPU is off (excl. the between-frames gap)
    opts: tuple               # Opt per option: level 0 first, then the board's gate levels

    @property
    def between(self) -> bool:
        return "between" in self.slots


@dataclass(frozen=True)
class Interval:
    gate_owner: object
    wake_owner: object
    slots: tuple
    gated_s: float            # seconds the GPU is off: in-frame gap + the between-frames gap if the interval has it
    level: int
    d_t: float                # seconds vs the base parameters
    d_e: float                # joules inside the frame vs the base accounting
    standby: bool = False     # the between-frames gap sleeps in Software Standby: gate level 1 is required
    standby_corr: float = 0.0  # kept for compatibility (the standby energy is computed in gfxc.plan.levels)
    d_c: float = 0.0          # CPU-busy seconds vs the base accounting


def _raw(problem):
    """The base accounting of the problem: no gate / wait levels, no idle states (same frame period)."""
    from dataclasses import replace
    return replace(problem, board=replace(problem.board, gate_levels=(), wait_levels=(), idle_states=()))


def _ref(problem):
    """The reference the low-power options are measured against: the base accounting (_raw) without the frame period.
    The options are differences of two evaluations of the same plan; the frame period is applied once to the
    assembled result (gfxc.plan.levels.solve). F3: with the period kept here, a plan whose base-level latency
    misses it evaluated as infeasible (metrics inf), so an option's delta became -inf (a plan reported feasible with
    energy / power / CPU busy -inf, written to plans.json) or inf (a plan that meets the period at another level
    refused)."""
    from dataclasses import replace
    return replace(_raw(problem), frame_period_s=None)


def base_level(board):
    """The GateLevel whose parameters are the board's base ones (the deepest, p_gated 0), or None."""
    for L in board.gate_levels:
        if (abs(L.wake_s - board.gpu_wake_s) <= 1e-15 and abs(L.gate_s - board.gpu_gate_s) <= 1e-15
                and abs(L.wake_cost - board.gpu_wake_cost) <= 1e-18 and abs(L.gate_cost - board.gpu_gate_cost) <= 1e-18
                and L.p_gated == 0.0):
            return L
    return None


def sites(problem, plan, pm: float | None = None) -> list[Site]:
    b = problem.board
    if not b.gate_levels:
        return []
    from .timeline import Plan, evaluate
    n = len(plan.gpu_on)
    slots = [(plan.gpu_on[i], i) for i in range(n)] + [(plan.between_on, "between")]
    if all(not on for on, _ in slots) or all(on for on, _ in slots):
        return []
    m = len(slots)
    first_on = next(k for k in range(m) if slots[k][0])
    base_pair = (b.gpu_wake_s + b.gpu_gate_s) * b.p_cpu_active + b.gpu_wake_cost + b.gpu_gate_cost
    base_s = b.gpu_wake_s + b.gpu_gate_s
    raw = _ref(problem)
    m0 = evaluate(raw, plan)
    if pm is None:                  # memory-active power of the plan (charged on the final latency by levels)
        from .timeline import _base
        bb = _base(problem, plan)
        pm = bb["pm"] if bb["metrics"] is None else 0.0

    def level0(run):
        """No gate over the interval: the plan with its slots powered, exact (base accounting, no transitions).
        -> (Opt level 0 without the between term, in-frame GPU-off seconds)."""
        on = list(plan.gpu_on)
        for w in run:
            if w != "between":
                on[w] = True
        btw = plan.between_on or "between" in run
        m1 = evaluate(raw, Plan(plan.choices, tuple(on), btw, plan.mem))
        if not m1.feasible:          # deadline-free reference: only a structural failure; never pick it
            return Opt(0, float("inf"), float("inf"), float("inf")), m1.gpu_idle_on_s - m0.gpu_idle_on_s
        dt = m1.latency_s - m0.latency_s      # de without the memory-active power over dt (charged on the total)
        return (Opt(0, dt, m1.cpu_busy_s - m0.cpu_busy_s, m1.e_active_J - m0.e_active_J - pm * dt,
                    b.p_gpu_between if "between" in run else 0.0),
                m1.gpu_idle_on_s - m0.gpu_idle_on_s)

    out = []
    k = first_on
    seen = 0
    while seen < m:
        if slots[k % m][0]:
            k += 1; seen += 1
            continue
        g_owner = slots[(k - 1) % m][1]
        run = []
        while not slots[k % m][0]:
            run.append(slots[k % m][1])
            k += 1; seen += 1
        w_owner = slots[k % m][1]
        o0, gap = level0(run)
        opts = [o0]
        for L in b.gate_levels:
            dt = (L.wake_s + L.gate_s) - base_s
            opts.append(Opt(L.level, dt, dt, L.pair_energy(b.p_cpu_active, gap) - base_pair,
                            L.p_gated if "between" in run else 0.0))
        out.append(Site(g_owner, w_owner, tuple(run), gap, tuple(opts)))
    return out


def intervals(problem, plan, step_t=None, latency_s=None) -> list[Interval]:
    """Gated intervals of the plan with the options chosen for plan.levels (gfxc.plan.levels)."""
    from .levels import solve
    r = solve(problem, plan)
    return r.intervals if r is not None else []


def levels_by_gate(ivs: list[Interval]) -> dict:
    """{gate owner (step index or "between"): level} for the code generator."""
    return {iv.gate_owner: iv.level for iv in ivs}


def forced(problem, plan, level: int) -> tuple[float, float]:
    """(seconds, joules) vs the base accounting if every gated interval of the plan used `level` (0 = no gate):
    what a harness that forces the runtime's gate level runs (validation of each level's terms)."""
    from .timeline import gate_intervals
    b = problem.board
    base_pair = (b.gpu_wake_s + b.gpu_gate_s) * b.p_cpu_active + b.gpu_wake_cost + b.gpu_gate_cost
    base_s = b.gpu_wake_s + b.gpu_gate_s
    ivs = gate_intervals(problem, plan)
    if level == 0:      # the whole plan powered through its gated intervals (no transitions), exact
        from .timeline import Plan, evaluate
        raw = _ref(problem)
        m0 = evaluate(raw, plan)
        on = list(plan.gpu_on)
        btw = plan.between_on
        for iv in ivs:
            for w in iv.slots:
                if w == "between":
                    btw = True
                else:
                    on[w] = True
        m1 = evaluate(raw, Plan(plan.choices, tuple(on), btw, plan.mem))
        T = problem.frame_period_s
        tb = (T - m0.latency_s) if (T is not None and btw and not plan.between_on) else 0.0
        return m1.latency_s - m0.latency_s, m1.e_active_J - m0.e_active_J + tb * b.p_gpu_between
    L = next(L for L in b.gate_levels if L.level == level)
    d_t = d_e = 0.0
    for iv in ivs:
        d_t += (L.wake_s + L.gate_s) - base_s
        d_e += L.pair_energy(b.p_cpu_active, iv.gated_s) - base_pair
    return d_t, d_e
