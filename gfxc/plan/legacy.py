"""The accounting and level choice of the planner before (compiler 776963c), kept verbatim so that the
planner's level fallback can re-run the search exactly as it ran before: every objective took the
least-energy gate level per gated interval (old gfxc.plan.gating.intervals), list-wait level (lowpower.wait_choice)
and idle state (lowpower.idle_choice). Used only inside planner.plan's level fallback (levels.LEGACY); results are
re-evaluated with the current accounting before they are compared or reported."""
from __future__ import annotations

from .gating import Interval, _ref
from .model import Problem
from .timeline import (Metrics, Plan, _run_chain, _run_dag, between_power, capacity_violation, extra_groups,
                       group_active_power, group_retain_power, mem_active_power, plan_memories, plan_retained,
                       step_breakdown)


def _gate_intervals(problem: Problem, plan: Plan) -> list:
    b = step_breakdown(problem, plan, _raw=True)
    t = [r["t_s"] for r in b["steps"]]
    t[0] += b["start"]["t_s"]
    return _intervals(problem, plan, t, b["latency_s"])


def _intervals(problem, plan, step_t: list[float], latency_s: float) -> list[Interval]:
    b = problem.board
    if not b.gate_levels:
        return []
    from dataclasses import replace
    from .timeline import Plan, evaluate  # raw problem: the base accounting, unchanged by
    n = len(plan.gpu_on)
    T = problem.frame_period_s
    slots = [(plan.gpu_on[i], step_t[i], i) for i in range(n)]
    slots.append((plan.between_on, max(0.0, T - latency_s) if T is not None else 0.0, "between"))
    if all(not on for on, _, _ in slots) or all(on for on, _, _ in slots):
        return []
    m = len(slots)
    first_on = next(k for k in range(m) if slots[k][0])
    base_pair = (b.gpu_wake_s + b.gpu_gate_s) * b.p_cpu_active + b.gpu_wake_cost + b.gpu_gate_cost
    base_s = b.gpu_wake_s + b.gpu_gate_s
    from .timeline import between_power
    p_btw = between_power(problem, (), False) if T is not None else 0.0   # sleep power the added latency displaces
    raw = _ref(problem)       # F3: deadline-free reference (the deltas only)
    m0 = evaluate(raw, plan)

    def level0(run):
        """No gate over the interval: the plan with its slots powered, exact (base accounting, no transitions).
        Returns (e_active delta vs the base plan incl. its pair, seconds delta, GPU-off seconds of the interval)."""
        on = list(plan.gpu_on)
        for w in run:
            if w != "between":
                on[w] = True
        btw = plan.between_on or "between" in run
        m1 = evaluate(raw, Plan(plan.choices, tuple(on), btw, plan.mem))
        tb = (T - m0.latency_s) if (T is not None and "between" in run) else 0.0
        e = m1.e_active_J - m0.e_active_J + tb * b.p_gpu_between
        return e, m1.latency_s - m0.latency_s, (m1.gpu_idle_on_s - m0.gpu_idle_on_s) + tb

    out = []
    k = first_on
    seen = 0
    while seen < m:
        if slots[k % m][0]:
            k += 1; seen += 1
            continue
        g_owner = slots[(k - 1) % m][2]
        run = []
        while not slots[k % m][0]:
            run.append(slots[k % m][2])
            k += 1; seen += 1
        w_owner = slots[k % m][2]
        e0, t0, gap = level0(run)             # gap: time the GPU is really off (incl. post/pre work around it)
        opts = [(0, e0, t0, e0 - t0 * p_btw)]
        for L in b.gate_levels:
            e = L.pair_energy(b.p_cpu_active, gap) - base_pair
            dt = (L.wake_s + L.gate_s) - base_s
            opts.append((L.level, e, dt, e - dt * p_btw))
        sb = False
        if "between" in run and T is not None and b.idle_states:
            # Software Standby needs the GPU gated at level 1 between frames (runtime: never with the Graphics domain
            # off). Every option is compared with the idle state it allows over the between gap G: standby only
            # with level 1 (its measured power includes the level-1 gated power, which the level-1 option also charges
            # over G: removed once), the other options with the best other state.
            from .lowpower import idle_choice
            G = max(0.0, T - latency_s)
            _, e_ns = idle_choice(replace(b, idle_states=tuple(x for x in b.idle_states if not x.gpu_off)), G, p_btw,
                                  False)
            g_ns = e_ns - p_btw * G
            opts = [(o[0], o[1], o[2], o[3] + g_ns) for o in opts]
            L1 = next((L for L in b.gate_levels if L.level == 1), None)
            S = next((x for x in b.idle_states if x.gpu_off), None)
            if L1 is not None and S is not None and S.energy(G, 0.0) is not None:
                o1 = next(o for o in opts if o[0] == 1)
                g_ss = S.energy(G, 0.0) - p_btw * G - L1.p_gated * G
                if o1[3] - g_ns + g_ss < min(o[3] for o in opts) - 1e-15:
                    sb = True
                    opts = [(1, o1[1], o1[2], o1[3] - g_ns + g_ss)]
        lv, de, dt, _ = min(opts, key=lambda o: (o[3], -o[0]))
        corr = -next(L.p_gated for L in b.gate_levels if L.level == 1) * max(0.0, T - latency_s) if sb else 0.0
        out.append(Interval(g_owner, w_owner, tuple(run), gap, lv, dt, de, sb, corr))
    return out


def evaluate(problem: Problem, plan: Plan) -> Metrics:
    """evaluate() as of 776963c (before): least-energy level choice for every objective."""
    n = len(problem.steps)
    if len(plan.choices) != n or len(plan.gpu_on) != n or (plan.mem is not None and len(plan.mem) != n):
        return Metrics(False, "plan length != number of steps")
    for i, j in enumerate(plan.choices):
        if plan.placement(problem, i) not in problem.steps[i].variants[j].placements:
            return Metrics(False, f"step {problem.steps[i].name}: placement {plan.placement(problem, i)!r} not offered")
    mems = plan_memories(problem, plan)
    b = problem.board
    per = [] if b.wait_levels else None
    tot, why, out_mem = (_run_chain if problem.edges is None else _run_dag)(
        problem, plan, per, problem.board.idle_interaction(mems))
    if tot is None:
        return Metrics(False, why)
    why = capacity_violation(problem, plan, out_mem)
    if why:
        return Metrics(False, why)
    keep = plan_retained(problem, plan)
    xg = extra_groups(problem, plan, out_mem)
    lat = tot.t
    pm = mem_active_power(problem, mems) + group_active_power(problem, xg)
    e_gate = 0.0
    n_skip = 0
    ivs = []
    if problem.board.gate_levels:            # per-interval gate level (gfxc.plan.gating), vs the base accounting
        ivs = _gate_intervals(problem, plan)
        lat += sum(iv.d_t for iv in ivs)
        e_gate = sum(iv.d_e for iv in ivs)
        n_skip = sum(iv.level == 0 for iv in ivs)   # level 0: the code does not gate (nor wake) there
    T = problem.frame_period_s
    p_btw = between_power(problem, keep, plan.between_on) + group_retain_power(problem, xg, keep)
    wl = ()
    if b.wait_levels:                         # list-wait level per GPU step (gfxc.plan.lowpower)
        from .lowpower import step_waits, wait_choice
        ch = wait_choice(b, step_waits(per, n), p_btw if T is not None else 0.0)
        wl = tuple(c[0] for c in ch)
        lat += sum(c[1] for c in ch)
        e_gate += sum(c[2] for c in ch)
    e_active = tot.e + e_gate + pm * lat
    idle = 0
    if T is not None:
        if lat > T * (1 + 1e-12):
            return Metrics(False, f"latency {lat:.6g} s exceeds frame period {T:.6g} s", latency_s=lat)
        e_btw = p_btw * (T - lat)
        if b.idle_states:                     # CPU state between frames (gfxc.plan.lowpower)
            from dataclasses import replace as _rep
            from .lowpower import idle_choice
            sb = next((iv for iv in ivs if iv.standby), None)
            uses_gpu = plan.between_on or any(plan.gpu_on) or bool(ivs)
            S = next(x for x in b.idle_states if x.gpu_off) if sb is not None else None
            e_sb = S.energy(T - lat, p_btw - b.p_cpu_sleep) if S is not None else None
            if e_sb is not None:              # Software Standby with the GPU at level 1 (gfxc.plan.gating)
                idle, e_btw = S.state, e_sb + sb.standby_corr
            elif uses_gpu:                    # standby only via the gate level choice above. the interval
                # chose standby on the base-latency gap (_gate_intervals), but the gate / wait levels added latency
                # and the real gap T - lat is below the Standby minimum (S.energy None): no standby, the GPU stays
                # gated at the interval's level and the CPU sleeps in the best other state
                idle, e_btw = idle_choice(_rep(b, idle_states=tuple(x for x in b.idle_states if not x.gpu_off)),
                                          T - lat, p_btw, True)
            else:                             # no GPU: the domain stays on (level-1 state) for standby (+ its gated
                idle, e_btw = idle_choice(b, T - lat, p_btw, False)    # power over the frame)
                if any(x.state == idle and x.gpu_off for x in b.idle_states):
                    L1 = next((L for L in b.gate_levels if L.level == 1), None)
                    if L1 is not None:
                        e_btw += L1.p_gated * lat
        energy = e_active + e_btw
        period = T
    else:
        energy = e_active
        period = lat
    return Metrics(True, "", latency_s=lat, e_active_J=e_active, energy_J=energy,
                   avg_power_W=energy / period if period > 0 else 0.0, cpu_busy_s=tot.cpu_busy,
                   cpu_free_s=period - tot.cpu_busy, gpu_busy_s=tot.gpu_busy, gpu_idle_on_s=tot.gpu_idle,
                   err_sum=tot.err, n_wake=tot.n_wake - n_skip, n_gate=tot.n_gate - n_skip, wait_levels=wl,
                   idle_state=idle, memories=mems,
                   memories_retained=keep, mem_extra_groups=xg)
