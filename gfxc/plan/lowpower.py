"""Low-power states of boards whose runtime has them (RA8P1: CPU Deep Sleep while a list runs, CPU Deep Sleep
or Software Standby between frames; measured in gfxc/boards/energy/ra8p1*_measured.yaml board_model.low_power).

step_waits gives the per-step wait seconds and sleeping waits the options are built from. Which level a step waits in
and which idle state the gap uses is chosen per objective by gfxc.plan.levels; wait_choice / idle_choice
below are the earlier energy-only rules, kept for tools and comparison."""
from __future__ import annotations


def step_waits(per: list, n: int) -> list[tuple[float, int]]:
    """(wait seconds, sleeping waits) per step from the per-step Deltas of _run_chain/_run_dag (the frame-finish wait
    belongs to the last step: its code waits there)."""
    out = [(d.wait_s, d.n_wait) for d in per[:n]]
    if len(per) > n and n:
        w, k = out[-1]
        out[-1] = (w + per[n].wait_s, k + per[n].n_wait)
    return out


def wait_choice(board, waits: list[tuple[float, int]], p_btw: float) -> list[tuple[int, float, float]]:
    """(level, d_latency, d_energy) per step; p_btw: power of the between-frame time the added latency displaces
    (0 without a frame period)."""
    out = []
    for w, k in waits:
        best = (0, 0.0, 0.0)
        if k:
            key0 = 0.0
            for L in board.wait_levels:
                dt, de = L.delta(w, k)
                if de - dt * p_btw < key0 - 1e-15:
                    best, key0 = (L.level, dt, de), de - dt * p_btw
        out.append(best)
    return out


def idle_choice(board, gap_s: float, p_btw: float, gpu_on_between: bool) -> tuple[int, float]:
    """(state, energy over the gap) of the cheapest idle state; p_btw = the plan's between-frames power with the base
    state (p_cpu_sleep + retained memories + GPU if powered). State 0 = the base (p_btw x gap)."""
    best = (0, p_btw * gap_s)
    p_other = p_btw - board.p_cpu_sleep
    for s in board.idle_states:
        if s.gpu_off and gpu_on_between:
            continue
        e = s.energy(gap_s, p_other)
        if e is not None and e < best[1] - 1e-15:
            best = (s.state, e)
    return best
