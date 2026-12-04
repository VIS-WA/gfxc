"""Seeded random planner problems for invariant tests (DP == MILP == enumeration) and harness sweeps.

Magnitudes follow a microcontroller (ms steps, mW powers, uJ wake costs) but are otherwise arbitrary; the ranges are
wide enough that the GPU is sometimes faster but costlier, conversions sometimes dominate, deadlines sometimes bind
and some conversions are missing (infeasible pairs).
"""
from __future__ import annotations

import random

from dataclasses import replace

from .model import BoardModel, Conversion, MemCost, MemGate, Problem, Step, Variant

MEMS = ("tcm", "ssram")


def random_board(rng: random.Random, *, capacity: bool = False) -> BoardModel:
    conv = {}
    for k in ("cpu->gpu", "gpu->cpu", "mem:tcm->ssram", "mem:ssram->tcm"):
        if rng.random() < 0.9:
            conv[k] = Conversion(cpu_s=rng.uniform(0, 3e-4), cpu_s_per_byte=rng.uniform(0, 2e-8),
                                 p_cpu=rng.choice((None, rng.uniform(3e-3, 9e-3))))
    return BoardModel(
        p_cpu_active=rng.uniform(3e-3, 6e-3),
        p_cpu_sleep=(rng.uniform(20e-6, 80e-6) if rng.random() < 0.6 else rng.uniform(0.5e-3, 3e-3)),  # deep / light sleep
        p_gpu_busy=rng.uniform(2e-3, 12e-3), p_gpu_idle=rng.uniform(0.5e-3, 3e-3),
        gpu_wake_cost=rng.uniform(0, 20e-6), gpu_gate_cost=rng.uniform(0, 5e-6),
        p_cpu_wait=rng.choice([None, rng.uniform(0.3e-3, 3e-3)]),
        p_gpu_idle_cg_cpu_ds=rng.choice([None, rng.uniform(0.5e-3, 3e-3)]),
        gpu_wake_s=rng.uniform(0, 2e-3), gpu_gate_s=rng.uniform(0, 5e-4),
        p_mem_active={"ssram": rng.uniform(0, 1e-3) if rng.random() < 0.5 else rng.uniform(2e-3, 6e-3)},
        p_mem_retain={"ssram": rng.uniform(0, 40e-6)},
        p_mem_access=rng.choice(({}, {"ssram": rng.uniform(0.5e-3, 3e-3)}, {"ssram": rng.uniform(0.5e-3, 3e-3),
                                                                           "tcm": rng.uniform(0, 1e-3)})),
        conversions=conv,
        mem_capacity=({"tcm": rng.randint(20_000, 60_000), "ssram": rng.randint(40_000, 120_000)} if capacity else {}))


def _rand_segments(rng: random.Random) -> tuple:
    """2..8 (gpu_frac, cpu_frac) shares, each column summing to 1."""
    n = rng.randint(2, 8)
    g = [rng.uniform(0.2, 1.0) for _ in range(n)]
    c = [rng.uniform(0.1, 1.0) for _ in range(n)]
    return tuple((a / sum(g), b / sum(c)) for a, b in zip(g, c))


def random_problem(rng: random.Random, n: int, *, max_variants: int = 3, async_ok: bool = False,
                   none_fields: bool = False, period: str = "random", dag: bool = False,
                   capacity: bool = False, placement: bool = False, groups: bool = False,
                   access: bool = False, work: bool = False, io: bool = False, idle_cpu: bool = False,
                   segments: bool = False, gate: bool = False) -> Problem:
    """period: 'none' | 'loose' | 'tight' | 'random'. none_fields: some layout/memory fields None (DP-only).
    groups (needs capacity): SSRAM split into separately powered groups. access: variant / conversion
    p_access overrides. work (needs capacity): variant / placement work_bytes (resident only while the step
    runs, e.g. GPU accumulators; live-range allocation). io (needs capacity): graph inputs with several readers,
    sink output bytes, reserved bytes per memory and buffer alignment (on-chip capacity). idle_cpu: GPU idle
    power with the CPU running and memory x GPU-idle interaction terms. segments: gpu_batched variants get 2..8
    uneven per-list shares (Variant.segments, gpu_nband), placements their own. These draw from rng only when set,
    so other seeds keep their problems. gate: SSRAM per-phase power gating (BoardModel.mem_gate) with
    command-list bytes in the engine variants and run()'s input / output copies."""
    board = random_board(rng, capacity=capacity)
    steps = []
    for i in range(n):
        c = rng.uniform(0.5e-3, 20e-3)
        mem_c = rng.choice(MEMS)
        vs = [Variant("cpu", "cpu", c, 0.0, "cpu", "cpu", mem_c, True, 0.0,
                      static_bytes=rng.randint(0, 15_000) if capacity else 0,
                      p_cpu_active=rng.choice((None, rng.uniform(3e-3, 7e-3))))]
        if max_variants >= 2 and rng.random() < 0.6:
            n_gpu = rng.randint(1, max_variants - 1)
            for k in range(n_gpu):
                eng = rng.choice(("gpu", "gpu_batched"))
                exact = rng.random() < 0.6
                v = Variant(f"{eng}{k}", eng, rng.uniform(0.05, 0.6) * c, rng.uniform(0.05, 0.8) * c,
                            "gpu", "gpu", rng.choice(MEMS), exact, 0.0 if exact else rng.uniform(0.05, 0.6),
                            async_window=(aw := (rng.choice((0, 0, 1, 2)) if async_ok else 0)),
                            static_bytes=rng.randint(0, 15_000) if capacity else 0,
                            p_gpu_busy=rng.choice((None, rng.uniform(2e-3, 15e-3))),
                            p_cpu_active=rng.choice((None, rng.uniform(3e-3, 7e-3))),
                            extra_memories=rng.choice(((), (), ("ssram",))),
                            cpu_pre_s=rng.choice((0.0, rng.uniform(0, 0.4) * c)),
                            cpu_post_s=(0.0 if aw else rng.choice((0.0, rng.uniform(0, 0.4) * c))))
                if segments and eng == "gpu_batched":
                    v = replace(v, segments=_rand_segments(rng))
                vs.append(v)
        elif max_variants >= 2 and rng.random() < 0.3:  # a second CPU kernel (e.g. plain C in the other memory)
            vs.append(Variant("cpu_alt", "cpu", c * rng.uniform(0.8, 2.0), 0.0, "cpu", "cpu",
                              "ssram" if mem_c == "tcm" else "tcm", True, 0.0))
        if placement:  # some variants may run in either memory with memory-dependent costs
            out = []
            for v in vs:
                if rng.random() < 0.5:
                    other = "ssram" if v.memory == "tcm" else "tcm"
                    f = rng.uniform(0.7, 3.0)
                    mc = MemCost(cpu_busy_s=v.cpu_busy_s * (f if v.engine == "cpu" else 1.0),
                                 gpu_busy_s=v.gpu_busy_s * f if v.uses_gpu else None,
                                 static_bytes=rng.choice((None, 0, rng.randint(0, 15_000))) if capacity else None)
                    if segments and v.segments:
                        mc = replace(mc, segments=_rand_segments(rng))
                    v = replace(v, mem_costs=((v.memory, MemCost()), (other, mc)))
                out.append(v)
            vs = out
        if none_fields:
            vs = [Variant(v.name, v.engine, v.cpu_busy_s, v.gpu_busy_s,
                          None if rng.random() < 0.3 else v.layout_in,
                          None if rng.random() < 0.3 else v.layout_out,
                          None if rng.random() < 0.3 else v.memory, v.exact, v.err_est,
                          async_window=v.async_window, cpu_pre_s=v.cpu_pre_s, cpu_post_s=v.cpu_post_s,
                          p_gpu_busy=v.p_gpu_busy, p_cpu_active=v.p_cpu_active, extra_memories=v.extra_memories,
                          mem_costs=v.mem_costs) for v in vs]
        steps.append(Step(f"s{i}", tuple(vs), rng.randint(0, 40_000)))
    edges = None
    if dag:
        es = {(i - 1, i) for i in range(1, n)}
        for _ in range(rng.randint(1, max(1, n // 2))):
            if n >= 3:
                i = rng.randint(2, n - 1)
                j = rng.randint(0, i - 2)
                es.add((j, i))
        edges = tuple((j, i, rng.randint(0, 30_000)) for j, i in sorted(es))
    if access:
        pick = lambda: rng.choice((None, 0.0, rng.uniform(0, 1e-3)))
        steps = [replace(s, variants=tuple(replace(v, p_access=pick(), mem_costs=tuple(
            (m, replace(c, p_access=pick())) for m, c in v.mem_costs)) for v in s.variants)) for s in steps]
        board = replace(board, conversions={k: replace(c, p_access=pick()) for k, c in board.conversions.items()})
    if work:
        if not capacity:
            raise ValueError("work needs capacity")
        wb = lambda: rng.choice((0, rng.randint(0, 40_000)))
        steps = [replace(s, variants=tuple(replace(v, work_bytes=wb(), mem_costs=tuple(
            (m, replace(c, work_bytes=rng.choice((None, wb())))) for m, c in v.mem_costs)) for v in s.variants))
            for s in steps]
    if groups:
        if not capacity:
            raise ValueError("groups need capacity")
        cap = board.mem_capacity["ssram"]
        board = replace(board, mem_group_bytes={"ssram": rng.randint(cap // 4, cap // 2)},
                        p_mem_group_active={"ssram": rng.uniform(0.2e-3, 2e-3)},
                        p_mem_group_retain={"ssram": rng.uniform(5e-6, 60e-6)})
    graph_inputs = None
    if io:
        if not capacity:
            raise ValueError("io needs capacity")
        steps = [replace(s, out_bytes=rng.randint(0, 20_000)) for s in steps]
        graph_inputs = tuple((rng.randint(0, 20_000), tuple(sorted(rng.sample(range(n), rng.randint(1, min(3, n))))))
                             for _ in range(rng.randint(1, 2)))
        board = replace(board, mem_reserved={m: rng.randint(0, board.mem_capacity[m] // 4) for m in MEMS
                                             if rng.random() < 0.7},
                        mem_align=rng.choice((1, 32, 4096)))
    if idle_cpu:
        board = replace(board, p_gpu_idle_cpu_busy=rng.choice((None, rng.uniform(0.5e-3, 3e-3))),
                        p_mem_gpu_idle_cpu_busy={m: rng.uniform(0.05e-3, 1e-3) for m in MEMS if rng.random() < 0.6})
    io_t = (0.0, 0.0, 0.0, 0.0)
    if gate:
        tcm_cap = board.mem_capacity.get("tcm")
        board = replace(board, mem_gate={"ssram": MemGate(
            t_on_s=rng.uniform(0, 1e-4), t_off_s=rng.uniform(0, 1e-4), e_cycle_J=rng.choice((0.0, rng.uniform(0, 3e-6))),
            e_cycle_group_J=rng.uniform(0, 1e-6), p_wfi_delta=-rng.uniform(0, 0.3e-3),
            restore_s_per_byte=rng.uniform(0, 3e-8), p_restore=rng.choice((None, rng.uniform(4e-3, 9e-3))),
            restore_fixed_bytes=rng.choice((0, 1024)), heap_memory="tcm",
            heap_default_bytes=rng.randint(0, 10_000), heap_fixed_bytes=(rng.randint(0, 8_000) if tcm_cap else 0))})
        # edge maintenance and per-power-up restore: drawn from their own generator (seeded by the draws above)
        # so the main stream, and every other part of the problem, stays as before
        g0 = board.mem_gate["ssram"]
        aux = random.Random(int(g0.t_on_s * 1e12) ^ 0x146)
        board = replace(board, mem_gate={"ssram": replace(
            g0, t_up_maint_s=aux.uniform(0, 3e-6), t_down_maint_s=aux.uniform(0, 3e-6),
            t_up_restore_s=aux.choice((0.0, aux.uniform(0, 1e-4))), p_up_restore=aux.choice((None, aux.uniform(4e-3, 9e-3))))})
        def gv(v):
            if not v.uses_gpu:
                return v
            lb = rng.randint(0, v.static_bytes) if v.static_bytes else 0
            return replace(v, list_bytes=lb, list_heap_bytes=int(lb * rng.uniform(1.0, 1.3)), mem_costs=tuple(
                (m, replace(c, list_bytes=(None if c.static_bytes is None else rng.randint(0, c.static_bytes)),
                            list_heap_bytes=rng.randint(0, 20_000))) for m, c in v.mem_costs))
        steps = [replace(s, variants=tuple(gv(v) for v in s.variants)) for s in steps]
        io_t = (rng.choice((0.0, rng.uniform(0, 1e-3))), rng.uniform(0, 5e-6), rng.choice((0.0, rng.uniform(0, 1e-3))),
                rng.uniform(0, 5e-6))
    cpu_lat = sum(min(v.cpu_busy_s for v in s.variants if v.engine == "cpu") for s in steps)
    if period == "random":
        period = rng.choice(("none", "loose", "tight", "loose"))
    T = {"none": None, "loose": cpu_lat * rng.uniform(1.5, 40.0), "tight": cpu_lat * rng.uniform(0.7, 1.2)}[period]
    return Problem(tuple(steps), board, T, "cpu", rng.choice(MEMS), "cpu", rng.choice(MEMS), edges,
                   graph_inputs, io_in_s=io_t[0], io_in_e=io_t[0] * io_t[1] * 1e3, io_out_s=io_t[2],
                   io_out_e=io_t[2] * io_t[3] * 1e3).validate()
