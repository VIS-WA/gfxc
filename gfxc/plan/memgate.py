"""per-step power gating of a memory while the CPU runs (Apollo4 Plus SSRAM; BoardModel.mem_gate, MemGate).

A plan with Plan.gated powers each gateable memory m only in the phases of the frame that need it. Phases, in time
order: I (run()'s input copy), then per step i its entry phase E_i (everything of the step's segment before its core:
the previous step's post-work, the restore and pre-work, the GPU wake, the conversions / copies into the step) and its
core phase K_i (core, engine waits, a sink's output conversion in DAG semantics), then F (frame end: last post-work,
output conversion in chain semantics, GPU gate, run()'s output copy). Index: I = 0, E_i = 1 + 2 i, K_i = 2 + 2 i,
F = 2 n + 1.

A phase needs m (gate_need) when it touches m: K_i if the step's variant has m among its memories; E_i if that
variant has engine pre-work or a restore there, if the previous step's post-work touches m, or if a memory copy into
the step reads or writes m; F likewise for the last post-work and the output conversion. A buffer living in m needs
every phase from the one that writes it to the last one that reads it: a step's output in its home memory from K_j to
its last reader (a consumer in m reads it in K_i, the first consumer in another memory copies it in E_i, a sink is
read by run() in F), a copy into m from the first consumer's E to the last consumer's K, a graph input in m from I.
Nothing lives in m across an off phase: the memory has no retention while the CPU runs, so placements and
copies keep data elsewhere, persistent engine bytes (planes, palettes) are rewritten before each engine step
(Variant.restore_s, from gated_variant), the runtime's own palettes once per power-up (MemGate.up_fixed_s)
and the command lists live in MemGate.heap_memory.

schedule() then powers m in every needed phase and, for each run of phases that do not need m between two that do,
keeps it on if that is cheaper than a power cycle (exact for energy: the cycle's cost is linear and independent per
gap). Not powered between frames. The MILP (milp._build with mem_gate) models the same rules exactly.
"""
from __future__ import annotations

from dataclasses import replace

from .model import BoardModel, Problem, Variant


def gated_variant(board: BoardModel, v: Variant) -> Variant:
    """v as it runs in a gated plan: for every gateable memory holding its static bytes, the command lists move to the
    heap memory and the rest (planes, palettes) is rewritten before the step (restore, at MemGate's rate). The
    runtime's fixed bytes (identity palette) are rewritten once per power-up, not per step (schedule, MILP rises)."""
    for m, gt in board.mem_gate.items():
        if m not in v.memories:
            continue
        rb = 0
        se = list(v.static_elsewhere)
        sb = v.static_bytes
        if v.memory == m and v.static_bytes:
            lb = min(int(v.list_bytes), int(v.static_bytes))
            rb = v.static_bytes - lb
            sb = v.static_bytes - lb
            if lb and gt.heap_memory is not None:
                se.append((gt.heap_memory, int(v.list_heap_bytes)))
        rs = rb * gt.restore_s_per_byte if v.uses_gpu else 0.0
        v = replace(v, static_bytes=sb, static_elsewhere=tuple(se), restore_s=v.restore_s + rs,
                    p_restore=gt.p_restore if rs else v.p_restore)
    return v


def gate_blocked(board: BoardModel, v: Variant) -> bool:
    """A variant that cannot run in a gated plan: a CPU variant keeping static bytes (weights) in a gateable memory
    (nothing rewrites them after a power-down)."""
    return (not v.uses_gpu) and v.memory in board.mem_gate and v.static_bytes > 0


def plan_reserved(problem: Problem, plan) -> dict:
    """Reserved bytes per memory as the plan's image holds them: in a gated plan the default engine heap leaves the
    gated memory and the heap's fixed bytes go to MemGate.heap_memory when the plan uses the engine."""
    res = dict(problem.board.mem_reserved)
    if not getattr(plan, "gated", False):
        return res
    from .timeline import resolved
    gpu = any(problem.steps[i].variants[j].uses_gpu for i, j in enumerate(plan.choices))
    for m, gt in problem.board.mem_gate.items():
        if m in res:
            res[m] = max(0, res[m] - gt.heap_default_bytes)
        if gpu and gt.heap_memory is not None and gt.heap_fixed_bytes:
            res[gt.heap_memory] = res.get(gt.heap_memory, 0) + gt.heap_fixed_bytes
    return res


def heap_bytes(problem: Problem, rv: list) -> dict:
    """Engine list heap bytes a gated plan holds per heap memory: its variants' static_elsewhere plus the fixed heap
    bytes when it uses the engine."""
    out = {}
    for v in rv:
        for mm, nb in v.static_elsewhere:
            out[mm] = out.get(mm, 0) + nb
    if any(v.uses_gpu for v in rv):
        for gt in problem.board.mem_gate.values():
            if gt.heap_memory is not None and gt.heap_fixed_bytes:
                out[gt.heap_memory] = out.get(gt.heap_memory, 0) + gt.heap_fixed_bytes
    return out


def heap_violation(problem: Problem, rv: list) -> str:
    hb = heap_bytes(problem, rv)
    for mm, cap in problem.gate_heap_budget:
        if hb.get(mm, 0) > cap:
            return (f"gated plan: engine list heap {hb[mm]} B in {mm} > {cap} B left next to the CPU-only plan's "
                    f"arena (Problem.gate_heap_budget)")
    return ""


def E(i: int) -> int:
    return 1 + 2 * i


def K(i: int) -> int:
    return 2 + 2 * i


def gate_need(problem: Problem, rv: list, out_mem: list, m: str) -> list[bool]:
    """Phases (I, E_0, K_0, ..., F) of a gated plan that need memory m (module docstring)."""
    n = len(rv)
    F = 2 * n + 1
    need = [False] * (2 * n + 2)

    def span(a, b):
        for q in range(a, b + 1):
            need[q] = True

    chain = problem.edges is None
    for i, v in enumerate(rv):
        if m in v.memories:
            need[K(i)] = True
            if v.uses_gpu and (v.cpu_pre_s > 0 or v.restore_s > 0):
                need[E(i)] = True
            if v.cpu_post_s > 0:
                need[E(i + 1) if i + 1 < n else F] = True
    if problem.input_memory == m and problem.io_in_s > 0:
        need[0] = True
    if chain:
        cur = problem.input_memory
        for i, v in enumerate(rv):
            if cur is not None and v.memory is not None and cur != v.memory and m in (cur, v.memory):
                need[E(i)] = True
            # the live tensor entering step i (graph input or step i-1's output) lives in `cur` until read
            if cur == m:
                rd = E(i) if (v.memory is not None and v.memory != cur) else K(i)
                span(0 if i == 0 else K(i - 1), rd)
            cur = out_mem[i]
        if cur == m:
            span(K(n - 1), F)          # the last output: output conversion / run()'s output copy in F
        elif problem.output_memory == m:
            need[F] = True             # converted into m in F, read there by run()'s output copy
        return need
    # explicit edges (timeline._run_dag)
    from .timeline import tensors
    ins = [[] for _ in range(n)]
    for j, i, nb in problem.edge_list():
        ins[i].append((j, nb))
    copied = set()
    for i, v in enumerate(rv):
        for j, nb in (ins[i] or [(None, problem.steps[i].in_bytes)]):
            ma = problem.input_memory if j is None else out_mem[j]
            if j is not None and (j, v.memory) in copied:
                continue
            if ma is not None and v.memory is not None and ma != v.memory:
                if m in (ma, v.memory):
                    need[E(i)] = True
                if j is not None:
                    copied.add((j, v.memory))
    srcs = {i for i in range(n) if not ins[i]}
    has_out = {j for j, _, _ in problem.edge_list()}
    for i in range(n):              # a sink's output conversion runs right after its core (K_i)
        oa, ob = out_mem[i], problem.output_memory
        if i not in has_out and oa is not None and ob is not None and oa != ob and m in (oa, ob):
            need[K(i)] = True
    for key, j, nb, cons in tensors(problem):
        if not nb:
            continue
        if j is None:                                  # graph input in input_memory, its copies at source readers
            if not cons:
                continue
            if problem.input_memory == m:
                last = max((E(r) if (rv[r].memory not in (None, m) and r in srcs) else K(r)) for r in cons)
                span(0, last)
            inm = [r for r in cons if rv[r].memory == m]
            if problem.input_memory != m and len(inm) >= 2:
                span(E(inm[0]), K(inm[-1]))
            continue
        home = out_mem[j]
        if home == m:
            if not cons:
                span(K(j), F if problem.output_memory in (None, m) else K(j))
            else:
                first_in, last = {}, K(j)
                for i in cons:
                    mb = rv[i].memory
                    if mb is None or mb == home:
                        last = max(last, K(i))
                    elif mb not in first_in:
                        first_in[mb] = i
                        last = max(last, E(i))
                span(K(j), last)
        else:
            inm = [i for i in cons if rv[i].memory == m]
            if len(inm) >= 2:
                span(E(inm[0]), K(inm[-1]))
        if not cons and problem.output_memory == m and home not in (None, m):
            span(K(j), F)                              # sink converted into m in K_j, read by run() in F
    return need


def phase_durations(per: list, n: int, io_t: float) -> tuple[list[float], list[float]]:
    """(seconds, engine-wait seconds in K phases) of phases I, E_0, K_0, ..., F from the per-step Deltas of
    timeline._run_chain / _run_dag (per[n] = frame end; io_t = run()'s input copy, added to per[0] by _add_io_in)."""
    dur = [0.0] * (2 * n + 2)
    wk = [0.0] * (2 * n + 2)
    dur[0] = io_t
    for i in range(n):
        dur[K(i)] = per[i].t_k
        wk[K(i)] = per[i].w_k
        dur[E(i)] = max(0.0, per[i].t - per[i].t_k - (io_t if i == 0 else 0.0))
    dur[2 * n + 1] = per[n].t
    return dur, wk


def schedule(problem: Problem, rv: list, out_mem: list, dur: list, wk: list, xg: dict, coef_t: float) -> dict:
    """Power schedule of every gateable memory the plan uses and its cost: {"on": {m: [bool per phase]},
    "cycles": {m: n}, "t": added seconds (power-ups/downs with their cache maintenance, the per-power-up restore of
    an engine plan; CPU busy), "e": energy (J: powered-idle while on, the WFI credit, the cycles), "need": {m: [bool]}}.
    coef_t: energy per second of added frame time outside these terms (the CPU-active transition time is charged
    here; the plan's other whole-frame memory power and, with a frame period, minus the between-frames power: these
    follow from the latency), used to decide which gaps to close."""
    b = problem.board
    n = len(rv)
    gpu = any(v.uses_gpu for v in rv)
    out = {"on": {}, "cycles": {}, "need": {}, "t": 0.0, "e": 0.0,
           "t_ph": [0.0] * (2 * n + 2), "e_ph": [0.0] * (2 * n + 2)}
    for m, gt in sorted(b.mem_gate.items()):
        need = gate_need(problem, rv, out_mem, m)
        if not any(need):
            continue
        k = int(xg.get(m, 0))
        p_on = b.p_mem_active.get(m, 0.0) + k * b.p_mem_group_active.get(m, 0.0)
        t_up = gt.up_fixed_s if gpu else 0.0             # runtime palettes, once per power-up
        e_up = gt.up_fixed_J(b.p_cpu_active) if gpu else 0.0
        c_cycle = gt.e_cycle_J + k * gt.e_cycle_group_J + gt.t_cycle_s * (b.p_cpu_active + coef_t) \
            + e_up + t_up * coef_t
        on = list(need)
        idx = [q for q, x in enumerate(need) if x]
        for a, c in zip(idx, idx[1:]):
            if c - a > 1:
                gap = sum(dur[a + 1:c])
                if not p_on * gap > c_cycle:          # keeping it on is no dearer: close the gap
                    for q in range(a + 1, c):
                        on[q] = True
        e_cyc = gt.e_cycle_J + k * gt.e_cycle_group_J + gt.t_cycle_s * b.p_cpu_active + e_up
        cyc = 0
        tch = [i for i in range(n) if m in rv[i].memories]
        for q in range(len(on)):
            if not on[q]:
                continue
            e_q = p_on * dur[q]
            if q >= 2 and q % 2 == 0 and q < 2 * n + 1 and (q - 2) // 2 in tch:
                e_q += gt.p_wfi_delta * wk[q]              # powered idle drops while the CPU waits in WFI
            if q == 0 or not on[q - 1]:
                cyc += 1
                out["t_ph"][q] += gt.t_cycle_s + t_up
                e_q += e_cyc
            out["e_ph"][q] += e_q
            out["e"] += e_q
        out["on"][m], out["cycles"][m], out["need"][m] = on, cyc, need
        out["t"] += cyc * (gt.t_cycle_s + t_up)
    return out
