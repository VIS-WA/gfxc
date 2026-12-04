"""Cost semantics: how one step (or the frame end) advances the machine state, and the whole-plan evaluator.

The DP (dp.py) and the brute-force enumerator (brute.py) both use `advance`/`finish` for the per-step physics, so the
search is checked against one model. `evaluate` is the reference whole-plan accounting: it charges memory power for
the memories the plan actually uses and the between-frame idle energy directly from T - latency, whereas the DP folds
those terms into per-edge weights over enumerated memory subsets; tests check the two agree.

Order inside a step: (1) wait for in-flight GPU work if the step needs it, (2) for a GPU variant: the previous step's
post-work and this step's pre-work (GPU power unchanged), then the wake; for a CPU variant: the power transition, then
the previous step's post-work, (3) live-tensor conversions on the CPU (layout, then memory), (4) the variant's core.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

from .model import Problem, Variant

_ROUND = 12  # in-flight seconds are rounded to 1e-12 s so equal DP states merge
_DEFAULT = object()


@dataclass(frozen=True)
class State:
    gpu_on: bool
    layout: str | None
    memory: str | None
    inflight_s: float = 0.0  # GPU work still running that nobody has waited for
    window: int = 0          # steps that may still start before that work must be waited for
    post_s: float = 0.0      # CPU post-work of the previous GPU step, run after the next power transition
    inflight_p: float = 0.0  # GPU-busy power of the in-flight work (its variant's p_gpu_busy)
    post_pa: float = 0.0     # memory access power during that post-work (the previous variant's memories)
    post_pc: float | None = None  # CPU power during that post-work (the previous variant's p_cpu_active)


@dataclass
class Delta:
    """Additive per-segment quantities (energy excludes memory-active power, which depends on the whole plan)."""

    t: float = 0.0
    e: float = 0.0
    cpu_busy: float = 0.0
    gpu_busy: float = 0.0
    gpu_idle: float = 0.0
    err: float = 0.0
    n_wake: int = 0
    n_gate: int = 0
    wait_s: float = 0.0      # time the CPU waits for running GPU work (sleeps in the list-wait state)
    n_wait: int = 0          # waits that find the GPU still running (each sleeps and wakes once)
    # Part of this step's segment that program order puts at the end of the PREVIOUS step: waiting for its GPU work,
    # its CPU post-work (combine) and the GPU gate after it. Only step_breakdown reads these (per-step attribution as
    # the generated code runs); the search and evaluate ignore them.
    t_prev: float = 0.0
    e_prev: float = 0.0
    # (memory gating): time and waits of the step's core phase (from the start of its core to the end of its
    # segment); the rest of the segment is its entry phase (gfxc.plan.memgate)
    t_k: float = 0.0
    w_k: float = 0.0

    def __iadd__(self, o: "Delta") -> "Delta":
        self.t += o.t; self.e += o.e; self.cpu_busy += o.cpu_busy; self.gpu_busy += o.gpu_busy
        self.gpu_idle += o.gpu_idle; self.err += o.err; self.n_wake += o.n_wake; self.n_gate += o.n_gate
        self.wait_s += o.wait_s; self.n_wait += o.n_wait
        self.t_prev += o.t_prev; self.e_prev += o.e_prev
        self.t_k += o.t_k; self.w_k += o.w_k
        return self


class _Clock:
    def __init__(self, problem: Problem, st: State, p_int: float = 0.0):
        self.b = problem.board
        # GPU powered idle while the CPU runs (the only way the GPU idles inside a frame): CPU-state-dependent power
        # plus the plan's memory x GPU-idle interaction (p_int, from the memories the plan powers; the DP adds it per
        # step from d.gpu_idle instead, so advance() runs with 0)
        self.p_idle = problem.board.p_idle_busy + p_int
        self.on = st.gpu_on
        self.r = st.inflight_s
        self.win = st.window
        self.pb = st.inflight_p if st.inflight_s > 0 else self.b.p_gpu_busy
        self.d = Delta()

    def launch(self, v: Variant, seconds: float | None = None) -> None:
        self.r = v.gpu_busy_s if seconds is None else seconds
        self.pb = self.b.p_gpu_busy if v.p_gpu_busy is None else v.p_gpu_busy

    def cpu(self, dt: float, pc: float | None = None) -> None:
        """CPU runs for dt (at power pc, default the board's p_cpu_active); in-flight GPU work progresses."""
        if dt <= 0:
            return
        b, d = self.b, self.d
        busy = min(self.r, dt)
        idle = (dt - busy) if self.on else 0.0
        d.t += dt; d.cpu_busy += dt; d.gpu_busy += busy; d.gpu_idle += idle
        d.e += dt * (b.p_cpu_active if pc is None else pc) + busy * self.pb + idle * self.p_idle
        self.r = max(0.0, self.r - dt)
        if self.r == 0.0:
            self.win = 0

    def wait(self) -> None:
        """CPU waits until in-flight GPU work is done: it sleeps (engine_wait irq), or busy-polls the engine
        (engine_wait poll: the wait is CPU-busy time too)."""
        r = self.r
        if r > 0:
            b, d = self.b, self.d
            d.t += r; d.gpu_busy += r
            if b.wait_busy:
                d.cpu_busy += r
            d.e += r * (b.p_wait + self.pb)
            d.wait_s += r; d.n_wait += 1
        self.r = 0.0
        self.win = 0

    def set_power(self, on: bool) -> None:
        if on == self.on:
            return
        b, d = self.b, self.d
        if on:
            d.t += b.gpu_wake_s; d.cpu_busy += b.gpu_wake_s
            d.e += b.gpu_wake_cost + b.gpu_wake_s * b.p_cpu_active
            d.n_wake += 1
        else:
            self.wait()
            d.t += b.gpu_gate_s; d.cpu_busy += b.gpu_gate_s
            d.e += b.gpu_gate_cost + b.gpu_gate_s * b.p_cpu_active
            d.n_gate += 1
        self.on = on

    def access(self, p: float, dt: float) -> None:
        if p and dt > 0:
            self.d.e += p * dt

    def state(self, layout, memory, post_s=0.0, post_pa=0.0, post_pc=None) -> State:
        r = round(self.r, _ROUND)
        return State(self.on, layout, memory, r, self.win if r > 0 else 0, round(post_s, _ROUND),
                     self.pb if r > 0 else 0.0, post_pa if post_s > 0 else 0.0, post_pc if post_s > 0 else None)


def batched_halves(v: Variant) -> tuple[float, float]:
    """CPU seconds overlapped with each half list of a gpu_batched step, as the generated code runs (emit.py): pack
    half 0 (cpu_pre_s, before the wake); submit list 0; pack half 1 || list 0; wait; submit list 1; combine half 0 ||
    list 1; wait; combine half 1 (cpu_post_s, after the gate). The core's CPU part (cpu_busy_s) = pack + combine of one
    half (equal to cpu_pre_s / cpu_post_s) + the rest (submits, overheads), the rest split evenly; the halves always sum
    to cpu_busy_s (pre / post capped by it). Core wall time = max(G/2, h0) + max(G/2, h1); with cpu_pre_s =
    cpu_post_s = 0 it is max(G, cpu_busy_s) (full overlap)."""
    c = v.cpu_busy_s
    x = min(v.cpu_pre_s, c)
    y = min(v.cpu_post_s, c - x)
    rest = (c - x - y) / 2
    return x + rest, y + rest


def batched_segments(v: Variant) -> list[tuple[float, float]]:
    """(GPU seconds, overlapped CPU seconds) of each list of a gpu_batched-engine core, in run order: the two halves
    (batched_halves, G/2 each) or, with Variant.segments (gpu_nband, n row bands), list k = gpu_frac_k x
    gpu_busy_s overlapped with cpu_frac_k x cpu_busy_s. Core wall time = sum over lists of max(GPU_k, CPU_k)."""
    if v.segments:
        q, c = v.gpu_busy_s, v.cpu_busy_s
        return [(q * fg, c * fc) for fg, fc in v.segments]
    return [(v.gpu_busy_s / 2, ck) for ck in batched_halves(v)]


def _batched_core(clk: _Clock, v: Variant, pc) -> None:
    for k, (gpu_k, cpu_k) in enumerate(batched_segments(v)):
        if k:
            clk.wait()       # the previous list's combine (in this segment) needs that list done
        clk.launch(v, gpu_k)
        clk.cpu(cpu_k, pc)


def _convert(problem: Problem, clk: _Clock, kind: str, a, b, nbytes: int) -> bool:
    if a is None or b is None or a == b:
        return True
    key = f"{a}->{b}" if kind == "layout" else f"mem:{a}->{b}"
    c = problem.board.conversions.get(key)
    if c is None:
        return False
    sec = c.seconds(nbytes)
    clk.cpu(sec, c.p_cpu)
    if kind == "mem":
        clk.access(problem.board.conv_access(c, a, b), sec)
    return True


def _prev_power_and_post(clk: _Clock, gpu_on: bool, post_s: float, post_pc, post_pa: float) -> None:
    """CPU variant: GPU power transition, then the previous step's post-work. Everything so far (a wait for earlier
    GPU work), a gate and the post-work belong to the previous step in program order; a wake belongs to this one."""
    if gpu_on and not clk.on:
        clk.d.t_prev, clk.d.e_prev = clk.d.t, clk.d.e
        clk.set_power(True)
    else:
        clk.set_power(gpu_on)
        clk.d.t_prev, clk.d.e_prev = clk.d.t, clk.d.e
    t0, e0 = clk.d.t, clk.d.e
    clk.cpu(post_s, post_pc)
    clk.access(post_pa, post_s)
    clk.d.t_prev += clk.d.t - t0
    clk.d.e_prev += clk.d.e - e0


def advance(problem: Problem, st: State, i: int, j: int, gpu_on: bool, mem=_DEFAULT,
            p_int: float = 0.0, var: Variant | None = None) -> tuple[State, Delta] | None:
    """Run step i with variant j placed in memory `mem` (default: the variant's first placement) and GPU power
    `gpu_on` during the step. None if infeasible. var: the variant already resolved for the whole plan
    (resolved(): placement and producer_adj); the incremental searches leave it None (base cost)."""
    step = problem.steps[i]
    v0 = step.variants[j]
    v: Variant = var if var is not None else v0.at(v0.placements[0] if mem is _DEFAULT else mem)
    if v.uses_gpu and not gpu_on:
        return None
    clk = _Clock(problem, st, p_int)
    if clk.r > 0 and (clk.win == 0 or v.uses_gpu):
        clk.wait()
    pa = problem.board.var_access(v)
    pc = v.p_cpu_active
    if v.uses_gpu:  # previous post-work and this pre-work run in the gap, before the wake
        clk.cpu(st.post_s, st.post_pc)
        clk.access(st.post_pa, st.post_s)
        clk.d.t_prev, clk.d.e_prev = clk.d.t, clk.d.e
        clk.cpu(v.restore_s, v.p_restore)      # gated plan: rewrite the step's persistent bytes
        clk.cpu(v.cpu_pre_s, pc)
        clk.access(pa, v.cpu_pre_s)
        clk.set_power(True)
    else:
        _prev_power_and_post(clk, gpu_on, st.post_s, st.post_pc, st.post_pa)
    if not _convert(problem, clk, "layout", st.layout, v.layout_in, step.in_bytes):
        return None
    if not _convert(problem, clk, "mem", st.memory, v.memory, step.in_bytes):
        return None
    t0, w0 = clk.d.t, clk.d.wait_s
    if v.engine == "cpu":
        had_inflight = clk.r > 0
        clk.cpu(v.cpu_busy_s, pc)
        if had_inflight and clk.r > 0:
            clk.win -= 1
    elif v.engine == "gpu":
        clk.cpu(v.cpu_busy_s, pc)
        clk.launch(v)
    else:  # gpu_batched: two half lists; each half's GPU work overlaps the CPU work queued behind it
        _batched_core(clk, v, pc)
    if v.uses_gpu:
        if v.async_window == 0 or clk.r == 0:
            clk.wait()
        else:
            clk.win = v.async_window
    clk.access(pa, clk.d.t - t0)  # core (async GPU work still in flight is not charged access power)
    clk.d.t_k, clk.d.w_k = clk.d.t - t0, clk.d.wait_s - w0
    clk.d.err += v.err_est
    layout = v.layout_out if v.layout_out is not None else st.layout
    memory = v.memory if v.memory is not None else st.memory
    return clk.state(layout, memory, v.cpu_post_s, pa, pc), clk.d


def finish(problem: Problem, st: State, between_on: bool, p_int: float = 0.0) -> Delta | None:
    """End of frame: wait for the GPU, convert to the output layout/memory, set the between-frame GPU power."""
    clk = _Clock(problem, st, p_int)
    clk.wait()
    clk.cpu(st.post_s, st.post_pc)
    clk.access(st.post_pa, st.post_s)
    if not _convert(problem, clk, "layout", st.layout, problem.output_layout, 0):
        return None
    if not _convert(problem, clk, "mem", st.memory, problem.output_memory, 0):
        return None
    clk.set_power(between_on)
    _io_out(problem, clk)
    clk.d.t_prev, clk.d.e_prev = clk.d.t, clk.d.e    # all of it closes the last step
    return clk.d


def io_pc(seconds: float, joules: float) -> float | None:
    return joules / seconds if seconds > 0 else None


def io_in_delta(problem: Problem, between_on: bool, p_int: float = 0.0, share: float = 1.0) -> Delta:
    """run_io: run()'s copy of the caller's input into input_memory, before step 0 (GPU in its between-frames
    state); share: the part of it the plan makes (io_in_share). The search, the evaluator and the MILP charge it
    identically."""
    clk = _Clock(problem, State(between_on, None, None), p_int)
    clk.cpu(problem.io_in_s * share if share != 1.0 else problem.io_in_s, io_pc(problem.io_in_s, problem.io_in_e))
    return clk.d


def io_in_share(problem: Problem, gated: bool, mem_of) -> float:
    """follow-up (Problem.io_direct): the fraction of run()'s input copy into input_memory a plan makes. An input
    marked direct whose readers (mem_of(step): the reader's placed memory) all sit in one memory other than
    input_memory (None counts as input_memory: read in place) goes from the caller straight there (emit.direct_inputs),
    so its share by bytes is not charged; gated plans copy every input (the readers' memory may be off at the
    frame start). 1.0 = the whole copy (also every problem without io_direct)."""
    if not problem.io_direct or gated or problem.io_in_s <= 0:
        return 1.0
    gi = problem.input_list()
    tot = sum(b for b, _ in gi)
    saved = 0
    for (b, readers), ok in zip(gi, problem.io_direct):
        if ok and b > 0:
            ms = {mem_of(r) for r in readers}
            if len(ms) == 1 and None not in ms and problem.input_memory not in ms:
                saved += b
    return 1.0 - saved / tot if saved else 1.0


def _io_out(problem: Problem, clk: "_Clock") -> None:
    """run_io: run()'s copy of the result into the caller's buffer, charged after the frame-end transition."""
    clk.cpu(problem.io_out_s, io_pc(problem.io_out_s, problem.io_out_e))


def start_state(problem: Problem, between_on: bool) -> State:
    return State(between_on, problem.input_layout, problem.input_memory)


# ----------------------------------------------------------------------------------------------- plans + metrics

@dataclass(frozen=True)
class Plan:
    choices: tuple[int, ...]   # variant index per step
    gpu_on: tuple[bool, ...]   # GPU power during each step
    between_on: bool           # GPU power between frames (also the state at frame start: frames repeat)
    mem: tuple | None = None   # placement per step (memory of its working buffers and output tensor);
                               # None = each variant's first placement
    levels: str | None = field(default=None, compare=False)  # objective whose low-power choice the plan runs with (gate level per gated interval,
                               # list-wait level per GPU step, idle state between frames; gfxc.plan.levels);
                               # None = energy. Not part of ident() / ==: the same code shape, other level settings.
    gated: bool = False        # the board's gateable memories (BoardModel.mem_gate) are powered per step
                               # phase (gfxc.plan.memgate) instead of for the whole frame

    def placement(self, problem: Problem, i: int):
        if self.mem is not None:
            return self.mem[i]
        return problem.steps[i].variants[self.choices[i]].placements[0]

    def normalized(self, problem: Problem) -> "Plan":
        return Plan(self.choices, self.gpu_on, self.between_on,
                    tuple(self.placement(problem, i) for i in range(len(self.choices))), self.levels, self.gated)

    def with_levels(self, objective: str | None) -> "Plan":
        return self if objective == self.levels else Plan(self.choices, self.gpu_on, self.between_on, self.mem,
                                                          objective, self.gated)

    def ident(self):
        return (self.choices, self.gpu_on, self.between_on, self.mem) + ((True,) if self.gated else ())


def resolved(problem: Problem, plan: Plan) -> list[Variant]:
    rv = [problem.steps[i].variants[j].at(plan.placement(problem, i)) for i, j in enumerate(plan.choices)]
    for i, v in enumerate(rv):           # Variant.producer_adj: cost that follows the producer's variant
        for j, u, d_s, p_w in v.producer_adj:
            if j < len(rv) and problem.steps[j].variants[plan.choices[j]].name == u:
                rv[i] = v = replace(v, gpu_busy_s=v.gpu_busy_s + d_s, p_gpu_busy=v.p_gpu_busy if p_w is None else p_w,
                                    producer_adj=())
    if plan.gated:
        from .memgate import gated_variant
        rv = [gated_variant(problem.board, v) for v in rv]
    return rv


@dataclass
class Metrics:
    feasible: bool
    reason: str = ""
    latency_s: float = float("inf")
    e_active_J: float = float("inf")
    energy_J: float = float("inf")     # per frame, including idle time up to the frame period
    avg_power_W: float = float("inf")
    cpu_busy_s: float = float("inf")
    cpu_free_s: float = float("-inf")
    gpu_busy_s: float = 0.0
    gpu_idle_on_s: float = 0.0
    err_sum: float = 0.0
    n_wake: int = 0
    n_gate: int = 0
    wait_levels: tuple = ()           # list-wait level per step (boards with wait_levels; 0 = WFI)
    idle_state: int = 0               # CPU state between frames (boards with idle_states; 0 = p_cpu_sleep)
    memories: tuple[str, ...] = field(default_factory=tuple)           # powered during the frame
    memories_retained: tuple[str, ...] = field(default_factory=tuple)  # retained between frames
    mem_extra_groups: dict = field(default_factory=dict)  # grouped memory -> powered groups beyond the first
    gated: bool = False                # gateable memories powered per phase (Plan.gated)
    mem_gate_cycles: dict = field(default_factory=dict)   # gated memory -> power-ups per frame

    @property
    def edp_Js(self) -> float:
        """Energy-delay product (J*s) of one frame: energy_J (including idle up to the frame period) x latency_s."""
        return self.energy_J * self.latency_s

    def as_dict(self) -> dict:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__}
        if not self.gated:            # fields only on gated plans (others print as before)
            d.pop("gated"), d.pop("mem_gate_cycles")
        d["edp_Js"] = self.edp_Js
        return d


def plan_memories(problem: Problem, plan: Plan) -> tuple[str, ...]:
    """Memories powered during the frame: placements, extra memories, problem input/output memories."""
    ms = {m for v in resolved(problem, plan) for m in v.memories}
    ms |= {problem.input_memory, problem.output_memory}
    ms.discard(None)
    return tuple(sorted(ms))


def plan_retained(problem: Problem, plan: Plan) -> tuple[str, ...]:
    """Memories that must keep their content between frames (extra memories, placements holding static bytes)."""
    return tuple(sorted({m for v in resolved(problem, plan) for m in v.retained}))


def between_power(problem: Problem, mems, between_on: bool) -> float:
    b = problem.board
    return b.p_cpu_sleep + sum(b.p_mem_retain.get(m, 0.0) for m in mems) + (b.p_gpu_between if between_on else 0.0)


def mem_active_power(problem: Problem, mems) -> float:
    return sum(problem.board.p_mem_active.get(m, 0.0) for m in mems)


def group_active_power(problem: Problem, xg: dict) -> float:
    return sum(problem.board.p_mem_group_active.get(m, 0.0) * k for m, k in xg.items())


def group_retain_power(problem: Problem, xg: dict, keep) -> float:
    return sum(problem.board.p_mem_group_retain.get(m, 0.0) * k for m, k in xg.items() if m in keep)


def _add_io_in(problem: Problem, plan: Plan, tot: Delta, per: list | None, p_int: float) -> None:
    """the run() input copy, before step 0; step_breakdown attributes it to 'start' (the part of step 0's
    segment before the step)."""
    if problem.io_in_s <= 0:
        return
    rv = resolved(problem, plan) if problem.io_direct else None
    sh = io_in_share(problem, plan.gated, lambda r: rv[r].memory) if rv is not None else 1.0
    if sh <= 0:
        return                                   # follow-up: every input goes straight to its readers
    d0 = io_in_delta(problem, plan.between_on, p_int, sh)
    tot += d0
    if per:
        per[0] += Delta(t=d0.t, e=d0.e, cpu_busy=d0.cpu_busy, gpu_idle=d0.gpu_idle, t_prev=d0.t, e_prev=d0.e)


def _run_chain(problem: Problem, plan: Plan, per: list | None = None, p_int: float = 0.0):
    n = len(problem.steps)
    st = start_state(problem, plan.between_on)
    tot = Delta()
    out_mem = []
    rv = resolved(problem, plan)
    for i in range(n):
        res = advance(problem, st, i, plan.choices[i], plan.gpu_on[i], plan.placement(problem, i), p_int, rv[i])
        if res is None:
            return None, f"infeasible at step {i} ({problem.steps[i].name})", None
        st, d = res
        tot += d
        if per is not None:
            per.append(d)
        out_mem.append(st.memory)
    d = finish(problem, st, plan.between_on, p_int)
    if d is None:
        return None, "no conversion to the output layout/memory", None
    tot += d
    if per is not None:
        per.append(d)
    _add_io_in(problem, plan, tot, per, p_int)
    return tot, "", out_mem


def _run_dag(problem: Problem, plan: Plan, per: list | None = None, p_int: float = 0.0):
    """Explicit-edge semantics (used for DAGs and by the MILP): steps run in index order (a topological order); at
    step i: GPU power transition, then one conversion per incoming edge (producer's output layout/memory -> this
    variant's input), or from the problem input for a source step, then the variant (synchronous only); a sink step
    converts its output to the problem output layout/memory right after it runs. None layout/memory = no conversion.
    A tensor read by several consumers in the same memory is copied once, at the first of them (layout conversions
    stay per edge).
    """
    n = len(problem.steps)
    ins = [[] for _ in range(n)]
    has_out = [False] * n
    for j, i, nb in problem.edge_list():
        ins[i].append((j, nb))
        has_out[j] = True
    on = plan.between_on
    post, post_pa, post_pc = 0.0, 0.0, None
    copied = set()  # (producer, memory): one copy per tensor and destination memory, made at its first consumer
    tot = Delta()
    lay_out, mem_out = [None] * n, [None] * n
    rv = resolved(problem, plan)
    for i in range(n):
        v = rv[i]
        if v.async_window:
            return None, f"async_window not supported with explicit edges (step {problem.steps[i].name})", None
        if v.uses_gpu and not plan.gpu_on[i]:
            return None, f"infeasible at step {i} ({problem.steps[i].name})", None
        clk = _Clock(problem, State(on, None, None), p_int)
        pa = problem.board.var_access(v)
        pc = v.p_cpu_active
        if v.uses_gpu:
            clk.cpu(post, post_pc)
            clk.access(post_pa, post)
            clk.d.t_prev, clk.d.e_prev = clk.d.t, clk.d.e
            clk.cpu(v.restore_s, v.p_restore)    # gated plan: rewrite the step's persistent bytes
            clk.cpu(v.cpu_pre_s, pc)
            clk.access(pa, v.cpu_pre_s)
            clk.set_power(True)
        else:
            _prev_power_and_post(clk, plan.gpu_on[i], post, post_pc, post_pa)
        post, post_pa, post_pc = v.cpu_post_s, pa, pc
        srcs = ins[i] or [(None, problem.steps[i].in_bytes)]
        for j, nb in srcs:
            la = problem.input_layout if j is None else lay_out[j]
            ma = problem.input_memory if j is None else mem_out[j]
            if not _convert(problem, clk, "layout", la, v.layout_in, nb):
                return None, f"no conversion into step {i} ({problem.steps[i].name})", None
            if j is not None and (j, v.memory) in copied:
                continue  # tensor j already copied into this memory for an earlier consumer: reuse the copy
            if not _convert(problem, clk, "mem", ma, v.memory, nb):
                return None, f"no conversion into step {i} ({problem.steps[i].name})", None
            if j is not None and ma is not None and v.memory is not None and ma != v.memory:
                copied.add((j, v.memory))
        t0, w0 = clk.d.t, clk.d.wait_s
        if v.engine == "cpu":
            clk.cpu(v.cpu_busy_s, pc)
        elif v.engine == "gpu":
            clk.cpu(v.cpu_busy_s, pc)
            clk.launch(v)
        else:
            _batched_core(clk, v, pc)
        clk.wait()
        clk.access(pa, clk.d.t - t0)
        lay_out[i] = v.layout_out if v.layout_out is not None else v.layout_in
        mem_out[i] = v.memory
        if not has_out[i]:
            if not _convert(problem, clk, "layout", lay_out[i], problem.output_layout, 0) or \
                    not _convert(problem, clk, "mem", mem_out[i], problem.output_memory, 0):
                return None, "no conversion to the output layout/memory", None
        clk.d.t_k, clk.d.w_k = clk.d.t - t0, clk.d.wait_s - w0
        clk.d.err += v.err_est
        tot += clk.d
        if per is not None:
            per.append(clk.d)
        on = clk.on
    clk = _Clock(problem, State(on, None, None), p_int)
    clk.cpu(post, post_pc)
    clk.access(post_pa, post)
    clk.set_power(plan.between_on)
    _io_out(problem, clk)
    clk.d.t_prev, clk.d.e_prev = clk.d.t, clk.d.e    # all of it closes the last step
    tot += clk.d
    if per is not None:
        per.append(clk.d)
    _add_io_in(problem, plan, tot, per, p_int)
    return tot, "", mem_out


def aligned(problem: Problem, nbytes) -> int:
    a = int(problem.board.mem_align)
    return -(-int(nbytes) // a) * a if a > 1 else int(nbytes)


def tensors(problem: Problem) -> list[tuple]:
    """The buffers of the data flow for capacity accounting, independent of the plan: (key, producer, bytes,
    consumers). One per step output (key ("t", j), producer j, bytes = the largest of its out-edges, or out_bytes for
    a sink; consumers sorted) and one per graph input (key ("in", k), producer None, consumers = its readers)."""
    n = len(problem.steps)
    cons, nbytes = [[] for _ in range(n)], [None] * n
    for j, i, nb in problem.edge_list():
        cons[j].append(i)
        nbytes[j] = max(nbytes[j] or 0, int(nb))
    out = [(("t", j), j, (nbytes[j] if cons[j] else int(problem.steps[j].out_bytes)), tuple(sorted(set(cons[j]))))
           for j in range(n)]
    out += [(("in", k), None, int(nb), tuple(sorted(set(r)))) for k, (nb, r) in enumerate(problem.input_list())]
    return out


def residency(problem: Problem, plan: Plan, out_mem) -> list[tuple]:
    """Every buffer the plan holds and when, as the capacity rows count it: (key, memory, first step, last step,
    bytes rounded up to mem_align). key ("t", j) / ("in", k): the tensor in its home memory (the producer's placement
    from j to its last consumer, a sink to the frame end; a graph input in input_memory from step 0 to its last
    reader); ("t", j, m) / ("in", k, m): its copy in memory m != home, from the first to the last consumer placed in
    m (one copy per tensor and memory, as the evaluator charges and the generated code holds)."""
    n = len(problem.steps)
    rv = resolved(problem, plan)
    out = []
    for key, j, nb, cons in tensors(problem):
        home = problem.input_memory if j is None else out_mem[j]
        b = aligned(problem, nb)
        if home is None or not b or (j is None and not cons):
            continue            # no memory (the evaluator makes no copies from None either), no bytes, no reader
        out.append((key, home, 0 if j is None else j, max(cons) if cons else n - 1, b))
        span = {}
        for i in cons:
            mb = rv[i].memory
            if mb is not None and mb != home:
                lo, hi = span.get(mb, (i, i))
                span[mb] = (min(lo, i), max(hi, i))
        for mb, (lo, hi) in sorted(span.items()):
            out.append((key + (mb,), mb, lo, hi, b))
    return out


def mem_usage(problem: Problem, plan: Plan, out_mem) -> list[dict]:
    """Bytes the plan holds per memory at every step p (reserved bytes not included): static bytes of the chosen
    variants (in their placement), the work bytes of step p's variant (only while it runs), plus every buffer of
    `residency` live at p."""
    n = len(problem.steps)
    static = {}
    rv = resolved(problem, plan)
    for v in rv:
        if v.memory is not None:
            static[v.memory] = static.get(v.memory, 0) + v.static_bytes
        for mm, nb in v.static_elsewhere:          # gated plan: command lists in the heap memory
            static[mm] = static.get(mm, 0) + nb
    out = []
    for p in range(n):
        use = dict(static)
        if rv[p].memory is not None and rv[p].work_bytes:
            use[rv[p].memory] = use.get(rv[p].memory, 0) + rv[p].work_bytes
        out.append(use)
    for _, m, lo, hi, b in residency(problem, plan, out_mem):
        for p in range(lo, hi + 1):
            out[p][m] = out[p].get(m, 0) + b
    return out


def _reserved(problem: Problem, plan: Plan) -> dict:
    if not plan.gated:
        return problem.board.mem_reserved
    from .memgate import plan_reserved
    return plan_reserved(problem, plan)


def capacity_violation(problem: Problem, plan: Plan, out_mem) -> str:
    """Per-bank capacity (reserved + mem_usage against mem_capacity). Empty string if within capacity."""
    cap = problem.board.mem_capacity
    if not cap:
        return ""
    res = _reserved(problem, plan)
    heap = {}                  # Problem.caps_without_heap: the display-list heap bytes those rows leave out
    if problem.caps_without_heap:
        for v in resolved(problem, plan):
            if v.memory is not None and v.heap_bytes:
                heap[v.memory] = heap.get(v.memory, 0) + v.heap_bytes
    for p, use in enumerate(mem_usage(problem, plan, out_mem)):
        for m, c in cap.items():
            u = use.get(m, 0) + res.get(m, 0)
            if u > c:
                return f"memory {m} over capacity at step {p}: {u} > {c} bytes (reserved {res.get(m, 0)})"
        for m, c in problem.caps_without_heap:
            if m not in cap:
                continue
            u = use.get(m, 0) + res.get(m, 0) - heap.get(m, 0)
            if u > c:
                return (f"memory {m} over its capacity without the list heap at step {p}: {u} > {c} bytes "
                        f"(reserved {res.get(m, 0)})")
    return ""


def extra_groups(problem: Problem, plan: Plan, out_mem) -> dict:
    """Powered groups beyond the first, per grouped memory, from the plan's peak resident bytes plus the reserved
    bytes (which sit in the first group)."""
    b = problem.board
    if not b.mem_group_bytes:
        return {}
    use = mem_usage(problem, plan, out_mem)
    out = {}
    for m in b.mem_group_bytes:
        k = b.extra_groups(m, max((u.get(m, 0) for u in use), default=0) + _reserved(problem, plan).get(m, 0))
        if k:
            out[m] = k
    return out


def _base(problem: Problem, plan: Plan, per: bool = False) -> dict:
    """Base accounting of one plan (every gate pair at the base level, base waits, base sleep between frames):
    {"metrics": failed Metrics} or {tot, per, out_mem, mems, keep, xg, pm, p_btw}."""
    n = len(problem.steps)
    if len(plan.choices) != n or len(plan.gpu_on) != n or (plan.mem is not None and len(plan.mem) != n):
        return {"metrics": Metrics(False, "plan length != number of steps")}
    for i, j in enumerate(plan.choices):
        if plan.placement(problem, i) not in problem.steps[i].variants[j].placements:
            return {"metrics": Metrics(False, f"step {problem.steps[i].name}: placement "
                                              f"{plan.placement(problem, i)!r} not offered")}
    mems = plan_memories(problem, plan)
    gm = tuple(m for m in problem.board.mem_gate) if plan.gated else ()
    if plan.gated:
        from .memgate import gate_blocked
        if not set(gm) & set(mems):
            return {"metrics": Metrics(False, "gated plan without a gateable memory in use")}
        if any(gate_blocked(problem.board, v) for v in resolved(problem, plan)):
            return {"metrics": Metrics(False, "gated plan with a CPU variant keeping static bytes in a gated memory")}
        from .memgate import heap_violation
        why = heap_violation(problem, resolved(problem, plan))
        if why:
            return {"metrics": Metrics(False, why)}
    pl = [] if (per or plan.gated) else None
    tot, why, out_mem = (_run_chain if problem.edges is None else _run_dag)(
        problem, plan, pl, problem.board.idle_interaction(mems))
    if tot is None:
        return {"metrics": Metrics(False, why)}
    why = capacity_violation(problem, plan, out_mem)
    if why:
        return {"metrics": Metrics(False, why)}
    keep = tuple(m for m in plan_retained(problem, plan) if m not in gm)
    xg = extra_groups(problem, plan, out_mem)
    mems_w = tuple(m for m in mems if m not in gm)           # powered for the whole frame
    xg_w = {m: k for m, k in xg.items() if m not in gm}
    pm = mem_active_power(problem, mems_w) + group_active_power(problem, xg_w)
    p_btw = between_power(problem, keep, plan.between_on) + group_retain_power(problem, xg, keep)
    gate = None
    if plan.gated:
        from .memgate import phase_durations, schedule
        io_t = io_in_delta(problem, plan.between_on).t if problem.io_in_s > 0 else 0.0
        dur, wk = phase_durations(pl, len(problem.steps), io_t)
        coef = pm - (p_btw if problem.frame_period_s is not None else 0.0)
        gate = schedule(problem, resolved(problem, plan), out_mem, dur, wk, xg, coef)
    return {"metrics": None, "tot": tot, "per": pl, "out_mem": out_mem, "mems": mems, "keep": keep, "xg": xg,
            "pm": pm, "p_btw": p_btw, "gate": gate}


def has_levels(board) -> bool:
    return bool(board.gate_levels or board.wait_levels or board.idle_states)


def variant_engine(v) -> str:
    """the engine unit a variant runs on: "G" (primary engine), "D" (@dma2d unit) or "" (CPU; silu_fused
    emits no code)."""
    if v.engine == "cpu" or v.name.split("@")[0] == "silu_fused":
        return ""
    return "D" if v.name.split("@")[-1] == "dma2d" else "G"


def plan_engine_key(problem: Problem, plan: Plan) -> str:
    """"G" / "D" / "GD" / "" for the engines plan runs (G = primary engine variants, D = @dma2d unit variants;
    silu_fused emits no code)."""
    es = {variant_engine(st.variants[k]) for st, k in zip(problem.steps, plan.choices)}
    return ("G" if "G" in es else "") + ("D" if "D" in es else "")


def evaluate(problem: Problem, plan: Plan) -> Metrics:
    """Reference accounting for one fully specified plan; on boards with low-power levels (gate levels, wait levels,
    idle states) with the choice that is best for plan.levels (gfxc.plan.levels; None = energy). on a board
    with engine_set, priced with the wake / gate / powered-idle values of the engines the plan runs."""
    if problem.board.engine_set:
        es = problem.board.engine_set.get(plan_engine_key(problem, plan))
        if es is not None:
            from dataclasses import replace as _rp
            problem = _rp(problem, board=_rp(problem.board, gpu_wake_s=es[0], gpu_gate_s=es[1], p_gpu_idle=es[2],
                                             engine_set={}))
    b = problem.board
    lv = has_levels(b)
    if lv:
        from .levels import LEGACY
        if LEGACY[0]:                 # planner level fallback: the accounting before
            from .legacy import evaluate as _legacy_evaluate
            return _legacy_evaluate(problem, plan)
    base = _base(problem, plan, per=lv)
    if base["metrics"] is not None:
        return base["metrics"]
    tot, mems, keep, xg, pm, p_btw = base["tot"], base["mems"], base["keep"], base["xg"], base["pm"], base["p_btw"]
    gate = base.get("gate")
    g_t, g_e = (gate["t"], gate["e"]) if gate else (0.0, 0.0)
    T = problem.frame_period_s
    period = T
    if lv:
        from .levels import solve
        r = solve(problem, plan, base)
        if not r.feasible:
            lat = tot.t
            return Metrics(False, f"latency exceeds frame period {T:.6g} s", latency_s=lat)
        lat, cpu, e_active, idle, n_skip = r.latency_s, r.cpu_busy_s, r.e_active_J, r.idle_state, r.n_skip
        wl = tuple(w[0] for w in r.waits) if b.wait_levels else ()
        energy = e_active + (r.e_btw_J or 0.0)
        if T is None:
            period = lat
    else:
        lat, cpu, n_skip, idle, wl = tot.t + g_t, tot.cpu_busy + g_t, 0, 0, ()
        e_active = tot.e + g_e + pm * lat
        if T is not None:
            if lat > T * (1 + 1e-12):
                return Metrics(False, f"latency {lat:.6g} s exceeds frame period {T:.6g} s", latency_s=lat)
            energy = e_active + p_btw * (T - lat)
        else:
            energy = e_active
            period = lat
    return Metrics(True, "", latency_s=lat, e_active_J=e_active, energy_J=energy,
                   avg_power_W=energy / period if period > 0 else 0.0, cpu_busy_s=cpu,
                   cpu_free_s=period - cpu, gpu_busy_s=tot.gpu_busy, gpu_idle_on_s=tot.gpu_idle,
                   err_sum=tot.err, n_wake=tot.n_wake - n_skip, n_gate=tot.n_gate - n_skip, wait_levels=wl,
                   idle_state=idle, memories=mems,
                   memories_retained=keep, mem_extra_groups=xg, gated=plan.gated,
                   mem_gate_cycles=dict(gate["cycles"]) if gate else {})


def step_breakdown(problem: Problem, plan: Plan, _raw: bool = False) -> dict:
    """Per-step time and energy of one plan as the generated code runs the steps, for joining with on-board
    per-step timestamps. evaluate() charges a GPU step's CPU post-work (combine) and the gate after it to the NEXT
    step's segment (they run in the gap before its power transition); the code runs them at the end of the GPU step
    itself, so here they are moved back: step i = its own conversions (copies), pre-work, wake, core, then its gate
    and post-work. Memory-active power (a whole-plan term in evaluate) is charged pro rata to each step's time.
    'start' is what precedes step 0 at frame start (a gate from the between-frames state, if any).
    Exact: sum of t_s over start + steps == latency_s and sum of e_J == e_active_J of evaluate()."""
    n = len(problem.steps)
    per: list[Delta] = []
    tot, why, out_mem = (_run_chain if problem.edges is None else _run_dag)(
        problem, plan, per, problem.board.idle_interaction(plan_memories(problem, plan)))
    if tot is None:
        raise ValueError(why)
    assert len(per) == n + 1
    gate = None
    if plan.gated:      # whole-frame memory power without the gated memories; their phases charged below
        base = _base(problem, plan)
        if base["metrics"] is not None:
            raise ValueError(base["metrics"].reason)
        pm, gate = base["pm"], base["gate"]
    else:
        pm = mem_active_power(problem, plan_memories(problem, plan)) + \
            group_active_power(problem, extra_groups(problem, plan, out_mem))
    rows = []
    for i in range(n):
        d, nx = per[i], per[i + 1]
        t = d.t - d.t_prev + nx.t_prev
        e = d.e - d.e_prev + nx.e_prev
        rows.append({"step": problem.steps[i].name, "index": i, "t_s": t, "e_J": e + pm * t, "e_mem_J": pm * t,
                     "t_own_s": d.t - d.t_prev, "t_tail_s": nx.t_prev})
    start = {"t_s": per[0].t_prev, "e_J": per[0].e_prev + pm * per[0].t_prev}
    lat, e_tot = tot.t, tot.e + pm * tot.t
    if gate is not None:   # gated memory: each phase's on-energy and power cycles to its step (I: start, F: last)
        for q, (tq, eq) in enumerate(zip(gate["t_ph"], gate["e_ph"])):
            row = start if q == 0 else rows[min((q - 1) // 2, n - 1)]
            row["t_s"] += tq
            row["e_J"] += eq + pm * tq
            if "e_mem_J" in row:
                row["e_mem_J"] += eq + pm * tq
            lat += tq
            e_tot += eq + pm * tq
    if has_levels(problem.board) and not _raw:
        # chosen low-power options (gfxc.plan.levels): gate levels charged to the step whose end gates (frame start:
        # 'start'), wait levels to the step whose waits sleep
        from .levels import solve
        r = solve(problem, plan)
        if r is not None and r.feasible:
            for iv in r.intervals:
                row = start if iv.gate_owner == "between" else rows[iv.gate_owner]
                row["t_s"] += iv.d_t
                row["e_J"] += iv.d_e + pm * iv.d_t
                row["gate_level"] = iv.level
                lat += iv.d_t
                e_tot += iv.d_e + pm * iv.d_t
            if problem.board.wait_levels:
                for row, (lv, dt, de) in zip(rows, r.waits):
                    row["t_s"] += dt
                    row["e_J"] += de + pm * dt
                    row["wait_level"] = lv
                    lat += dt
                    e_tot += de + pm * dt
    return {"start": start, "steps": rows, "latency_s": lat, "e_active_J": e_tot, "p_mem_active_W": pm}


def gate_intervals(problem: Problem, plan: Plan) -> list:
    """Gated intervals of the plan with their chosen gate levels (gfxc.plan.gating / levels, for plan.levels)."""
    if not problem.board.gate_levels:
        return []
    from .levels import solve
    r = solve(problem, plan)
    return r.intervals if r is not None and r.feasible else []
