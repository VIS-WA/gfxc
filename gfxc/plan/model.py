"""Planner input model (independent of the IR).

Contract: ("Planner input"). A problem is an ordered chain of steps; each step has
variants (cpu | gpu | gpu_batched) with times, layouts, memory, exactness and an error estimate; plus a board power
model and a frame period. Units are SI throughout: seconds, watts, joules, bytes.

Fields beyond the contract are optional and default to "no effect" (listed in BoardModel / Variant docstrings):
p_cpu_wait, gpu_wake_s, gpu_gate_s, p_mem_active, p_mem_retain, conversions, f_cpu_hz, f_gpu_hz, async_window,
in_bytes, static_bytes, mem_capacity, edges (DAG), cpu_pre_s, cpu_post_s, Variant.p_gpu_busy,
extra_memories, p_gpu_idle_cg_cpu_ds, Variant/MemCost/Conversion.p_access, mem_group_bytes (+ group powers),
mem_reserved, mem_align, Step.out_bytes, Problem.graph_inputs, p_gpu_idle_cpu_busy, p_mem_gpu_idle_cpu_busy.

Capacity accounting (timeline.residency / mem_usage, the MILP capacity rows): per memory and step q,
  reserved bytes (firmware: stack, heap, runtime statics) + static bytes of the chosen variants + work bytes of step q
  + every buffer live at q: a step output in its placement from the step to its last consumer (a sink: to the frame
  end), a graph input in input_memory from step 0 to its last reader, and a copy of a tensor into another memory from
  its first to its last consumer placed there; each buffer rounded up to mem_align bytes.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any, Mapping, Sequence

ENGINES = ("cpu", "gpu", "gpu_batched")
GPU_ENGINES = ("gpu", "gpu_batched")


@dataclass(frozen=True)
class MemCost:
    """Cost of a variant when its working buffers (inputs it reads after any copy, the output tensor it writes) live
    in one memory. None = the variant's base value."""

    cpu_busy_s: float | None = None
    gpu_busy_s: float | None = None
    cpu_pre_s: float | None = None
    cpu_post_s: float | None = None
    static_bytes: int | None = None
    p_access: float | None = None
    work_bytes: int | None = None
    estimated: bool | None = None   # this placement's cost uses extrapolated (not measured) profile rows
    est_err_s: float | None = None  # F4: seconds of cost-model error of this placement's estimated parts
    segments: tuple | None = None   # this placement's Variant.segments
    list_bytes: int | None = None   # part of static_bytes that is the engine's recorded command lists
    list_heap_bytes: int | None = None   # list heap bytes those lists take in MemGate.heap_memory when gated
    e_unc_J: float | None = None    # this placement's Variant.e_unc_J
    heap_bytes: int | None = None   # this placement's Variant.heap_bytes


@dataclass(frozen=True)
class Variant:
    """One way to run a step.

    engine "cpu": CPU busy for cpu_busy_s.
    engine "gpu": CPU part (record/pack/combine, cpu_busy_s) then GPU part (gpu_busy_s) while the CPU waits.
    engine "gpu_batched": two half-batch GPU lists, each overlapped with the CPU work queued behind it (pack of the
      next half, combine of the previous one; timeline.batched_halves); with cpu_pre_s = cpu_post_s = 0 the CPU part
      and GPU part overlap fully. With Variant.segments (gpu_nband) the core is len(segments) lists instead,
      list k overlapped with its own share of the CPU part (timeline.batched_segments).
    cpu_pre_s / cpu_post_s (GPU engines): CPU work that does not need the GPU powered, done before the wake (pack)
      and after the GPU result (combine); they run under the power state of the gap before/after the step, so a
      tightly gated plan does them with the GPU off.
    async_window (GPU engines): number of following steps that may start before this step's GPU work must be
      waited for (0 = synchronous). Models GPU work left in flight, e.g. two frames in flight.
    memory: memory the step's buffers live in (None = no constraint, tensor stays where it is).
    layout_in/layout_out: data layout consumed/produced (None = pass-through, no conversion).
    """

    name: str
    engine: str
    cpu_busy_s: float
    gpu_busy_s: float = 0.0
    layout_in: str | None = None
    layout_out: str | None = None
    memory: str | None = None
    exact: bool = True
    err_est: float = 0.0
    cycles_cpu: float | None = None
    cycles_gpu: float | None = None
    async_window: int = 0
    # name of a variant of the same step whose output values this one reproduces bit for bit (gpu_rows -> gpu,
    # the same engine operations on row bands): the accuracy oracle and its no-good cuts treat the two as one inexact
    # choice (Step.value_class), so one verdict covers both and the search does not test the twin again
    values_of: str | None = None
    static_bytes: int = 0  # resident in `memory` for the whole frame (weights, command lists); capacity rows only
    work_bytes: int = 0    # resident in `memory` only while the step runs (scratch, GPU accumulators); capacity rows
    cpu_pre_s: float = 0.0   # GPU engines: CPU work before the GPU is needed (e.g. pack); runs before the wake
    cpu_post_s: float = 0.0  # GPU engines: CPU work after the GPU result (e.g. combine); runs after the next gate
    p_gpu_busy: float | None = None  # W, GPU-busy increment over p_cpu_wait for this variant's work (None = board)
    p_cpu_active: float | None = None  # W, CPU power while this variant's own CPU work runs (core, pre, post);
                                       # kernels differ (busy loop vs CMSIS vs memcpy); None = board value
    extra_memories: tuple[str, ...] = ()  # memories the variant also touches and that must keep their content
                                          # (command lists, planes): active power and retention are charged
    # W, memory-access power while this variant runs (pre-work, core incl. its GPU wait, post-work); None = the
    # board's p_mem_access summed over its memories. A kernel class whose power was measured with its buffers in a
    # memory already contains that memory's access power (pack/combine, GPU busy): it sets 0 (or the
    # measured increment) here so the access is not charged twice.
    p_access: float | None = None
    # Placement options: ((memory, MemCost), ...). Empty = the variant runs in `memory` only. The planner
    # picks one memory per step; the step's output tensor lives there and inputs elsewhere are copied in
    # (board conversions "mem:a->b"), which also enforces the same-memory rule for GPU blits.
    mem_costs: tuple[tuple[str, MemCost], ...] = ()
    # name of the variant of the same step this one refines (gamma 1 conv twins): same code shape and
    # buffers, cheaper, a different approximation. With an accuracy oracle the planner searches without refinements
    # and then tries them on the chosen plan (planner._refine); without one they are ordinary variants.
    refines: str | None = None
    # the cost rests on extrapolated profile rows (a CPU kernel shape without a measured row: nearest-row
    # scaling / fit); a plan whose gain over CPU-only depends on such costs must clear Problem.min_gain
    estimated: bool = False
    # F4: cost-model error of the variant's estimated parts, seconds of CPU time: each part costed from a
    # nearest-row / fitted / proxy row (CPU kernel without its shape's row, engine pack / combine / conversion stage
    # without its geometry's row) x the leave-one-out error of its own kind (cost table). 0 = all measured. Used by
    # the per-kind cost-model margin (Problem.margin "kind", gfxc.plan.margin).
    est_err_s: float = 0.0
    # cost that depends on which variant produced this step's input. ((j, variant name at
    # step j, extra GPU seconds, p_gpu_busy or None), ...): when the plan runs step j as that variant, this variant's
    # engine time grows by the seconds (and its GPU-busy power becomes p_gpu_busy). Apollo4 gpu_lut / gpu_silu: the
    # palette-cache misses follow the LUT input's values, which an inexact producer (e.g. a gamma 1 conv twin) shifts.
    # Applied by timeline.resolved (evaluate, plan_to_dict, step_breakdown); the DP / MILP search costs the base value.
    producer_adj: tuple[tuple[int, str, float, float | None], ...] = ()
    # (gpu_nband): engine "gpu_batched" core as len(segments) lists run one after the other, list k taking
    # gpu_frac_k of gpu_busy_s while the CPU does cpu_frac_k of cpu_busy_s (combine of band k-1 + pack of band k+1 +
    # list overheads); ((gpu_frac, cpu_frac), ...), each column summing to 1. Empty = the two-halves model
    # (timeline.batched_halves).
    segments: tuple[tuple[float, float], ...] = ()
    # (SSRAM gating, BoardModel.mem_gate): list_bytes = the part of static_bytes that is the engine's recorded
    # command lists (they move to MemGate.heap_memory, list_heap_bytes there, in a gated plan); the rest of
    # static_bytes in a gated memory (input planes, LUT palettes) is lost at every power-down and rewritten before the
    # step (restore_s at p_restore, set by timeline.gated_variant; 0 in plans that keep the memory powered).
    list_bytes: int = 0
    list_heap_bytes: int = 0
    restore_s: float = 0.0
    p_restore: float | None = None
    static_elsewhere: tuple[tuple[str, int], ...] = ()   # (memory, bytes) held all frame outside `memory`
    # (STM32N6): energy uncertainty (J) of the parts of this variant priced with a proxy power class (no
    # measured class of its own): the spread between the low and high bounds of those classes over their seconds
    # (energy profile board_model.class_bounds, gfxc.codegen.cost.n6_power_unc). 0 = every part at a measured class.
    # Used by the cost-model margin for the energy / edp objectives (gfxc.plan.margin).
    e_unc_J: float = 0.0
    # (accumulator pin room, pipeline.pin_problem): the part of static_bytes that is the engine's display-list
    # heap the pin-room problem charges per list. Problem.caps_without_heap rows leave it out, so the capacity an
    # earlier re-plan or a memory decision set (counted without the lists) still holds exactly. 0 elsewhere.
    heap_bytes: int = 0

    @property
    def placements(self) -> tuple[str | None, ...]:
        return tuple(m for m, _ in self.mem_costs) or (self.memory,)

    def at(self, memory: str | None) -> "Variant":
        """This variant resolved to one placement (costs from mem_costs)."""
        return _resolve(self, memory)

    @property
    def memories(self) -> tuple[str, ...]:
        """Memories active while this (resolved) variant runs: its placement plus extra_memories."""
        ms = set(self.extra_memories)
        if self.memory is not None:
            ms.add(self.memory)
        return tuple(sorted(ms))

    @property
    def retained(self) -> tuple[str, ...]:
        """Memories whose content must survive between frames: extra_memories, and the placement memory when the
        variant keeps static bytes (weights, lists) there. Tensors alone need the memory only while the frame runs."""
        ms = set(self.extra_memories)
        if self.memory is not None and self.static_bytes > 0:
            ms.add(self.memory)
        return tuple(sorted(ms))

    @property
    def uses_gpu(self) -> bool:
        return self.engine in GPU_ENGINES

    def validate(self) -> None:
        if self.engine not in ENGINES:
            raise ValueError(f"variant {self.name}: engine {self.engine!r} not in {ENGINES}")
        if self.cpu_busy_s < 0 or self.gpu_busy_s < 0 or self.err_est < 0:
            raise ValueError(f"variant {self.name}: negative time or error")
        if self.engine == "cpu" and (self.gpu_busy_s or self.async_window or self.cpu_pre_s or self.cpu_post_s):
            raise ValueError(f"variant {self.name}: cpu variant with GPU time, async_window or pre/post work")
        if self.cpu_pre_s < 0 or self.cpu_post_s < 0:
            raise ValueError(f"variant {self.name}: negative pre/post time")
        if self.p_cpu_active is not None and self.p_cpu_active < 0:
            raise ValueError(f"variant {self.name}: p_cpu_active < 0")
        if self.p_gpu_busy is not None and self.p_gpu_busy < 0:
            raise ValueError(f"variant {self.name}: p_gpu_busy < 0")
        if self.p_access is not None and self.p_access < 0:
            raise ValueError(f"variant {self.name}: p_access < 0")
        if self.engine == "cpu" and self.p_gpu_busy is not None:
            raise ValueError(f"variant {self.name}: cpu variant with p_gpu_busy")
        if self.cpu_post_s and self.async_window:
            raise ValueError(f"variant {self.name}: cpu_post_s needs the GPU result, so async_window must be 0")
        if self.async_window < 0:
            raise ValueError(f"variant {self.name}: async_window < 0")
        for a in self.producer_adj:
            if len(a) != 4 or not isinstance(a[0], int) or a[0] < 0 or self.gpu_busy_s + a[2] < 0 \
                    or (a[3] is not None and a[3] < 0):
                raise ValueError(f"variant {self.name}: bad producer_adj {a!r}")
        ms = [m for m, _ in self.mem_costs]
        if len(set(ms)) != len(ms) or any(m is None for m in ms):
            raise ValueError(f"variant {self.name}: mem_costs needs distinct named memories")
        for m in ms:
            r = self.at(m)
            if r.cpu_busy_s < 0 or r.gpu_busy_s < 0 or r.cpu_pre_s < 0 or r.cpu_post_s < 0 or r.static_bytes < 0 \
                    or r.work_bytes < 0 or (r.p_access is not None and r.p_access < 0):
                raise ValueError(f"variant {self.name}@{m}: negative cost")
            if r.engine == "cpu" and (r.gpu_busy_s or r.cpu_pre_s or r.cpu_post_s):
                raise ValueError(f"variant {self.name}@{m}: cpu variant with GPU/pre/post time")


@lru_cache(maxsize=None)
def _resolve(v: Variant, memory):
    if not v.mem_costs:
        if memory != v.memory:
            raise ValueError(f"variant {v.name}: placement {memory!r} not offered (runs in {v.memory!r})")
        return v
    mc = dict(v.mem_costs).get(memory)
    if mc is None:
        raise ValueError(f"variant {v.name}: placement {memory!r} not in {v.placements}")
    pick = lambda a, b: b if a is None else a
    return replace(v, memory=memory, mem_costs=(), cpu_busy_s=pick(mc.cpu_busy_s, v.cpu_busy_s),
                   gpu_busy_s=pick(mc.gpu_busy_s, v.gpu_busy_s), cpu_pre_s=pick(mc.cpu_pre_s, v.cpu_pre_s),
                   cpu_post_s=pick(mc.cpu_post_s, v.cpu_post_s), static_bytes=pick(mc.static_bytes, v.static_bytes),
                   p_access=pick(mc.p_access, v.p_access), work_bytes=pick(mc.work_bytes, v.work_bytes),
                   estimated=pick(mc.estimated, v.estimated), est_err_s=pick(mc.est_err_s, v.est_err_s),
                   segments=pick(mc.segments, v.segments), list_bytes=pick(mc.list_bytes, v.list_bytes),
                   list_heap_bytes=pick(mc.list_heap_bytes, v.list_heap_bytes), e_unc_J=pick(mc.e_unc_J, v.e_unc_J),
                   heap_bytes=pick(mc.heap_bytes, v.heap_bytes))


@dataclass(frozen=True)
class Step:
    name: str
    variants: tuple[Variant, ...]
    in_bytes: int = 0  # size of the live tensor entering this step (scales conversion costs)
    out_bytes: int = 0  # size of the step's output tensor (capacity accounting of a sink, whose output has no edge)

    def value_class(self, j: int) -> int:
        """Index of the variant whose output values variant j reproduces (Variant.values_of), else j."""
        vo = self.variants[j].values_of
        if vo is None:
            return j
        return next((k for k, v in enumerate(self.variants) if v.name == vo), j)

    def validate(self) -> None:
        if not self.variants:
            raise ValueError(f"step {self.name}: no variants")
        names = [v.name for v in self.variants]
        if len(set(names)) != len(names):
            raise ValueError(f"step {self.name}: duplicate variant names {names}")
        for v in self.variants:
            v.validate()


@dataclass(frozen=True)
class Conversion:
    """CPU work to convert the live tensor: cpu_s + cpu_s_per_byte * in_bytes, at CPU power p_cpu (W; None = the
    board's p_cpu_active). Memory copies may carry measured per-direction power; the memories' powered term
    is charged through p_mem_active, the access term through p_access (W; None = the board's p_mem_access of both
    memories; a measured copy class already contains it and sets 0)."""

    cpu_s: float = 0.0
    cpu_s_per_byte: float = 0.0
    p_cpu: float | None = None
    p_access: float | None = None
    # measured ((bytes, seconds), ...) points of a copy whose rate depends on its size (ESP32-P4 PSRAM copies
    # beyond the 128 KB cache); when set, seconds() interpolates them (piecewise linear, end segments extended) and
    # cpu_s / cpu_s_per_byte are only the descriptive linear fit
    curve: tuple = ()

    def seconds(self, nbytes: int) -> float:
        if self.curve:
            return interp_curve(self.curve, nbytes)
        return self.cpu_s + self.cpu_s_per_byte * nbytes


def interp_curve(pts, x: float) -> float:
    """Piecewise-linear value at x of sorted (x, y) points; outside them the end segment is extended, the result is
    clipped at >= 0 (one point: y scaled by x / x0)."""
    if len(pts) == 1:
        x0, y0 = pts[0]
        return y0 * x / x0 if x0 else y0
    i = 1
    while i < len(pts) - 1 and x > pts[i][0]:
        i += 1
    (x0, y0), (x1, y1) = pts[i - 1], pts[i]
    return max(0.0, y0 + (y1 - y0) * (x - x0) / (x1 - x0))


@dataclass(frozen=True)
class GateLevel:
    """One GPU gate depth of a board whose runtime can gate at several levels (RA8P1 D/AVE, 1 = module stop,
    2 = + Graphics power domain off). wake/gate seconds and costs as BoardModel.gpu_wake_s / gpu_wake_cost (energy of a
    transition = cost + seconds x p_cpu_active; cost may be negative, the total may not); p_gated: power above the
    board floor while the GPU is gated at this level (the deepest level is the floor: 0)."""

    level: int
    wake_s: float
    gate_s: float
    wake_cost: float
    gate_cost: float
    p_gated: float = 0.0

    def pair_energy(self, p_cpu_active: float, gated_s: float) -> float:
        return (self.wake_s + self.gate_s) * p_cpu_active + self.wake_cost + self.gate_cost + self.p_gated * gated_s


@dataclass(frozen=True)
class WaitLevel:
    """A CPU state for waiting on a GPU list, deeper than the base wait (RA8P1 CPU Deep Sleep): dp = power
    change while the CPU waits for a running list (W, vs p_cpu_wait); every wait that sleeps (the list still runs when
    the CPU waits) adds t_wake seconds of latency drawing e_wake joules (absolute). c_awake: seconds of every
    sleeping wait at this level the CPU is awake although the list runs (sleep entry / exit, the engine IRQ): CPU-busy
    time only (no latency or energy term; the board energy fits already contain it)."""

    level: int
    dp: float
    t_wake: float
    e_wake: float
    c_awake: float = 0.0

    def delta(self, wait_s: float, n_wait: int) -> tuple[float, float]:
        """(latency, energy) change of a step whose waits total wait_s over n_wait sleeping waits."""
        return n_wait * self.t_wake, self.dp * wait_s + n_wait * self.e_wake


@dataclass(frozen=True)
class IdleState:
    """A CPU state between frames (RA8P1 CPU Deep Sleep / Software Standby): p = whole-board power in the
    state, in place of p_cpu_sleep; entering it and waking from it take t_s seconds of the gap drawing e_s joules
    (absolute); gpu_off: only when the GPU is gated between frames (Software Standby stops every module clock);
    t_margin_s: the state is offered only for gaps >= t_s + t_margin_s (wake-time spread, RA8P1 Standby wake
    30.8 ms waits for the main-oscillator restart)."""

    state: int
    name: str
    p: float
    t_s: float
    e_s: float
    gpu_off: bool = False
    t_margin_s: float = 0.0
    lead_s: float = 0.0          # the frame timer fires this early (wake path longer than an IRQ, e.g. N6 PLL1 relock)

    @property
    def min_gap_s(self) -> float:
        return self.t_s + self.t_margin_s

    def energy(self, gap_s: float, p_other: float) -> float | None:
        """Energy of a gap of gap_s seconds in this state (p_other: retained memories / GPU, unchanged); None if the
        gap is shorter than the transition plus its margin."""
        if gap_s < self.min_gap_s:
            return None
        return (self.p + p_other) * (gap_s - self.t_s) + self.e_s + p_other * self.t_s


@dataclass(frozen=True)
class MemGate:
    """per-step power gating of one memory while the CPU runs (Apollo4 Plus SSRAM).

    A plan with Plan.gated keeps the memory powered only in the phases that need it (timeline.gate_need: every step
    phase that touches it or that a buffer living in it spans) and powers it down elsewhere when that saves energy;
    it is never retained between frames. Content does not survive a power-down (no retention while the CPU runs), so
    nothing may live in it across an off interval: tensors are kept elsewhere (placement + copies, as the planner
    chooses), the persistent bytes of engine steps (planes, palettes) are rewritten before each step (restore) and the
    engine's command lists move to heap_memory.
    t_on_s / t_off_s: CPU time of a power-up / power-down (write + status poll), CPU active.
    e_cycle_J: net energy of one off->on->off cycle of the first group above holding each state; e_cycle_group_J per
      further powered group (BoardModel.mem_group_bytes).
    p_wfi_delta: change (W, <= 0) of the powered-idle power while the CPU waits in WFI for the engine (vs CPU active).
    t_up_maint_s / t_down_maint_s: CPU time of the runtime's cache maintenance around a power-up / power-down edge
      (Apollo4: DAXI flush + invalidate before the PWREN write, invalidate after a power-up), CPU active,
      charged with every power cycle like t_on_s / t_off_s (t_cycle_s is their sum).
    restore_s_per_byte / p_restore: CPU seconds per persistent byte rewritten after a power-up and the CPU power then
      (None = the board's p_cpu_active).
    t_up_restore_s / p_up_restore, restore_fixed_bytes: work done once per power-up in a plan that uses the engine
      (the runtime's own palettes, gfx_mem_restore): t_up_restore_s seconds at p_up_restore (None = p_cpu_active)
      plus restore_fixed_bytes bytes at the restore rate (up_fixed_s / up_fixed_J). Before the fixed bytes were
      charged to every engine step, but the generated code rewrites them once per power-up.
    heap_memory: memory that holds the engine list heap in gated plans; heap_default_bytes: default heap held in the
      gated memory's reserved bytes (freed there when gated); heap_fixed_bytes: heap bytes in heap_memory whatever the
      lists (pool, ring buffer, slack, alignment), held when the plan uses the engine."""

    t_on_s: float
    t_off_s: float
    e_cycle_J: float
    e_cycle_group_J: float = 0.0
    p_wfi_delta: float = 0.0
    restore_s_per_byte: float = 0.0
    p_restore: float | None = None
    restore_fixed_bytes: int = 0
    heap_memory: str | None = None
    heap_default_bytes: int = 0
    heap_fixed_bytes: int = 0
    t_up_maint_s: float = 0.0
    t_down_maint_s: float = 0.0
    t_up_restore_s: float = 0.0
    p_up_restore: float | None = None

    @property
    def t_cycle_s(self) -> float:
        """CPU seconds of one power cycle (up + down edges with the runtime's cache maintenance)."""
        return self.t_on_s + self.t_off_s + self.t_up_maint_s + self.t_down_maint_s

    @property
    def up_fixed_s(self) -> float:
        """CPU seconds of the fixed restore work after each power-up of a plan that uses the engine."""
        return self.t_up_restore_s + self.restore_fixed_bytes * self.restore_s_per_byte

    def up_fixed_J(self, p_cpu_active: float) -> float:
        """Energy of up_fixed_s (its two parts at their own CPU powers)."""
        pu = p_cpu_active if self.p_up_restore is None else self.p_up_restore
        pr = p_cpu_active if self.p_restore is None else self.p_restore
        return self.t_up_restore_s * pu + self.restore_fixed_bytes * self.restore_s_per_byte * pr


@dataclass(frozen=True)
class BoardModel:
    """Board power model. Powers are whole-system contributions that add up:

    P(t) = cpu term + gpu term + sum(p_mem_active[m] for memories m the plan powers)  while a frame is active
           + p_mem_access[m] while the running step / copy accesses m
    cpu term: p_cpu_active (CPU running) | p_cpu_wait (CPU waiting for the GPU inside a frame)
    gpu term: p_gpu_busy (GPU running) | p_gpu_idle_cpu_busy (powered, idle, CPU running; default p_gpu_idle)
              + p_mem_gpu_idle_cpu_busy[m] for every memory m the plan powers | 0 (gated)
    Between frames: p_cpu_sleep + sum(p_mem_retain[m]) + (p_gpu_idle_cg_cpu_ds, default p_gpu_idle, if the GPU
      stays powered). A variant may override p_gpu_busy for its own GPU work (per-op-class GPU power).
    Wake (gated->on): gpu_wake_cost J extra plus gpu_wake_s of CPU-active time; gate likewise.
    conversions: {"<layout_a>-><layout_b>": Conversion, "mem:<a>-><b>": Conversion}; a needed conversion that is
      missing makes the transition infeasible (no silent zero cost).
    """

    p_cpu_active: float
    p_cpu_sleep: float
    p_gpu_busy: float
    p_gpu_idle: float
    gpu_wake_cost: float = 0.0
    gpu_gate_cost: float = 0.0
    p_cpu_wait: float | None = None  # default: p_cpu_active (conservative: waiting costs as much as running)
    gpu_wake_s: float = 0.0
    gpu_gate_s: float = 0.0
    p_mem_active: Mapping[str, float] = field(default_factory=dict)
    p_mem_retain: Mapping[str, float] = field(default_factory=dict)
    conversions: Mapping[str, Conversion] = field(default_factory=dict)
    f_cpu_hz: float | None = None
    f_gpu_hz: float | None = None
    mem_capacity: Mapping[str, int] = field(default_factory=dict)  # bytes per memory bank (empty = unlimited)
    # bytes of a memory the firmware holds whatever the plan (stack, heap, runtime statics, engine heap): they count
    # against mem_capacity and, for grouped memories, fill the first group (it holds them physically)
    mem_reserved: Mapping[str, int] = field(default_factory=dict)
    mem_align: int = 1  # capacity accounting rounds every buffer (tensor, copy, graph input) up to this many bytes
    # GPU powered (clock-gated, idle) while the CPU is in deep sleep between frames; None = p_gpu_idle
    p_gpu_idle_cg_cpu_ds: float | None = None
    # GPU powered idle while the CPU runs (inside a frame the GPU idles only while the CPU works: pack/combine, CPU
    # steps, copies under GPU power); None = p_gpu_idle (measured with the CPU in WFI). (profiling).
    p_gpu_idle_cpu_busy: float | None = None
    # W added while the GPU idles powered with the CPU running, per memory the plan powers: the memory x GPU-idle
    # interaction (Apollo4 lower 1 MB SSRAM: 0.84 mW with the GPU idle vs 0.62 mW with it off)
    p_mem_gpu_idle_cpu_busy: Mapping[str, float] = field(default_factory=dict)
    # Memory access power above powered-idle (W), charged while a step placed in / touching the memory runs (its
    # pre-work, core and post-work) and while a copy reads or writes it. p_mem_active is the powered-idle part,
    # charged over the whole frame for every memory the plan powers.
    p_mem_access: Mapping[str, float] = field(default_factory=dict)
    # Memories built of separately powered groups (Apollo4 SSRAM: two 1 MB groups). p_mem_active / p_mem_retain are
    # the first group's; every further group the plan's peak resident bytes (capacity accounting: static bytes +
    # live tensors) reach adds p_mem_group_active while the frame runs and p_mem_group_retain between frames when
    # the memory is retained. mem_capacity stays the total over all groups.
    mem_group_bytes: Mapping[str, int] = field(default_factory=dict)
    p_mem_group_active: Mapping[str, float] = field(default_factory=dict)
    p_mem_group_retain: Mapping[str, float] = field(default_factory=dict)
    # Gate levels (GateLevel, empty = one level: gpu_wake_s / gpu_gate_s / costs). The base parameters above must be
    # the deepest level's (p_gated 0). Low-power states (empty = WFI waits and p_cpu_sleep between frames):
    # list-wait levels per GPU step and idle states between frames. Which gate level each gated interval, which wait
    # level each GPU step and which idle state the gap uses is chosen per objective (Plan.levels, gfxc.plan.levels,
    #); the MILP models the same choice exactly and the codegen emits it, so the accounting matches the
    # runtime. The DP costs the base parameters only.
    gate_levels: tuple = ()
    wait_levels: tuple = ()
    idle_states: tuple = ()
    # CPU-busy seconds of every sleeping list wait at the base wait level (WFI entry / exit, the engine IRQ);
    # busy only, like WaitLevel.c_awake; charged through the wait-level sites (gfxc.plan.levels, milp._level_terms)
    wait_awake_s: float = 0.0
    # How the CPU waits for engine work (board descriptor engine.wait): "irq" = it sleeps (WFI / interrupt)
    # and the wait is CPU-free time; "poll" = it busy-polls the engine (ESP32-P4 register path, runtime/ppa/gfx_ppa.c
    # wait_rx), so every second of engine work the CPU waits for is also CPU-busy time (cpu_free objective).
    engine_wait: str = "irq"
    # memories that plans may power per step phase instead of for the whole frame (MemGate); empty = none
    mem_gate: Mapping[str, MemGate] = field(default_factory=dict)
    # (STM32N6): engine units with their own clocks; the reference accounting (timeline.evaluate) prices a
    # plan with the wake / gate seconds and the powered-idle W of the engines it runs: {"G" | "D" | "GD": (wake_s,
    # gate_s, p_gpu_idle)}, G = the primary engine, D = the dma2d unit (gfxc.codegen.emit powers only those). The base
    # gpu_wake_s / gpu_gate_s / p_gpu_idle above stay the all-engines values (the search's conservative bound). Empty =
    # one engine power state (every other board).
    engine_set: Mapping[str, tuple] = field(default_factory=dict)
    # (STM32N6 sleep runtime, gfxc.codegen.cost.sleep_model): margin_frame_relative prices the cost-model time
    # error of a plan at a fixed frame period at the power above the sleep floor (a time error only moves energy between
    # the active state and the floor), not at the absolute power; p_sleep_unc (W) is the half spread of the
    # measured floor, charged in the energy margin over the difference in floor time of the two plans
    # (gfxc.plan.margin). False / 0 on every other board model.
    margin_frame_relative: bool = False
    p_sleep_unc: float = 0.0

    @property
    def wait_busy(self) -> bool:
        """True if waiting for the engine keeps the CPU busy (engine_wait == "poll")."""
        return self.engine_wait == "poll"

    def access_power(self, mems) -> float:
        return sum(self.p_mem_access.get(m, 0.0) for m in mems)

    def var_access(self, v: "Variant") -> float:
        """Access power while variant v runs: its own p_access, else the board's over its memories."""
        return self.access_power(v.memories) if v.p_access is None else v.p_access

    def conv_access(self, c: "Conversion", a, b) -> float:
        return self.access_power((a, b)) if c.p_access is None else c.p_access

    def extra_groups(self, mem: str, peak_bytes: int) -> int:
        gb = self.mem_group_bytes.get(mem)
        if not gb or peak_bytes <= gb:
            return 0
        return -(-int(peak_bytes) // int(gb)) - 1

    @property
    def p_idle_busy(self) -> float:
        """GPU powered-idle power while the CPU runs (without the memory interaction terms)."""
        return self.p_gpu_idle if self.p_gpu_idle_cpu_busy is None else self.p_gpu_idle_cpu_busy

    def idle_interaction(self, mems) -> float:
        return sum(self.p_mem_gpu_idle_cpu_busy.get(m, 0.0) for m in mems)

    @property
    def p_gpu_between(self) -> float:
        return self.p_gpu_idle if self.p_gpu_idle_cg_cpu_ds is None else self.p_gpu_idle_cg_cpu_ds

    @property
    def p_wait(self) -> float:
        return self.p_cpu_active if self.p_cpu_wait is None else self.p_cpu_wait

    def validate(self) -> None:
        for k in ("p_cpu_active", "p_cpu_sleep", "p_gpu_busy", "p_gpu_idle", "gpu_wake_s", "gpu_gate_s"):
            if getattr(self, k) < 0:
                raise ValueError(f"board: {k} < 0")
        # wake/gate energy = cost + seconds x p_cpu_active: the cost may be negative when the CPU work of the transition
        # draws less than the busy loop (RA8P1 module-stop gate: FSP settling delay loop), the total may not
        for k in ("wake", "gate"):
            if getattr(self, f"gpu_{k}_cost") + getattr(self, f"gpu_{k}_s") * self.p_cpu_active < -1e-15:
                raise ValueError(f"board: gpu_{k}_cost + gpu_{k}_s * p_cpu_active < 0")
        if self.p_gpu_idle_cg_cpu_ds is not None and self.p_gpu_idle_cg_cpu_ds < 0:
            raise ValueError("board: p_gpu_idle_cg_cpu_ds < 0")
        if self.p_gpu_idle_cpu_busy is not None and self.p_gpu_idle_cpu_busy < 0:
            raise ValueError("board: p_gpu_idle_cpu_busy < 0")
        if any(v < 0 for v in self.p_mem_gpu_idle_cpu_busy.values()):
            raise ValueError("board: p_mem_gpu_idle_cpu_busy < 0")
        if self.p_cpu_wait is not None and self.p_cpu_wait < 0:
            raise ValueError("board: p_cpu_wait < 0")
        if self.mem_align < 1:
            raise ValueError("board: mem_align < 1")
        if self.engine_wait not in ("irq", "poll"):
            raise ValueError(f"board: engine_wait {self.engine_wait!r} not in ('irq', 'poll')")
        for m, r in self.mem_reserved.items():
            if r < 0 or (m in self.mem_capacity and r > self.mem_capacity[m]):
                raise ValueError(f"board: mem_reserved[{m}] outside [0, capacity]")
        for m, gb in self.mem_group_bytes.items():
            if gb <= 0:
                raise ValueError(f"board: mem_group_bytes[{m}] <= 0")
            if m not in self.mem_capacity:
                raise ValueError(f"board: memory {m} has groups but no mem_capacity (total over the groups)")
        for m, gt in self.mem_gate.items():
            if min(gt.t_on_s, gt.t_off_s, gt.e_cycle_J, gt.e_cycle_group_J, gt.restore_s_per_byte, gt.t_up_maint_s,
                   gt.t_down_maint_s, gt.t_up_restore_s, gt.restore_fixed_bytes) < 0 \
                    or gt.p_wfi_delta > 0 or gt.heap_fixed_bytes < 0 or gt.heap_default_bytes < 0:
                raise ValueError(f"board: bad mem_gate[{m}]")
            if self.gate_levels or self.wait_levels or self.idle_states:
                raise ValueError("board: mem_gate is not modelled together with gate / wait levels or idle states")


@dataclass(frozen=True)
class Problem:
    steps: tuple[Step, ...]
    board: BoardModel
    frame_period_s: float | None = None  # None = frames back to back (no idle time between frames)
    input_layout: str | None = None
    input_memory: str | None = None
    output_layout: str | None = None
    output_memory: str | None = None
    # Data edges (producer j, consumer i, tensor bytes) with j < i (steps are in a topological order).
    # None = chain: edges (i-1, i, steps[i].in_bytes).
    edges: tuple[tuple[int, int, int], ...] | None = None
    # Graph inputs for capacity accounting: ((bytes, (reader steps...)), ...), each held in input_memory from step 0
    # to its last reader. None = one input per source step (no incoming edge) of its in_bytes, read by that step.
    graph_inputs: tuple[tuple[int, tuple[int, ...]], ...] | None = None
    #: a plan whose predicted gain over the CPU-only plan depends on estimated variant costs
    # (Variant.estimated, on a step where the two plans differ) is chosen only if its gain on the objective's primary
    # metric exceeds this fraction of the CPU-only value (the cost model's error there); 0 = any gain (old rule)
    min_gain: float = 0.0
    # F4: how the margin is applied (gfxc.plan.margin.check). "table": the rule above (one fraction,
    # steps with Variant.estimated, i.e. CPU kernels only). "kind": the gain must exceed the propagated error of the
    # estimated parts of the steps where the plans differ (Variant.est_err_s: each part's own kind error, CPU kernels
    # and engine pack / combine / conversion stages); min_gain > 0 only switches it on. "fixed": min_gain as one
    # fraction, steps with est_err_s (an explicit --min-gain).
    margin: str = "table"
    # run_io: the copies run(in, out) itself makes every frame -- the caller's input into input_memory before
    # step 0, and the result from output_memory into the caller's buffer after the last step: CPU seconds and their
    # CPU energy (J, at the copy's CPU power). The GPU stays in its between-frames state during both (the output copy
    # is charged after the frame-end power transition; the code makes it just before). Plan-independent except for
    # the GPU idle power when the GPU stays on between frames. 0 = not costed (problems built before).
    io_in_s: float = 0.0
    io_in_e: float = 0.0
    io_out_s: float = 0.0
    io_out_e: float = 0.0
    # follow-up: per graph input (input_list() order), whether run() may copy it from the caller straight into
    # the memory its readers use (gfxc.codegen.emit.direct_inputs; False for an input that is also a graph output).
    # A plan that is not gated and places every reader of such an input in one memory other than input_memory makes
    # no copy into input_memory for it: its share of io_in_* (by bytes) is not charged (timeline.io_in_share; the DP
    # and the MILP charge it identically). The copy into the readers' memory stays charged as the edge conversion.
    # Empty = every input goes through input_memory (problems built before this rule).
    io_direct: tuple = ()
    # ((memory, bytes), ...) a gated plan's engine list heap (MemGate.heap_memory: fixed bytes + the lists of
    # its engine steps) may take there. The image links the largest plan's CPU arena, which is at least the CPU-only
    # plan's (every image holds it), so planner.plan sets it to capacity - reserved - the CPU-only plans' peak
    # bytes there. Empty = only the capacity rows.
    gate_heap_budget: tuple = ()
    # ((memory, bytes), ...) second capacity rows: reserved + static bytes without Variant.heap_bytes + work +
    # live buffers <= bytes at every step (the MILP's capacity rows and timeline.capacity_violation). The pin-room
    # problem (pipeline.pin_problem) counts every display list's heap against the room below the accumulator pin in
    # mem_capacity, and keeps an engine-memory capacity set before it (memory-decision limit, arena-fit round), which
    # counts no list heap, as a row of its own instead of lowering the room by it. Empty = only the capacity rows.
    caps_without_heap: tuple = ()

    @property
    def is_chain(self) -> bool:
        if self.edges is None:
            return True
        return sorted((j, i) for j, i, _ in self.edges) == [(i - 1, i) for i in range(1, len(self.steps))]

    def input_list(self) -> tuple[tuple[int, tuple[int, ...]], ...]:
        if self.graph_inputs is not None:
            return tuple((int(b), tuple(sorted(r))) for b, r in self.graph_inputs)
        has_in = {i for _, i, _ in self.edge_list()}
        return tuple((self.steps[i].in_bytes, (i,)) for i in range(len(self.steps))
                     if i not in has_in and self.steps[i].in_bytes)

    def edge_list(self) -> tuple[tuple[int, int, int], ...]:
        if self.edges is not None:
            return tuple(self.edges)
        return tuple((i - 1, i, self.steps[i].in_bytes) for i in range(1, len(self.steps)))

    def validate(self) -> "Problem":
        if not self.steps:
            raise ValueError("problem: no steps")
        if self.margin not in ("table", "kind", "fixed"):
            raise ValueError(f"problem: margin must be table, kind or fixed, not {self.margin!r}")
        for s in self.steps:
            s.validate()
        if self.edges is not None:
            n = len(self.steps)
            for j, i, nb in self.edges:
                if not (0 <= j < i < n) or nb < 0:
                    raise ValueError(f"problem: bad edge {(j, i, nb)} (need 0 <= j < i < n, bytes >= 0)")
        for nb, readers in self.graph_inputs or ():
            if nb < 0 or not readers or any(not (0 <= r < len(self.steps)) for r in readers):
                raise ValueError(f"problem: bad graph input {(nb, readers)} (bytes >= 0, readers in 0..n-1)")
        self.board.validate()
        if self.frame_period_s is not None and self.frame_period_s <= 0:
            raise ValueError("problem: frame_period_s must be > 0 or None")
        for k in ("io_in_s", "io_in_e", "io_out_s", "io_out_e"):
            if not getattr(self, k) >= 0:
                raise ValueError(f"problem: {k} must be >= 0")
        if self.io_direct and len(self.io_direct) != len(self.input_list()):
            raise ValueError(f"problem: io_direct has {len(self.io_direct)} entries for "
                             f"{len(self.input_list())} inputs")
        return self

    def with_period(self, frame_period_s: float | None) -> "Problem":
        return replace(self, frame_period_s=frame_period_s)

    def memories(self) -> list[str]:
        ms = {m for s in self.steps for v in s.variants for p in v.placements for m in v.at(p).memories}
        ms |= {self.input_memory, self.output_memory}
        ms.discard(None)
        return sorted(ms)


# ----------------------------------------------------------------------------------------------- dict loaders

def _variant_from_dict(d: Mapping[str, Any], board: BoardModel) -> Variant:
    d = dict(d)
    cpu_s = d.get("cpu_busy_s")
    if cpu_s is None:
        if d.get("cycles_cpu") is None or not board.f_cpu_hz:
            raise ValueError(f"variant {d.get('name')}: need cpu_busy_s or cycles_cpu + board f_cpu_hz")
        cpu_s = d["cycles_cpu"] / board.f_cpu_hz
    gpu_s = d.get("gpu_busy_s")
    if gpu_s is None:
        if d.get("cycles_gpu"):
            if not board.f_gpu_hz:
                raise ValueError(f"variant {d.get('name')}: cycles_gpu needs board f_gpu_hz")
            gpu_s = d["cycles_gpu"] / board.f_gpu_hz
        else:
            gpu_s = 0.0
    return Variant(name=d["name"], engine=d["engine"], cpu_busy_s=float(cpu_s), gpu_busy_s=float(gpu_s),
                   layout_in=d.get("layout_in"), layout_out=d.get("layout_out"), memory=d.get("memory"),
                   exact=bool(d.get("exact", True)), err_est=float(d.get("err_est", 0.0) or 0.0),
                   cycles_cpu=d.get("cycles_cpu"), cycles_gpu=d.get("cycles_gpu"),
                   async_window=int(d.get("async_window", 0)), static_bytes=int(d.get("static_bytes", 0)),
                   work_bytes=int(d.get("work_bytes", 0)),
                   cpu_pre_s=float(d.get("cpu_pre_s", 0.0)), cpu_post_s=float(d.get("cpu_post_s", 0.0)),
                   p_gpu_busy=(float(d["p_gpu_busy"]) if d.get("p_gpu_busy") is not None else None),
                   p_cpu_active=(float(d["p_cpu_active"]) if d.get("p_cpu_active") is not None else None),
                   p_access=(float(d["p_access"]) if d.get("p_access") is not None else None),
                   extra_memories=tuple(d.get("extra_memories", ()) or ()),
                   mem_costs=tuple((m, c if isinstance(c, MemCost) else MemCost(**c))
                                   for m, c in (d.get("mem_costs") or {}).items()))


def board_from_dict(d: Mapping[str, Any]) -> BoardModel:
    d = dict(d)
    conv = {k: (v if isinstance(v, Conversion) else Conversion(**v)) for k, v in (d.pop("conversions", {}) or {}).items()}
    return BoardModel(conversions=conv, **d)


def problem_from_dict(d: Mapping[str, Any]) -> Problem:
    """Build a Problem from the contract's dict form:
    {steps: [{name, in_bytes?, variants: [{name, engine, cycles_cpu?, cycles_gpu?, cpu_busy_s?, gpu_busy_s?,
      layout_in, layout_out, memory, exact, err_est, async_window?}]}], board: {...}, frame_period_s,
      input_layout?, input_memory?, output_layout?, output_memory?}
    """
    board = board_from_dict(d["board"])
    steps = tuple(Step(name=s["name"], in_bytes=int(s.get("in_bytes", 0)), out_bytes=int(s.get("out_bytes", 0)),
                       variants=tuple(_variant_from_dict(v, board) for v in s["variants"]))
                  for s in d["steps"])
    return Problem(steps=steps, board=board, frame_period_s=d.get("frame_period_s"),
                   input_layout=d.get("input_layout"), input_memory=d.get("input_memory"),
                   output_layout=d.get("output_layout"), output_memory=d.get("output_memory"),
                   edges=(tuple(tuple(e) for e in d["edges"]) if d.get("edges") is not None else None),
                   graph_inputs=(tuple((int(b), tuple(r)) for b, r in d["graph_inputs"])
                                 if d.get("graph_inputs") is not None else None)).validate()


def steps_from_lists(rows: Sequence[Sequence[Variant]], names: Sequence[str] | None = None,
                     in_bytes: Sequence[int] | None = None) -> tuple[Step, ...]:
    names = names or [f"s{i}" for i in range(len(rows))]
    in_bytes = in_bytes or [0] * len(rows)
    return tuple(Step(n, tuple(r), b) for n, r, b in zip(names, rows, in_bytes))
