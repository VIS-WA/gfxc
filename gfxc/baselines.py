"""Baseline plans to compare the staged-hybrid planner against.

Every baseline is a gfxc.plan.Plan on the planner's own Problem, scored by the same evaluator
(gfxc.plan.timeline.evaluate), so the only difference to the planner is how the plan is chosen:

  cpu_only   every step on its CPU variant; the planner's reference (best CPU-only plan for the objective:
             CPU variant and memory placement chosen by the same solver, GPU gated throughout). The CPU kernels are
             the compiler's CMSIS-NN kernels, so this is the CMSIS-NN CPU baseline.
  cpu_plain  the plain-C CPU baseline: the same CPU-only plan search on a Problem whose CPU variants
             are costed with the profiler's straightforward int8 plain-C kernels (no CMSIS-NN, no SIMD; same integer
             arithmetic as the CPU reference, bit-exact on MNIST CNN/CIFAR-10 CNN) instead of CMSIS-NN
             (plain_c_problem). A costed baseline: gfxc.codegen does not emit plain-C kernels; plain-C rows missing
             for a shape or kernel are estimated (plain_c_sources).
  vela       Vela-style rule (Arm Ethos-U Vela places by operator support only): every step that has a GPU variant
             allowed in the quality mode runs on its first such variant (lowering order); no cost model, default
             memory placement (each variant's first placement) and a fixed GPU power policy.
  greedy     per-layer greedy: each step independently picks the (variant, placement) that is cheapest for the
             objective when costed alone by the cost model (no copies, no layout conversions, no wake/gate: the GPU is
             assumed already on), then a fixed GPU power policy. Transition, copy and gating costs appear only when
             the whole plan is scored. Feasibility only (feasible_repair): a variant the evaluator cannot run after its
             predecessor (a chained GPU conv after a CPU step, a layout with no conversion) is banned at that step and
             the step re-chosen, as a per-layer compiler never emits an unbuildable layer; capacity overflows stay
             illegal.
  match      MATCH-style analogue (Hamdi et al., IEEE TCAD 2025, doi 10.1109/TCAD.2025.3556967; TVM BYOC pattern
             offload as in HTVM, DAC 2023): every step is a matched pattern (the lowering already fuses
             conv-bias-requant-activation into one step); among the engines that support it in the quality mode, the
             step goes to the one with the minimum per-layer cost-model estimate ("offload patterns to the HW execution
             unit with the minimum expected latency/energy among those supporting a given pattern", p. 6): energy for
             the energy and edp objectives, latency otherwise (MATCH has no CPU-time metric). Fixed memory
             and power policy: every step's tensors in the memory both engines address (MATCH's L2 main memory; the
             engine memory, shared_memory; with no GPU variant in the Problem the board's largest memory, the same
             SSRAM / SRAM), accelerator powered for the whole inference and gated between inferences ("frame"); the
             same feasibility-only repair as greedy. No cross-layer view: transitions, copies and gating are not costed when choosing. An analogue
             on our Problem, not MATCH itself (MATCH/TVM has no NEMA or D/AVE backend).
             Differs from greedy_* in (i) memory: greedy picks each step's placement by its isolated cost, match
             keeps everything in the shared memory; (ii) metric: greedy ranks cpu_free by CPU-busy time, match ranks
             by energy or latency only; (iii) power policy: greedy_tight
             gates around every GPU step, match keeps the GPU on for the frame. It coincides with greedy_frame when
             the objective is latency or energy and greedy picks the shared memory for
             every step; eval_baselines reports how often that happens.
  gpu_max    every step with an allowed GPU variant runs on the GPU; the solver chooses the GPU variant, the memory
             placement and the power state for the objective (GPU-max with the best placement and gating).

Fixed GPU power policies (vela, greedy): "tight" = powered exactly during GPU steps, gated otherwise and between
frames (what gfxc.pipeline's forced plans use); "frame" = powered for the whole frame when the plan has a GPU step,
gated between frames; "on" = never gated (powered all the time when the plan has a GPU step). A plan without GPU
steps never powers the GPU under any policy.

Legality: a baseline is illegal when the evaluator rejects the plan (memory capacity, missing conversion, deadline)
or, in best-effort mode, when the accuracy check (the planner's oracle) rejects it: Vela and a greedy
partitioner do not check accuracy. The repaired variants (<method>_rep, best-effort only) add the repair rule
without a cost model: while the oracle rejects the plan, the GPU step with the largest error estimate is forced to the
CPU and the baseline is rebuilt (vela/greedy: same rule on the remaining steps; gpu_max: re-solved).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable, Sequence

from .plan import OBJECTIVES, Plan, evaluate
from .quality import canon_quality
from .plan.model import Problem, Step
from .plan.objectives import PRIMARY, metric_key, worse_than
from .plan.planner import _search, choose_solver, cpu_only_allowed, quality_allowed, refinements
from .plan.timeline import Metrics

POLICIES = ("tight", "frame", "on")
MATCH_POLICY = "frame"                 # MATCH has no power management: accelerator on for the inference
REPAIRABLE = ("vela_tight", "greedy_tight", "greedy_frame", "match", "gpu_max")
PLAIN_METHODS = ("cpu_plain",)         # need the plain-C Problem (plain_c_problem)
METHODS = (("cpu_plain", "cpu_only") + tuple(f"vela_{p}" for p in POLICIES) + tuple(f"greedy_{p}" for p in POLICIES)
           + ("match", "gpu_max") + tuple(f"{m}_rep" for m in REPAIRABLE))
PRIMARY_METHODS = ("cpu_plain", "cpu_only", "vela_tight", "greedy_tight", "match", "gpu_max")
# methods whose plans lie in the planner's search space (same Problem): none of them may beat the planner
IN_SPACE = tuple(m for m in METHODS if m not in PLAIN_METHODS)

AccuracyCheck = Callable[[Problem, Plan], bool]


def _q(quality: str) -> str:
    q = canon_quality(quality)          # planner kind: "exact" | "best_effort" (internal name of "bounded")
    return "best_effort" if q == "bounded" else q


def allowed_for(problem: Problem, quality: str, cpu_steps=()) -> list[list[int]]:
    """Variant indices allowed per step in the quality mode (same rule as the planner's search); steps in cpu_steps
    keep only their CPU variants. Refinement variants (Variant.refines: the gamma 1 conv twins <v>_g1) are
    left out: the planner's search excludes them too and adds them only in its refinement pass, which no
    baseline models, so every baseline (and the planner's rescue chains built from gpu_max / match) picks among
    the base variants only."""
    a = quality_allowed(problem, _q(quality))
    rset = {(i, r) for (i, _), rs in refinements(problem).items() for r in rs}
    if rset:
        a = [[j for j in x if (i, j) not in rset] for i, x in enumerate(a)]
    for i in cpu_steps:
        a[i] = [j for j in a[i] if not problem.steps[i].variants[j].uses_gpu]
    return a


def power_policy(problem: Problem, choices: Sequence[int], policy: str) -> tuple[tuple[bool, ...], bool]:
    """GPU power per step and between frames for a fixed policy."""
    gpu = [problem.steps[i].variants[j].uses_gpu for i, j in enumerate(choices)]
    if policy == "tight":
        return tuple(gpu), False
    if policy == "frame":
        return tuple([any(gpu)] * len(gpu)), False
    if policy == "on":                          # a plan with no GPU step never powers the GPU
        return tuple([any(gpu)] * len(gpu)), any(gpu)
    raise ValueError(f"policy must be one of {POLICIES}")


def vela_choices(problem: Problem, quality: str, cpu_steps=()) -> tuple[int, ...]:
    """Operator-support rule: first allowed GPU variant if the step has one, else the first allowed CPU variant."""
    out = []
    for s, a in zip(problem.steps, allowed_for(problem, quality, cpu_steps)):
        gpu = [j for j in a if s.variants[j].uses_gpu]
        cpu = [j for j in a if not s.variants[j].uses_gpu]
        out.append(gpu[0] if gpu else cpu[0])
    return tuple(out)


def vela_plan(problem: Problem, quality: str, policy: str = "tight", cpu_steps=()) -> Plan:
    ch = vela_choices(problem, quality, cpu_steps)
    on, between = power_policy(problem, ch, policy)
    return Plan(ch, on, between, None)          # mem None = every variant's first (default) placement


def isolated_metrics(problem: Problem, i: int, j: int, memory) -> Metrics:
    """Step i, variant j at `memory`, costed alone: input already in the variant's layout and memory, output left
    where it is, GPU already powered for a GPU variant (no wake/gate), frames back to back."""
    v = problem.steps[i].variants[j].at(memory)
    s = Step(problem.steps[i].name, (v,), 0)
    p1 = Problem((s,), problem.board, None, input_layout=v.layout_in, input_memory=v.memory, output_layout=None,
                 output_memory=None)
    return evaluate(p1, Plan((0,), (v.uses_gpu,), v.uses_gpu, (v.memory,)))


def isolated_key(objective: str, m: Metrics):
    """Lexicographic per-layer key."""
    if objective == "latency":
        return (m.latency_s, m.energy_J)
    if objective == "energy":
        return (m.energy_J, m.latency_s)
    if objective == "cpu_free":
        return (m.cpu_busy_s, m.energy_J)
    if objective == "edp":      # the step's own E * t [proxy: the plan's E * t is not a sum of the steps']
        return (m.energy_J * m.latency_s, m.latency_s)
    raise ValueError(f"unknown objective {objective!r}")


def greedy_choices(problem: Problem, objective: str, quality: str, cpu_steps=(),
                   memory: str | None = None, banned=frozenset()) -> tuple[tuple[int, ...], tuple]:
    """Per step the (variant, placement) with the smallest isolated key. Returns (choices, placements).
    memory: fixed placement (each variant at `memory` if it can be placed there, else at its first placement)
    instead of the cheapest one. banned: (step, variant) pairs not to choose."""
    ch, mem = [], []
    for i, (s, a) in enumerate(zip(problem.steps, allowed_for(problem, quality, cpu_steps))):
        best = None
        for j in a:
            if (i, j) in banned:
                continue
            pl = s.variants[j].placements
            for m in (pl if memory is None else ((memory,) if memory in pl else pl[:1])):
                met = isolated_metrics(problem, i, j, m)
                if not met.feasible:
                    continue
                key = isolated_key(objective, met)
                if best is None or key < best[0]:
                    best = (key, j, m)
        if best is None:
            raise ValueError(f"greedy: no feasible variant on step {s.name}")
        ch.append(best[1])
        mem.append(best[2])
    return tuple(ch), tuple(mem)


_STEP_FAULT = re.compile(r"(?:infeasible at|no conversion into) step (\d+)")


def feasible_repair(problem: Problem, build: Callable[[frozenset], Plan]) -> Plan:
    """Rebuild a per-layer plan until the evaluator can run it: when it fails at step i for a transition reason
    (no conversion into step i, infeasible at step i), ban the variant chosen there and rebuild. No cost of the
    transition is used; capacity and deadline failures are returned as they are."""
    banned: set = set()
    plan = build(frozenset())
    for _ in range(sum(len(s.variants) for s in problem.steps)):
        m = evaluate(problem, plan)
        f = None if m.feasible else _STEP_FAULT.search(m.reason or "")
        if f is None:
            return plan
        i = int(f.group(1))
        if (i, plan.choices[i]) in banned:
            return plan
        banned.add((i, plan.choices[i]))
        try:
            plan = build(frozenset(banned))
        except ValueError:                       # nothing left on that step: keep the infeasible plan
            return plan
    return plan


def greedy_plan(problem: Problem, objective: str, quality: str, policy: str = "tight", cpu_steps=()) -> Plan:
    def build(banned):
        ch, mem = greedy_choices(problem, objective, quality, cpu_steps, banned=banned)
        on, between = power_policy(problem, ch, policy)
        return Plan(ch, on, between, mem)
    return feasible_repair(problem, build)


def shared_memory(problem: Problem) -> str | None:
    """The memory both engines address (MATCH's L2 main-memory analogue): the engine memory GPU variants keep their
    lists and planes in (Variant.extra_memories, gfxc.codegen.cost: SSRAM on apollo4p, SRAM on ra8p1). Without a GPU
    variant: the board's largest memory (the main memory: the same SSRAM / SRAM), None if capacities are unknown."""
    for s in problem.steps:
        for v in s.variants:
            if v.uses_gpu and v.extra_memories:
                return v.extra_memories[0]
    cap = problem.board.mem_capacity or {}
    return max(cap, key=cap.get) if cap else None


def match_metric(objective: str) -> str:
    """MATCH's per-layer selection metric for an objective: its cost models give latency or energy (p. 6)."""
    return "energy" if objective in ("energy", "edp") else "latency"


def match_choices(problem: Problem, objective: str, quality: str, cpu_steps=(),
                  banned=frozenset()) -> tuple[tuple[int, ...], tuple]:
    """MATCH-style dispatch: per step the supported engine/variant with the smallest isolated latency or energy, all
    tensors in the shared memory. Returns (choices, placements)."""
    return greedy_choices(problem, match_metric(objective), quality, cpu_steps, memory=shared_memory(problem),
                          banned=banned)


def match_plan(problem: Problem, objective: str, quality: str, cpu_steps=()) -> Plan:
    def build(banned):
        ch, mem = match_choices(problem, objective, quality, cpu_steps, banned)
        on, between = power_policy(problem, ch, MATCH_POLICY)
        return Plan(ch, on, between, mem)
    return feasible_repair(problem, build)


def gpu_max_allowed(problem: Problem, quality: str, cpu_steps=()) -> list[list[int]]:
    out = []
    for s, a in zip(problem.steps, allowed_for(problem, quality, cpu_steps)):
        gpu = [j for j in a if s.variants[j].uses_gpu]
        out.append(gpu or [j for j in a if not s.variants[j].uses_gpu])
    return out


def gpu_max_plan(problem: Problem, objective: str, quality: str, cpu_steps=()) -> tuple[Plan, Metrics] | None:
    """GPU-max engine assignment; GPU variant, placement and power state chosen by the planner's solver."""
    r = _search(problem, gpu_max_allowed(problem, quality, cpu_steps), objective, 1, None, [],
                choose_solver(problem), gate=False)
    return r[0] if r else None


def cpu_only_plan(problem: Problem, objective: str, quality: str) -> tuple[Plan, Metrics] | None:
    """The planner's reference: the best CPU-only plan for the objective (same rule as gfxc.plan.plan)."""
    a = cpu_only_allowed(problem)
    if _q(quality) == "exact":
        a = [[j for j in x if problem.steps[i].variants[j].exact] or x for i, x in enumerate(a)]
    r = _search(problem, a, objective, 1, None, [], choose_solver(problem), gate=False)
    return r[0] if r else None


_CPU_REF: dict = {}


def _cpu_ref(problem: Problem, obj: str, quality: str):
    """cpu_only_plan, cached per Problem object (the margin check of _score needs it for every baseline)."""
    hit = _CPU_REF.get(id(problem))
    if hit is None or hit[0] is not problem:
        if len(_CPU_REF) > 64:
            _CPU_REF.clear()
        hit = _CPU_REF[id(problem)] = (problem, {})
    k = (obj, _q(quality))
    if k not in hit[1]:
        hit[1][k] = cpu_only_plan(problem, obj, quality)
    return hit[1][k]


@dataclass
class BaselineResult:
    method: str
    objective: str
    plan: Plan | None
    metrics: Metrics | None
    legal: bool
    reason: str = ""
    accuracy_ok: bool | None = None   # best-effort only; None = not checked
    notes: list[str] = field(default_factory=list)

    def choice_names(self, problem: Problem) -> list[str]:
        if self.plan is None:
            return []
        return [problem.steps[i].variants[j].name for i, j in enumerate(self.plan.choices)]

    def n_gpu(self, problem: Problem) -> int:
        if self.plan is None:
            return 0
        return sum(problem.steps[i].variants[j].uses_gpu for i, j in enumerate(self.plan.choices))


def _score(problem, method, obj, plan, met, quality, accuracy_check) -> BaselineResult:
    if plan is None:
        return BaselineResult(method, obj, None, None, False, "no feasible plan")
    met = met if met is not None else evaluate(problem, plan)
    if not met.feasible:
        return BaselineResult(method, obj, plan, met, False, f"evaluator: {met.reason}")
    acc = None
    if _q(quality) == "best_effort" and accuracy_check is not None:
        uses_inexact = any(not problem.steps[i].variants[j].exact for i, j in enumerate(plan.choices))
        acc = accuracy_check(problem, plan) if uses_inexact else True
        if not acc:
            return BaselineResult(method, obj, plan, met, False, "accuracy budget", acc)
    if problem.min_gain > 0 and method not in ("cpu_only", "cpu_plain"):
        # the planner's cost-model margin (gfxc.plan.margin) is a legality rule like the budget: a plan that
        # beats CPU-only by no more than min_gain on extrapolated costs is not a plan the compiler may claim
        from .plan.margin import check as margin_check
        ref = _cpu_ref(problem, obj, quality)
        if ref is not None and ref[1].feasible and primary_value(obj, met) < primary_value(obj, ref[1]):
            ok, inf = margin_check(problem, obj, plan, met, ref[0], ref[1])
            if not ok:
                return BaselineResult(method, obj, plan, met, False, "gain within the cost-model margin",
                                      acc)
    return BaselineResult(method, obj, plan, met, True, "", acc)


def build(problem: Problem, method: str, objective: str, quality: str, cpu_steps=()):
    """-> (plan, metrics or None) of a non-repaired method. The plan runs with the objective's low-power choice
    (Plan.levels, gfxc.plan.levels: what the compiler emits for that objective), like the planner's."""
    p, m = _build(problem, method, objective, quality, cpu_steps)
    if p is not None and p.levels != objective:
        p, m = p.with_levels(objective), None
    return p, m


def _build(problem: Problem, method: str, objective: str, quality: str, cpu_steps=()):
    if method == "cpu_only":
        return cpu_only_plan(problem, objective, quality) or (None, None)
    if method == "gpu_max":
        return gpu_max_plan(problem, objective, quality, cpu_steps) or (None, None)
    if method.startswith("vela_"):
        return vela_plan(problem, quality, method[5:], cpu_steps), None
    if method.startswith("greedy_"):
        return greedy_plan(problem, objective, quality, method[7:], cpu_steps), None
    if method == "match":
        return match_plan(problem, objective, quality, cpu_steps), None
    raise ValueError(f"unknown method {method!r}; known {METHODS}")


def repaired(problem: Problem, method: str, objective: str, quality: str, accuracy_check: AccuracyCheck,
             max_demotions: int | None = None) -> BaselineResult:
    """Baseline + demotion (no cost model): force the worst-error inexact GPU step to the CPU and rebuild
    until the accuracy oracle accepts the plan or no inexact GPU step is left."""
    cpu_steps: list[int] = []
    while True:
        plan, met = build(problem, method, objective, quality, cpu_steps)
        res = _score(problem, f"{method}_rep", objective, plan, met, quality, accuracy_check)
        res.notes.append(f"demoted {[problem.steps[i].name for i in cpu_steps]}")
        if res.legal or plan is None or res.reason != "accuracy budget":
            return res
        cand = [(problem.steps[i].variants[j].err_est, i) for i, j in enumerate(plan.choices)
                if problem.steps[i].variants[j].uses_gpu and not problem.steps[i].variants[j].exact]
        if not cand or (max_demotions is not None and len(cpu_steps) >= max_demotions):
            return res
        cpu_steps.append(max(cand)[1])


def evaluate_baselines(problem: Problem, quality: str, objectives: Sequence[str] = OBJECTIVES,
                       accuracy_check: AccuracyCheck | None = None,
                       methods: Sequence[str] | None = None,
                       plain_problem: Problem | None = None) -> dict[tuple[str, str], BaselineResult]:
    """{(method, objective): BaselineResult} for every method and objective. Objective-independent baselines
    (vela_*) are scored once and reported under every objective. cpu_plain needs plain_problem (plain_c_problem of
    the same steps, same frame period); without it the default method list leaves it out. Its result's plan indexes
    the same steps and variants; its metrics are on plain_problem."""
    problem.validate()
    if methods is None:
        methods = METHODS if plain_problem is not None else IN_SPACE
    if plain_problem is not None:
        same_structure(problem, plain_problem)
    out: dict[tuple[str, str], BaselineResult] = {}
    cache: dict = {}
    for obj in objectives:
        for meth in methods:
            if meth == "cpu_plain":
                if plain_problem is None:
                    raise ValueError("cpu_plain needs plain_problem (gfxc.baselines.plain_c_problem)")
                pp, pm = cpu_only_plan(plain_problem, obj, quality) or (None, None)
                res = _score(plain_problem, meth, obj, pp, pm, quality, None)
                res.notes.append("costed with plain-C CPU kernels (plain_c_problem)")
            elif meth.endswith("_rep"):
                base = meth[:-4]
                if _q(quality) == "exact" or accuracy_check is None:   # nothing to repair: same as the base method
                    b = out.get((base, obj)) or _score(problem, base, obj, *build(problem, base, obj, quality),
                                                       quality, accuracy_check)
                    res = BaselineResult(meth, obj, b.plan, b.metrics, b.legal, b.reason, b.accuracy_ok)
                elif meth.startswith("vela_") and meth in cache:
                    res = _vela_for(problem, cache[meth], meth, obj, notes=True)
                else:
                    res = cache[meth] = repaired(problem, base, obj, quality, accuracy_check)
            elif meth.startswith("vela_"):                # objective-independent: build and score once
                if meth not in cache:
                    cache[meth] = _score(problem, meth, obj, *build(problem, meth, obj, quality), quality,
                                         accuracy_check)
                res = _vela_for(problem, cache[meth], meth, obj)
            else:
                res = _score(problem, meth, obj, *build(problem, meth, obj, quality), quality, accuracy_check)
            out[(meth, obj)] = res
    return out


def _vela_for(problem: Problem, c: "BaselineResult", meth: str, obj: str, notes: bool = False) -> "BaselineResult":
    """An objective-independent (vela_*) result scored once, reported for `obj`: same plan and legality, metrics
    with obj's low-power choice on boards that have one."""
    plan, met = c.plan, c.metrics
    legal, reason = c.legal, c.reason
    if plan is not None and plan.levels != obj:
        plan = plan.with_levels(obj)
        met = evaluate(problem, plan)
        if c.legal and not met.feasible:
            legal, reason = False, f"evaluator: {met.reason}"
    return BaselineResult(meth, obj, plan, met, legal, reason, c.accuracy_ok, list(c.notes) if notes else [])


def primary_value(objective: str, m: Metrics) -> float:
    """The objective's primary metric as a cost (smaller is better): cpu_free is scored by CPU-busy seconds."""
    return m.cpu_busy_s if objective == "cpu_free" else getattr(m, PRIMARY[objective])


def saving_pct(objective: str, planner: Metrics, baseline: Metrics) -> float | None:
    """How much the planner's plan saves against the baseline on the objective, % of the baseline (> 0 = planner
    better; latency, energy, average power, CPU-busy time). None when the baseline's value is 0 (undefined: e.g. the
    energy of a board without an energy model; before, 0.0 % was reported)."""
    b, p = primary_value(objective, baseline), primary_value(objective, planner)
    return 100.0 * (b - p) / b if b else None


def worse(objective: str, a: Metrics, b: Metrics, rel_tol: float = 1e-9) -> bool:
    """a strictly worse than b on primary_value (cpu_free scored by CPU-busy seconds, the quantity the planner's
    cpu_free objective minimises). gfxc.plan.objectives.worse_than scores cpu_free by cpu_free_s instead, which with
    frames back to back is latency - CPU busy and can disagree."""
    x, y = primary_value(objective, a), primary_value(objective, b)
    return x > y + rel_tol * max(abs(x), abs(y), 1e-30)


def same_plan(problem: Problem, a: Plan, b: Plan) -> bool:
    return a.normalized(problem).ident() == b.normalized(problem).ident()


def beats(objective: str, a: Metrics, b: Metrics) -> bool:
    """a strictly better than b on the objective's full lexicographic key (planner order)."""
    k = metric_key(objective)
    return k(a) < k(b)


# --------------------------------------------------------------------------------------------- plain-C CPU baseline
# Whole-network board power of plain C over CMSIS-NN, same capture, CPU 96 MHz LP, SSRAM off, PPK2 source 1.8 V
# (EXP=28 pw_a2_plain: plain C 4.608 mW vs CMSIS-NN 4.838 mW; EXP=11 MNIST CNN:
# 4.502 vs 4.553 mW, ratio 0.989). The lower (CIFAR-10 CNN) ratio scales the measured CMSIS kernel-class powers of the CPU
# variants [estimate]; lower plain-C power makes the baseline cheaper, so planner savings vs plain C are not
# overstated by it. RA8P1 has no measured class powers (board p_cpu_active for both kernel sets): no scaling.
PLAIN_C_POWER_RATIO = {"apollo4p": (4.608 / 4.838, "TODO4_PLAIN_C.md EXP=28: A2 plain C 4.608 mW / CMSIS-NN 4.838 mW")}
PLAIN_C_CLASSES = ("cmsis_conv", "cmsis_dw", "cmsis_pw", "cmsis_fc")
# cost sources of a step's CPU kernel (plain_c_sources)
MEASURED, NEAREST, PROXY = "measured", "nearest-shape", "proxy"
_KERNEL_KINDS = ("conv", "dw", "fc", "avgpool", "maxpool")
_SHAPE_KEYS = ("h", "w", "ci", "co", "k", "stride")
_POOL_KINDS = ("avgpool2", "maxpool2")
_GENERIC_ZOO_ROW = re.compile(r"^Z\d+\.")      # generic rows (e.g. the pool_u8 loop) named Z<n>.<model>.s<i>
_PLAIN_CM: dict = {}


def _plain_cost_model_class():
    """CostModel whose CPU kernels are the profiler's plain-C rows (impl plain_c) instead of CMSIS-NN; elementwise
    ops costed with a CMSIS row (add, mul) use the plain-C row of the same op when the table has one."""
    if "cls" not in _PLAIN_CM:
        from .codegen.cost import CostModel, row_matches

        class PlainCCostModel(CostModel):
            CPU_CONV1 = False   # the plain-C baseline's depthwise loop, not the CMSIS-NN conv call
            def cpu_kernel(self, op_kind, shape, macs, memory):
                memory = self.row_mem(memory)
                rows = [r for r in self.table["cpu"]["kernels"] if r["op"] == op_kind and r["impl"] == "plain_c"
                        and r["memory"] == memory and r.get("ok", True)]
                if not rows:
                    raise KeyError(f"no plain-C kernel rows for {op_kind}/{memory}")
                # F1: the full layer geometry (row_matches), rows with the step's legacy stride key first
                same = lambda r: row_matches(r["shape"], shape, macs, r.get("macs"))  # noqa: E731
                first = lambda rs: min(rs, key=lambda r: r["shape"].get("stride") != shape.get("stride"))  # noqa
                if op_kind in _POOL_KINDS:
                    # profiling (4a5de49): the plain-C pool baseline is the nn.c 2x2 pool loop (plain_c_nn, NHWC);
                    # it replaces the generic pool_u8 rows (layers Z<n>.*) at the shapes it was measured at;
                    # a workload's own measured plain-C pool row (A1.pool1/pool2, the boards' cpu_pool2) stays
                    own = [r for r in rows if same(r) and not _GENERIC_ZOO_ROW.match(str(r.get("layer", "")))]
                    if own:
                        return float(first(own)["cycles"])
                    nn = [r for r in self.table["cpu"]["kernels"] if r["op"] == op_kind and r["impl"] == "plain_c_nn"
                          and r["memory"] == memory and r.get("ok", True) and same(r)]
                    if nn:
                        return float(first(nn)["cycles"])
                hit = [r for r in rows if same(r)]
                if hit:
                    return float(first(hit)["cycles"])

                def dist(r):            # the CMSIS lookup's nearest-shape rule (CostModel.cpu_kernel)
                    return abs(math.log(max(r["macs"], 1) / max(macs, 1))) + 0.5 * abs(
                        math.log(max(r["shape"]["ci"], 1) / max(shape.get("ci", 1), 1)))
                return min(rows, key=dist)["cycles_per_mac"] * macs

            def cpu_elementwise(self, op, impl, n, memory, src=None):    # src: run_io copies (--io-mem)
                if impl == "cmsis":
                    try:
                        return super().cpu_elementwise(op, "plain_c", n, memory, src)
                    except KeyError:
                        pass
                return super().cpu_elementwise(op, impl, n, memory, src)

        _PLAIN_CM["cls"] = PlainCCostModel
    return _PLAIN_CM["cls"]


def kernel_row_status(table: dict, impl: str, op_kind: str, shape: dict, memory: str,
                      macs: float | None = None) -> str:
    """MEASURED if the cost table has a row of this kernel/impl/memory at exactly this layer geometry (the rule of
    CostModel.cpu_row, gfxc.codegen.cost.row_matches; F1), else NEAREST (CostModel.cpu_kernel's fallback)."""
    from .codegen.cost import row_matches
    for r in table["cpu"]["kernels"]:
        if (r["op"] == op_kind and r["impl"] == impl and r["memory"] == memory and r.get("ok", True)
                and row_matches(r["shape"], shape, macs, r.get("macs"))):
            return MEASURED
    return NEAREST


def cpu_cost_source(cm, s, g, impl: str, memory: str) -> str:
    """Where a step's CPU kernel cycles come from under the CMSIS-NN (impl "cmsis") or plain-C ("plain_c") model:
    MEASURED (profiled row of that kernel: exact layer shape, or the size-fitted elementwise row of that op),
    NEAREST (layer kernel at an unprofiled shape, scaled by cycles/MAC) or PROXY (another op's row)."""
    from .codegen.cost import CPU_PROXY, _macs, cpu_kernel_macs
    if s.kind in _KERNEL_KINDS:
        kind, shape, macs = cpu_kernel_macs(cm, s, g) if impl == "cmsis" else _macs(s, g)
        return kernel_row_status(cm.table, impl, kind, shape, memory, macs)
    if s.kind in ("add", "mul", "table", "pad", "resize_nn", "reshape"):
        return MEASURED
    if s.kind in ("softmax", "quantize", "dequantize") or s.kind in CPU_PROXY:
        return PROXY
    return PROXY


def plain_c_problem(graph, board: str, steps, batch: int = 1, frame_period_s: float | None = None,
                    const_place: dict | None = None, table: str | None = None, cpu_arena_psram: bool = False):
    """-> (Problem, sources): the planner Problem of `steps` with every CPU variant costed by the plain-C kernels
    (GPU variants, conversions and the board model unchanged), and per step the cost source of its CPU kernel under
    both kernel sets. The steps' own costs (CMSIS-NN) are restored afterwards. const_place: the compile's constant
    placement, applied to the plain-C costs too so both CPU-only baselines see the same memory. table: the
    compile's cost table (gfxc.pipeline.compile table=, e.g. ra8p1_c1000_i250.yaml); None = the board's default.
    cpu_arena_psram: the compile's CPU arena decision (esp32p4; CompileResult.cpu_arena_psram): True = its CPU
    arena moved to real PSRAM, so the plain-C CPU steps cost with the PSRAM rows too (same memory setup as
    the planner; before, the plain-C baseline always aliased PSRAM to the internal-RAM rows)."""
    from .board import load_board
    from .codegen import cost as C
    bd = load_board(board) if isinstance(board, str) else board
    cm = _plain_cost_model_class().load(bd.name, bd, table)
    ref = C.CostModel.load(bd.name, bd, table)
    cm.const_place = ref.const_place = dict(const_place or {})
    cm.cpu_arena_psram = ref.cpu_arena_psram = bool(cpu_arena_psram)
    saved = [(s, list(s.variants), list(s.notes), [(v, getattr(v, "cost", None)) for v in s.variants])
             for s in steps]
    ratio = PLAIN_C_POWER_RATIO.get(bd.name)
    sources = []
    try:
        for s in steps:
            C.variant_costs(cm, s, g=graph, batch=batch)
            for v in s.variants:
                if v.impl == "cpu" and ratio and v.cost.get("p_cpu_class") in PLAIN_C_CLASSES \
                        and v.cost.get("p_cpu_active") is not None:
                    v.cost["p_cpu_active"] *= ratio[0]
                    v.cost["p_cpu_src"] = f"{v.cost.get('p_cpu_src', v.cost['p_cpu_class'])} x {ratio[0]:.4f} " \
                                          f"({ratio[1]}) [estimate]"
            cv = next((v for v in s.variants if v.impl == "cpu"), None)
            mems = list(cv.cost["mem"]) if cv is not None else []
            sources.append(dict(step=s.index, kind=s.kind, memories=mems,
                                cmsis={m: cpu_cost_source(ref, s, graph, "cmsis", m) for m in mems},
                                plain_c={m: cpu_cost_source(cm, s, graph, "plain_c", m) for m in mems},
                                plain_c_cycles={m: cv.cost["mem"][m]["kernel_cpu"] for m in mems}))
        P = C.build_problem(cm, steps, graph, batch, frame_period_s)
    finally:
        for s, vs, notes, costs in saved:
            s.variants[:] = vs
            s.notes[:] = notes
            for v, c in costs:
                v.cost = c
    for s, src in zip(steps, sources):              # CMSIS kernel cycles from the restored costs
        cv = next((v for v in s.variants if v.impl == "cpu"), None)
        src["cmsis_cycles"] = {m: cv.cost["mem"][m]["kernel_cpu"] for m in src["memories"]} if cv else {}
    return P, sources


def same_structure(a: Problem, b: Problem) -> None:
    """Raise unless a and b have the same steps and variant names (plans index both)."""
    if [[v.name for v in s.variants] for s in a.steps] != [[v.name for v in s.variants] for s in b.steps]:
        raise ValueError("plain-C Problem differs in steps/variants from the CMSIS-NN Problem")


def accuracy_oracle(res, acc_budget_pts: float | None = None):
    """The check gfxc.pipeline.compile uses (gfxc.pipeline.Oracle), rebuilt from a CompileResult: the whole
    plan simulated bit-exactly (gfxc.sim, non-strict) on the compile's calibration inputs against the CPU reference,
    with the criterion of its calibration data (res.calib_info): real labelled set -> accuracy (AUC) within
    the budget of the CPU path; real unlabelled and random inputs -> the per-output
    rules of the compile (gfxc.heads; a single class vector keeps top-1 agreement, >= 99 % on random inputs
    independent of the budget). acc_budget_pts None = the compile's budget (res.calib_info), else ACC_BUDGET_PTS.
    Returns an Oracle that unpacks as (check, simulate): check(problem, plan) -> bool, simulate(choice names) ->
    metrics dict (cached); .test(choice names) scores the held-out split when the compile kept one (res.calib_test)."""
    from .board import load_board
    from .pipeline import ACC_BUDGET_PTS, Oracle

    if acc_budget_pts is None:
        acc_budget_pts = (getattr(res, "calib_info", None) or {}).get("budget_pts", ACC_BUDGET_PTS)
    info = getattr(res, "calib_full", None) or {"kind": "random", "data": "random"}
    o = getattr(res, "oracle", None)                              # reuse the compile's reference store
    store = o.store if o is not None and getattr(o, "x", None) is res.calib else None
    return Oracle(res.graph, res.steps, load_board(res.board), res.calib, info, res.quality == "exact",
                  acc_budget_pts, getattr(res, "calib_test", None), output_kinds=getattr(res, "output_kinds", None),
                  out_tol=getattr(res, "out_tol", None), ref_store=store,
                  out_criteria=getattr(res, "out_criteria", "strict"))   # the compile's per-output criteria


__all__ = ["accuracy_oracle", "build", "repaired", "REPAIRABLE", "POLICIES", "METHODS", "PRIMARY_METHODS", "IN_SPACE",
           "PLAIN_METHODS", "MATCH_POLICY", "BaselineResult", "allowed_for", "power_policy", "vela_choices",
           "vela_plan", "isolated_metrics", "isolated_key", "greedy_choices", "greedy_plan", "shared_memory",
           "match_metric", "match_choices", "match_plan", "feasible_repair", "gpu_max_allowed", "gpu_max_plan", "cpu_only_plan",
           "evaluate_baselines", "plain_c_problem", "kernel_row_status", "cpu_cost_source", "same_structure",
           "PLAIN_C_POWER_RATIO", "MEASURED", "NEAREST", "PROXY", "primary_value", "saving_pct", "same_plan", "beats",
           "worse", "worse_than"]
