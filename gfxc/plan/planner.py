"""Planner front end: objectives, CPU-only baseline, quality modes, Pareto set, explanations.

plan(problem, ...) returns a PlanReport. For every objective it holds the top-k plans, the CPU-only plan (always
evaluated), the plans rejected because they are worse than CPU-only on that objective's primary metric, the chosen
plan (best accepted, else CPU-only), and in best-effort mode the demotion history.

Quality modes:
* "exact": only variants with exact=True.
* "best_effort": summed err_est <= err_budget (exact constrained search), then, if `accuracy_check(problem, plan)`
  is given: with the MILP, a complete search over the plans the oracle accepts (no-good cuts on rejected inexact
  sets, singleton screening used for ordering only) under a run limit; with the DP, the demotion heuristic.

Every objective reports a search status: "optimal" (the chosen plan is proven best under the model, among the plans
the oracle accepts), "best_found" (a run limit stopped the search first: the chosen plan is the best accepted plan
found, possibly CPU-only; `bound` is a lower bound on the primary metric of every plan not examined and `gap` the
relative distance of the chosen plan to it), or "heuristic" (DP demotion loop: no optimality claim).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence
import os
import time

from . import par
from .dp import search
from .model import Problem
from .objectives import OBJECTIVES, PRIMARY, metric_key, primary, worse_than
from .timeline import Metrics, Plan, evaluate, has_levels, resolved

AccuracyCheck = Callable[[Problem, Plan], bool]


@dataclass
class ObjectiveResult:
    objective: str
    chosen: tuple[Plan, Metrics]
    chosen_is_cpu_only: bool
    top_k: list[tuple[Plan, Metrics]]
    rejected: list[tuple[Plan, Metrics, str]]
    cpu_only: tuple[Plan, Metrics]
    demotions: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    search: dict = field(default_factory=lambda: {"status": "optimal"})

    @property
    def status(self) -> str:
        return self.search["status"]


@dataclass
class PlanReport:
    problem: Problem
    quality: str
    err_budget: float | None
    objectives: dict[str, ObjectiveResult]
    pareto: list[tuple[Plan, Metrics]]
    oracle: dict | None = None      # best-effort no-good search: oracle calls, screening, suspects, planning time
    pool: list = field(default_factory=list)   # accepted plans of every objective [(objective, plan)]
    archive: list = field(default_factory=list)   # verified plans of the call (GFXC_ARCHIVE=1), [Plan]
                                               # (accepted_pool; empty for the DP demotion loop: verdicts unknown)
    planned_objectives: dict = field(default_factory=dict)   # (pipeline): every planned objective's result
                                               # when only the requested ones are emitted ({} = objectives is the set)

    def to_dict(self) -> dict:
        P = self.problem
        return {
            "quality": self.quality, "err_budget": self.err_budget, "frame_period_s": P.frame_period_s,
            "objectives": {name: {
                "chosen": plan_to_dict(P, *r.chosen, search=r.search), "chosen_is_cpu_only": r.chosen_is_cpu_only,
                "search": r.search,
                "cpu_only": plan_to_dict(P, *r.cpu_only),
                "top_k": [plan_to_dict(P, p, m) for p, m in r.top_k],
                "rejected": [dict(plan_to_dict(P, p, m), reason=why) for p, m, why in r.rejected],
                "demotions": r.demotions, "notes": r.notes,
            } for name, r in self.objectives.items()},
            "pareto": [plan_to_dict(P, p, m) for p, m in self.pareto],
            "oracle": self.oracle,
        }


def plan_to_dict(problem: Problem, plan: Plan, m: Metrics, search: dict | None = None) -> dict:
    """Codegen interface. steps[i]: variant, engine, memory (placement: where the step's working buffers and output
    tensor live), GPU power and wake/gate actions. copies: the memory moves the plan pays for, each
    {"before_step", "from_step" (None = model input), "from", "to", "bytes"}; plus "to_output" moves after sinks.
    With explicit edges a tensor is copied once per destination memory, before its first consumer there; later
    consumers in that memory read the same copy.
    search (optional, the objective's ObjectiveResult.search): adds "search" = {status optimal | best_found |
    heuristic, bound, gap, hit, work counters}, i.e. whether the plan is proven optimal or the best found under a run
    limit."""
    n = len(problem.steps)
    rv = resolved(problem, plan)
    rows = []
    for i in range(n):
        v = rv[i]
        prev_on = plan.gpu_on[i - 1] if i > 0 else plan.between_on
        nxt_on = plan.gpu_on[i + 1] if i + 1 < n else plan.between_on
        rows.append({"step": problem.steps[i].name, "variant": v.name, "engine": v.engine, "memory": v.memory,
                     "gpu": "on" if plan.gpu_on[i] else "gated",
                     "wake_before": plan.gpu_on[i] and not prev_on, "gate_after": plan.gpu_on[i] and not nxt_on})
    # effective memory of each step's output (chain mode carries the live tensor through None placements)
    out_mem, cur = [], problem.input_memory
    for i in range(n):
        cur = rv[i].memory if (rv[i].memory is not None or problem.edges is not None) else cur
        out_mem.append(cur)
    copies = []
    srcs = {i for _, i, _ in problem.edge_list()}
    sinks = set(range(n)) - {j for j, _, _ in problem.edge_list()}
    done = set()  # explicit edges: one copy per tensor and destination memory, at its first consumer
    for j, i, nb in sorted(problem.edge_list(), key=lambda e: (e[1], e[0])):
        a, b = out_mem[j], rv[i].memory
        if a is not None and b is not None and a != b:
            if problem.edges is not None and (j, b) in done:
                continue
            done.add((j, b))
            copies.append({"before_step": problem.steps[i].name, "from_step": problem.steps[j].name, "from": a,
                           "to": b, "bytes": nb})
    for i in range(n):
        if i not in srcs and problem.input_memory and rv[i].memory and problem.input_memory != rv[i].memory:
            copies.append({"before_step": problem.steps[i].name, "from_step": None, "from": problem.input_memory,
                           "to": rv[i].memory, "bytes": problem.steps[i].in_bytes})
        if i in sinks and problem.output_memory and out_mem[i] and problem.output_memory != out_mem[i]:
            copies.append({"before_step": "to_output", "from_step": problem.steps[i].name, "from": out_mem[i],
                           "to": problem.output_memory, "bytes": 0})
    if problem.board.gate_levels:              # gate depth per gate (gfxc.plan.gating; the runtime takes it per gate)
        from .timeline import gate_intervals
        ivs = gate_intervals(problem, plan)
        for iv in ivs:
            if iv.gate_owner != "between":
                rows[iv.gate_owner]["gate_level"] = iv.level
        lv = {iv.gate_owner: iv.level for iv in ivs}
        start_gate = lv.get("between")             # GPU on between frames, gated from step 0
        btw = next((iv.level for iv in ivs if "between" in iv.slots), None)   # gated between frames (init, frame end)
    if problem.board.wait_levels and m.wait_levels:   # list-wait level per GPU step (gfxc.plan.lowpower)
        for i, lv in enumerate(m.wait_levels):
            rows[i]["wait_level"] = lv
    d = {"steps": rows, "copies": copies, "between_frames_gpu": "on" if plan.between_on else "gated",
         "levels": plan.levels,
         "memories_powered": list(m.memories), "memories_retained": list(m.memories_retained),
         "metrics": m.as_dict()}
    if problem.board.gate_levels:
        d["gate_levels"] = {"start": start_gate, "between": btw,
                            "intervals": [{"gate_after": iv.gate_owner, "wake_before": iv.wake_owner, "gated_s": iv.gated_s,
                                           "level": iv.level} for iv in ivs]}
    if problem.board.idle_states:
        d["idle_state"] = m.idle_state
    if plan.gated:                 # per-phase power of the gated memories (gfxc.plan.memgate)
        from .timeline import _base
        base = _base(problem, plan)
        gate = base.get("gate") if base["metrics"] is None else None
        if gate:
            d["mem_gate"] = {mm: {"on": [bool(x) for x in on], "need": [bool(x) for x in gate["need"][mm]],
                                  "groups": 1 + int(base["xg"].get(mm, 0)), "cycles": int(gate["cycles"][mm]),
                                  "phases": "I, then E_i, K_i per step, then F"}
                             for mm, on in gate["on"].items()}
    if search is not None:
        d["search"] = dict(search)
    return d


def format_search(objective: str, s: dict) -> str:
    """One line for CLI output: the objective's search status, gap and work."""
    if s.get("status") == "optimal":
        head = "optimal"
    elif s.get("status") == "heuristic":
        head = "heuristic (DP demotion loop, no optimality claim)"
    else:
        g = s.get("gap")
        head = (f"best found under the run limit ({s.get('hit') or 'limit'}), optimality NOT proven, gap "
                + (f"{g * 100:.2f} %" if g is not None else "unknown") + " to the lower bound")
    w = (f"; {s.get('candidates', 0)} candidates, {s.get('oracle_calls', 0)} oracle calls, "
         f"{s.get('solves', 0)} MILP solves" if "candidates" in s else "")
    return f"{objective}: {head}{w}"


# CPU variants that are not part of the CPU-only reference (guard, the cpu_only / plain-C baselines, which
# stay the input program's kernels: CMSIS-NN / ESP-NN, or nn.c plain C): the generated plain-C loop
# (gfxc.codegen.cost.PLAINC_VARIANT), a compiler choice the planner may take where it is measured faster
CPU_REF_EXCLUDE = ("cpu_plainc",)


def cpu_only_allowed(problem: Problem) -> list[list[int]]:
    allowed = [[j for j, v in enumerate(s.variants) if v.engine == "cpu" and v.name not in CPU_REF_EXCLUDE]
               for s in problem.steps]
    missing = [problem.steps[i].name for i, a in enumerate(allowed) if not a]
    if missing:
        raise ValueError(f"CPU-only baseline needs a cpu variant on every step; missing on {missing}")
    return allowed


def quality_allowed(problem: Problem, quality: str) -> list[list[int]]:
    if quality == "exact":
        allowed = [[j for j, v in enumerate(s.variants) if v.exact] for s in problem.steps]
    elif quality == "best_effort":
        allowed = [list(range(len(s.variants))) for s in problem.steps]
    else:
        raise ValueError("quality must be 'exact' or 'best_effort'")
    missing = [problem.steps[i].name for i, a in enumerate(allowed) if not a]
    if missing:
        raise ValueError(f"no variant allowed in {quality} mode on steps {missing}")
    return allowed


def choose_solver(problem: Problem, solver: str = "auto") -> str:
    """auto: the MILP whenever it applies, i.e. unless a variant leaves GPU work in flight (async_window, DP only).
    The MILP covers DAGs, bank capacity and guard rows, and in best-effort mode its no-good cuts return the best
    plan the accuracy oracle accepts (the DP's demote loop is a heuristic); on MNIST CNN/CIFAR-10 CNN it is as fast or faster
. The Pareto set always comes from the DP (chains)."""
    if solver in ("dp", "milp"):
        return solver
    if solver != "auto":
        raise ValueError("solver must be auto, dp or milp")
    has_async = any(v.async_window for s in problem.steps for v in s.variants)
    if has_async and (problem.edges is not None or problem.board.mem_capacity):
        raise ValueError("in-flight GPU work (async_window) needs the DP, which handles chains without capacity")
    return "dp" if has_async else "milp"


# objectives whose search also offers plans that power the board's gateable memories per step phase
# (BoardModel.mem_gate, Plan.gated, gfxc.plan.memgate; MILP only). Gating only adds time (power cycles, restores), so
# latency and cpu_free never gain from it and keep the model before. Env GFXC_MEM_GATE=0: off everywhere.
GATE_OBJECTIVES = ("energy", "edp")
# cpu_guard "all": a plan must be no worse than the CPU-only plan on each of these (the default set before,
# kept so that the mode's behaviour does not change with the default objectives)
GUARD_ALL_OBJECTIVES = ("latency", "energy", "cpu_free")
MEM_GATE = os.environ.get("GFXC_MEM_GATE", "1").strip().lower() not in ("0", "off", "false", "no", "")


def gate_for(problem: Problem, objective: str) -> bool:
    return MEM_GATE and objective in GATE_OBJECTIVES and bool(problem.board.mem_gate)


def gate_heap_budget(problem: Problem, cpu_ref: dict) -> Problem:
    """Problem.gate_heap_budget from the CPU-only reference plans: a gated plan's engine list heap lives in
    MemGate.heap_memory next to the image's CPU arena, which is at least the CPU-only plan's (every image links it),
    so it may take capacity - reserved - the largest CPU-only peak there. Unchanged without gateable memories."""
    b = problem.board
    if not (MEM_GATE and b.mem_gate) or problem.gate_heap_budget:
        return problem
    from dataclasses import replace as _r
    from .timeline import _base, mem_usage
    out = []
    for mm in sorted({gt.heap_memory for gt in b.mem_gate.values() if gt.heap_memory}):
        if mm not in b.mem_capacity:
            continue
        peak = 0
        for o, ref in cpu_ref.items():
            if o.startswith("_"):
                continue
            base = _base(problem, ref[0])
            if base["metrics"] is None:
                peak = max([peak] + [u.get(mm, 0) for u in mem_usage(problem, ref[0], base["out_mem"])])
        out.append((mm, max(0, int(b.mem_capacity[mm]) - int(b.mem_reserved.get(mm, 0)) - int(peak))))
    return _r(problem, gate_heap_budget=tuple(out)) if out else problem


def _search(problem, allowed, objective, k, err_budget, notes, solver, guard=None, accuracy_check=None,
            stats=None, work=None, seeds=None, gate=None):
    """gate: offer gated plans (None = gate_for(problem, objective); the CPU-only references and the baseline
    methods pass False, so they stay the plans before).
(boards with BoardModel.engine_set, STM32N6): engine-set enumeration, see _engine_set_search."""
    if problem.board.engine_set:
        return _engine_set_search(problem, allowed, objective, k, err_budget, notes, solver, guard, accuracy_check,
                                  stats, work, seeds, gate)
    return _search1(problem, allowed, objective, k, err_budget, notes, solver, guard, accuracy_check, stats, work,
                    seeds, gate)


def _engine_set_search(problem, allowed, objective, k, err_budget, notes, solver, guard, accuracy_check, stats, work,
                       seeds, gate):
    """(study option B): the engine set of a plan (G / D / GD,
    BoardModel.engine_set) is a plan-level choice; each set has its own wake / gate seconds and powered-idle W (a
    DMA2D-only plan never runs nema_init). The search solves the full space as before (every plan priced with the
    all-engines values, the conservative bound) and, when the allowed space holds both engine units, once more per
    single-engine set with the variants of that unit only, priced with that set's values. Every result is re-scored by
    evaluate() (the plan's own set) and the top-k merged (ties keep the full search's order). Exact for the plan-level
    terms: each plan is found by the solve of its own set at its own price, and the all-engines values bound the
    single-engine ones on every term. The full search's stats stay the caller's; the extra solves share the oracle
    (cached verdicts) with a run limit of their own (same limit / deadline) and no seeds; their status is reported
    in stats["engine_sets"]."""
    from dataclasses import replace as _r
    from .timeline import variant_engine
    al = allowed if allowed is not None else [list(range(len(s.variants))) for s in problem.steps]
    present = {variant_engine(problem.steps[i].variants[j]) for i, a in enumerate(al) for j in a} - {""}
    top = _search1(problem, allowed, objective, k, err_budget, notes, solver, guard, accuracy_check, stats, work,
                   seeds, gate)
    if present != {"G", "D"}:
        return top
    b = problem.board
    info = {}
    for S in ("G", "D"):
        es = b.engine_set.get(S)
        if es is None:
            continue
        al_s = [[j for j in a if variant_engine(problem.steps[i].variants[j]) in ("", S)] for i, a in enumerate(al)]
        if any(not a for a in al_s):
            continue
        ps = _r(problem, board=_r(b, gpu_wake_s=es[0], gpu_gate_s=es[1], p_gpu_idle=es[2], engine_set={}))
        from .milp import Work
        w = None if work is None else Work(limit=work.limit, deadline=work.deadline)
        st: dict = {}
        r = _search1(ps, al_s, objective, k, err_budget, [], solver, guard, accuracy_check, st, w, None, gate)
        info[S] = {"status": st.get("status"), "plans": len(r)}
        top = _merge(top, [(p, evaluate(problem, p)) for p, _ in r], objective, k, problem)
    if stats is not None:
        stats["engine_sets"] = info
    return top


def _search1(problem, allowed, objective, k, err_budget, notes, solver, guard=None, accuracy_check=None,
             stats=None, work=None, seeds=None, gate=None):
    gate = gate_for(problem, objective) if gate is None else (gate and bool(problem.board.mem_gate))
    if objective == "edp":        # E * t: epsilon-constraint walk over latency (gfxc.plan.edp); seeds not used
        from .edp import edp_search
        if k > 1:
            notes.append("edp: top-1 exact (epsilon-constraint over latency), ranks 2..k best-effort")
        return edp_search(problem, allowed, solver=solver, k=k, err_budget=err_budget, guard=guard,
                          accuracy_check=accuracy_check if solver == "milp" else None, stats=stats,
                          work=work if solver == "milp" else None, gate=gate)
    if solver == "milp":
        from .milp import milp_search
        return milp_search(problem, allowed, objective=objective, k=k, err_budget=err_budget, guard=guard,
                           accuracy_check=accuracy_check, stats=stats, work=work, seeds=seeds, gate=gate)
    return search(problem, allowed, objective=objective, k=k, err_budget=err_budget)


import os as _os
# twin fallback mode: "rerun" = every run-limited objective is re-searched without value twins,
# "twins_only" = only those whose plan uses a value twin, "off"; env GFXC_TWIN_FALLBACK
TWIN_FALLBACK = _os.environ.get("GFXC_TWIN_FALLBACK", "rerun")
# level fallback (see plan()): "on" | "off"; env GFXC_LEVEL_FALLBACK
LEVEL_FALLBACK = _os.environ.get("GFXC_LEVEL_FALLBACK", "on")
# exact reuse of pure work between one plan() call's searches (the with-twins search, its twin fallback
# re-search, and the objectives of each): CPU-only references, baseline / repair-chain builds and the restricted
# no-oracle solves (_set_plans seeds, rank siblings). Each is a deterministic function of its key, so results are
# identical with it off (GFXC_PLAN_MEMO=0); only compile time changes.
PLAN_MEMO = _os.environ.get("GFXC_PLAN_MEMO", "1") not in ("0", "off", "false", "")
# value-class polish of each objective's chosen plan (plan(), _polish); env GFXC_POLISH=0 turns it off
POLISH = _os.environ.get("GFXC_POLISH", "1") not in ("0", "off", "false", "")
# replay (plan()): "all" (default) = re-run the whole call as before whenever one of its objectives
# stopped at a run limit; "limited" = only the objectives that stopped (opt-in: a replayed objective then misses the
# earlier objectives' searches and the picks from the others' plans of the call before, so it can end
# worse than that call: 3 of 1335 objective results in randomised cases, latency +8.2 % worst; v160fix sweep);
# "off". Env GFXC_REPLAY (1 / on / all = all, limited, 0 = off), read per call.
def replay_mode() -> str:
    return {"0": "off", "off": "off", "false": "off", "no": "off", "": "off", "limited": "limited"}.get(
        _os.environ.get("GFXC_REPLAY", "1").strip().lower(), "all")


WORK_LIMIT = 20   # default run limit: candidate plans examined per objective by the accuracy loop (see plan());
                  # 20 = smallest limit that reached the best-known plan in 160/160 zoo cases
SEEDS = ("exact", "accepted", "gpu_max_rep", "match_rep")   # known-good plan sources of the accuracy loop
FREE_SEEDS = ("exact", "accepted")       # no oracle call: incumbents from the search's first rejection
RESCUE_SEEDS = ("gpu_max_rep", "match_rep")   # oracle calls: only when the run limit stopped the search


def _stamp(problem: Problem, pms, obj: str) -> list:
    """Plans run with the objective's own low-power choice (Plan.levels = obj, gfxc.plan.levels); the MILP
    already returns them so, other sources (DP) are re-evaluated."""
    out = []
    for p, m in pms:
        if p.levels != obj:
            p = p.with_levels(obj)
            m = evaluate(problem, p)
        out.append((p, m))
    return out


def _set_allowed(problem: Problem, base_allowed, S: frozenset) -> list[list[int]] | None:
    """Allowed variants of the plans whose inexact-variant set is exactly S: S's variant (its value class,
    Step.value_class) on its steps, the exact variants elsewhere (None if a step is left with nothing)."""
    on = dict(S)
    out = []
    for i, a in enumerate(base_allowed):
        if i in on:
            cls = [j for j in a if problem.steps[i].value_class(j) == on[i] and not problem.steps[i].variants[j].exact]
            if not cls:
                return None
            out.append(cls)
        else:
            ex = [j for j in a if problem.steps[i].variants[j].exact]
            if not ex:
                return None
            out.append(ex)
    return out


def _pure_search(problem: Problem, al, obj: str, k: int, budget, solver, guard, guard_objs, memo: dict | None) -> list:
    """_search(problem, al, obj, k, budget, [], solver, guard) without an accuracy check (a pure function of its
    arguments: deterministic MILP / DP), memoised in `memo` (None = no memo). The guard dict is determined by
    guard_objs and the CPU-only references, which a memo shares (plan(): one memo per top-level call)."""
    if memo is None:
        return _search(problem, al, obj, k, budget, [], solver, guard)
    key = ("search", obj, k, budget, solver, tuple(guard_objs or ()), guard is None, tuple(tuple(a) for a in al))
    if key not in memo:
        memo[key] = _search(problem, al, obj, k, budget, [], solver, guard)
    return list(memo[key])


def _build_cached(problem: Problem, cache: dict | None, base: str, obj: str, quality: str, cpu_steps) -> tuple:
    """gfxc.baselines.build -> (plan, metrics: the build's or evaluate(); None if no plan), cached by (base, obj,
    demoted steps, quality) (vela_* plans are objective-independent, their levels are not). Shared by the final
    selection (_baseline_candidates) and the run-limit rescue repair chains (_repair_set) of one plan() call."""
    from .. import baselines as B
    key = (base, obj, tuple(cpu_steps), quality)
    if cache is None or key not in cache:
        p, m = B.build(problem, base, obj, quality, cpu_steps)
        v = (p, (m if m is not None else evaluate(problem, p)) if p is not None else None)
        if cache is None:
            return v
        cache[key] = v
    return cache[key]


def _set_plans(problem: Problem, obj: str, sets: dict, base_allowed, budget, solver, guard, guard_objs, cpu_ref,
               log: list, memo: dict | None = None, bcache: dict | None = None) -> list:
    """Best plan for `obj` with exactly each inexact set S (sets: S -> source labels): one restricted solve each, no
    oracle call (the verdict depends only on S). The solve also picks placement, power and exact-variant swaps, so the
    plan is no worse than the plan S came from. Plans worse than CPU-only on a guard objective are dropped.
    log (filled): one dict per plan (source, inexact set size, primary)."""
    out = []
    als = {S: _set_allowed(problem, base_allowed, S) for S in sets}
    # the restricted solves are pure (no oracle): solved by worker threads (gfxc.plan.par), then read in the
    # loop's order from the results, exactly as the serial loop would have computed them
    res = dict(zip(sets, par.pmap(lambda S: _pure_search(problem, als[S], obj, 1, budget, solver, guard, guard_objs,
                                                         memo) if als[S] is not None else [], list(sets))))
    for S, srcs in sets.items():
        r = res[S]
        if not r:
            continue
        p, m = r[0]
        if any(worse_than(o, m, cpu_ref[o][1]) for o in (guard_objs or [obj])):
            continue
        out.append((p, m))
        log.append({"source": "+".join(srcs), "inexact": len(S), "primary": primary(obj, m)})
    return out


def _free_seeds(problem, obj, oracle, sources, **kw) -> list:
    """Incumbents loaded at an objective's first oracle rejection (milp.Seeds), no oracle call: exact = the exact-mode
    optimum (empty inexact set, always accepted); accepted = the best plan for every set the shared oracle accepted
    so far (screened singletons, earlier objectives' plans and rescue seeds)."""
    sets: dict[frozenset, list[str]] = {}
    if "exact" in sources:
        sets[frozenset()] = ["exact"]
    if "accepted" in sources:
        for S in oracle.accepted_sets():
            sets.setdefault(S, []).append("accepted")
    return _set_plans(problem, obj, sets, **kw)


def _rescue_seeds(problem, obj, oracle, sources, limit: int | None, log: list, **kw) -> tuple[list, int]:
    """Run-limit rescue: the repaired gfxc.baselines GPU-max (Vela-style) and MATCH-style plans' inexact sets through
    the shared oracle (demotion chains, at most `limit` fresh oracle calls in all; cached verdicts free), each
    re-optimised for `obj` (_set_plans). -> (plans, fresh oracle calls)."""
    sets: dict[frozenset, list[str]] = {}
    left = [limit]
    calls = 0
    for meth in ("gpu_max", "match"):
        if f"{meth}_rep" not in sources:
            continue
        S, c = _repair_set(problem, meth, obj, oracle, left, kw.get("bcache"))
        calls += c
        log.append({"source": f"{meth}_rep", "oracle_calls": c, "found": S is not None})
        if S is not None:
            sets.setdefault(S, []).append(f"{meth}_rep")
    return _set_plans(problem, obj, sets, log=log, **kw), calls


def _repair_set(problem: Problem, method: str, obj: str, oracle, left: list,
                bcache: dict | None = None) -> tuple[frozenset | None, int]:
    """The inexact set of the gfxc.baselines `<method>_rep` plan (baseline + demotion, the rule of
    baselines.repaired) through the shared oracle. left[0] = fresh oracle calls still allowed (None = no limit),
    decremented per call; cached verdicts are free. Gives up (None) when it runs out before the chain ends.
    -> (accepted set or None, fresh oracle calls made). bcache: _build_cached's cache."""
    cpu_steps: list[int] = []
    calls = 0
    while True:
        p, _ = _build_cached(problem, bcache, method, obj, "best_effort", cpu_steps)
        if p is None or not evaluate(problem, p).feasible:
            return None, calls
        ok = oracle.known(p)
        if ok is None:
            if left[0] is not None and left[0] <= 0:
                return None, calls
            c0, s0 = oracle.calls, oracle.screen_calls
            ok = oracle(p)
            n = (oracle.calls - c0) - (oracle.screen_calls - s0)
            calls += n
            if left[0] is not None:
                left[0] -= n
        if ok:
            return oracle.inexact_set(p), calls
        cand = [(problem.steps[i].variants[j].err_est, i) for i, j in enumerate(p.choices)
                if problem.steps[i].variants[j].uses_gpu and not problem.steps[i].variants[j].exact]
        if not cand:
            return None, calls
        cpu_steps.append(max(cand)[1])


def _merge(top: list, extra: list, obj: str, k: int, problem: Problem) -> list:
    """Top-k of two accepted-plan lists by the objective's lexicographic key (duplicates dropped)."""
    mk = metric_key(obj)
    seen, out = set(), []
    for p, m in sorted(list(top) + list(extra), key=lambda pm: mk(pm[1])):
        i = p.normalized(problem).ident()
        if i not in seen:
            seen.add(i)
            out.append((p, m))
    return out[:k]


def _baseline_candidates(problem: Problem, obj: str, quality: str, ref: Metrics, check, known, guard_objs,
                         cpu_ref: dict, budget: float | None, cache: dict | None = None) -> list[tuple[str, Plan, Metrics]]:
    """In-space baseline plans (gfxc.baselines.IN_SPACE) that strictly beat `ref` on the objective's primary metric,
    each scored by the reference evaluate() (gated: per-interval gate level, gfxc.plan.gating) and legal as in
    gfxc.baselines: accepted by `check` (plan -> bool; None = no accuracy check), within `budget` (summed err_est),
    no worse than CPU-only on the guard objectives. The search costs every gate+wake pair at the base gate
    level and picks the level per gap only afterwards, so its optimum under the model can lose to a baseline under
    the gated accounting. A repaired method (<m>_rep) is the first accepted plan of its demotion
    chain (gfxc.baselines.repaired); the chain is fixed by the plans alone, so it is walked lazily and the check is
    asked only once a chain plan would beat `ref` (then for the earlier plans still unknown, in chain order); a plan
    with a known accepting verdict (`known`: plan -> True/False/None) ends the chain. cache (optional, shared by the
    objectives of one plan() call): built plans by (method, objective, demoted steps); <m> and <m>_rep share their
    first plan and vela_* is objective-independent. -> [(method, plan, metrics)], best first."""
    from .. import baselines as B
    verdict: dict = {}
    cache = {} if cache is None else cache

    def build(base, cpu_steps):
        return _build_cached(problem, cache, base, obj, quality, cpu_steps)

    def is_exact(p):
        return all(problem.steps[i].variants[j].exact for i, j in enumerate(p.choices))

    def ask(p):
        key = p.normalized(problem).ident()
        if key not in verdict:
            verdict[key] = True if (check is None or is_exact(p)) else bool(check(p))
        return verdict[key]

    def cached(p):
        if check is None or is_exact(p):
            return True
        key = p.normalized(problem).ident()
        return verdict[key] if key in verdict else (known(p) if known is not None else None)

    def wins(m):
        return m is not None and m.feasible and worse_than(obj, ref, m) and \
            (budget is None or m.err_sum <= budget * (1 + 1e-12)) and \
            not any(worse_than(o, m, cpu_ref[o][1]) for o in guard_objs)

    def result(meth):
        """The method's plan if it wins, else None (gfxc.baselines.build / repaired, legality as _score)."""
        rep = meth.endswith("_rep") and check is not None and quality == "best_effort"
        base = meth[:-4] if meth.endswith("_rep") else meth
        cpu_steps, pending = [], []
        while True:
            p, m = build(base, cpu_steps)
            if p is None or not m.feasible:
                return None
            w = wins(m)
            c = cached(p)
            if c is True and not w and rep:
                return None                         # the chain ends at a known-accepted plan that does not win
            if w:
                for q, qm in pending:               # the first accepted plan of the chain is the method's plan
                    if ask(q):
                        return None
                pending = []
                if c is True or (c is None and ask(p)):
                    return p, m
            elif c is None:
                pending.append((p, m))
            if not rep:
                return None
            cand = [(problem.steps[i].variants[j].err_est, i) for i, j in enumerate(p.choices)
                    if problem.steps[i].variants[j].uses_gpu and not problem.steps[i].variants[j].exact]
            if not cand:
                return None
            cpu_steps.append(max(cand)[1])

    found = [("cpu_only", *cpu_ref[obj])] if wins(cpu_ref[obj][1]) else []
    for meth in B.IN_SPACE:
        if meth != "cpu_only":
            r = result(meth)
            if r is not None:
                found.append((meth, *r))
    mk = metric_key(obj)
    return sorted(found, key=lambda t: mk(t[2]))


REFINE_MAX_SINGLES = 6    # refinement pass: single swaps tried after the all-swaps plan is rejected (largest saving first)


def twin_refine_enabled() -> bool:
    """env GFXC_TWIN_REFINE (default on; 0 / off = refinements of the chosen variant only, as before)."""
    return os.environ.get("GFXC_TWIN_REFINE", "1").strip().lower() not in ("0", "off", "no", "false")


def refinements(problem: Problem, twins: bool | None = None) -> dict:
    """{(step, base variant index): [refining variant indices]} from Variant.refines (gamma 1 conv twins).
    twins (default twin_refine_enabled()): a base variant's list also holds the refinements of its value
    twins (Step.value_class: gpu, gpu_rows and gpu_nband are one value class, so are their gamma 1 twins). The base
    search may pick gpu_nband where gpu_rows_g1 beats gpu_nband_g1 (a cheaper gamma 1 combine favours fewer bands);
    without this the refinement pass could only reach gpu_nband_g1 and the plan came out worse than with gpu_nband
    off (MNIST CNN RA8P1 96 MHz latency +0.78 %)."""
    out: dict = {}
    twins = twin_refine_enabled() if twins is None else twins
    for i, s in enumerate(problem.steps):
        idx = {v.name: j for j, v in enumerate(s.variants)}
        for j, v in enumerate(s.variants):
            if v.refines and v.refines in idx:
                out.setdefault((i, idx[v.refines]), []).append(j)
        if twins:
            own = {k: list(rs) for (i_, k), rs in out.items() if i_ == i}
            for j, v in enumerate(s.variants):
                if v.refines:                    # refinements themselves are not searched as bases
                    continue
                vc = s.value_class(j)
                extra = [r for k, rs in own.items() if k != j and s.value_class(k) == vc for r in rs]
                if extra:
                    cur = out.setdefault((i, j), [])
                    cur += [r for r in extra if r not in cur]
    return out


def refine_cpu_enabled() -> bool:
    """env GFXC_REFINE_CPU (default on; 0 / off = the refinement pass leaves CPU steps alone, as before)."""
    return os.environ.get("GFXC_REFINE_CPU", "1").strip().lower() not in ("0", "off", "no", "false")


def _cpu_step_bound(obj: str, v) -> float:
    """A resolved GPU variant's own step seconds on the objective's resource, without wake / gate / layout
    conversions (CPU-step refinement filter): cpu_free = its CPU-side seconds (pack and combine run outside
    cpu_busy_s on a plain gpu step, inside it on a batched one); otherwise its wall time: CPU part + engine part on a
    plain gpu step (the CPU waits for the list), max(CPU part, engine part) where they overlap (batched / n-band)."""
    c = v.cpu_busy_s + (v.cpu_pre_s + v.cpu_post_s if v.engine == "gpu" else 0.0)
    if obj == "cpu_free":
        return c
    return c + v.gpu_busy_s if v.engine == "gpu" else max(c, v.gpu_busy_s)


def _refine(problem: Problem, chosen, obj: str, guard_objs, cpu_ref: dict, refs: dict, check,
            open_steps=None) -> tuple:
    """Refinement pass on the plan chosen without refinements: swap base variants for their refinements
    (same placement, power states and code shape) when that improves the objective's primary metric, keeps the
guard and passes the accuracy check. First all improving swaps at once; if rejected, single swaps in order
    of their own saving (at most REFINE_MAX_SINGLES), each kept when accepted (greedy, accumulating). Never worse
    than the input plan.
(CPU steps): a step the search left on the CPU may also take a refinement (GPU powered during the step,
    placement kept when the refinement has it, else its best placement), but only where the search could have put a
    GPU variant (open_steps: the allowed set after demotions) and only when the refinement's own step time beats the
    CPU step's (_cpu_step_bound: CPU-side seconds for cpu_free, the step's own wall seconds otherwise), so the extra
    evaluate() calls and accuracy checks stay few; the swap is then kept by the same rule as above (plan-level
    primary metric, guard, accuracy check) in a second phase on top of the engine-step pass's result (never worse
    than it; the CPU-step twins do not take its single-swap budget). Without it a step whose plain GPU variant loses
    to the CPU never reaches its gamma 1 twin that wins (str_ww cpu_free s2). GFXC_REFINE_CPU=0 turns it off.
    -> ((plan, metrics), info)."""
    p0, m0 = chosen
    p0 = p0.normalized(problem)

    def with_swaps(base, sw):
        ch, on, mem = list(base.choices), list(base.gpu_on), list(base.mem)
        for i, r, pl in sw:
            ch[i] = r
            if pl is not None:                           # a CPU step moved to the engine
                on[i], mem[i] = True, pl
        p = Plan(tuple(ch), tuple(on), base.between_on, tuple(mem), base.levels, base.gated)
        return p, evaluate(problem, p)

    def better(m, ref):
        return m.feasible and primary(obj, m) < primary(obj, ref) - 1e-12 * max(abs(primary(obj, ref)), 1e-30) and \
            not any(worse_than(o, m, cpu_ref[o][1]) for o in (guard_objs or [obj]))
    info = {"candidates": 0, "tried": 0, "swapped": [], "cpu_evals": 0}

    def greedy(b0, bm, cand):
        """All improving swaps at once, else single swaps in order of saving (REFINE_MAX_SINGLES), each kept when
        accepted. -> ((plan, metrics), kept swaps) or None."""
        info["candidates"] += len(cand)
        if not cand:
            return None
        cand.sort(key=lambda t: t[:3])
        seen = set()                                     # one refinement per step: the best single saving
        sw = [(i, r, pl) for _, i, r, pl in cand if not (i in seen or seen.add(i))]
        p, m = with_swaps(b0, sw)
        if better(m, bm):
            info["tried"] += 1
            if check(problem, p):
                return (p, m), sw
        cur, cm, kept = b0, bm, []
        for s_ in sw[:REFINE_MAX_SINGLES]:
            p, m = with_swaps(cur, [s_])
            if not better(m, cm):
                continue
            info["tried"] += 1
            if check(problem, p):
                cur, cm, kept = p, m, kept + [s_]
        return ((cur, cm), kept) if kept else None

    # phase 1: twins of the steps the search put on the engine (the pass, unchanged)
    cand = []
    for i, j in enumerate(p0.choices):
        for r in refs.get((i, j), []):
            if p0.mem[i] not in problem.steps[i].variants[r].placements:   # a twin's refinement elsewhere only
                continue
            p, m = with_swaps(p0, [(i, r, None)])
            if better(m, m0):
                cand.append((primary(obj, m), i, r, None))
    res = greedy(p0, m0, cand)
    cur, kept = (res[0], res[1]) if res else ((p0, m0), [])
    # phase 2: twins of the steps left on the CPU, on top of phase 1's plan, so the result is never worse
    # than phase 1's and phase 1 never loses its single-swap budget to them
    if open_steps is not None and refine_cpu_enabled():
        b0, bm = cur
        cand = []
        rset = sorted({(i_, r) for (i_, _), rs in refs.items() for r in rs})
        for i, r in rset:
            v0 = problem.steps[i].variants[b0.choices[i]]
            if v0.engine != "cpu" or i not in open_steps:
                continue
            c0 = v0.at(b0.mem[i]).cpu_busy_s
            vr = problem.steps[i].variants[r]
            pls = [pl for pl in vr.placements if _cpu_step_bound(obj, vr.at(pl)) < c0]
            pls = [b0.mem[i]] if b0.mem[i] in pls else pls
            best_pl = None
            for pl in pls:
                info["cpu_evals"] += 1
                p, m = with_swaps(b0, [(i, r, pl)])
                if better(m, bm) and (best_pl is None or primary(obj, m) < best_pl[0]):
                    best_pl = (primary(obj, m), pl)
            if best_pl is not None:
                cand.append((best_pl[0], i, r, best_pl[1]))
        res = greedy(b0, bm, cand)
        if res:
            cur, kept = res[0], kept + res[1]
    if not kept:
        return chosen, info
    info["swapped"] = [f"{problem.steps[i].name}:{problem.steps[i].variants[r].name}" + ("(cpu)" if pl is not None
                                                                                          else "")
                       for i, r, pl in kept]
    return cur, info


def _polish(problem: Problem, results: dict, oracle, allowed, budget, solver, cpu_guard, cpu_ref: dict,
            memo: dict | None, bcache: dict | None) -> None:
    """value-class polish (see plan()): each objective's chosen plan is replaced by the best plan with the same
    inexact value-class set when that is strictly better on the objective (worse_than) and passes the objective's
guard and cost-model margin. No oracle call (the set's verdict is cached and accepting). The replaced plan
    moves into top-k; search["polish"] = the primary before and after."""
    from .margin import check as margin_check
    for o, r in results.items():
        p0, m0 = r.chosen
        if r.chosen_is_cpu_only or oracle.known(p0) is not True:
            continue
        S = oracle.inexact_set(p0)
        if not S:
            continue
        guard_objs = [] if cpu_guard is None else ([o] if cpu_guard == "objective" else list(GUARD_ALL_OBJECTIVES))
        guard = {g: cpu_ref[g][1] for g in guard_objs} if solver == "milp" else None
        got = _set_plans(problem, o, {S: ["polish"]}, allowed, budget, solver, guard, guard_objs, cpu_ref, [],
                         memo=memo, bcache=bcache)
        if not got:
            continue
        p, m = _stamp(problem, got[:1], o)[0]
        if not m.feasible or not worse_than(o, m0, m) or oracle.known(p) is not True:
            continue
        if problem.min_gain > 0 and not margin_check(problem, o, p, m, r.cpu_only[0], r.cpu_only[1])[0]:
            continue
        ident = p.normalized(problem).ident()
        r.top_k = ([(p, m)] + [x for x in r.top_k if x[0].normalized(problem).ident() != ident])[:max(len(r.top_k), 1)]
        r.chosen = (p, m)
        r.search["polish"] = {"before": primary(o, m0), "after": primary(o, m)}
        r.notes.append(f"value-class polish: the best plan with the chosen plan's inexact set is better on {o} "
                       f"({PRIMARY[o]} {primary(o, m0):.6g} -> {primary(o, m):.6g}; same accuracy verdict)")


def accepted_pool(problem: Problem, results: dict, admit: Callable[[Plan], bool] | None = None) -> list:
    """Every accepted plan of a plan() call's objectives: each objective's chosen plan, its top-k and its
    rejected plans (worse than CPU-only on that objective, possibly better on another), CPU-only plans left out (every
    objective's fallback anyway); a plan counts once (first source, objective order), keyed by its code shape,
    placement and low-power choice (Plan.ident, Plan.levels). admit(plan) -> accuracy verdict already known to be accepting
    (None = no accuracy check: every plan the search returns is legal). -> [(source objective, plan)]."""
    out, seen = [], set()
    for o, r in results.items():
        for p in [r.chosen[0]] + [p for p, _ in r.top_k] + [p for p, _, _ in r.rejected]:
            key = (p.normalized(problem).ident(), p.levels)
            if key in seen or all(problem.steps[i].variants[j].engine == "cpu" for i, j in enumerate(p.choices)):
                continue
            if admit is not None and not admit(p):
                continue
            seen.add(key)
            out.append((o, p))
    return out


def cross_objective(results: dict, pool: list, problem_for: Callable[[str], Problem], *, objectives=None,
                    guard: Callable[[str, Metrics], bool] | None = None,
                    fits: Callable[[str, Plan], bool] | None = None, check: Callable[[Plan], bool] | None = None,
                    tag: str = "") -> dict:
    """Cross-objective check (generalises the energy check to every objective): each
    objective o keeps its chosen plan unless another objective's accepted plan of the same compile (pool, from
    accepted_pool) is strictly better on o's primary metric (worse_than) and legal for o:
    * re-costed on o's Problem (problem_for(o): capacities, frame period) with its own low-power choice and with o's
      (Plan.with_levels(o)), whichever is better; feasible;
    * fits(o, plan): o's other constraints (split: the energy plans stay within the latency / cpu_free
      memory decisions);
    * guard(o, metrics): no worse than CPU-only (default: o's own CPU-only plan);
    * the cost-model margin of o against o's CPU-only plan;
    * check(plan): the accuracy verdict when the pool's verdicts are not all known (DP demotion loop), asked only for
      a plan that would win.
    The search differs per objective (accuracy rejections met in another order, run limits, twin / level fallbacks,
    the refinement pass), so an objective's search can end on a plan worse on its own metric than a plan another
    objective found (stm_mbv2_a035_128_person RA8P1 96 MHz best-effort, the energy plan 205.09 ms vs the
    latency plan 209.95 ms predicted). The pool is fixed before any swap and scanned in order, ties keep the earlier
    plan: one pass, deterministic. A replaced plan: chosen <- the better plan, the search's plan moves into top-k,
    search["cross_objective"] = source objective, search["searched_primary"] = the search's own value; the search's
    status, bound and gap still describe the search itself. -> {objective: source objective} of the replaced plans."""
    from .margin import check as margin_check
    swapped = {}
    for o in (objectives if objectives is not None else list(results)):
        r = results.get(o)
        if r is None:
            continue
        P = problem_for(o)
        cur_key = (r.chosen[0].normalized(P).ident(), r.chosen[0].levels)
        best_p, best_m = r.chosen
        src, old = None, primary(o, best_m)
        cands = []
        for so, p in pool:
            if so == o:
                continue
            # the plan with its own low-power choice (as the source objective runs it, the check) and with
            # o's (gfxc.plan.levels): o's choice is not always the better one on o's metric (screen:
            # stm_yamnet_e256_64x96_esc10 esp32p4 best-effort power 0.28656 W with energy's choice)
            cands += [(so, q) for q in ([p] if p.levels == o else [p, p.with_levels(o)])]
        for so, q in cands:
            if (q.normalized(P).ident(), q.levels) == cur_key or (fits is not None and not fits(o, q)):
                continue
            m = evaluate(P, q)
            if not m.feasible or not worse_than(o, best_m, m):
                continue
            if guard is not None and not guard(o, m):
                continue
            if guard is None and worse_than(o, m, r.cpu_only[1]):
                continue
            if P.min_gain > 0 and not margin_check(P, o, q, m, r.cpu_only[0], r.cpu_only[1])[0]:
                continue
            if check is not None and not check(q):
                continue
            best_p, best_m, src = q, m, so
        if src is None:
            continue
        new_key = best_p.normalized(P).ident()
        r.top_k = ([(best_p, best_m)] + [x for x in r.top_k if x[0].normalized(P).ident() != new_key]
                   )[:max(len(r.top_k), 1)]
        r.chosen, r.chosen_is_cpu_only = (best_p, best_m), False
        r.search = {**r.search, "cross_objective": src, "searched_primary": old}
        r.notes.append(f"cross-objective check ({tag}): the {src} plan is better on {o} "
                       f"({PRIMARY[o]} {old:.6g} -> {primary(o, best_m):.6g}) and legal for {o}; chosen (the search "
                       f"status describes the {o} search's own plan)")
        swapped[o] = src
    return swapped


# ---------------------------------------------------------------------------------------------------------------
# verified-plan archive (default on; GFXC_ARCHIVE=0 = the selection before).
# Every plan a compile verified (accepted by the accuracy check, or exact) goes into one archive: each objective's
# search results (every plan the MILP accepted, edp front points), seeds, rescue plans, baseline candidates,
# refinement and polish results, the fallback re-searches' plans and (pipeline) the plans of the compile's other
# planner calls. Each objective then takes the lexicographic minimum of the archive plans legal for it (feasible on its
# Problem, guard, cost-model margin, err budget, the caller's fits()): own primary metric, its metric_key
# tie-break, the remaining primaries in ARCHIVE_ORDER, then the canonical plan id. No archived plan legal for an
# objective is then better than its pick on its own metric, whatever objectives were requested or searched first.
# ARCHIVE_ORDER is the planning order and the tie-break order of the remaining primaries (archive_key); which
# objectives a compile plans is archive_objectives (the default set unless an opt-in objective is requested)
ARCHIVE_ORDER = ("latency", "energy", "cpu_free", "edp")


def archive_objectives(requested) -> tuple:
    """the objectives a compile plans with the archive on, in ARCHIVE_ORDER: the default set
    (energy, cpu_free) when only default objectives are requested; the full ARCHIVE_ORDER set (the set before)
    as soon as an opt-in objective (latency, edp) is requested, so an opt-in request plans exactly as before.
    The caller drops the objectives the board cannot plan (no energy model; edp with a frame period, unless
    requested)."""
    full = any(o not in OBJECTIVES for o in requested)
    return tuple(o for o in ARCHIVE_ORDER if full or o in OBJECTIVES)


def archive_enabled() -> bool:
    """(default on; env GFXC_ARCHIVE=0 restores the selection before cross-objective check,
    each request planning only its objectives)."""
    return os.environ.get("GFXC_ARCHIVE", "1").strip().lower() not in ("0", "off", "false", "no", "")


def plan_names(problem: Problem, p: Plan) -> tuple:
    """Problem-independent form of a plan (variant names instead of indices), for archives shared between the
    planner calls of one compile (their Problems are rebuilt; variant order is not relied on)."""
    p = p.normalized(problem)
    return (tuple(problem.steps[i].variants[j].name for i, j in enumerate(p.choices)), p.gpu_on, p.between_on, p.mem,
            p.levels, p.gated)


def plan_from_names(problem: Problem, t: tuple) -> Plan | None:
    names, gpu_on, between_on, mem, levels, gated = t
    if len(names) != len(problem.steps):
        return None
    ch = []
    for s, n in zip(problem.steps, names):
        j = next((j for j, v in enumerate(s.variants) if v.name == n), None)
        if j is None:
            return None
        ch.append(j)
    return Plan(tuple(ch), gpu_on, between_on, mem, levels, gated)


def canon_id(problem: Problem, p: Plan) -> tuple:
    """Canonical plan id (last lexicographic tie-break): names, placements, power flags, gating, levels as strings."""
    n = plan_names(problem, p)
    return (n[0], tuple(str(x) for x in n[3]), tuple(bool(x) for x in n[1]), bool(n[2]), repr(n[5]), str(n[4] or ""))


def archive_key(o: str, m: Metrics, problem: Problem, p: Plan) -> tuple:
    from .objectives import _q
    mk = metric_key(o)(m)
    sec = {"latency": "energy", "energy": "latency", "cpu_free": "energy", "edp": "latency"}[o]
    rest = tuple(_q(primary(x, m)) for x in ARCHIVE_ORDER if x not in (o, sec))
    # ties: the objective's own low-power choice first (Plan.levels), then the canonical id
    return mk + rest + (0 if p.levels == o else 1, canon_id(problem, p))


def archive_select(results: dict, archive: list, problem_for: Callable[[str], Problem], cpu_only_for: Callable,
                   guard_objs_for: Callable[[str], list], *, k: int, objectives=None, budget: float | None = None,
                   fits: Callable[[str, Plan], bool] | None = None, tag: str = "") -> dict:
    """Each objective's chosen plan and top-k = the lexicographic minimum (archive_key) of the archive plans legal
    for it: re-costed on problem_for(o) with the plan's own low-power choice and with o's (Plan.with_levels), feasible,
    within the guard (no worse than cpu_only_for(o, g) on each g in guard_objs_for(o)), the cost-model margin
    against o's CPU-only plan, the err budget and fits(o, plan). archive: [Plan] on problem_for(o)'s indices (the
    caller converts). The objective's CPU-only plan is always a candidate. Status / bound stay the search's; the gap
    is recomputed for the pick. Asserts that no legal archive plan is better than the pick on o's primary metric.
    -> {objective: (old primary, new primary)} of the objectives whose chosen plan changed."""
    from .margin import check as margin_check
    changed = {}
    for o in (objectives if objectives is not None else list(results)):
        r = results.get(o)
        if r is None:
            continue
        P = problem_for(o)
        cpu_p, cpu_m = r.cpu_only
        cands, seen = [], set()
        for p in [r.chosen[0], cpu_p] + [p for p, _ in r.top_k] + list(archive):
            for q in ([p] if p.levels == o else [p, p.with_levels(o)]):
                q = q.normalized(P)
                key = (q.ident(), q.levels)
                if key in seen:
                    continue
                seen.add(key)
                m = evaluate(P, q)
                if not m.feasible:
                    continue
                if any(worse_than(g, m, cpu_only_for(o, g)) for g in guard_objs_for(o)):
                    continue
                if budget is not None and sum(P.steps[i].variants[j].err_est for i, j in enumerate(q.choices)) \
                        > budget * (1 + 1e-12):
                    continue
                is_cpu = all(P.steps[i].variants[j].engine == "cpu" for i, j in enumerate(q.choices))
                if not is_cpu and P.min_gain > 0 and not margin_check(P, o, q, m, cpu_p, cpu_m)[0]:
                    continue
                if not is_cpu and fits is not None and not fits(o, q):
                    continue
                cands.append((archive_key(o, m, P, q), q, m, is_cpu))
        cands.sort(key=lambda t: t[0])
        if not cands:
            continue
        _, bp, bm, b_cpu = cands[0]
        best = primary(o, bm)
        bad = [c for c in cands if primary(o, c[2]) < best - 1e-9 * max(abs(best), 1e-30)]
        assert not bad, f"archive pick for {o} is not the minimum of the legal archive plans"
        old_p, old_m = r.chosen
        old = primary(o, old_m)
        top, ids = [], set()
        for _, q, m, _c in cands:
            i = q.normalized(P).ident()
            if i in ids:
                continue
            ids.add(i)
            top.append((q, m))
            if len(top) >= max(k, 1):
                break
        same = (old_p.normalized(P).ident(), old_p.levels) == (bp.ident(), bp.levels)
        if not same:          # an unchanged pick keeps the search's own (plan, metrics), e.g. r.chosen is r.cpu_only
            r.chosen, r.chosen_is_cpu_only = (bp, bm), b_cpu
        r.top_k = top
        r.search = dict(r.search)
        prev = r.search.get("archive") or {}
        r.search["archive"] = {"size": len(archive), "legal": len(cands),
                               "searched_primary": prev.get("searched_primary", old), "picked": best,
                               "changed": bool(prev.get("changed")) or not same}
        b_ = r.search.get("bound")
        if b_ is not None and best > 0 and r.search.get("status") != "optimal":
            r.search["gap"] = max(0.0, (best - b_) / best)
        if not same:
            changed[o] = (old, best)
            r.notes.append(f"verified-plan archive ({tag}): lexicographic minimum of {len(cands)} legal verified "
                           f"plan(s) of the compile ({PRIMARY[o]} {old:.6g} -> {best:.6g})")
    return changed


class InfeasibleError(ValueError):
    """No CPU-only plan is feasible (frame period, memory capacity, missing conversion): an input problem, not a bug."""


class SolverError(RuntimeError):
    """The MILP solver ended without a plan and without proving infeasibility (time limit with no incumbent, or a
    HiGHS error after the retry without presolve; F5): not a property of the problem."""


def _milp_safety():
    from .milp import MILP_SAFETY_S
    return MILP_SAFETY_S


def plan(problem: Problem, objectives: Sequence[str] = OBJECTIVES, *, k: int = 3, quality: str = "exact",
         err_budget: float | None = 1.0, accuracy_check: AccuracyCheck | None = None, max_demotions: int | None = None,
         with_pareto: bool = True, solver: str = "auto", cpu_guard: str | None = "objective",
         on_reject: str = "auto", screen: bool = True, work_limit: int | None = WORK_LIMIT,
         time_limit_s: float | None = None, seeds: Sequence[str] | None = SEEDS,
         seed_limit: int | None = None, baseline_candidates: bool = True, twin_fallback: bool | str | None = None,
         level_fallback: bool | str | None = None,
         _oracle=None, _no_twins: bool = False, _base_levels: bool = False,
         _memo: dict | None = None, known_plans=(), fits: Callable[[str, Plan], bool] | None = None,
         _twins: bool | None = None, _archive: bool | None = None) -> PlanReport:
    """cpu_guard: "objective" = per objective (a plan must be no worse than the best CPU-only plan on the
    objective it is chosen for), "all" = no worse than CPU-only on all the default objectives at once, None = report
    only.
    With the MILP the guard is a set of constraint rows; with the DP it is a post-filter (same result for top-1).
    on_reject (best-effort + accuracy_check): "demote" = demote the worst-error GPU step to the CPU and re-plan,
    "nogood" = complete MILP search with no-good cuts; "auto" = nogood for the MILP, demote for the DP.
    The no-good search (supersedes (b)/(c)) never removes a candidate solution:
    * cuts are exact: a rejected plan cuts its own inexact-variant set (shared across objectives, the oracle's verdict
      depends only on that set); accepted plans and the objective cutoff only exclude plans that are no better;
    * screen: at the first rejection every inexact variant is checked alone; the ones that fail alone get a cut on
      that singleton set only and are searched last (a dive without them finds incumbents early), never forbidden in
      combinations (errors can cancel);
    * run limit (a solver limit, like POET's 10-minute MILP cap, not a compiler rule): work_limit = candidate plans
      examined per objective (one MILP solve + at most one oracle call each; deterministic; None = unlimited),
      time_limit_s = optional wall clock for the whole call, split evenly over the objectives still to search. When a
      limit stops a search the objective returns the best accepted plan found so far (CPU-only if none) with status
      "best_found", the lower bound and the gap; with no limit the result is the true best accepted plan (top-k).
    * seeds: known-good plans (SEEDS; None or () = none), so that an objective never returns a plan worse
      than any of them, even when the run limit stops its search. Each seed is an inexact-variant set with an accepting
      verdict, re-optimised for the objective by one restricted solve (_set_plans).
      - free (FREE_SEEDS, no oracle call): the exact-mode optimum and every set the shared oracle has accepted; loaded
        at the objective's first rejection as incumbents (no-good rows + objective cutoff, milp.Seeds), so an easy
        search (unconstrained optimum accepted) never builds them;
      - rescue (RESCUE_SEEDS): when the run limit stopped the search, the gfxc.baselines GPU-max (Vela-style) and
        MATCH-style plans repaired by the demotion rule through the shared oracle, merged into the top-k.
        Their fresh oracle calls are capped by seed_limit per objective (None = work_limit; reported as seed_calls,
        on top of the search's candidates): spent only when the search could not finish, and cached verdicts (sets
        already checked, e.g. by an earlier objective) are free. Charging them inside work_limit instead lost plans
        the search finds by itself. With k > 1 the ranks are then refilled from the best k plans
        of each top-k plan's inexact set (restricted solves, no oracle call), since incumbents can move the limit
        before the search reaches a top plan's placement/power siblings.
    Refinements (Variant.refines, gamma 1 conv twins): (default, GFXC_TWINS_IN_SEARCH): ordinary
    variants of the search, with their own verdict keys; _refine still runs on each chosen plan as a heuristic, and
    search["bound_space"] says the bound covers all variants. GFXC_TWINS_IN_SEARCH=0 (before): with an
    accuracy check the search runs without them, then _refine tries them on each objective's chosen plan with its
    placement and power state (so a twin that needs another power state, e.g. gated SSRAM, is out of reach);
    the bound then covers the space without refinements. Without an accuracy check they are ordinary variants.
verified-plan archive (default, GFXC_ARCHIVE; archive_select): every plan the call verified (searches,
    seeds, rescue, baselines, refinement / polish results, the fallback or replay re-searches, known_plans from the
    compile's other calls) goes into one archive and each objective takes its lexicographic minimum among the plans
    legal for it (guard, margin, budget, fits); this replaces the cross-objective check. Replay (GFXC_REPLAY,
    with both flags): when an objective's search stops at a run limit, the call is re-run as before on a view
    of the oracle and its plans join the archive (no objective ends worse than that search); it replaces the twin /
    level fallbacks of the larger search. Seeds stay: they bound each run-limited search (incumbents, cutoffs).
    baseline_candidates: the final selection also takes the in-space gfxc.baselines plans (same legality:
    accuracy check, guard, budget), scored by the gated evaluate(); one replaces the search's plan only when it
    is strictly better on the primary metric (worse_than), so no in-space baseline beats the chosen plan. Needed
    where the search's model differs from evaluate(): boards with gate levels (the search costs every gate+wake pair
    at the base level, gfxc.plan.gating picks the level per gap afterwards). search["chosen_baseline"] names the
    method; the check is asked only for a baseline that would win.
    twin_fallback: value twins (Variant.values_of, e.g. gpu_rows) only add choices, but under a run limit
    they change the order in which the accuracy search meets inexact sets, so a limited search could end on a worse
    plan than the search without them. When the problem has twins and an objective stops at its run limit
    (best_found), that objective is searched again without the twins (same shared oracle: cached verdicts are free)
    and the better of the two chosen plans is kept (search["twin_fallback"]), so the result is never worse than
    without the twins.
    Value-class polish (POLISH): with the no-good search, each objective's chosen plan is finally replaced by
    the best plan with the same inexact value-class set when that is strictly better (one restricted solve over all
    variants incl. twins and refinements; no oracle call), before and, for swapped objectives, after the
    cross-objective check. _oracle / _no_twins / _memo: internal (the shared oracle, the twin-free search, the pure-work memo
    of the top-level call, PLAN_MEMO)."""
    problem.validate()
    t_start = time.monotonic()
    solver = choose_solver(problem, solver)
    base_allowed = quality_allowed(problem, quality)
    budget = err_budget if quality == "best_effort" else None
    cpu_allowed = cpu_only_allowed(problem)
    if quality == "exact":
        cpu_allowed = [[j for j in a if problem.steps[i].variants[j].exact] or a for i, a in enumerate(cpu_allowed)]
    if on_reject == "auto":
        on_reject = "nogood" if solver == "milp" else "demote"
    if on_reject == "nogood" and solver != "milp":
        raise ValueError("no-good cuts need solver='milp'")
    use_check = quality == "best_effort" and accuracy_check is not None
    refs = refinements(problem) if use_check else {}
    from .milp import twins_in_search
    twins_on = twins_in_search() if _twins is None else _twins
    if refs and not twins_on:      # GFXC_TWINS_IN_SEARCH=1: refinements stay ordinary variants
        rset = {(i, r) for (i, _), rs in refs.items() for r in rs}
        base_allowed = [[j for j in a if (i, j) not in rset] for i, a in enumerate(base_allowed)]
    if _no_twins:
        base_allowed = [[j for j in a if problem.steps[i].variants[j].values_of is None]
                        for i, a in enumerate(base_allowed)]
    nogood = use_check and on_reject == "nogood"
    oracle = None
    if nogood:
        from .milp import AccuracyOracle, Work
        oracle = _oracle if _oracle is not None else AccuracyOracle(accuracy_check, problem, screen=screen)
        if _oracle is None:
            oracle.screen_refines = twins_on

    memo = (_memo if _memo is not None else {}) if PLAN_MEMO else None
    # verified-plan archive (GFXC_ARCHIVE=1): every plan this call verified; not for the DP demotion loop
    # (verdicts of the plans it did not choose are unknown)
    arch_on = archive_enabled() if _archive is None else _archive    # passed on to the fallback re-searches
    use_arch = arch_on and (nogood or not use_check)
    # replay: with twins in the search and the archive, a run-limited objective's larger search can end
    # below the search without them (gate: VWW Apollo4 latency +1.7 %). The fallback re-searches of
    # the larger search (twin / level fallback) are replaced by one replay of the call as before (refinements
    # after the search, its own twin / level fallbacks and check) on a view of the oracle (cached verdicts
    # free); its plans join the archive, so no objective ends worse than that search. Only when an objective of the
    # larger search stopped at a run limit (else its result is proven over the whole space). The whole call is
    # replayed: an objective of the call before also depends on the earlier objectives' searches (shared cuts,
    # accepted seeds) and on the picks from the others' plans, so replaying only the limited objectives
    # (GFXC_REPLAY=limited, opt-in) can end worse than that call. GFXC_REPLAY=0: off (the fallbacks of the larger
    # search run instead).
    replay = use_arch and twins_on and bool(refs) and nogood and not _no_twins and not _base_levels and \
        replay_mode() != "off"
    arch: list = []
    arch_ids: set = set()

    def put(pms, verified=False):
        if not use_arch:
            return
        for pm in pms:
            p_ = pm[0] if isinstance(pm, tuple) else pm
            if p_ is None:
                continue
            key = (p_.normalized(problem).ident(), p_.levels)
            if key in arch_ids:
                continue
            if not verified and nogood and oracle.known(p_) is not True:
                continue
            arch_ids.add(key)
            arch.append(p_)
    if use_arch:
        put([q for q in (plan_from_names(problem, t) for t in known_plans) if q is not None], verified=True)
    cpu_ref = memo.get(("cpu_ref", quality, solver)) if memo is not None else None
    # CPU-only references: the default objectives, the cpu_guard "all" set and any requested opt-in objective
    base_refs = tuple(OBJECTIVES) + (GUARD_ALL_OBJECTIVES if cpu_guard == "all" else ())
    ref_objs = [o for o in dict.fromkeys(base_refs + tuple(objectives)) if cpu_ref is None or o not in cpu_ref]
    if ref_objs:
        cpu_ref = cpu_ref if cpu_ref is not None else {}

        def ref_search(obj):          # pure (no oracle): the objectives in worker threads
            rst: dict = {}
            return _search(problem, cpu_allowed, obj, 1, None, [], solver, stats=rst, gate=False), rst
        for obj, (r, rst) in zip(ref_objs, par.pmap(ref_search, ref_objs)):
            if not r:
                if str(rst.get("hit") or "").startswith("solver"):      # F5: not a proof of infeasibility
                    raise SolverError(f"the MILP solver found no CPU-only plan for {obj} ({rst['hit']}, HiGHS statuses "
                                      f"{rst.get('solver_unproven')}); infeasibility not proven")
                raise InfeasibleError(f"no feasible CPU-only plan for {obj} (frame period too short, missing "
                                      f"conversion, or the tensors do not fit the board's memory)")
            cpu_ref[obj] = _stamp(problem, [r[0]], obj)[0]
            if rst.get("status", "optimal") != "optimal":
                cpu_ref.setdefault("_unproven", []).append(f"{obj} ({rst.get('hit')})")
        if memo is not None:
            memo[("cpu_ref", quality, solver)] = cpu_ref
    problem = gate_heap_budget(problem, cpu_ref)
    deadline = None if time_limit_s is None else t_start + time_limit_s
    results = {}
    # baseline plans built for the final selection (_baseline_candidates) and the rescue repair chains
    bcache: dict = memo.setdefault("bcache", {}) if memo is not None else {}
    for n_obj, obj in enumerate(objectives):
        notes: list[str] = []
        if cpu_ref.get("_unproven"):
            notes.append(f"CPU-only reference not proven optimal for {', '.join(cpu_ref['_unproven'])}: the solver "
                         f"stopped at a limit / error; the guard compares with the best CPU-only plan found (F5)")
        cpu_only = cpu_ref[obj]
        guard_objs = [] if cpu_guard is None else ([obj] if cpu_guard == "objective" else list(GUARD_ALL_OBJECTIVES))
        guard = {o: cpu_ref[o][1] for o in guard_objs} if solver == "milp" else None
        allowed = [list(a) for a in base_allowed]
        demotions = []
        mst: dict = {}
        work = None
        oc0 = oracle.calls if oracle else 0
        from .milp import WALL_HITS
        wh0 = WALL_HITS[0]
        seeder, seed_log, rescue, seed_calls = None, [], [], 0
        seed_kw = dict(base_allowed=base_allowed, budget=budget, solver=solver, guard=guard, guard_objs=guard_objs,
                       cpu_ref=cpu_ref, memo=memo, bcache=bcache if memo is not None else None)
        if nogood:
            left = len(objectives) - n_obj
            dl = None if deadline is None else time.monotonic() + max(0.0, deadline - time.monotonic()) / left
            work = Work(limit=work_limit, deadline=dl)
            if seeds and set(seeds) & set(FREE_SEEDS):
                from .milp import Seeds
                seeder = Seeds(lambda obj=obj, kw=seed_kw, log=seed_log:
                               _free_seeds(problem, obj, oracle, tuple(seeds), log=log, **kw))
        while True:
            top = _stamp(problem, _search(problem, allowed, obj, k, budget, notes, solver, guard, oracle, mst, work,
                                          seeder), obj)
            if nogood and seeds and set(seeds) & set(RESCUE_SEEDS) and mst.get("status") == "best_found" \
                    and mst.get("hit") == "work_limit":       # a wall-clock limit is not overrun by the rescue
                lim = seed_limit if seed_limit is not None else work_limit
                rescue, seed_calls = _rescue_seeds(problem, obj, oracle, tuple(seeds), lim, seed_log, **seed_kw)
                top = _merge(top, rescue, obj, k, problem)
                if k > 1:       # ranks 2..k: the best k plans of each top-k plan's (accepted) inexact set
                    sib = []
                    als_ = [_set_allowed(problem, base_allowed, S) for S in {oracle.inexact_set(p_) for p_, _ in top}]
                    for r_ in par.pmap(lambda al: _pure_search(problem, al, obj, k, budget, solver, guard, guard_objs,
                                                               memo) if al is not None else [], als_):
                        sib += r_
                    top = _merge(top, [pm for pm in sib if not any(worse_than(o, pm[1], cpu_ref[o][1])
                                                                   for o in (guard_objs or [obj]))], obj, k, problem)
            accepted, rejected = [], []
            for p, m in top:
                bad = [o for o in (guard_objs or [obj]) if worse_than(o, m, cpu_ref[o][1])]
                if bad:
                    rejected.append((p, m, f"worse than CPU-only on {', '.join(bad)}"))
                else:
                    accepted.append((p, m))
            chosen = accepted[0] if accepted else cpu_only
            if not use_check or on_reject == "nogood" or accuracy_check(problem, chosen[0]):
                break
            # demote the GPU step with the largest error estimate to its CPU variants
            p = chosen[0]
            cand = [(problem.steps[i].variants[j].err_est, i) for i, j in enumerate(p.choices)
                    if problem.steps[i].variants[j].uses_gpu]
            if not cand or (max_demotions is not None and len(demotions) >= max_demotions):
                notes.append("accuracy check failed and nothing left to demote; falling back to CPU-only")
                chosen, accepted = cpu_only, []
                break
            err, i = max(cand)
            allowed[i] = list(cpu_allowed[i])
            demotions.append({"step": problem.steps[i].name, "err_est": err,
                              "variant": problem.steps[i].variants[p.choices[i]].name})
        if not accepted and chosen is not cpu_only:
            chosen = cpu_only
        put(list(top) + list(mst.get("accepted_plans") or []) + list(rescue)
            + list(seeder.plans if seeder is not None and seeder.loaded else []) + [cpu_only])
        bwin = None
        # final selection over the in-space baselines too, by the gated evaluate, wherever the search's own
        # optimality proof does not already cover evaluate(): gate levels (model != evaluate), a run limit, the DP
        # demotion heuristic
        inexact_model = has_levels(problem.board) and (solver != "milp" or not mst.get("levels_exact", True))
        if baseline_candidates and (inexact_model or (use_check and not nogood)
                                    or (nogood and mst.get("status", "optimal") != "optimal")):
            chk = (lambda p_: oracle(p_)) if oracle is not None else \
                ((lambda p_: accuracy_check(problem, p_)) if use_check else None)
            bc = _baseline_candidates(problem, obj, quality, chosen[1], chk, oracle.known if oracle is not None else None,
                                      guard_objs or [obj], cpu_ref, budget, bcache)
            put([(bp_, bm_) for _, bp_, bm_ in bc])
            if bc:
                bwin, bp, bm = bc[0]
                notes.append(f"baseline {bwin} chosen: {primary(obj, bm):.9g} vs the search's "
                             f"{primary(obj, chosen[1]):.9g} (gated evaluation; the search costs gate pairs at the "
                             f"base level)")
                ident = bp.normalized(problem).ident()
                chosen = (bp, bm)
                accepted = ([chosen] + [a for a in accepted if a[0].normalized(problem).ident() != ident])[:k]
        rinfo = None
        if refs and chosen is not cpu_only:
            chk = (lambda _P, p_: oracle(p_)) if oracle is not None else accuracy_check
            old = chosen
            open_steps = {i for i, a in enumerate(allowed) if any(problem.steps[i].variants[j].uses_gpu for j in a)}
            chosen, rinfo = _refine(problem, chosen, obj, guard_objs, cpu_ref, refs, chk, open_steps)
            put([chosen])
            if chosen is not old:
                accepted = [chosen] + [a for a in accepted if a is not old]
                notes.append(f"refinement pass: {', '.join(rinfo['swapped'])}")
        #: a gain that rests on extrapolated costs must exceed the cost model's error (min_gain);
        # else the next accepted plan that passes, else CPU-only
        minfo = None
        if problem.min_gain > 0 and chosen is not cpu_only:
            from .margin import check as margin_check
            pool, keep, failed, passed = [chosen] + [a for a in accepted if a is not chosen], None, [], []
            for pm in pool:
                ok, inf = margin_check(problem, obj, pm[0], pm[1], cpu_only[0], cpu_only[1])
                if ok:
                    passed.append(pm)
                    keep = keep or pm
                elif keep is None:
                    failed.append(inf)
            if failed:                                       # the best plan failed the margin
                f0 = failed[0]
                minfo = {"min_gain": f0["min_gain"], "margin": f0.get("margin"), "rejected_gain": f0["gain"],
                         "extrapolated_steps": f0["extrapolated_steps"], "kept": "cpu_only" if keep is None else "next"}
                notes.append(f"cost-model margin ({f0.get('margin')}): the best plan's {f0['gain'] * 100:.2f} % "
                             f"gain rests on extrapolated costs ({', '.join(f0['extrapolated_steps'][:6])}"
                             f"{', ...' if len(f0['extrapolated_steps']) > 6 else ''}) and does not exceed "
                             f"{f0['min_gain'] * 100:.2f} %; "
                             + ("kept CPU-only" if keep is None else "took the next accepted plan that does"))
            chosen = keep or cpu_only
            accepted = passed
        # search status of this objective
        if nogood:
            srch = {"status": mst.get("status", "optimal"), "topk_proven": mst.get("topk_proven", True),
                    "bound": None if mst.get("bound") is None else float(mst["bound"]), "hit": mst.get("hit"), "candidates": mst.get("candidates", 0),
                    "oracle_calls": oracle.calls - oc0, "solves": mst.get("solves", 0),
                    "rejections": mst.get("accuracy_rejections", 0), "work_limit": work_limit,
                    "time_limit_s": time_limit_s,
                    "seeds": (len(seeder.plans) if seeder is not None and seeder.loaded else 0) + len(rescue),
                    "seed_calls": seed_calls}
            if refs:     # what the bound covers (with refinements outside the search it bounds a sub-space)
                srch["bound_space"] = "all variants" if twins_on else "without refinements"
            v = primary(obj, chosen[1])
            if srch["status"] == "optimal":
                srch.update(gap=0.0, bound=v)
            elif srch["bound"] is not None and v > 0:
                srch["gap"] = max(0.0, (v - srch["bound"]) / v)
                if srch["gap"] <= 1e-7:
                    srch.update(status="optimal", gap=0.0)
            else:
                srch["gap"] = None
        else:
            srch = {"status": "heuristic" if use_check else "optimal"}
            if mst.get("solves") is not None:        # search cost (report only; edp: one solve per front point)
                srch["solves"] = mst["solves"]
            if solver == "milp" and mst.get("status", "optimal") != "optimal":   # F5: solver limit / error
                srch.update(status="best_found", hit=mst.get("hit"), gap=None,
                            bound=None if mst.get("bound") is None else float(mst["bound"]))
            elif solver == "milp" and mst.get("hit"):
                srch["topk_hit"] = mst["hit"]
        if srch.get("status") == "optimal" and srch.get("hit"):
            # F12: top-1 proven (or within 1e-7 of the bound); the limit only stopped ranks 2..k
            srch["topk_hit"] = srch.pop("hit")
            srch["hit"] = None
        if inexact_model and srch["status"] == "optimal":
            # the search did not model the board's low-power choices exactly (DP, or a level set the MILP does not
            # cover): no optimality claim for the evaluated metrics
            srch.update(status="best_found", hit="levels_model", gap=None)
            notes.append("search model does not cover the board's low-power levels exactly: optimality not claimed")
        if srch["status"] == "optimal" and any(problem.steps[i].variants[j].producer_adj
                                                for i, a in enumerate(base_allowed) for j in a):
            # F7: producer-dependent engine costs (Variant.producer_adj) are applied by evaluate() but
            # the search costs the base value: no optimality claim for the evaluated metrics
            srch.update(status="best_found", hit="producer_adj_model", gap=None)
            notes.append("search model costs producer-dependent LUT terms at their base value: optimality not claimed")
        if WALL_HITS[0] > wh0:
            # a solve stopped at the wall-clock safety net, not the node limit: this result can depend on the
            # machine's speed and load
            srch["wall_limited"] = WALL_HITS[0] - wh0
            notes.append(f"{WALL_HITS[0] - wh0} MILP solve(s) stopped at the wall-clock safety limit "
                         f"({_milp_safety()} s) before the node limit: this plan may differ on another machine")
        if work is not None and (work.over_deadline or (work.deadline is not None and time.monotonic() >= work.deadline
                                                         and work.hit != "time_limit")):
            # (milp.DEADLINE_MODE "report"): the planning wall clock only reports; the plan is the same on any
            # machine and load
            srch["over_time_limit"] = True
            notes.append(f"planning time limit ({time_limit_s:g} s for the call, split over the objectives) exceeded; "
                         f"reported only (GFXC_TIME_LIMIT=report): the search ran to its work / node limits")
        if rinfo is not None:
            srch["refine"] = rinfo
        if bwin is not None:
            srch["chosen_baseline"] = bwin
        if minfo is not None:
            srch["margin"] = minfo
        if nogood and mst.get("first_plan") is not None and \
                (mst.get("accuracy_rejections") or mst.get("shared_cuts")):
            # report like the DP's demote loop: GPU steps of the first (pre-oracle) optimum that the accepted plan
            # runs on the CPU, worst error estimate first
            first = mst["first_plan"]
            dem = [(problem.steps[i].variants[j].err_est, i, problem.steps[i].variants[j].name)
                   for i, j in enumerate(first.choices) if problem.steps[i].variants[j].uses_gpu
                   and not problem.steps[i].variants[chosen[0].choices[i]].uses_gpu]
            demotions = [{"step": problem.steps[i].name, "err_est": e, "variant": nm}
                         for e, i, nm in sorted(dem, key=lambda t: -t[0])]
            notes.append(f"accuracy oracle rejected {mst.get('accuracy_rejections', 0)} plan(s) "
                         f"(+{mst.get('shared_cuts', 0)} cuts shared from earlier searches); no-good cuts on their "
                         f"inexact-variant sets")
        if nogood and srch["seeds"]:
            ch = chosen[0].normalized(problem).ident()
            plans_ = (seeder.plans if seeder is not None and seeder.loaded else []) + rescue
            src = next((d["source"] for (p_, _), d in zip(plans_, [d for d in seed_log if "primary" in d])
                        if p_.normalized(problem).ident() == ch), None)
            srch["chosen_seed"] = src
            best = sorted((d for d in seed_log if "primary" in d), key=lambda d: d["primary"])
            notes.append(f"seeded with {srch['seeds']} known-good plan(s) (best: "
                         + ", ".join(f"{d['source']} {d['primary']:.6g}" for d in best[:3])
                         + (f", +{len(best) - 3} more" if len(best) > 3 else "")
                         + (f"; {seed_calls} oracle call(s) for the repaired baselines" if rescue or seed_calls else "")
                         + ")" + (f"; chosen plan is the {src} seed" if src else ""))
        if nogood and srch["status"] == "best_found":
            g = srch["gap"]
            notes.append(f"run limit hit ({srch['hit']}): best accepted plan found so far"
                         + ("" if accepted else " (none: CPU-only)") + ", optimality not proven, gap "
                         + (f"{g * 100:.2f} %" if g is not None else "unknown") + " to the lower bound")
        elif nogood and not srch["topk_proven"] and k > 1:
            notes.append("top-1 proven optimal; ranks 2..k not proven"
                         + (f" (run limit: {srch['topk_hit']})" if srch.get("topk_hit")
                            else " (ranks 2..k best-effort)"))
        elif not nogood and srch["status"] == "best_found" and str(srch.get("hit") or "").startswith("solver"):
            notes.append(f"MILP solver stopped at {srch['hit']} (HiGHS statuses {mst.get('solver_unproven')}): best plan "
                         f"found so far, optimality not proven (F5)")
        if oracle is not None and oracle.screened:
            notes.append(f"{len(oracle.screened)} inexact variant(s) fail the accuracy check alone: cut as singletons, "
                         f"searched last, still allowed in combinations")
        if solver == "milp" and guard and not top:
            notes.append("no accepted plan satisfies the CPU-only guard rows; CPU-only chosen"
                         if not str(mst.get("hit") or "").startswith("solver") else
                         f"the MILP solver returned no plan ({mst.get('hit')}); CPU-only chosen, not proven optimal")
        same_as_cpu = all(problem.steps[i].variants[j].engine == "cpu" for i, j in enumerate(chosen[0].choices))
        notes.append(f"solver={solver}")
        results[obj] = ObjectiveResult(obj, chosen, same_as_cpu, accepted, rejected, cpu_only, demotions, notes,
                                       srch)
    pareto = []
    if with_pareto:
        if problem.edges is None and not problem.board.mem_capacity:
            pareto = search(problem, base_allowed, err_budget=budget, pareto=True)
        else:
            for r in results.values():
                r.notes.append("no Pareto set: the DP handles chains without bank capacity only")
    limited = [o for o, r in results.items() if r.search.get("status") == "best_found"
               and r.search.get("hit") not in ("levels_model", "producer_adj_model")]

    def uses_twin(o):
        p_ = results[o].chosen[0]
        return any(problem.steps[i].variants[j].values_of is not None for i, j in enumerate(p_.choices))
    tw_mode = TWIN_FALLBACK if twin_fallback is None else twin_fallback
    tw_mode = {"off": False, True: "rerun"}.get(tw_mode, tw_mode)
    if tw_mode == "twins_only":       # rerun only objectives whose limited plan uses a value twin
        limited = [o for o in limited if uses_twin(o)]
    if tw_mode and nogood and not _no_twins and limited and not replay and \
            any(v.values_of is not None for s_ in problem.steps for v in s_.variants):
        used = {o: uses_twin(o) for o in limited}
        t_alt = time.monotonic()
        alt = plan(problem, limited, k=k, quality=quality, err_budget=err_budget, accuracy_check=accuracy_check,
                   max_demotions=max_demotions, with_pareto=False, solver=solver, cpu_guard=cpu_guard,
                   on_reject=on_reject, screen=screen, work_limit=work_limit, time_limit_s=time_limit_s, seeds=seeds,
                   seed_limit=seed_limit, baseline_candidates=baseline_candidates, _oracle=oracle, _no_twins=True,
                   _twins=twins_on, _archive=arch_on,
                   _memo=memo)
        put(getattr(alt, "archive", []))
        t_alt = time.monotonic() - t_alt
        for o in limited:
            a, r = alt.objectives[o], results[o]
            better = metric_key(o)(a.chosen[1]) < metric_key(o)(r.chosen[1])
            if better:
                a.notes.append("twin fallback: the search without value twins found a better plan under "
                               "the run limit; kept")
                # the twin-free search covers the plans without value twins only (its "optimal" and its
                # bound hold there only); over the whole space the search with twins stopped at its run limit. The
                # objective reports that search's status, hit and bound (a lower bound over the whole space), the gap
                # recomputed for the kept plan; twin_free_status / twin_free_bound keep the twin-free search's own.
                v_ = primary(o, a.chosen[1])
                b_ = r.search.get("bound")
                a.search.update(twin_free_status=a.search.get("status"), twin_free_bound=a.search.get("bound"),
                                status=r.search.get("status"), hit=r.search.get("hit"), bound=b_,
                                gap=(max(0.0, (v_ - b_) / v_) if b_ is not None and v_ > 0 else None))
                if a.search.get("twin_free_status") == "optimal":
                    a.search.pop("topk_hit", None)
                    a.notes.append("twin fallback: optimal among the plans without value twins only; the "
                                   f"search with twins stopped at its run limit ({r.search.get('hit')}), so optimality "
                                   "over all plans is not proven")
                results[o] = a
            results[o].search["twin_fallback"] = "without twins" if better else "with twins"
            results[o].search.update(twin_plan_uses_twins=used[o], twin_rerun_s=round(t_alt, 2),
                                     twin_rerun_objectives=len(limited))
    # level fallback: on boards with low-power levels the search (level model, per-objective levels)
    # meets inexact sets in another order than the search before, so a run-limited search could end on a worse
    # plan (mcunet_vww1 ra8p1 cpu_free +2.61 %). Every run-limited objective is therefore also searched
    # exactly as before (levels.LEGACY: base model, the earlier accounting inside the search, its twin
    # fallback and baseline selection; a fresh view of the oracle that shares the verdict cache, so the search runs as
    # with a fresh oracle but cached sets cost no check). Its plans are re-evaluated with the objective's own levels
    # and the better chosen plan is kept, so the result is never worse than the search before (boards without
    # levels run that search unchanged). search["level_fallback"] = "before" | "".
    lf = LEVEL_FALLBACK if level_fallback is None else level_fallback
    lim_l = [o for o, r in results.items() if r.search.get("status") == "best_found"
             and r.search.get("hit") in ("work_limit", "time_limit", "solver_time_limit", "solver_node_limit",
                                         "solver_error")
             and r.search.get("twin_free_status") != "optimal"]   # reported status only; same searches
    if lf and lf != "off" and nogood and not _base_levels and not _no_twins and lim_l and has_levels(problem.board) \
            and not replay:
        from .levels import LEGACY
        t_alt = time.monotonic()
        LEGACY[0] = True
        try:
            alt = plan(problem, lim_l, k=k, quality=quality, err_budget=err_budget, accuracy_check=accuracy_check,
                       max_demotions=max_demotions, with_pareto=False, solver=solver, cpu_guard=cpu_guard,
                       on_reject=on_reject, screen=screen, work_limit=work_limit, time_limit_s=time_limit_s,
                       seeds=seeds, seed_limit=seed_limit, baseline_candidates=baseline_candidates,
                       twin_fallback="rerun", _oracle=oracle.view(), _base_levels=True, _twins=twins_on,
                       _archive=arch_on)
        finally:
            LEGACY[0] = False
        put(getattr(alt, "archive", []))
        t_alt = time.monotonic() - t_alt

        def now(pm):
            p_, _ = pm
            return p_, evaluate(problem, p_)
        for o in lim_l:
            a, r = alt.objectives[o], results[o]
            a.chosen, a.cpu_only = now(a.chosen), now(a.cpu_only)
            a.top_k = [now(pm) for pm in a.top_k]
            a.rejected = [(*now((p_, m_)), why) for p_, m_, why in a.rejected]
            a.chosen_is_cpu_only = all(problem.steps[i].variants[j].engine == "cpu"
                                       for i, j in enumerate(a.chosen[0].choices))
            guard_o = [] if cpu_guard is None else ([o] if cpu_guard == "objective" else list(GUARD_ALL_OBJECTIVES))
            better = a.chosen[1].feasible and metric_key(o)(a.chosen[1]) < metric_key(o)(r.chosen[1]) and \
                not any(worse_than(g_, a.chosen[1], cpu_ref[g_][1]) for g_ in guard_o)
            if better:
                a.notes.append("level fallback: the search as before found a better plan under the run "
                               "limit; kept (evaluated with this objective's levels)")
                a.cpu_only = r.cpu_only
                a.search.update(status="best_found", hit=r.search.get("hit"), bound=r.search.get("bound"))
                v_ = primary(o, a.chosen[1])
                a.search["gap"] = (max(0.0, (v_ - a.search["bound"]) / v_) if a.search.get("bound") is not None
                                   and v_ > 0 else None)
                results[o] = a
            results[o].search.update(level_fallback="before" if better else "",
                                     level_rerun_s=round(t_alt, 2))
    lim_r = [o for o, r_ in results.items() if r_.search.get("status") == "best_found" and r_.search.get("hit") not in
             ("levels_model", "producer_adj_model")]
    if replay and lim_r:
        # GFXC_REPLAY=limited (opt-in): only the objectives that stopped at a run limit; default: the whole call
        r_objs = [o for o in objectives if o in lim_r] if replay_mode() == "limited" else list(objectives)
        t_alt = time.monotonic()
        v_ = oracle.view()
        v_.screen_refines = False          # the search before screens no refinements (same suspects)
        alt = plan(problem, r_objs, k=k, quality=quality, err_budget=err_budget,
                   accuracy_check=accuracy_check, max_demotions=max_demotions, with_pareto=False, solver=solver,
                   cpu_guard=cpu_guard, on_reject=on_reject, screen=screen, work_limit=work_limit,
                   time_limit_s=time_limit_s, seeds=seeds, seed_limit=seed_limit,
                   baseline_candidates=baseline_candidates, twin_fallback=twin_fallback,
                   level_fallback=level_fallback, _oracle=v_, _memo=memo, _twins=False, _archive=False)
        t_alt = time.monotonic() - t_alt
        for r_ in alt.objectives.values():
            put([r_.chosen] + list(r_.top_k) + [(p_, m_) for p_, m_, _ in r_.rejected])
        for o, r_ in results.items():
            a_ = alt.objectives.get(o)
            r_.search["replay"] = {"primary": primary(o, a_.chosen[1]) if a_ else None, "s": round(t_alt, 2),
                                   "status": a_.search.get("status") if a_ else "not replayed (proven optimal)",
                                   "objectives": list(r_objs)}
    # value-class polish: the best plan with exactly each objective's chosen inexact value-class set (one
    # restricted solve, no oracle call: the verdict depends only on that set), over every variant of the quality
    # (value twins and refinements included); kept when strictly better. The run-limited search, its twin-free
    # fallback (no twins at all) and the refinement pass can each leave a same-values plan with better twins,
    # placement or power unexamined (Apollo4 VWW bounded latency: a row-band twin set 268.8 vs 270.8 ms).
    if nogood and not _no_twins and not _base_levels and POLISH:
        _polish(problem, results, oracle, quality_allowed(problem, quality), budget, solver, cpu_guard, cpu_ref, memo,
                bcache)
    # cross-objective check: every objective also considers the other objectives' accepted plans of this call
    # (re-costed with its own levels, its guard, margin and the accuracy verdict); top-level call only (the fallback
    # re-searches above are compared with their own objective's plan)
    pool = []
    top_level = not _no_twins and not _base_levels
    for r_ in results.values():
        put([r_.chosen] + list(r_.top_k) + [(p_, m_) for p_, m_, _ in r_.rejected])
    if use_arch and top_level:
        # each objective = the lexicographic minimum of the verified archive (replaces the check)
        g_of = lambda o: [] if cpu_guard is None else ([o] if cpu_guard == "objective" else list(GUARD_ALL_OBJECTIVES))  # noqa
        sel = lambda: archive_select(results, arch, lambda o: problem, lambda o, g: cpu_ref[g][1], g_of, k=k,  # noqa
                                     budget=budget, fits=fits)
        changed = sel()
        if changed and nogood and POLISH:     # the picked plan's set, polished for its objective
            _polish(problem, {o: results[o] for o in changed}, oracle, quality_allowed(problem, quality), budget,
                    solver, cpu_guard, cpu_ref, memo, bcache)
            for r_ in results.values():
                put([r_.chosen])
            sel()
        pool = accepted_pool(problem, results, (lambda p_: oracle.known(p_) is True) if nogood else None)
    elif not _no_twins and not _base_levels:
        g_of = lambda o: [] if cpu_guard is None else ([o] if cpu_guard == "objective" else list(GUARD_ALL_OBJECTIVES))  # noqa
        vcache: dict = {}

        def lazy_check(p_):
            key = p_.normalized(problem).ident()
            if key not in vcache:
                vcache[key] = bool(accuracy_check(problem, p_))
            return vcache[key]
        pool = accepted_pool(problem, results, (lambda p_: oracle.known(p_) is True) if nogood else None)
        swapped = cross_objective(results, pool, lambda o: problem,
                                  guard=lambda o, m: not any(worse_than(g_, m, cpu_ref[g_][1]) for g_ in g_of(o)),
                                  check=lazy_check if use_check and not nogood else None)
        if swapped and nogood and POLISH:     # another objective's plan, polished for this one
            _polish(problem, {o: results[o] for o in swapped}, oracle, quality_allowed(problem, quality), budget,
                    solver, cpu_guard, cpu_ref, memo, bcache)
        if use_check and not nogood:
            pool = []
    rep = PlanReport(problem, quality, budget, results, pareto, pool=pool)
    rep.archive = arch
    if oracle is not None:
        rep.oracle = {"calls": oracle.calls, "screen_calls": oracle.screen_calls, "rejected_sets": len(oracle.rejected),
                      "suspects": oracle.screened, "plan_time_s": time.monotonic() - t_start}
    return rep


def gating_break_even_s(problem: Problem) -> float:
    """Idle gap above which gating the GPU beats keeping it powered (Benini et al. break-even): the energy
    of a gate+wake pair (including CPU time to do it) over the powered-idle GPU power."""
    b = problem.board
    if b.p_gpu_idle <= 0:
        return float("inf")
    e_pair = b.gpu_wake_cost + b.gpu_gate_cost + (b.gpu_wake_s + b.gpu_gate_s) * b.p_cpu_active
    return e_pair / b.p_gpu_idle


def explain(problem: Problem, plan_: Plan, m: Metrics | None = None) -> str:
    m = m or evaluate(problem, plan_)
    t_be = gating_break_even_s(problem)
    lines = [f"latency {m.latency_s*1e3:.3f} ms, energy/frame {m.energy_J*1e6:.2f} uJ, avg power "
             f"{m.avg_power_W*1e3:.4f} mW, CPU busy {m.cpu_busy_s*1e3:.3f} ms, GPU busy {m.gpu_busy_s*1e3:.3f} ms, "
             f"GPU powered-idle {m.gpu_idle_on_s*1e3:.3f} ms, wakes {m.n_wake}, err {m.err_sum:.3g}, "
             f"memories {list(m.memories)}; gating break-even {t_be*1e6:.1f} us"]
    for row in plan_to_dict(problem, plan_, m)["steps"]:
        flag = (" wake" if row["wake_before"] else "") + (" gate" if row["gate_after"] else "")
        lines.append(f"  {row['step']:<10} {row['variant']:<14} {row['engine']:<11} gpu={row['gpu']:<5}{flag}")
    lines.append(f"  between frames: GPU {'on' if plan_.between_on else 'gated'}")
    return "\n".join(lines)
