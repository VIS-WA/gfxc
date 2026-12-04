"""MILP formulation of the planner (POET-style, s3a), solved with HiGHS through
scipy.optimize.milp (no extra dependency).

Handles what the chain DP cannot: DAGs (residual/branching data edges), per-bank memory capacity, global rows such as
the"no worse than CPU-only" guards, and lazy no-good cuts from an accuracy oracle. The chain DP stays the fast
path for chains; tests check DP == MILP == enumeration on chains and MILP == enumeration on DAGs.

Semantics = timeline._run_dag (explicit edges): steps run in index order; GPU power g_i during step i, between-frame
power g_b (frames repeat, so the first step starts from g_b and the frame ends by switching to g_b); one CPU layout
conversion per data edge whose producer output and consumer input layouts differ; one memory copy per tensor and
destination memory, made at the first consumer placed there (indicator first[j,i,m] = p[i,m] * prod over earlier
consumers (1 - p[i',m]), linearised exactly); conversions run at Conversion.p_cpu; GPU work is synchronous
(async_window must be 0; a gpu_batched variant's internal CPU/GPU overlap is a per-variant constant,
timeline.batched_segments).

GPU variants' cpu_pre_s/cpu_post_s run under the power of the gap before/after the step (products x*g_{i-1}, x*g_{i+1}).

Variables (binary unless noted): x[i,v] variant choice; g_i, g_b power; w_k, z_k wake/gate on the n+1 transitions;
y[e,u,v] in [0,1] adjacency product for edges whose (u,v) pair needs a conversion; h[i,v] = x[i,v]*g_i for CPU
variants (powered-idle GPU); U_i = tau_i*g_i (conversion time with the GPU powered, continuous); u_m memory m used;
a_m = T*u_m and bT = T*g_b (continuous, McCormick-exact because the binary factor is binary); T, C, E continuous
(latency, CPU-busy time, energy per frame incl. the inter-frame gap). Products are linearised exactly.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from ..deps import check_scipy

from .model import Problem, Variant
from .objectives import metric_key
from .timeline import Metrics, Plan, aligned, batched_segments, evaluate, tensors

INF = float("inf")

import os as _os
# per-solve HiGHS limit. A wall-clock limit makes the plan depend on the machine: where a solve stops at it,
# its incumbent and dual bound depend on how many branch-and-bound nodes the node managed in that time (CPU speed,
# load), and both steer the accuracy search (stop rule, lower bounds, cutoffs): mcunet_vww1 ra8p1 best-effort
# power 0.107214 vs 0.107472 W from the same code on two machines. "nodes" (default): a node limit
# (MILP_NODES, HiGHS mip_max_nodes), deterministic for a given HiGHS build and input, so the same input gives the same
# plan on any machine and load; the wall clock (MILP_SAFETY_S) is only a safety net, and a solve that stops there is
# counted (WALL_HITS) and reported, since its result is machine-dependent again. "time": the wall clock alone
# (SOLVE_TL_S per solve; the behaviour before). An explicit --time-limit (Work.deadline) is a wall clock in
# both modes. Env GFXC_MILP_LIMIT, GFXC_MILP_NODES, GFXC_MILP_SAFETY_S.
MILP_LIMIT = _os.environ.get("GFXC_MILP_LIMIT", "nodes")
if MILP_LIMIT not in ("nodes", "time"):
    raise ValueError(f"GFXC_MILP_LIMIT={MILP_LIMIT!r}: expected 'nodes' or 'time'")
MILP_NODES = int(_os.environ.get("GFXC_MILP_NODES", "10000"))
# declare the per-power-up restore terms of gated plans (_gate_block Ug, riseU) integer (True) or continuous
# with exact envelopes (False, default; same optimum, see _gate_block)
UPFIX_INTEGER = False
MILP_SAFETY_S = float(_os.environ.get("GFXC_MILP_SAFETY_S", "600"))
SOLVE_TL_S = 60.0
import threading as _threading
_WALL_LOCK = _threading.Lock()
WALL_HITS = [0]          # solves stopped by the wall clock in "nodes" mode (machine-dependent results), process-wide
_HIGHS_SOLUTION_LIMIT = "HiGHS Status 16"      # scipy 1.18 reports HiGHS's node limit as status 4 with this message


def default_wall() -> float:
    """Wall-clock limit of one solve when the caller gives none: the limit itself ("time") or the safety net."""
    return SOLVE_TL_S if MILP_LIMIT == "time" else MILP_SAFETY_S


def _solve_key(c, r, cidx, vals, lo, hi, m) -> bytes:
    """Digest of everything HiGHS receives for one solve (objective, matrix, row and column bounds, integrality,
    presolve, node limit); the wall-clock limit is checked separately (SolveCache.get)."""
    h = hashlib.blake2b(digest_size=20)
    for a in (c, np.asarray(r, np.int64), np.asarray(cidx, np.int64), np.asarray(vals, float), np.asarray(lo, float),
              np.asarray(hi, float), np.asarray(m.lb, float), np.asarray(m.ub, float), np.asarray(m.integ, np.int8)):
        h.update(np.ascontiguousarray(a).tobytes())
        h.update(b"|")
    h.update(repr((len(m.names), len(m.rows), m.PRESOLVE, MILP_LIMIT, MILP_NODES)).encode())
    return h.digest()


class SolveCache:
    """Exact memo of HiGHS solves, process-wide. With the node limit (MILP_LIMIT "nodes") a solve is
    a deterministic function of its input, and the planner solves the very same model again in several places (the
    CPU-only references of every plan() call, the fallback re-searches, the re-plans
    of the compile); a repeat gets the stored result and its side effects (status, limit, dual bound, presolve
    retry) instead of a new solve, so every result is what the solve would have returned. Not stored: solves that
    stopped at the wall clock (machine-dependent). A stored result is served only when the caller's wall
    clock is at least the time the original solve took, so a repeat never returns what a fresh solve could not
    have finished. Bounded by CAP_BYTES (least recently used out). Env GFXC_SOLVE_CACHE=0: off (every solve runs);
    MILP_LIMIT "time": off."""
    CAP_BYTES = int(_os.environ.get("GFXC_SOLVE_CACHE_MB", "256")) * 2 ** 20

    def __init__(self):
        from collections import OrderedDict
        self.d: "OrderedDict[bytes, tuple]" = OrderedDict()
        self.bytes = 0
        self.hits = 0
        self.misses = 0
        self.saved_s = 0.0
        self.lock = _threading.Lock()

    @staticmethod
    def enabled() -> bool:
        # only for scipy's own solver: a replaced `milp` (tests' fakes) may answer by call count, not by input
        return MILP_LIMIT == "nodes" and milp is _SCIPY_MILP and \
            _os.environ.get("GFXC_SOLVE_CACHE", "1") not in ("0", "off", "false", "")

    def get(self, key, wall):
        with self.lock:
            e = self.d.get(key)
            if e is None or e[5] > wall:
                self.misses += 1
                return None
            self.d.move_to_end(key)
            self.hits += 1
            self.saved_s += e[5]
        x, status, limit, bound, message, dt, retried = e[0], e[1], e[2], e[3], e[4], e[5], e[6]

        class _R:
            pass
        res = _R()
        res.x = None if x is None else x.copy()
        res.status, res.mip_dual_bound, res.message = status, bound, message
        if limit is not None:
            res.limit = limit
        return res, retried

    def put(self, key, res, retried, dt):
        limit = getattr(res, "limit", None) if res.status == 1 else None
        if limit == "time":
            return                                  # stopped by the wall clock: machine-dependent, never reused
        x = None if res.x is None else np.array(res.x, copy=True)
        nb = (0 if x is None else x.nbytes) + 200
        e = (x, res.status, limit, getattr(res, "mip_dual_bound", None), str(getattr(res, "message", "")), dt,
             retried)
        with self.lock:
            if key in self.d:
                return
            self.d[key] = e
            self.bytes += nb
            while self.bytes > self.CAP_BYTES and self.d:
                _, old = self.d.popitem(last=False)
                self.bytes -= (0 if old[0] is None else old[0].nbytes) + 200

    def clear(self):
        with self.lock:
            self.d.clear()
            self.bytes = 0


SOLVE_CACHE = SolveCache()
_SCIPY_MILP = milp


class _Model:
    # HiGHS presolve. scipy 1.14.1 (the project venv) returns a non-optimal plan as "optimal" (status 0) in both
    # settings, on different problems: presolve on misses the best plan after no-good cuts
    # (tests/test_plan_planner.py::test_screening_orders_but_never_prunes_cancelling_errors: 22.083 vs 22.040 ms; the
    # mcunet_vww1 apollo4p latency MILP: 454.6016 vs 454.5548 ms), presolve off misses a tied plan
    # (tests/test_plan_invariants.py::test_dp_equals_milp_equals_enumeration_chain[5]). scipy 1.18.1 solves both
    # correctly either way (highs_cases.py). The package requires scipy>=1.18
    # (pyproject.toml; gfxc.deps.check_scipy refuses older versions at the first solve). Presolve stays on (the
    # setting the invariant suite validates).
    PRESOLVE = True

    def __init__(self):
        self.lb, self.ub, self.integ, self.names = [], [], [], []
        self.rows = []  # (dict idx->coef, lo, hi)
        self.last_status = None  # scipy/HiGHS status of the last solve: 0 optimal, 1 time/iteration limit, 2 infeasible
        self.last_bound = None   # HiGHS dual bound of the last solve (model units; a valid lower bound), or None
        self.unproven = []       # F5: statuses of proof-relevant solves that ended without a proven optimum
        self.retries = 0         # solves re-run without presolve after a solver error
        self.last_limit = None   # which limit stopped the last solve with status 1: "nodes" | "time" | None
        self.limits = set()      # kinds of limit that stopped proof-relevant solves (with unproven)

    def var(self, name, lb=0.0, ub=1.0, integer=True) -> int:
        self.names.append(name); self.lb.append(lb); self.ub.append(ub); self.integ.append(1 if integer else 0)
        return len(self.names) - 1

    def row(self, terms, lo=-INF, hi=INF):
        d = {}
        for idx, c in terms:
            if c != 0.0:
                d[idx] = d.get(idx, 0.0) + c
        self.rows.append((d, lo, hi))
        return len(self.rows) - 1

    def solve(self, obj_terms, time_limit=None, proof=True):
        """Minimise obj_terms. -> x (the optimum; or, F5, the incumbent of a node / time limited solve) or
        None (infeasible: last_status 2; or no plan from a limit / solver error). A HiGHS status other than optimal /
        limit / infeasible (4: solver error, seen with presolve on) is retried once without presolve.
        Limits: MILP_LIMIT "nodes" = node limit MILP_NODES plus the wall clock time_limit (default
        MILP_SAFETY_S) as a safety net; "time" = the wall clock alone (default SOLVE_TL_S). Both endings are status 1
        (last_limit tells which).
        proof: the solve decides optimality (a primary solve); its non-optimal endings are recorded in `unproven`
        (1 = node/time limit, other = solver error) so the search does not claim optimality or infeasibility.
        Tie-break solves (primary already fixed) pass proof=False."""
        check_scipy()                                  # older HiGHS returns wrong "optimal" plans (gfxc.deps)
        nv = len(self.names)
        c = np.zeros(nv)
        for idx, v in obj_terms:
            c[idx] += v
        r, cidx, vals, lo, hi = [], [], [], [], []
        for k, (d, a, b) in enumerate(self.rows):
            for idx, v in d.items():
                r.append(k); cidx.append(idx); vals.append(v)
            lo.append(a); hi.append(b)
        cons = []
        if self.rows:
            A = coo_matrix((vals, (r, cidx)), shape=(len(self.rows), nv)).tocsr()
            cons = [LinearConstraint(A, np.array(lo), np.array(hi))]
        wall = default_wall() if time_limit is None else time_limit
        opts = {"mip_rel_gap": 1e-9, "time_limit": wall}
        if MILP_LIMIT == "nodes":
            opts["node_limit"] = MILP_NODES

        def run(presolve):
            try:
                r_ = milp(c, constraints=cons, integrality=np.array(self.integ), bounds=Bounds(self.lb, self.ub),
                          options={**opts, "presolve": presolve})
            except (ValueError, RuntimeError) as e:
                # HiGHS raised instead of returning a status (seen with presolve on: "ValueError: vector", an
                # internal C++ container error, mcunet_mbv2_w035_r144 ra8p1 bounded edp): a solver error like
                # status 4, retried without presolve, then recorded as unproven (never read as "no plan" proof)
                from types import SimpleNamespace
                return SimpleNamespace(status=4, x=None, message=f"HiGHS exception: {type(e).__name__}: {e}",
                                       mip_dual_bound=None)
            if r_.status == 4 and _HIGHS_SOLUTION_LIMIT in str(getattr(r_, "message", "")):
                r_.status = 1                 # the node limit: a limit like the time limit, not a solver error
                r_.limit = "nodes"
            elif r_.status == 1:
                r_.limit = "time"
            return r_
        key = _solve_key(c, r, cidx, vals, lo, hi, self) if SOLVE_CACHE.enabled() else None
        hit = SOLVE_CACHE.get(key, wall) if key is not None else None
        if hit is not None:
            res, retried = hit
            self.retries += retried
        else:
            t0 = time.perf_counter()
            res = run(self.PRESOLVE)
            retried = 0
            if res.status not in (0, 1, 2) and self.PRESOLVE:
                self.retries += 1
                retried = 1
                res = run(False)
            if key is not None:
                SOLVE_CACHE.put(key, res, retried, time.perf_counter() - t0)
        self.last_status = res.status
        self.last_limit = getattr(res, "limit", None) if res.status == 1 else None
        if self.last_limit == "time" and MILP_LIMIT == "nodes":
            with _WALL_LOCK:                  # solves may run in worker threads (gfxc.plan.par)
                WALL_HITS[0] += 1             # machine-dependent: reported by the planner (search["wall_limited"])
        db = getattr(res, "mip_dual_bound", None)
        self.last_bound = float(db) if db is not None and np.isfinite(db) else None
        if res.status == 0 and res.x is not None:
            return res.x
        if proof and res.status != 2:
            self.unproven.append(int(res.status))
            if self.last_limit:
                self.limits.add(self.last_limit)
        if res.status == 1 and res.x is not None:     # limit with an incumbent: a feasible plan, not proven optimal
            return res.x
        return None


def _conv(problem: Problem, kind: str, a, b, nbytes: int):
    """(seconds, CPU power, memory-access power) of a conversion, (0, 0, 0) if none is needed, None if the needed
    conversion is missing."""
    if a is None or b is None or a == b:
        return 0.0, 0.0, 0.0
    key = f"{a}->{b}" if kind == "layout" else f"mem:{a}->{b}"
    c = problem.board.conversions.get(key)
    if c is None:
        return None
    return (c.seconds(nbytes), (problem.board.p_cpu_active if c.p_cpu is None else c.p_cpu),
            problem.board.conv_access(c, a, b) if kind == "mem" else 0.0)


def _lout(v: Variant):
    return v.layout_out if v.layout_out is not None else v.layout_in


def _check_supported(problem: Problem):
    for s in problem.steps:
        for v in s.variants:
            if v.async_window:
                raise NotImplementedError(f"MILP models synchronous GPU work; variant {v.name} has async_window")
    if problem.edges is None:
        # chain mode: the DP carries the previous layout/memory through None fields, the MILP does not; require
        # explicit fields wherever the problem uses them at all, so both semantics coincide.
        vs = [v0.at(mm) for s in problem.steps for v0 in s.variants for mm in v0.placements]
        any_layout = any(v.layout_in or v.layout_out for v in vs) or problem.input_layout or problem.output_layout
        any_mem = any(v.memory for v in vs) or problem.input_memory or problem.output_memory
        for v in vs:
            if any_layout and v.layout_out is None:
                raise ValueError(f"MILP chain mode needs explicit layout_out (variant {v.name}); or give edges")
            if any_mem and v.memory is None:
                raise ValueError(f"MILP chain mode needs explicit memory (variant {v.name}); or give edges")


@dataclass
class _Built:
    m: _Model
    z: dict
    x: dict
    g: list
    gb: int
    T: int
    C: int
    E: int
    err_terms: list
    ts: float
    es: float
    n: int
    levels_exact: bool = True      # the model equals the evaluator's low-power accounting (gfxc.plan.levels)
    levels: str | None = None      # Plan.levels of the extracted plans (the objective being solved)
    Gm: int | None = None          # the gated-plan binary (None: the model offers no gated plans)


def _mc(m: _Model, a: int, b_: int, name: str) -> int:
    """v = a*b for 0/1 a, b: exact McCormick. Declared integer (it is 0/1 at every integer point): with these as
    continuous columns, HiGHS presolve (scipy 1.14.1) returned a wrong 'optimal' plan on a random DAG
    (0.1828 vs 0.1735 without presolve; tests/test_plan_invariants.py::test_milp_equals_enumeration_dag[1])."""
    v = m.var(name)
    m.row([(v, 1.0), (a, -1.0)], hi=0.0)
    m.row([(v, 1.0), (b_, -1.0)], hi=0.0)
    m.row([(v, 1.0), (a, -1.0), (b_, -1.0)], lo=-1.0)
    return v


def _io_direct(m: "_Model", P: Problem, p: dict) -> list:
    """follow-up (Problem.io_direct, timeline.io_in_share): per graph input that run() may copy straight into its
    readers' memory and whose readers have a placement outside input_memory, [D, conditions, share]: D = 1 iff the
    plan copies it into input_memory (a reader placed in input_memory or None, two readers in different memories;
    the gated-plan binary joins the conditions in _build), share = its bytes / all input bytes. D is fixed to OR of
    the conditions (both directions), so the model charges io_in_s * share * D exactly as the evaluator. Inputs whose
    readers have no such placement are charged as a constant (no variable)."""
    if not P.io_direct or P.io_in_s <= 0:
        return []
    gi = P.input_list()
    tot = sum(b for b, _ in gi)
    out = []
    for k, ((b, rs), ok) in enumerate(zip(gi, P.io_direct)):
        if not ok or b <= 0:
            continue
        far = {(i, mem): pv for (i, mem), pv in p.items() if i in rs and mem is not None and mem != P.input_memory}
        if not far:
            continue
        conds = [pv for (i, mem), pv in p.items() if i in rs and (mem is None or mem == P.input_memory)]
        rr = sorted(rs)
        for a_ in range(len(rr)):
            for c_ in range(a_ + 1, len(rr)):
                for (i1, m1), v1 in far.items():
                    for (i2, m2), v2 in far.items():
                        if i1 == rr[a_] and i2 == rr[c_] and m1 != m2:
                            conds.append(_mc(m, v1, v2, f"iodp[{k},{i1},{m1},{i2},{m2}]"))
        out.append([m.var(f"iod[{k}]"), conds, b / tot])
    return out


def _tprod(m: _Model, T: int, u: int, Tsc: float, name: str) -> int:
    """Continuous v = T*u (T in [0, Tsc], u binary): exact McCormick."""
    v = m.var(name, 0.0, Tsc, integer=False)
    m.row([(v, 1.0), (T, -1.0)], hi=0.0)
    m.row([(v, 1.0), (u, -Tsc)], hi=0.0)
    m.row([(v, 1.0), (T, -1.0), (u, -Tsc)], lo=-Tsc)
    return v


def _waits(v: Variant) -> tuple[float, int]:
    """(seconds, sleeping waits) of a synchronous GPU option's core, as timeline.advance runs it."""
    q = v.gpu_busy_s
    if v.engine == "gpu":
        return (q, 1) if q > 0 else (0.0, 0)
    w, k = 0.0, 0
    for qk, ck in batched_segments(v):
        r = max(0.0, qk - ck)
        if r > 0:
            w += r; k += 1
    return w, k


def _level_model(P: Problem) -> bool:
    """True if the model carries the board's low-power level terms: a board with levels, outside the planner's
    level fallback, which re-runs the search as it ran before (levels.LEGACY)."""
    from .levels import LEGACY
    b = P.board
    return bool(b.gate_levels or b.wait_levels or b.idle_states) and not LEGACY[0]


def _level_terms(m: _Model, P: Problem, const: dict, z: dict, g: list, gb: int, W: list, tau_terms: list,
                 n: int) -> dict:
    """Low-power options of the board (gfxc.plan.levels), modelled exactly:
    * wait level per GPU option (binary w <= z): + n_wait t_wake latency, + dp wait_s + n_wait e_wake energy;
      CPU busy + n_wait x the level's awake seconds (base level: board.wait_awake_s on z);
    * gate level per gated interval: per slot s (steps 0..n-1, between = n) and non-base level L a binary l[s,L]
      (sum <= 1; none = the base level), equal on consecutive gated slots (an interval has one level; the circular
      order crosses the frame edge through the between slot); the wake that ends an interval pays L's pair instead
      of the base pair (l * W, McCormick), and the in-frame GPU-off time of every gated slot at L draws p_gated(L):
      the slot's CPU options, its conversions, the neighbouring GPU steps' pre/post work (the terms timeline charges
      as powered-idle GPU when the slot is on), each a 3-way product with a lower-bound variable (positive cost);
      the between-frames gap at L draws p_gated(L) (Tf - T) through the exact product l[n,L] (1 - g_b);
    * idle state between frames (frame period): binary per state (sum <= 1), the gap must fit its transition, energy
      (p_s - p_sleep)(Tf - T) + e_s - p_s t_s vs the base sleep; Software Standby (gpu_off) only with the GPU gated
      at level 1 between frames (then the level-1 gated power over the gap is in its p, removed once), or with no GPU
      at all when the board has no level 1.
    -> {"t": [(var, s)], "c": [(var, s)], "e": [(var, J)], "gap": [(kind, var, W or s)], "t_slack": s, "exact"}."""
    b = P.board
    out = {"t": [], "c": [], "e": [], "gap": [], "t_slack": 0.0, "exact": True}
    Tf = P.frame_period_s
    if not _level_model(P):
        if b.gate_levels or b.wait_levels or b.idle_states:
            out["exact"] = False     # the base model (search before): planner level fallback
        return out
    # wait levels
    if b.wait_levels:
        mx = 0.0
        for k, zi in z.items():
            v = const[k][4]
            if not v.uses_gpu or b.wait_busy:
                continue
            w, nw = _waits(v)
            if not nw:
                continue
            a0 = b.wait_awake_s
            if a0:                              # CPU-awake seconds of the base-level waits (busy only)
                out["c"].append((zi, nw * a0))
            om = []
            for L in b.wait_levels:
                dt, de = L.delta(w, nw)
                o = m.var(f"wl[{k},{L.level}]")
                m.row([(o, 1.0), (zi, -1.0)], hi=0.0)
                om.append(o)
                out["t"].append((o, dt)); out["e"].append((o, de))
                if L.c_awake != a0:             # the level's awake time replaces the base level's
                    out["c"].append((o, nw * (L.c_awake - a0)))
                mx = max(mx, dt)
            if len(om) > 1:
                m.row([(o, 1.0) for o in om] + [(zi, -1.0)], hi=0.0)
            out["t_slack"] += mx
    # gate levels
    from .gating import base_level
    gs = [g[s] for s in range(n)] + [gb]
    nu1 = None
    L1 = next((L for L in b.gate_levels if L.level == 1), None)
    if b.gate_levels:
        bL = base_level(b)
        if bL is None:
            out["exact"] = False          # no option equals the base accounting: keep the base model, no claim
        else:
            NB = [L for L in b.gate_levels if L is not bL]
            base_pair = (b.gpu_wake_s + b.gpu_gate_s) * b.p_cpu_active + b.gpu_wake_cost + b.gpu_gate_cost
            base_s = b.gpu_wake_s + b.gpu_gate_s
            ell = {(s, L.level): m.var(f"gl[{s},{L.level}]") for s in range(n + 1) for L in NB}
            for s in range(n + 1):
                if len(NB) > 1:
                    m.row([(ell[s, L.level], 1.0) for L in NB], hi=1.0)
            for s in range(n + 1):
                s2 = (s + 1) % (n + 1)
                for L in NB:
                    a_, c_ = ell[s, L.level], ell[s2, L.level]
                    m.row([(a_, 1.0), (c_, -1.0), (gs[s], -1.0), (gs[s2], -1.0)], hi=0.0)
                    m.row([(c_, 1.0), (a_, -1.0), (gs[s], -1.0), (gs[s2], -1.0)], hi=0.0)
            # the wake on transition k ends the interval holding slot prev(k): k = 0 -> between, else k - 1
            for k, w in enumerate(W):
                prev = n if k == 0 else k - 1
                for L in NB:
                    lam_ = _mc(m, w, ell[prev, L.level], f"gp[{k},{L.level}]")
                    dt = (L.wake_s + L.gate_s) - base_s
                    out["t"].append((lam_, dt)); out["c"].append((lam_, dt))
                    out["e"].append((lam_, L.pair_energy(b.p_cpu_active, 0.0) - base_pair))
                    out["t_slack"] += max(0.0, dt)
            # in-frame GPU-off time per slot: (binary var, seconds) gated iff the slot's g is 0
            terms = [[] for _ in range(n + 1)]
            for k, zi in z.items():
                i = k[0]
                v = const[k][4]
                if not v.uses_gpu and const[k][2] > 0:
                    terms[i].append((zi, const[k][2]))
                if v.cpu_pre_s > 0:
                    terms[n if i == 0 else i - 1].append((zi, v.cpu_pre_s))
                if v.cpu_post_s > 0 and i < n - 1:
                    terms[i + 1].append((zi, v.cpu_post_s))
            for i in range(n):
                terms[i] += list(tau_terms[i])
            for s in range(n + 1):
                for L in NB:
                    if L.p_gated <= 0:
                        continue
                    if not terms[s]:
                        continue
                    # mu >= gated seconds of the slot when it is gated at L (big-M on l and g; mu has a positive
                    # cost, so it equals that time, else 0)
                    M_ = sum(sec for _, sec in terms[s])
                    mu = m.var(f"gt[{s},{L.level}]", 0.0, M_, integer=False)
                    m.row([(mu, 1.0)] + [(vv, -sec) for vv, sec in terms[s]]
                          + [(ell[s, L.level], -M_), (gs[s], M_)], lo=-M_)
                    out["e"].append((mu, L.p_gated))
            if Tf is not None:
                for L in NB:
                    nu = m.var(f"gn[{L.level}]")          # l[n,L] * (1 - g_b), exact
                    m.row([(nu, 1.0), (ell[n, L.level], -1.0)], hi=0.0)
                    m.row([(nu, 1.0), (gb, 1.0)], hi=1.0)
                    m.row([(nu, 1.0), (ell[n, L.level], -1.0), (gb, 1.0)], lo=0.0)
                    if L.p_gated:
                        out["gap"].append(("power", nu, L.p_gated))
                    if L is L1:
                        nu1 = nu
            if L1 is bL:
                L1 = "base"
    # idle states between frames
    if Tf is not None and b.idle_states:
        sig = []
        nogpu = None
        for st in b.idle_states:
            if st.gpu_off:
                if L1 == "base":
                    out["exact"] = False      # standby with the GPU at the base level is not modelled: no claim
                    continue
                if L1 is not None and nu1 is None:
                    out["exact"] = False
                    continue
            sv = m.var(f"idle[{st.state}]")
            sig.append(sv)
            if st.gpu_off:
                if L1 is None:                # no level 1: standby only without any GPU
                    if nogpu is None:
                        nogpu = m.var("nogpu")
                        for gg in gs:
                            m.row([(nogpu, 1.0), (gg, 1.0)], hi=1.0)
                    m.row([(sv, 1.0), (nogpu, -1.0)], hi=0.0)
                else:
                    m.row([(sv, 1.0), (nu1, -1.0)], hi=0.0)
                    out["gap"].append(("power", sv, -L1.p_gated))
            dp = st.p - b.p_cpu_sleep
            out["e"].append((sv, st.e_s - st.p * st.t_s))
            out["gap"].append(("power", sv, dp))
            out["gap"].append(("deadline", sv, st.min_gap_s))   # gap >= t_s + margin
        if len(sig) > 1:
            m.row([(sv, 1.0) for sv in sig], hi=1.0)
    return out


def _gate_block(m: _Model, P: Problem, const: dict, split: dict, z: dict, p: dict, g: list, gb: int, W: list,
                Z: list, tau_terms: list, tau_max: list, first_in, ts: float, n: int) -> dict:
    """gated plans (gfxc.plan.memgate is the reference): binary Gm (the plan is gated; only when it uses a
    gateable memory), per option zg = z * Gm (exact) with the gated variant's restore work and WFI credit, and per
    gateable memory mm and phase q (I, E_i, K_i, F) a binary o[mm,q] >= every need of q (each a product of binaries,
    + Gm - 1) and <= Gm, rising edges r[mm,q] = o_q (1 - o_{q-1}) (exact), phase seconds tp_q (linear in the
    option, conversion and wake / gate variables) and a_q = tp_q * o_q (exact McCormick). Returns the terms the
    caller adds to the T / C / E rows and to the memory / capacity rows."""
    from .memgate import E as PE, K as PK, gate_blocked, gated_variant
    b = P.board
    out = {"t": [], "e": [], "e_scaled": [], "idle": [], "zg": {}, "vg": {}, "Gm": None, "onT": {}, "r": {},
           "t_slack": 0.0, "rise_terms": {}}
    gms = sorted(mm for mm in b.mem_gate if any(mm in const[k][4].memories for k in const)
                 or mm in (P.input_memory, P.output_memory))
    if not gms:
        return out
    Gm = m.var("Gm")
    out["Gm"] = Gm
    # Gm only when a gateable memory is in use (else a gated plan would duplicate the plan)
    users = [zi for k, zi in z.items() if set(gms) & set(const[k][4].memories)]
    if not set(gms) & {P.input_memory, P.output_memory}:
        m.row([(Gm, 1.0)] + [(zi, -1.0) for zi in users], hi=0.0)
    zg, vg = {}, {}
    for k, zi in z.items():
        v = const[k][4]
        if gate_blocked(b, v):
            m.row([(zi, 1.0), (Gm, 1.0)], hi=1.0)
            continue
        w = gated_variant(b, v)
        vg[k] = w
        if v.uses_gpu or (set(gms) & set(v.memories)):
            zg[k] = _mc(m, zi, Gm, f"zg[{k}]")
    out["zg"], out["vg"] = zg, vg
    # a plan that uses the engine rewrites the runtime's palettes once per power-up (MemGate.up_fixed_s),
    # charged per rise as ru = rise * Ug, Ug = the plan uses the engine. Ug >= every engine option and Ug <= their
    # sum pin Ug to 0 / 1 at every integer point of the options, and ru carries the full McCormick envelope, which
    # at 0 / 1 values of rise and Ug admits only their product: both are exact without being integer columns, whatever
    # the sign of their cost (UPFIX_INTEGER = True declares them integer, the first form; the YOLOv5n energy
    # MILP ran several times longer with it; tests/test_plan_memgate.py compares the two)
    Ug = None
    if any(b.mem_gate[mm].up_fixed_s > 0 for mm in gms):
        gk = [zi for k, zi in z.items() if const[k][4].uses_gpu]
        if gk:
            Ug = m.var("Ugpu", 0.0, 1.0, integer=UPFIX_INTEGER)
            for zi in gk:
                m.row([(Ug, 1.0), (zi, -1.0)], lo=0.0)
            m.row([(Ug, 1.0)] + [(zi, -1.0) for zi in gk], hi=0.0)
    # restore work (CPU, before the pre-work, GPU in the previous gap's state)
    rmax = [0.0] * n
    for k, zgk in zg.items():
        w = vg[k]
        if w.restore_s > 0:
            i = k[0]
            pr = b.p_cpu_active if w.p_restore is None else w.p_restore
            out["t"].append((zgk, w.restore_s))
            out["e"].append((zgk, pr * w.restore_s))
            gn = gb if i == 0 else g[i - 1]
            out["idle"].append((_mc(m, zgk, gn, f"zgi[{k}]"), w.restore_s))
            rmax[i] = max(rmax[i], w.restore_s)
        if not b.wait_busy:
            wt = split[k][4]
            for mm in gms:
                if wt > 0 and mm in w.memories:
                    out["e"].append((zgk, b.mem_gate[mm].p_wfi_delta * wt))
    out["t_slack"] = sum(rmax)
    NQ = 2 * n + 2
    F = NQ - 1
    by_step = {}
    for k in z:
        by_step.setdefault(k[0], []).append(k)
    # phase seconds: tp_q = sum of (var, seconds) + constant
    terms = [[] for _ in range(NQ)]
    const_t = [0.0] * NQ
    ub = [0.0] * NQ
    const_t[0] = ub[0] = P.io_in_s
    chain = P.edges is None
    for i in range(n):
        ks = by_step.get(i, [])
        for k in ks:
            tE, tK, tO, post, _ = split[k]
            terms[PE(i)].append((z[k], tE))
            if k in zg and vg[k].restore_s > 0:
                terms[PE(i)].append((zg[k], vg[k].restore_s))
            terms[PK(i)].append((z[k], tK + (0.0 if chain else tO)))
            if chain and tO:
                terms[F].append((z[k], tO))
            if post:
                terms[PE(i + 1) if i + 1 < n else F].append((z[k], post))
        ub[PE(i)] += max([split[k][0] for k in ks] + [0.0]) + rmax[i] + tau_max[i] + b.gpu_wake_s + b.gpu_gate_s
        ub[PK(i)] += max([split[k][1] + split[k][2] for k in ks] + [0.0])
        ub[PE(i + 1) if i + 1 < n else F] += max([split[k][3] for k in ks] + [0.0])
        if chain:
            ub[F] += max([split[k][2] for k in ks] + [0.0])
        terms[PE(i)] += list(tau_terms[i])
        terms[PE(i)] += [(W[i], b.gpu_wake_s), (Z[i], b.gpu_gate_s)]
    terms[F] += [(W[n], b.gpu_wake_s), (Z[n], b.gpu_gate_s)]
    const_t[F] += P.io_out_s
    ub[F] += b.gpu_wake_s + b.gpu_gate_s + P.io_out_s
    tp = []
    for q in range(NQ):
        tq = [(v, sec * ts) for v, sec in terms[q] if sec]
        U = max(ub[q], const_t[q]) * ts * (1 + 1e-9) + 1e-15
        if not tq:
            tp.append((None, const_t[q] * ts, U))
            continue
        var = m.var(f"tp[{q}]", 0.0, U, integer=False)
        m.row([(var, 1.0)] + [(v, -c) for v, c in tq], const_t[q] * ts, const_t[q] * ts)
        tp.append((var, None, U))
    srcs = [i for i in range(n) if not any(e[1] == i for e in P.edge_list())]
    for mm in gms:
        gt = b.mem_gate[mm]
        o = [m.var(f"o[{mm},{q}]") for q in range(NQ)]
        for oq in o:
            m.row([(oq, 1.0), (Gm, -1.0)], hi=0.0)

        def req(q, vs, o=o):
            # o_q >= prod(vs) + Gm - 1  (prod of binaries linearised: sum - (len - 1))
            m.row([(o[q], 1.0)] + [(v, -1.0) for v in vs] + [(Gm, -1.0)], lo=-float(len(vs)))

        def span(a, c, vs):
            for q in range(a, c + 1):
                req(q, vs)

        # touches (variant memories), its pre / restore and post-work
        for k, zi in z.items():
            if k not in vg:
                continue
            w, i = vg[k], k[0]
            if mm in w.memories:
                req(PK(i), [zi])
                if w.uses_gpu and (w.cpu_pre_s > 0 or w.restore_s > 0):
                    req(PE(i), [zi])
                if w.cpu_post_s > 0:
                    req(PE(i + 1) if i + 1 < n else F, [zi])
        if P.input_memory == mm and P.io_in_s > 0:
            req(0, [])
        # memory conversions: source inputs and sink outputs (per option), edge copies (first consumer there)
        for k, zi in z.items():
            i, mem = k[0], k[2]
            if i in srcs and P.input_memory is not None and mem is not None and P.input_memory != mem \
                    and mm in (P.input_memory, mem):
                req(PE(i), [zi])
        sinks = [i for i in range(n) if not any(e[0] == i for e in P.edge_list())]
        for i in sinks:
            for k in by_step.get(i, []):
                mem = k[2]
                if P.output_memory is not None and mem is not None and P.output_memory != mem \
                        and mm in (P.output_memory, mem):
                    req(F if chain else PK(i), [z[k]])
        cons = {}
        for j, i, _ in P.edge_list():
            cons.setdefault(j, []).append(i)
        for j, i, nb in P.edge_list():
            for (jj, ma), pa in p.items():
                if jj != j or ma is None:
                    continue
                for (ii, mb), pb in p.items():
                    if ii != i or mb is None or ma == mb or mm not in (ma, mb):
                        continue
                    if _conv(P, "mem", ma, mb, nb) is None:
                        continue
                    req(PE(i), [pa, first_in(j, i, mb)])
        # liveness (memgate.gate_need)
        if chain:
            if P.input_memory == mm:
                span(0, PE(0), [])
                for pl in (mm, None):
                    if (0, pl) in p:
                        req(PK(0), [p[0, pl]])
            for i in range(1, n):
                if (i - 1, mm) in p:
                    span(PK(i - 1), PE(i), [p[i - 1, mm]])
                    for pl in (mm, None):
                        if (i, pl) in p:
                            req(PK(i), [p[i - 1, mm], p[i, pl]])
            if (n - 1, mm) in p:
                span(PK(n - 1), F, [p[n - 1, mm]])
            if P.output_memory == mm:
                req(F, [])
        else:
            from .timeline import tensors
            for key, j, nb, cs in tensors(P):
                if not nb:
                    continue
                if j is None:
                    if not cs:
                        continue
                    if P.input_memory == mm:
                        for r in cs:
                            if r not in srcs:
                                span(0, PK(r), [])
                                continue
                            span(0, PE(r), [])
                            for pl in (mm, None):
                                if (r, pl) in p:
                                    req(PK(r), [p[r, pl]])
                    else:
                        rd = [r for r in cs if (r, mm) in p]
                        for ai, a in enumerate(rd):
                            for c in rd[ai + 1:]:
                                span(PE(a), PK(c), [p[a, mm], p[c, mm]])
                    continue
                if (j, mm) in p:
                    h = p[j, mm]
                    if not cs:
                        span(PK(j), F if P.output_memory in (None, mm) else PK(j), [h])
                    for i in cs:
                        for pl in (mm, None):
                            if (i, pl) in p:
                                span(PK(j), PK(i), [h, p[i, pl]])
                        for (ii, mb), pb in p.items():
                            if ii == i and mb is not None and mb != mm:
                                span(PK(j), PE(i), [h, first_in(j, i, mb)])
                rd = [i for i in sorted(cs) if (i, mm) in p]
                for ai, a in enumerate(rd):
                    for c in rd[ai + 1:]:
                        # o_q >= p[a] + p[c] - 1 - home(mm) + Gm - 1
                        for q in range(PE(a), PK(c) + 1):
                            row = [(o[q], 1.0), (p[a, mm], -1.0), (p[c, mm], -1.0), (Gm, -1.0)]
                            if (j, mm) in p:
                                row.append((p[j, mm], 1.0))
                            m.row(row, lo=-2.0)
                if not cs and P.output_memory == mm:
                    for (jj, ma), pa in p.items():
                        if jj == j and ma is not None and ma != mm:
                            span(PK(j), F, [pa])
        # rising edges (exact), on-time products
        r = []
        for q in range(NQ):
            rq = m.var(f"rise[{mm},{q}]")
            m.row([(rq, 1.0), (o[q], -1.0)], hi=0.0)
            if q:
                m.row([(rq, 1.0), (o[q - 1], 1.0)], hi=1.0)
                m.row([(rq, 1.0), (o[q], -1.0), (o[q - 1], 1.0)], lo=0.0)
            else:
                m.row([(rq, 1.0), (o[q], -1.0)], lo=0.0)
            r.append(rq)
        out["r"][mm] = r
        a_terms = []
        for q, (var, cst, U) in enumerate(tp):
            if var is None:
                if cst:
                    a_terms.append((o[q], cst))
            else:
                a_terms.append((_tprod(m, var, o[q], U, f"ag[{mm},{q}]"), 1.0))
        onT = m.var(f"onT[{mm}]", 0.0, sum(U for _, _, U in tp), integer=False)
        m.row([(onT, 1.0)] + [(v, -c) for v, c in a_terms], 0.0, 0.0)
        out["onT"][mm] = (onT, sum(U for _, _, U in tp))
        out["e_scaled"].append((onT, b.p_mem_active.get(mm, 0.0)))
        for q, rq in enumerate(r):
            out["t"].append((rq, gt.t_cycle_s))
            out["e"].append((rq, gt.e_cycle_J + gt.t_cycle_s * b.p_cpu_active))
            if Ug is not None and gt.up_fixed_s > 0:
                ru = m.var(f"riseU[{mm},{q}]", 0.0, 1.0, integer=UPFIX_INTEGER)
                m.row([(ru, 1.0), (rq, -1.0)], hi=0.0)
                m.row([(ru, 1.0), (Ug, -1.0)], hi=0.0)
                m.row([(ru, 1.0), (rq, -1.0), (Ug, -1.0)], lo=-1.0)
                out["t"].append((ru, gt.up_fixed_s))
                out["e"].append((ru, gt.up_fixed_J(b.p_cpu_active)))
        out["t_slack"] += (n + 1) * (gt.t_cycle_s + (gt.up_fixed_s if Ug is not None else 0.0))
    return out


def _build(problem: Problem, allowed, err_budget, guard_rows, t_cap=None, gate: bool = False):
    """gate: also offer plans that power the board's gateable memories per step phase (Plan.gated,
    gfxc.plan.memgate) through one binary Gm; without it the model is the one before."""
    _check_supported(problem)
    P = problem
    b = P.board
    n = len(P.steps)
    Tf = P.frame_period_s
    edges = P.edge_list()
    has_in = [False] * n
    has_out = [False] * n
    for j, i, _ in edges:
        has_in[i] = True
        has_out[j] = True

    # per option (i, v, mem) constants in SI: wall, cpu, idle-if-powered, energy, resolved variant
    const = {}
    split = {}
    for i in range(n):
        for v_idx in allowed[i]:
            v0 = P.steps[i].variants[v_idx]
            for mem in v0.placements:
                v = v0.at(mem)
                c, q = v.cpu_busy_s, v.gpu_busy_s
                pgb = b.p_gpu_busy if v.p_gpu_busy is None else v.p_gpu_busy
                pc = b.p_cpu_active if v.p_cpu_active is None else v.p_cpu_active
                cbusy = c                 # CPU-busy part of the core: + the engine waits on a polling board
                if v.engine == "cpu":
                    wall, idle, e = c, c, pc * c
                elif v.engine == "gpu":
                    wall, idle, e = c + q, c, pc * c + (b.p_wait + pgb) * q
                    cbusy = c + (q if b.wait_busy else 0.0)
                else:   # gpu_batched: two half lists, each overlapped with its own CPU part (timeline)
                    wall = idle = e = 0.0
                    for qk, ck in batched_segments(v):
                        mn = min(ck, qk)
                        wall += max(ck, qk)
                        idle += ck - mn
                        e += pc * ck + pgb * mn + (b.p_wait + pgb) * (qk - mn)
                        cbusy += (qk - mn) if b.wait_busy else 0.0
                extra = 0.0
                e_acc = 0.0
                ok = True
                io = []
                if not has_in[i]:
                    io += [("layout", P.input_layout, v.layout_in, P.steps[i].in_bytes),
                           ("mem", P.input_memory, v.memory, P.steps[i].in_bytes)]
                if not has_out[i]:
                    io += [("layout", _lout(v), P.output_layout, 0), ("mem", v.memory, P.output_memory, 0)]
                e_conv = 0.0
                t_in = 0.0
                n_in = 0 if has_in[i] else 2
                for q_, (kind, a, bb, nb) in enumerate(io):
                    cv_ = _conv(P, kind, a, bb, nb)
                    ok &= cv_ is not None
                    s_, pw_, pa_ = cv_ or (0.0, 0.0, 0.0)
                    extra += s_
                    t_in += s_ if q_ < n_in else 0.0
                    e_conv += pw_ * s_
                    e_acc += pa_ * s_
                pp = v.cpu_pre_s + v.cpu_post_s  # GPU power during these follows the neighbouring gaps (below)
                e_acc += b.var_access(v) * (wall + pp)
                # phase split (gfxc.plan.memgate): entry = pre-work + input conversions, core = wall (+ the
                # sink's output conversion in DAG semantics; at the frame end in chain semantics), post-work
                split[i, v_idx, mem] = (v.cpu_pre_s + t_in, wall, extra - t_in, v.cpu_post_s, _waits(v)[0]
                                        if v.uses_gpu else 0.0)
                if ok:
                    const[i, v_idx, mem] = (wall + extra + pp, cbusy + extra + pp, idle + extra,
                                            e + e_conv + pc * pp + e_acc, v)

    # scaling: time unit ~ the slowest-plan latency, energy unit ~ that time at the largest power
    L0 = sum(max((cc[0] for k, cc in const.items() if k[0] == i), default=0.0) for i in range(n))
    L0 = max(L0, Tf or 0.0, 1e-12)
    pgb_max = max([b.p_gpu_busy] + [cc[4].p_gpu_busy for cc in const.values() if cc[4].p_gpu_busy is not None])
    pc_max = max([b.p_cpu_active] + [cc[4].p_cpu_active for cc in const.values() if cc[4].p_cpu_active is not None])
    Pref = max(pc_max, b.p_wait + pgb_max, b.p_gpu_idle, b.p_idle_busy + sum(b.p_mem_gpu_idle_cpu_busy.values()),
               1e-12)
    ts, es = 1.0 / L0, 1.0 / (Pref * L0)
    m = _Model()

    # option binaries z, aggregated variant choice x and placement p (continuous, integral by construction)
    z = {k: m.var(f"z[{k[0]},{k[1]},{k[2]}]") for k in const}
    x, p = {}, {}
    for (i, v_idx, mem), zi in z.items():
        x.setdefault((i, v_idx), []).append(zi)
        p.setdefault((i, mem), []).append(zi)
    for i in range(n):
        if not any(k[0] == i for k in z):
            return None
        m.row([(zi, 1.0) for k, zi in z.items() if k[0] == i], 1.0, 1.0)
    for d in (x, p):
        for key, zs in list(d.items()):
            if len(zs) == 1:
                d[key] = zs[0]
            else:
                var = m.var(f"agg{key}")  # 0/1 at integer points; integer for the presolve issue (see _mc)
                m.row([(var, 1.0)] + [(zi, -1.0) for zi in zs], 0.0, 0.0)
                d[key] = var
    g = [m.var(f"g[{i}]") for i in range(n)]
    gb = m.var("g_b")
    for (i, v_idx), xi in x.items():
        if P.steps[i].variants[v_idx].uses_gpu:
            m.row([(xi, 1.0), (g[i], -1.0)], hi=0.0)

    # wake/gate on transitions k = 0..n: prev -> next
    trans = [(gb, g[0])] + [(g[i - 1], g[i]) for i in range(1, n)] + [(g[n - 1], gb)]
    W, Z = [], []
    for k, (a, c) in enumerate(trans):
        w = m.var(f"w[{k}]"); zz = m.var(f"zg[{k}]")
        m.row([(w, 1.0), (c, -1.0), (a, 1.0)], lo=0.0)   # w >= c - a
        m.row([(w, 1.0), (c, -1.0)], hi=0.0)             # w <= c
        m.row([(w, 1.0), (a, 1.0)], hi=1.0)              # w <= 1 - a
        m.row([(zz, 1.0), (a, -1.0), (c, 1.0)], lo=0.0)  # zg >= a - c
        m.row([(zz, 1.0), (a, -1.0)], hi=0.0)
        m.row([(zz, 1.0), (c, 1.0)], hi=1.0)
        W.append(w); Z.append(zz)

    # edge conversions: layout (variant pairs) + memory copies (placement pairs), CPU work at the consumer step
    tau_terms = [[] for _ in range(n)]  # (var, seconds)
    conv_energy = []                    # (var, joules): CPU power of the conversion + memory access power
    tau_max = [0.0] * n
    consumers = {}
    for j, i, _ in edges:
        consumers.setdefault(j, []).append(i)
    first = {}

    def first_in(j, i, mb):
        """1 iff consumer i is the first consumer of tensor j (index order) placed in mb: the copy happens there."""
        key = (j, i, mb)
        if key not in first:
            earlier = [p[i2, mb] for i2 in sorted(consumers[j]) if i2 < i and (i2, mb) in p]
            if not earlier:
                first[key] = p[i, mb]
            else:
                f = m.var(f"first[{j},{i},{mb}]")
                m.row([(f, 1.0), (p[i, mb], -1.0)], hi=0.0)
                for e2 in earlier:
                    m.row([(f, 1.0), (e2, 1.0)], hi=1.0)
                m.row([(f, 1.0), (p[i, mb], -1.0)] + [(e2, 1.0) for e2 in earlier], lo=0.0)
                first[key] = f
        return first[key]

    for j, i, nb in edges:
        worst_l = 0.0
        for (jj, u), xu in x.items():
            if jj != j:
                continue
            for (ii, v_idx), xv in x.items():
                if ii != i:
                    continue
                c1 = _conv(P, "layout", _lout(P.steps[j].variants[u]), P.steps[i].variants[v_idx].layout_in, nb)
                if c1 is None:
                    m.row([(xu, 1.0), (xv, 1.0)], hi=1.0)
                elif c1[0] > 0:
                    yv = _mc(m, xu, xv, f"y[{j},{i},{u},{v_idx}]")
                    tau_terms[i].append((yv, c1[0]))
                    conv_energy.append((yv, c1[1] * c1[0]))
                    worst_l = max(worst_l, c1[0])
        worst_m = 0.0
        for (jj, ma), pa in p.items():
            if jj != j:
                continue
            for (ii, mb), pb in p.items():
                if ii != i:
                    continue
                c2 = _conv(P, "mem", ma, mb, nb)
                if c2 is None:
                    m.row([(pa, 1.0), (pb, 1.0)], hi=1.0)
                elif c2[0] > 0:
                    s2 = c2[0]
                    cv = _mc(m, pa, first_in(j, i, mb), f"cp[{j},{i},{ma},{mb}]")
                    tau_terms[i].append((cv, s2))
                    conv_energy.append((cv, (c2[1] + c2[2]) * s2))
                    worst_m = max(worst_m, s2)
        tau_max[i] += worst_l + worst_m
    U = [None] * n
    for i in range(n):
        if tau_terms[i]:
            Ui = m.var(f"U[{i}]", 0.0, tau_max[i] * ts, integer=False)  # scaled time units
            tau = [(y, s_ * ts) for y, s_ in tau_terms[i]]
            m.row([(Ui, 1.0)] + [(y, -c) for y, c in tau], hi=0.0)                      # U <= tau
            m.row([(Ui, 1.0), (g[i], -tau_max[i] * ts)], hi=0.0)                        # U <= tmax g
            m.row([(Ui, 1.0)] + [(y, -c) for y, c in tau] + [(g[i], -tau_max[i] * ts)],
                  lo=-tau_max[i] * ts)                                                   # U >= tau - tmax(1-g)
            U[i] = Ui

    # powered-idle GPU during CPU options (z*g), and during pre/post work (z*g_{i-1}, z*g_{i+1})
    idle_terms = []  # (var, idle seconds)
    for k, zi in z.items():
        i, v_idx, mem = k
        v = const[k][4]
        if const[k][2] > 0:
            idle_terms.append((zi if v.uses_gpu else _mc(m, zi, g[i], f"h[{k}]"), const[k][2]))
        for secs, gn in ((v.cpu_pre_s, gb if i == 0 else g[i - 1]), (v.cpu_post_s, None if i == n - 1 else g[i + 1])):
            if secs <= 0:
                continue
            idle_terms.append((zi if gn is None else _mc(m, zi, gn, f"hp[{k}]"), secs))

    io_s = P.io_in_s + P.io_out_s     # run_io: run()'s own input / output copies, GPU in its between state
    io_d = _io_direct(m, P, p)        # follow-up: [D, conditions, share]: input shares a plan may not copy
    io_ds = P.io_in_s * sum(sh for _, _, sh in io_d)
    io_c = (P.io_out_s + (P.io_in_s - io_ds)) if io_d else io_s     # the part every plan pays
    if io_c > 0:
        idle_terms.append((gb, io_c))
    for k, (D, _, sh) in enumerate(io_d):
        idle_terms.append((_mc(m, gb, D, f"iodg[{k}]"), P.io_in_s * sh))

    # gated plans (gfxc.plan.memgate): restore work, phase on-states, power cycles
    gt = _gate_block(m, P, const, split, z, p, g, gb, W, Z, tau_terms, tau_max, first_in, ts, n) if gate \
        else {"t": [], "e": [], "e_scaled": [], "idle": [], "zg": {}, "vg": {}, "Gm": None, "onT": {}, "r": {},
              "t_slack": 0.0}
    Gm = gt["Gm"]
    idle_terms += gt["idle"]
    for D, conds, _ in io_d:          # D = OR(conditions): a gated plan copies every input
        cs = conds + ([Gm] if Gm is not None else [])
        for cv in cs:
            m.row([(D, 1.0), (cv, -1.0)], lo=0.0)
        m.row([(D, 1.0)] + [(cv, -1.0) for cv in cs], hi=0.0)

    # low-power levels (gfxc.plan.levels is the reference): the same options as the evaluator, exactly
    lv = _level_terms(m, P, const, z, g, gb, W, tau_terms, n)

    # latency, CPU busy
    t_base = sum(max((cc[0] for k, cc in const.items() if k[0] == i), default=0.0) for i in range(n))
    t_max = (t_base + io_s + sum(tau_max) + (n + 1) * (b.gpu_wake_s + b.gpu_gate_s) + lv["t_slack"]
             + gt["t_slack"]) * (1 + 1e-6) + 1e-12
    Tub = min(t_max, Tf) if Tf is not None else t_max
    T = m.var("T", 0.0, Tub * ts * (1 + 1e-9), integer=False)
    C = m.var("C", 0.0, INF, integer=False)
    E = m.var("E", -INF, INF, integer=False)
    tconv = [(y, s_ * ts) for i in range(n) for y, s_ in tau_terms[i]]
    twg = [(w, b.gpu_wake_s * ts) for w in W] + [(zz, b.gpu_gate_s * ts) for zz in Z]
    iod_t = [(D, -P.io_in_s * sh * ts) for D, _, sh in io_d]
    m.row([(T, 1.0)] + [(zi, -const[k][0] * ts) for k, zi in z.items()] + [(y, -c) for y, c in tconv]
          + [(v, -c) for v, c in twg] + [(v, -sec * ts) for v, sec in lv["t"] + gt["t"]] + iod_t, io_c * ts, io_c * ts)
    m.row([(C, 1.0)] + [(zi, -const[k][1] * ts) for k, zi in z.items()] + [(y, -c) for y, c in tconv]
          + [(v, -c) for v, c in twg] + [(v, -sec * ts) for v, sec in lv["c"] + gt["t"]] + iod_t, io_c * ts, io_c * ts)

    # memory power: active set (placements, extra memories, problem I/O) and retained set (extra memories,
    # placements holding static bytes)
    io_mems = {P.input_memory, P.output_memory} - {None}
    act_users, ret_users = {}, {}
    for (i, mem), pv in p.items():
        if mem is not None:
            act_users.setdefault(mem, []).append(pv)
    for (i, v_idx), xi in x.items():
        for mem in P.steps[i].variants[v_idx].extra_memories:
            act_users.setdefault(mem, []).append(xi)
            ret_users.setdefault(mem, []).append(xi)
    for k, zi in z.items():
        v = const[k][4]
        if v.memory is not None and v.static_bytes > 0:
            ret_users.setdefault(v.memory, []).append(zi)
    Tsc = Tub * ts * (1 + 1e-9)
    am, rm, brm, uvar = {}, {}, {}, {}
    for mem in sorted(set(act_users) | io_mems):
        pa = b.p_mem_active.get(mem, 0.0)
        if pa == 0 and not b.p_mem_gpu_idle_cpu_busy.get(mem, 0.0):
            continue
        users = act_users.get(mem, [])
        uv = m.var(f"u[{mem}]")
        for xi in users:
            m.row([(uv, 1.0), (xi, -1.0)], lo=0.0)
        if mem in io_mems:
            m.row([(uv, 1.0)], 1.0, 1.0)
        else:
            m.row([(uv, 1.0)] + [(xi, -1.0) for xi in users], hi=0.0)
        uvar[mem] = uv
        if pa:
            uw = uv
            if Gm is not None and mem in gt["onT"]:      # gated plan: powered per phase instead (gt terms)
                uw = m.var(f"uw[{mem}]")
                m.row([(uw, 1.0), (uv, -1.0), (Gm, 1.0)], lo=0.0)
                m.row([(uw, 1.0), (uv, -1.0)], hi=0.0)
                m.row([(uw, 1.0), (Gm, 1.0)], hi=1.0)
            am[mem] = _tprod(m, T, uw, Tsc, f"a[{mem}]")
    if Tf is not None:
        for mem, users in sorted(ret_users.items()):
            pr = b.p_mem_retain.get(mem, 0.0)
            if pr == 0 and not (b.p_mem_group_retain.get(mem, 0.0) and b.mem_group_bytes.get(mem)):
                continue
            rv = m.var(f"r[{mem}]")
            gx = [(Gm, 1.0)] if (Gm is not None and mem in P.board.mem_gate) else []
            for xi in users:
                m.row([(rv, 1.0), (xi, -1.0)] + gx, lo=0.0)
            m.row([(rv, 1.0)] + [(xi, -1.0) for xi in users], hi=0.0)
            if gx:
                m.row([(rv, 1.0), (Gm, 1.0)], hi=1.0)         # a gated memory is not retained between frames
            rm[mem] = rv
            brm[mem] = _tprod(m, T, rv, Tsc, f"br[{mem}]")

    # grouped memories (separately powered groups): y[mem][k] = 1 iff the peak resident bytes need group k+2;
    # the capacity rows below tie them to the bytes (use <= group * (1 + sum y))
    ygrp, g_terms = {}, []
    for mem, gbytes in sorted(b.mem_group_bytes.items()):
        if mem not in b.mem_capacity:
            continue
        kmax = max(0, -(-int(b.mem_capacity[mem]) // int(gbytes)) - 1)
        ys = [m.var(f"grp[{mem},{k}]") for k in range(kmax)]
        for y0, y1 in zip(ys, ys[1:]):
            m.row([(y1, 1.0), (y0, -1.0)], hi=0.0)       # groups fill in order
        ygrp[mem] = ys
        pga, pgr = b.p_mem_group_active.get(mem, 0.0), b.p_mem_group_retain.get(mem, 0.0)
        gmem = Gm is not None and mem in gt["onT"]
        for k, y in enumerate(ys):
            if gmem:          # y_w = y (1 - Gm) for the whole frame, y_g = y Gm per powered phase + cycles
                yw, yg = m.var(f"grpw[{mem},{k}]"), m.var(f"grpg[{mem},{k}]")
                m.row([(yw, 1.0), (y, -1.0), (Gm, 1.0)], lo=0.0)
                m.row([(yw, 1.0), (y, -1.0)], hi=0.0)
                m.row([(yw, 1.0), (Gm, 1.0)], hi=1.0)
                m.row([(yg, 1.0), (y, -1.0), (Gm, -1.0)], lo=-1.0)
                m.row([(yg, 1.0), (y, -1.0)], hi=0.0)
                m.row([(yg, 1.0), (Gm, -1.0)], hi=0.0)
                onT, onU = gt["onT"][mem]
                if pga:
                    g_terms.append((_tprod(m, onT, yg, onU, f"gO[{mem},{k}]"), pga * es / ts))
                ecg = P.board.mem_gate[mem].e_cycle_group_J
                if ecg:
                    for q, rq in enumerate(gt["r"][mem]):
                        g_terms.append((_mc(m, rq, yg, f"gr_c[{mem},{k},{q}]"), ecg * es))
                y_ret = yw
            else:
                y_ret = y
            if pga:
                g_terms.append((_tprod(m, T, yw if gmem else y, Tsc, f"gT[{mem},{k}]"), pga * es / ts))
            if pgr and Tf is not None and mem in rm:
                yr = _mc(m, y, rm[mem], f"gr[{mem},{k}]")
                g_terms += [(yr, pgr * Tf * es), (_tprod(m, T, yr, Tsc, f"grT[{mem},{k}]"), -pgr * es / ts)]

    # energy (scaled): power coefficient on a scaled-time variable = P * es / ts
    pk = es / ts
    e_terms = [(zi, const[k][3] * es) for k, zi in z.items()]
    e_terms += [(v, b.p_idle_busy * secs * es) for v, secs in idle_terms]
    e_terms += [(cv, jl * es) for cv, jl in conv_energy]
    e_terms += [(Ui, b.p_idle_busy * pk) for Ui in U if Ui is not None]
    # memory x GPU-idle interaction: p_int[mem] * (GPU idle time with the CPU running) * u[mem]; Ig = that idle time
    # (scaled), a product with the binary u[mem] linearised exactly (_tprod; Ig <= T)
    if any(b.p_mem_gpu_idle_cpu_busy.get(mem, 0.0) for mem in uvar):
        Ig = m.var("Ig", 0.0, Tsc, integer=False)
        m.row([(Ig, 1.0)] + [(v, -secs * ts) for v, secs in idle_terms] + [(Ui, -1.0) for Ui in U if Ui is not None],
              0.0, 0.0)
        for mem, uv in uvar.items():
            pi = b.p_mem_gpu_idle_cpu_busy.get(mem, 0.0)
            if pi:
                e_terms.append((_tprod(m, Ig, uv, Tsc, f"ai[{mem}]"), pi * pk))
    e_terms += [(w, (b.gpu_wake_cost + b.gpu_wake_s * b.p_cpu_active) * es) for w in W]
    e_terms += [(zz, (b.gpu_gate_cost + b.gpu_gate_s * b.p_cpu_active) * es) for zz in Z]
    e_terms += [(am[mem], b.p_mem_active.get(mem, 0.0) * pk) for mem in am]
    e_terms += g_terms
    e_terms += [(v, jl * es) for v, jl in gt["e"]] + [(v, pw * pk) for v, pw in gt["e_scaled"]]
    rhs = (P.io_in_e + P.io_out_e) * es     # run_io: the copies' CPU energy (their GPU idle: idle_terms)
    if io_d:                                # follow-up: the input shares a plan may not copy
        rhs = (P.io_out_e + (P.io_in_e - P.io_in_e * sum(sh for _, _, sh in io_d))) * es
        e_terms += [(D, P.io_in_e * sh * es) for D, _, sh in io_d]
    if Tf is not None:
        # P_sleep (Tf - T) + sum_m P_ret_m (Tf r_m - T r_m) + P_gb (Tf g_b - T g_b)
        rhs += b.p_cpu_sleep * Tf * es
        e_terms.append((T, -b.p_cpu_sleep * pk))
        for mem in rm:
            pr = b.p_mem_retain.get(mem, 0.0)
            if pr:
                e_terms += [(rm[mem], pr * Tf * es), (brm[mem], -pr * pk)]
        if b.p_gpu_between > 0:
            bT = _tprod(m, T, gb, Tsc, "bT")
            e_terms += [(gb, b.p_gpu_between * Tf * es), (bT, -b.p_gpu_between * pk)]
        m.row([(T, 1.0)], hi=Tf * ts * (1 + 1e-12))  # deadline
    e_terms += [(v, jl * es) for v, jl in lv["e"]]
    if Tf is not None:
        Tsc_ = Tub * ts * (1 + 1e-9)
        for kind, v, p_ in lv["gap"]:
            # p_ W over the between-frames gap (Tf - T) while binary v: p_ (Tf v - T v); "deadline": T <= Tf - t_s v
            if kind == "deadline":
                m.row([(T, 1.0), (v, p_ * ts)], hi=Tf * ts * (1 + 1e-12))
                continue
            vT = _tprod(m, T, v, Tsc_, f"lvT[{v}]")
            e_terms += [(v, p_ * Tf * es), (vT, -p_ * pk)]
    m.row([(E, 1.0)] + [(v, -c) for v, c in e_terms], rhs, rhs)

    err_terms = [(xi, P.steps[i].variants[v].err_est) for (i, v), xi in x.items()
                 if P.steps[i].variants[v].err_est]
    if err_budget is not None and err_terms:
        m.row(err_terms, hi=err_budget + 1e-12)

    # capacity (Checkmate-style live ranges; timeline.residency is the reference): per memory and step q, reserved
    # bytes + static bytes of the chosen options + work bytes of step q's option + every buffer live at q: a step
    # output in its placement over [j, last consumer] (a sink: to the frame end), a graph input in input_memory over
    # [0, last reader] (constant), and the copy of a tensor in memory mb != its home over [first, last consumer placed
    # in mb]: cpl >= p[a,mb] + p[c,mb] - 1 - home[mb] for consumers a <= q <= c (cpl >= p[a,mb] - home[mb] for a = c),
    # continuous in [0, 1]; it only appears with positive weight in <= rows, so it never exceeds the need.
    cap = b.mem_capacity
    if cap:
        res = b.mem_reserved
        cvars = {}           # (mem, q) -> [(var, bytes)]
        const_in = {}        # (mem, q) -> bytes (graph inputs in input_memory)
        home_live = {}       # (mem, q) -> [(placement var, bytes)]
        for key, j, nb, cons in tensors(P):
            B = float(aligned(P, nb))
            if not B or (j is None and (not cons or P.input_memory is None)):
                continue
            if j is None:
                for q in range(0, max(cons) + 1):
                    const_in[P.input_memory, q] = const_in.get((P.input_memory, q), 0.0) + B
            else:
                last = max(cons) if cons else n - 1
                for (jj, mem), pv in p.items():
                    if jj == j and mem in cap:
                        for q in range(j, last + 1):
                            home_live.setdefault((mem, q), []).append((pv, B))
            for mb in sorted({mm for (i, mm) in p if i in cons and mm in cap}):
                if j is None and mb == P.input_memory:
                    continue
                home = None if j is None else p.get((j, mb))
                cs = [i for i in cons if (i, mb) in p]
                for q in range(cs[0], cs[-1] + 1):
                    lo_c, hi_c = [a for a in cs if a <= q], [c for c in cs if c >= q]
                    L = m.var(f"cpl[{key},{mb},{q}]", 0.0, 1.0, integer=False)
                    for a in lo_c:
                        for c in hi_c:
                            t = [(L, 1.0), (p[a, mb], -1.0)] + ([] if a == c else [(p[c, mb], -1.0)])
                            m.row(t + ([(home, 1.0)] if home is not None else []), lo=0.0 if a == c else -1.0)
                    cvars.setdefault((mb, q), []).append((L, B))
        # gated plans: an option's static bytes as gated_variant moves them (zg = z Gm), the default engine
        # heap out of the gated memory's reserved bytes (Gm) and the heap's fixed bytes into the heap memory when
        # the plan uses the engine (hg >= every engine option's zg; positive weight in <= rows)
        g_static, g_fixed = {}, {}
        if Gm is not None:
            for k, zgk in gt["zg"].items():
                v, w = const[k][4], gt["vg"][k]
                if v.memory is not None and w.static_bytes != v.static_bytes:
                    g_static.setdefault(v.memory, []).append((zgk, float(w.static_bytes - v.static_bytes)))
                for mm2, nb2 in w.static_elsewhere[len(v.static_elsewhere):]:   # the gated heap (v's: below)
                    if nb2:
                        g_static.setdefault(mm2, []).append((zgk, float(nb2)))
            for mm2, gt2 in b.mem_gate.items():
                if gt2.heap_default_bytes and mm2 in res:
                    g_fixed.setdefault(mm2, []).append((Gm, -float(min(gt2.heap_default_bytes, res[mm2]))))
                if gt2.heap_memory is not None and gt2.heap_fixed_bytes:
                    gz = [zgk for k, zgk in gt["zg"].items() if const[k][4].uses_gpu]
                    if gz:
                        hg = m.var(f"heapg[{mm2}]")
                        for zgk in gz:
                            m.row([(hg, 1.0), (zgk, -1.0)], lo=0.0)
                        g_fixed.setdefault(gt2.heap_memory, []).append((hg, float(gt2.heap_fixed_bytes)))
            for mm2, budget in P.gate_heap_budget:      # the heap next to the CPU-only plan's arena (memgate)
                hv = [(v, c) for v, c in g_fixed.get(mm2, []) if c > 0] + \
                     [(zgk, float(nb)) for k, zgk in gt["zg"].items() for mh, nb in gt["vg"][k].static_elsewhere
                      if mh == mm2 and nb]
                if hv:
                    m.row(hv, hi=float(budget))
        # bytes an option holds all frame outside its placement (Variant.static_elsewhere: a secondary engine unit's
        # op pool in the CPU memory), gated or not
        se_static = {}
        for k, zi in z.items():
            for mm2, nb2 in const[k][4].static_elsewhere:
                if nb2:
                    se_static.setdefault(mm2, []).append((zi, float(nb2)))
        for mem, cmax in cap.items():
            static = [(zi, float(const[k][4].static_bytes)) for k, zi in z.items()
                      if const[k][4].memory == mem and const[k][4].static_bytes]
            static += g_static.get(mem, []) + g_fixed.get(mem, []) + se_static.get(mem, [])
            gbytes = b.mem_group_bytes.get(mem)
            for q in range(n):
                live = home_live.get((mem, q), []) + cvars.get((mem, q), [])
                work = [(zi, float(const[k][4].work_bytes)) for k, zi in z.items()
                        if k[0] == q and const[k][4].memory == mem and const[k][4].work_bytes]
                fixed = float(res.get(mem, 0)) + const_in.get((mem, q), 0.0)
                if static or live or work or fixed:
                    m.row(static + live + work, hi=float(cmax) - fixed)
                    if gbytes and ygrp.get(mem):
                        m.row(static + live + work + [(y, -float(gbytes)) for y in ygrp[mem]],
                              hi=float(gbytes) - fixed)
        for mem, cmax in P.caps_without_heap:      # the same rows without the display-list heap bytes
            if mem not in cap:
                continue
            static = [(zi, float(const[k][4].static_bytes - const[k][4].heap_bytes)) for k, zi in z.items()
                      if const[k][4].memory == mem and const[k][4].static_bytes - const[k][4].heap_bytes]
            static += g_static.get(mem, []) + g_fixed.get(mem, []) + se_static.get(mem, [])
            for q in range(n):
                live = home_live.get((mem, q), []) + cvars.get((mem, q), [])
                work = [(zi, float(const[k][4].work_bytes)) for k, zi in z.items()
                        if k[0] == q and const[k][4].memory == mem and const[k][4].work_bytes]
                fixed = float(res.get(mem, 0)) + const_in.get((mem, q), 0.0)
                if static or live or work or fixed:
                    m.row(static + live + work, hi=float(cmax) - fixed)

    built = _Built(m, z, x, g, gb, T, C, E, err_terms, ts, es, n, lv["exact"], Gm=Gm)
    for name, ref in (guard_rows or {}).items():
        _guard_row(built, P, name, ref)
    if t_cap is not None:      # latency <= t_cap: the epsilon row of gfxc.plan.edp (no idle energy, unlike Tf)
        m.row([(T, 1.0)], hi=t_cap * ts * (1 + 1e-12) + 1e-12)
    return built


def _guard_row(bt: _Built, P: Problem, objective: str, ref: Metrics, rel=1e-9):
    """as a constraint: f_k(x) <= f_k(CPU-only)."""
    m = bt.m
    if objective == "latency":
        m.row([(bt.T, 1.0)], hi=ref.latency_s * bt.ts * (1 + rel) + 1e-12)
    elif objective == "energy":
        m.row([(bt.E, 1.0)], hi=ref.energy_J * bt.es * (1 + rel) + 1e-12)
    elif objective == "cpu_free":
        m.row([(bt.C, 1.0)], hi=ref.cpu_busy_s * bt.ts * (1 + rel) + 1e-12)
    else:
        raise ValueError(objective)


def _obj(bt: _Built, objective: str):
    if objective == "latency":
        return [(bt.T, 1.0)], [(bt.E, 1.0)]
    if objective == "energy":
        return [(bt.E, 1.0)], [(bt.T, 1.0)]
    if objective == "cpu_free":
        return [(bt.C, 1.0)], [(bt.E, 1.0)]
    raise ValueError(objective)


def _extract(bt: _Built, xs, P: Problem) -> Plan:
    n = bt.n
    choices, mems = [None] * n, [None] * n
    best = [-1.0] * n
    for (i, v, mem), idx in bt.z.items():
        if xs[idx] > best[i]:
            best[i], choices[i], mems[i] = xs[idx], v, mem
    return Plan(tuple(choices), tuple(bool(round(xs[gi])) for gi in bt.g), bool(round(xs[bt.gb])), tuple(mems),
                bt.levels, bt.Gm is not None and bool(round(xs[bt.Gm])))


def _nogood(bt: _Built, plan: Plan):
    """Exclude exactly this plan (variant, placement and power of every step)."""
    on, off = [], []
    for (i, v, mem), idx in bt.z.items():
        (on if (plan.choices[i] == v and plan.mem[i] == mem) else off).append(idx)
    for i, gi in enumerate(bt.g):
        (on if plan.gpu_on[i] else off).append(gi)
    (on if plan.between_on else off).append(bt.gb)
    if bt.Gm is not None:
        (on if plan.gated else off).append(bt.Gm)
    bt.m.row([(i, -1.0) for i in on] + [(i, 1.0) for i in off], lo=1.0 - len(on))


def _accuracy_cut(bt: _Built, P: Problem, plan: Plan, kind: str = "inexact_set"):
    """No-good cut after the accuracy oracle rejects `plan`.
    inexact_set (default): exclude every plan whose set of inexact (non-bit-exact) variant choices equals this
      plan's. Exact variants are bit-identical to the CPU reference by definition, so placements, power and exact
      variant swaps cannot change the oracle's verdict; one cut covers all of them (cutting single assignments made
      MNIST CNN with a TCM/SSRAM CPU variant per step take 119 s and 408 oracle calls).
    assignment: exclude only this variant assignment (any placement/power)."""
    if kind == "assignment":
        if any((i, v) not in bt.x for i, v in enumerate(plan.choices)):
            return
        on = [bt.x[i, v] for i, v in enumerate(plan.choices)]
        bt.m.row([(xi, 1.0) for xi in on], hi=len(on) - 1.0)
        return
    # inexact choices by value class (Step.value_class: variants with identical output values are one choice)
    S = {(i, P.steps[i].value_class(v)) for i, v in enumerate(plan.choices) if not P.steps[i].variants[v].exact}
    on, rest = [], []
    for (i, v), xi in bt.x.items():
        if P.steps[i].variants[v].exact:
            continue
        (on if (i, P.steps[i].value_class(v)) in S else rest).append(xi)
    if len({(i, P.steps[i].value_class(v)) for (i, v) in bt.x if (i, P.steps[i].value_class(v)) in S}) < len(S):
        return                      # a choice of the set is not allowed in this model: no plan has this set
    bt.m.row([(xi, 1.0) for xi in on] + [(xi, -1.0) for xi in rest], hi=len(S) - 1.0)


def _solve_lex(bt: _Built, objective: str, time_limit, work: "Work | None" = None):
    """Lexicographic solve (primary, then secondary with the primary fixed). Returns (xs, primary value in model
    units) or (None, None); bt.m.last_status tells infeasible (2) from a solver limit (1)."""
    prim, sec = _obj(bt, objective)
    tl = work.solve_time(time_limit) if work is not None else time_limit
    xs = bt.m.solve(prim, tl)
    if work is not None:
        work.solves += 1
    if xs is None:
        return None, None
    val = sum(c * xs[i] for i, c in prim)
    st1 = bt.m.last_status
    if st1 == 1 and not TL_CONTINUE:
        return xs, val              # stop rule: no tie-break solve after a time-limited primary
    r = bt.m.row(prim, hi=val + 1e-7 * max(1.0, abs(val)))
    xs2 = bt.m.solve(sec, work.solve_time(time_limit) if work is not None else time_limit, proof=False)
    if work is not None:
        work.solves += 1
    bt.m.rows.pop(r)
    if st1 != 0:                    # F5: the primary was an incumbent, not an optimum: report its status
        bt.m.last_status = st1
        return (xs2 if xs2 is not None else xs), val
    if xs2 is None and bt.m.last_status != 2:
        bt.m.last_status = 0        # secondary hit a limit: the primary optimum still stands
    return (xs2 if xs2 is not None else xs), val


def twins_in_search() -> bool:
    """(default on; env GFXC_TWINS_IN_SEARCH=0 restores the search before): refinements
    (Variant.refines, the gamma 1 twins) are ordinary variants of the accuracy-loop search (and are screened
    like any inexact variant) instead of being reachable only through the planner's refinement pass, which swapped
    them into the chosen plan with its power state (Gaze Apollo4 strict energy: the twin needs gated SSRAM).
    Their inexact value class is their own variant (or their values_of twin's), never the base variant's, so their
    verdicts and no-good cuts are their own."""
    return _os.environ.get("GFXC_TWINS_IN_SEARCH", "1").strip().lower() not in ("0", "off", "false", "no", "")


class AccuracyOracle:
    """The best-effort accuracy oracle as the MILP search uses it (replaces (b) pruning and (c)).
    * Verdicts are cached per inexact-variant set S: exact variants are bit-identical to the CPU reference, so the
      verdict depends only on S (placements, power, exact-variant swaps cannot change it).
    * Rejected plans are the shared no-good cuts: each excludes exactly its set S, for every objective ((a)).
    * Screening is ORDERING only: at the first rejection every inexact variant is checked alone (every other step on
      an exact CPU variant). A variant that fails alone gets the cut on exactly {v} (a valid no-good for that set
      only) and goes on the `suspects` list, which the search uses to order its work (a dive without suspects first,
      for an early incumbent). Combinations containing a suspect stay in the search: errors can cancel."""

    def __init__(self, check: Callable[[Problem, Plan], bool], problem: Problem, screen: bool = True):
        self.check, self.P, self.screen_enabled = check, problem, screen
        self.verdicts: dict[frozenset, bool] = {}
        self.rejected: list[Plan] = []
        self.suspects: set | None = None          # None = not screened yet
        self.screened: list[dict] = []
        self.calls = 0
        self.screen_calls = 0
        self._shared: dict | None = None     # verdict cache shared with the oracle this one is a view of
        self.screen_refines: bool | None = None   # screen refinements too (None = GFXC_TWINS_IN_SEARCH)

    def view(self) -> "AccuracyOracle":
        """A fresh oracle (no rejections, cuts, suspects or call count yet) that shares this one's verdict cache:
        the check is asked only for sets no oracle of the family has seen, but the search using the view runs
        exactly as with a fresh oracle (a cached verdict counts as a call the first time the view asks for it, and
        a cached rejection becomes the view's own rejection). Used by the planner's level fallback."""
        v = AccuracyOracle(self.check, self.P, screen=self.screen_enabled)
        v._shared = self._shared if self._shared is not None else self.verdicts
        v.screen_refines = self.screen_refines
        return v

    def inexact_set(self, plan: Plan) -> frozenset:
        """{(step, value class)} of the plan's inexact choices (Step.value_class: value-identical variants)."""
        return frozenset((i, self.P.steps[i].value_class(v)) for i, v in enumerate(plan.choices)
                         if not self.P.steps[i].variants[v].exact)

    def known(self, plan: Plan) -> bool | None:
        """The verdict on plan's inexact set without asking the check: True for an empty set (exact variants are
        bit-identical to the CPU reference), the cached verdict, or None (unknown)."""
        S = self.inexact_set(plan)
        return True if not S else self.verdicts.get(S)

    def accepted_sets(self) -> list[frozenset]:
        """Inexact-variant sets the check accepted so far (call order)."""
        return [S for S, ok in self.verdicts.items() if ok]

    def _ask(self, plan: Plan) -> bool:
        S = self.inexact_set(plan)
        if not S:
            return True                  # exact variants only: bit-identical to the CPU reference by definition
        if S in self.verdicts:
            return self.verdicts[S]
        if self._shared is not None and S in self._shared:
            ok = self._shared[S]         # view: the family's verdict, counted as this oracle's call
        else:
            ok = bool(self.check(self.P, plan))
            if self._shared is not None:
                self._shared[S] = ok
        self.calls += 1
        self.verdicts[S] = ok
        if not ok:
            self.rejected.append(plan)
        return ok

    def __call__(self, plan: Plan) -> bool:
        ok = self._ask(plan)
        if not ok and self.suspects is None and self.screen_enabled:
            self.screen()
        return ok

    def screen(self):
        P, n = self.P, len(self.P.steps)
        self.suspects = set()
        ref = []
        for s in P.steps:
            cpu = [j for j, v in enumerate(s.variants) if v.engine == "cpu"]
            ref.append(next((j for j in cpu if s.variants[j].exact), cpu[0] if cpu else 0))
        for i, s in enumerate(P.steps):
            for j, v in enumerate(s.variants):
                sr = twins_in_search() if self.screen_refines is None else self.screen_refines
                if v.exact or (v.refines and not sr):     # refinements: tried on the chosen plan (planner._refine)
                    continue                              # unless they are searched
                if s.value_class(j) != j:         # its value class is screened through the class variant
                    continue
                ch = list(ref)
                ch[i] = j
                c0 = self.calls
                ok = self._ask(Plan(tuple(ch), tuple(c == i and v.uses_gpu for c in range(n)), False))
                self.screen_calls += self.calls - c0
                if not ok:
                    self.suspects.add((i, j))
                    self.screened.append({"step": s.name, "variant": v.name, "err_est": v.err_est,
                                          "reason": "fails the accuracy check alone (searched last, not excluded)"})


class Seeds:
    """Incumbents of one objective's accuracy-loop search: `fn()` -> [(plan, metrics)], plans the accuracy
    oracle accepts (or that use exact variants only), each satisfying the search's constraints (allowed variants, err
    budget, guard). Loaded at most once, lazily: at the search's first oracle rejection, or at its start when the
    shared oracle has already rejected plans. Seeds are exactly what a search would record on accepting them (accepted
    list, no-good row, objective cutoff at the k-th accepted plan), so the search never returns a plan worse than its
    best seed and its completeness and bounds are unchanged; an easy search (unconstrained optimum accepted) never
    pays for them."""

    def __init__(self, fn: Callable[[], list]):
        self.fn, self.plans, self.loaded = fn, [], False

    def load(self) -> list:
        if not self.loaded:
            self.loaded = True
            self.plans = list(self.fn())
        return self.plans


# what the planning wall clock (compile time_limit_s / CLI --time-limit -> Work.deadline) does.
# "report" (default since): it never decides; a search that passes its share of the deadline goes on to its
# deterministic limits (work_limit candidates, MILP node limit) and reports it (search["over_time_limit"], a note), so
# plans no longer depend on machine speed and load (v1.4: yolov5n_160_raw esp32p4 best-effort power stopped after 13
# candidates on one node, 8 on another, different plans). "stop": the v1.4 behaviour (the search stops at the deadline
# with hit "time_limit", and solves are capped by it). Env GFXC_TIME_LIMIT.
DEADLINE_MODE = _os.environ.get("GFXC_TIME_LIMIT", "report")
if DEADLINE_MODE not in ("report", "stop"):
    raise ValueError(f"GFXC_TIME_LIMIT={DEADLINE_MODE!r}: expected 'report' or 'stop'")


@dataclass
class Work:
    """Run limit of one objective's accuracy-loop search: a solver/run limit (POET's 10-minute MILP cap), not a
    compiler rule. `limit` = candidate plans examined (one lexicographic MILP solve + at most one oracle call each;
    deterministic), `deadline` = optional time.monotonic() wall clock. Only searches with an oracle are capped."""
    limit: int | None = None
    deadline: float | None = None
    candidates: int = 0
    solves: int = 0
    hit: str | None = None
    over_deadline: bool = False      # DEADLINE_MODE "report": the deadline passed (reported, not acted on)

    def exhausted(self) -> bool:
        if self.hit is None:
            if self.limit is not None and self.candidates >= self.limit:
                self.hit = "work_limit"
            elif self.deadline is not None and time.monotonic() >= self.deadline:
                if DEADLINE_MODE == "stop":
                    self.hit = "time_limit"
                else:
                    self.over_deadline = True
        return self.hit is not None

    def solve_time(self, time_limit: float | None) -> float | None:
        """Wall clock of the next solve: time_limit (None = the solver default, default_wall()), capped by the
        deadline in DEADLINE_MODE "stop" only. The node limit (MILP_LIMIT "nodes") applies on top, unchanged."""
        if self.deadline is None or DEADLINE_MODE != "stop":
            return time_limit
        tl = default_wall() if time_limit is None else time_limit
        return max(1.0, min(tl, self.deadline - time.monotonic()))


def _scale(bt: _Built, P: Problem, objective: str) -> float:
    """Model units of the primary objective -> SI units of the objective's primary metric."""
    if objective in ("latency", "cpu_free"):
        return 1.0 / bt.ts
    return 1.0 / bt.es


def _primary_and_secondary(objective, met: Metrics):
    a, b = metric_key(objective)(met)
    return a, b


def _le(a, b, rel=1e-7):
    """Lexicographic a <= b with a relative tolerance (the MILP is solved to 1e-9 relative gap)."""
    if b[0] == INF or a[0] == -INF:
        return True
    t0 = rel * max(1e-30, abs(a[0]), abs(b[0]))
    if a[0] < b[0] - t0:
        return True
    if a[0] > b[0] + t0:
        return False
    if b[1] == -INF:
        return False
    return a[1] <= b[1] + rel * max(1e-30, abs(a[1]), abs(b[1]))


import os as _os
# suspect-free dive cap: rejections inside the dive before the repair dive takes over; 0 = no cap (default
# since the cap 3 changed run-limited trajectories and made mcunet_vww1 cpu_free 0.6-2.6 % worse)
DIVE_MAX_REJECTIONS = int(_os.environ.get("GFXC_DIVE_MAX", "0"))
# time-limit stop rule: a primary search solve that ends at the solver time limit with an
# incumbent ends that search. The incumbent is examined as the last candidate (oracle, then accepted or cut like any
# other) but proves nothing (status best_found, hit solver_time_limit), and gets no tie-break solve: with the primary
# unproven that solve faces the same time limit (mcunet_vww1 ra8p1: limited 24 of 24 times). The earlier rule continued
# instead, each further limited solve costing the full time limit (ra8p1 mcunet_mbv2 power 493 -> 1351 s, no plan
# change); GFXC_TL_CONTINUE=1 restores that behaviour (continue to the work limit, tie-break every incumbent).
# the rule applies to whichever limit stops the solve (the node limit by default, MILP_LIMIT; hit
# solver_node_limit), so where it stops is deterministic.
TL_CONTINUE = _os.environ.get("GFXC_TL_CONTINUE", "") not in ("", "0")
# incumbent neighbourhood (local branching, Fischetti & Lodi, Math. Program. 98, 2003): whenever the best accepted
# plan is not proven optimal, the search first looks at the plans one inexact choice away from it (its inexact set
# plus or minus one value class, any placement / power / exact swaps) that beat it, before it goes on; it leaves the
# neighbourhood when nothing there beats the incumbent or after NBHD_MAX_REJECTIONS oracle rejections in a row, and
# re-centres on every plan it accepts (a class whose addition was rejected is not added again in that chain: tabu).
# A variant that fails the check alone can pass next to the incumbent's (errors cancel): RA8P1 motion pipeline, the
# engine resize with the incumbent's depthwise row bands, 68.60 -> 64.11 ms. Ordering only (the cuts are unchanged,
# so an unlimited search returns the same plans); its candidates count in the work limit. 0 = off; env GFXC_NBHD_MAX.
NBHD_MAX_REJECTIONS = int(_os.environ.get("GFXC_NBHD_MAX", "2"))


def _limit_hit(kind: str | None) -> str:
    """Search hit name of a solver limit: solver_node_limit (deterministic) | solver_time_limit (wall clock)."""
    return "solver_node_limit" if kind == "nodes" else "solver_time_limit"


def milp_search(problem: Problem, allowed: Sequence[Sequence[int]] | None = None, *, objective: str = "energy",
                k: int = 1, err_budget: float | None = None, guard: dict | None = None,
                accuracy_check: "Callable[[Problem, Plan], bool] | AccuracyOracle | None" = None,
                time_limit: float | None = None, stats: dict | None = None, accuracy_cut: str = "inexact_set",
                work: Work | None = None, prove: bool = True, repair: bool = True,
                seeds: "Seeds | None" = None, levels: str | None = None,
                dive_max: int | None = None, t_cap: float | None = None,
                gate: bool = False, nbhd_max: int | None = None) -> list[tuple[Plan, Metrics]]:
    """Top-k plans by the MILP. levels: Plan.levels of the returned plans (default: the objective), i.e.
    whose low-power choice evaluate() applies; the model optimises the same choice jointly with the plan. `guard` = {objective: CPU-only Metrics} adds the rows.
    Without an oracle: solve, record, no-good cut on the plan, repeat (top-k exact).
    With `accuracy_check` (best-effort mode; a plain callable or a shared AccuracyOracle): the top-k plans the oracle
    accepts. The search is complete: it only adds valid cuts (a rejected plan's exact inexact set, an accepted plan, an
    objective cutoff at the k-th accepted plan), so with no run limit it returns the true top-k accepted plans under
    the model. Order of work: the full model first; after a rejection, when the oracle has suspects (variants that
    fail alone), a dive without them (and their value twins) finds incumbents early, then the full model continues
    under the cutoff until the top-k are proven (every remaining plan is lexicographically no better) or `work` runs
    out. Whenever the best accepted plan is not proven optimal, its neighbourhood comes first (nbhd_max).
    prove=False (with an oracle): stop at the k-th accepted plan without proving it.
    repair (with an oracle): after the suspect dive, a second dive by the demotion rule (after each rejection
    the worst-error inexact variant of the rejected set is forbidden, in this dive only) for one more incumbent; it
    stops when it can no longer beat the best accepted plan.
    dive_max (with an oracle): rejections after which the suspect-free dive gives up and the repair dive
    starts (default DIVE_MAX_REJECTIONS; None = no cap). With very few suspects the dive is nearly the full model and
    can spend the whole run limit on rejected large sets (vww1 ra8p1 cpu_free 3 pt) before the repair dive,
    which finds accepted plans, ever starts.
    seeds (with an oracle): known-good incumbents (Seeds), loaded at the first rejection; the search then only
    looks for plans better than the k-th of them and returns them when it finds nothing better (no worse than any seed).
    nbhd_max (with an oracle): incumbent neighbourhood (NBHD_MAX_REJECTIONS, the default; 0 = off): before any other
    work, the plans at distance 1 from the best accepted plan's inexact value-class set that beat it (local
    branching), until none is left or nbhd_max rejections in a row; re-centred on each plan it accepts, classes whose
    addition was rejected stay out for the rest of that chain. Skipped when the best accepted plan is proven optimal.
    t_cap: latency upper bound (s) as a constraint row (gfxc.plan.edp).
    A primary solve that stops at the solver time limit with a plan ends the search (TL_CONTINUE): that plan
    is the last candidate, examined like any other but without a tie-break solve, and unproven; hit
    solver_time_limit (also set on `work`).
    stats (filled): status "optimal" (top-1 proven) | "best_found" (run limit hit first), topk_proven, bound (lower
    bound on the primary metric of every plan not examined, SI), hit (which limit),
    candidates, solves, accuracy_rejections, first_plan (pre-oracle optimum), shared_cuts."""
    problem.validate()
    from .levels import LEGACY
    if dive_max is None:
        dive_max = 0 if LEGACY[0] else DIVE_MAX_REJECTIONS     # the search before had no cap
    if dive_max <= 0:
        dive_max = None
    if nbhd_max is None:
        nbhd_max = 0 if LEGACY[0] else NBHD_MAX_REJECTIONS     # the search before is kept as it was
    if allowed is None:
        allowed = [list(range(len(s.variants))) for s in problem.steps]
    orc = accuracy_check
    if orc is not None and not isinstance(orc, AccuracyOracle):
        orc = AccuracyOracle(accuracy_check, problem, screen=False)
    if orc is None:
        seeds = None
    work = work if work is not None else Work()
    st = {"status": "optimal", "topk_proven": True, "bound": None, "hit": None, "candidates": 0, "solves": 0,
          "accuracy_rejections": 0, "first_plan": None, "shared_cuts": 0, "rejected_plans": [], "seeded": 0}
    bt = _build(problem, allowed, err_budget, guard, t_cap, gate=gate and bool(problem.board.mem_gate))
    if bt is not None:
        bt.levels = levels or objective
    if bt is None:
        if stats is not None:
            stats.update(st)
        return []
    sc = _scale(bt, problem, objective)
    c0, s0, r0 = work.candidates, work.solves, (len(orc.rejected) if orc else 0)
    applied = 0

    def sync_cuts():
        nonlocal applied
        if orc is not None:
            for rp in orc.rejected[applied:]:
                _accuracy_cut(bt, problem, rp, accuracy_cut)
            applied = len(orc.rejected)

    if orc is not None and orc.rejected and stats is not None:
        xs0, _ = _solve_lex(bt, objective, time_limit, work)  # pre-oracle optimum (planner demotion report)
        st["first_plan"] = _extract(bt, xs0, problem) if xs0 is not None else None
    st["shared_cuts"] = len(orc.rejected) if orc else 0
    sync_cuts()
    prim, sec = _obj(bt, objective)
    accepted: list[tuple[Plan, Metrics, tuple]] = []      # (plan, metrics, lex key), kept sorted
    t_model: dict = {}     # plan ident -> the model's latency (s) of the accepted plan
    lb = None              # (primary SI) lower bound over every plan not examined: last full-model optimum
    lb_key = None
    complete = False       # the full model ran out of plans: everything better than the cutoff was examined
    cutoff = None          # row index of the objective cutoff (primary <= k-th accepted)
    phase = "full"         # "dive": without the suspects; "repair": demotion dive; both only order the work
    dived = repaired = False
    tl_stop = False        # a primary solve hit the time limit; its incumbent is the last candidate
    demoted: set = set()
    trace: list = []       # (phase, primary SI, inexact-set size, verdict, inexact set) per candidate checked

    def kth_ok():
        return len(accepted) >= k and lb_key is not None and _le(accepted[k - 1][2], lb_key)

    def set_cutoff():
        """Objective cutoff: primary <= the k-th accepted plan's (model units)."""
        nonlocal cutoff
        v = accepted[k - 1][2][0] / sc
        hi = v + 1e-7 * max(1.0, abs(v))
        if cutoff is None:
            cutoff = bt.m.row(prim, hi=hi)
        else:
            d, lo, _ = bt.m.rows[cutoff]
            bt.m.rows[cutoff] = (d, lo, hi)

    seeded = False

    def add_seeds():
        """Load the incumbents once (Seeds): record each like an accepted plan (no-good row) and set the cutoff."""
        nonlocal seeded
        if seeds is None or seeded:
            return
        seeded = True
        have = {p_.ident() for p_, _, _ in accepted}
        for p_, m_ in seeds.load():
            p_ = p_.normalized(problem)
            if p_.ident() in have:
                continue
            have.add(p_.ident())
            accepted.append((p_, m_, _primary_and_secondary(objective, m_)))
            _nogood(bt, p_)
            st["seeded"] += 1
        accepted.sort(key=lambda t: t[2])
        if len(accepted) >= k:
            set_cutoff()
        sync_cuts()                # sets the seeding's repair chains rejected

    def start_dive(kind):
        nonlocal phase, dived, repaired, lb, lb_key
        if tl_stop:
            return         # the search ends at the time limit: no dive (its bound solve faces the same limit)
        phase = kind
        if kind == "dive":
            dived = True
        else:
            repaired = True
            demoted.clear()
        if lb is None:     # bound of the full model before diving (primary only)
            xs = bt.m.solve(prim, work.solve_time(time_limit))
            work.solves += 1
            v_ = proven_bound(xs)
            if v_ is not None:
                lb = v_ * sc
                lb_key = (lb, -INF)

    dive_rej = [0]
    # model columns of each inexact value class (step, Step.value_class): the dives forbid a suspect / demoted
    # choice with its value twins, which give the same values and hence the same verdict (the twins used to
    # stay allowed, so the suspect-free dive still met the suspects through their twins). The search before
    # (levels.LEGACY, the planner's level fallback) keeps its per-variant keys.
    by_class = not LEGACY[0]

    def vkey(i, v):
        return (i, problem.steps[i].value_class(v)) if by_class else (i, v)
    cls_x: dict = {}
    for (i, v), xi in bt.x.items():
        if not problem.steps[i].variants[v].exact:
            cls_x.setdefault(vkey(i, v), []).append(xi)
    # incumbent neighbourhood state (NBHD_MAX_REJECTIONS): centre = inexact set of the plan it improves on, ret = the
    # phase to resume, rows = (distance row, strict cutoff row) model indices (added at the first use)
    nb = {"centre": None, "best": None, "rej": 0, "ret": None, "done": set(), "rows": None, "entered": 0,
          "accepted": 0, "had_rej": False, "tabu": set()}

    def nb_enter() -> bool:
        """Enter the neighbourhood of the best accepted plan when it is not proven optimal and that set's
        neighbourhood was not searched yet."""
        nonlocal phase
        if not nbhd_max or orc is None or not accepted or phase == "nbhd" or tl_stop:
            return False
        best = accepted[0]
        if lb_key is not None and _le(best[2], lb_key):
            return False           # proven optimal: nothing beats it
        A = orc.inexact_set(best[0])
        if A in nb["done"]:
            return False
        nb["done"].add(A)
        nb.update(centre=A, best=best[2][0], rej=0, ret=phase, had_rej=False, tabu=set())
        nb["entered"] += 1
        phase = "nbhd"
        return True

    def nb_leave():
        nonlocal phase
        phase = nb["ret"]
        if phase == "full" and nb["had_rej"]:
            on_reject(None)        # the rejections seen in the neighbourhood start the dives, as in the full model

    def nb_rows(on: bool):
        """Distance <= 1 from the centre's value classes and primary < the incumbent's (on), or free rows (off)."""
        if nb["rows"] is None:
            nb["rows"] = (bt.m.row([]), bt.m.row([]))
        r_d, r_c = nb["rows"]
        if not on:
            bt.m.rows[r_d] = ({}, -INF, INF)
            bt.m.rows[r_c] = ({}, -INF, INF)
            return
        A = nb["centre"]
        d = {}
        for key, xis in cls_x.items():
            for xi in xis:
                d[xi] = -1.0 if key in A else 1.0
        bt.m.rows[r_d] = (d, -INF, 1.0 - len(A))
        v = nb["best"] / sc
        bt.m.rows[r_c] = ({i: c for i, c in prim}, -INF, v - 1e-6 * max(1.0, abs(v)))

    def nb_reject(p_):
        """A rejection in the neighbourhood: a class it added to the centre is not added again in this chain of
        neighbourhoods (tabu; the other phases still try it)."""
        nb["tabu"] |= orc.inexact_set(p_) - nb["centre"]
        nb["rej"] += 1
        nb["had_rej"] = True
        if nb["rej"] >= nbhd_max:
            nb_leave()

    def proven_bound(xs):
        """Lower bound (model units) on every plan of the model just solved: its optimum when proven, else the
        solver's dual bound (F5: a time-limited incumbent is no bound), else None."""
        if bt.m.last_status == 0 and xs is not None:
            return sum(c * xs[i] for i, c in prim)
        return bt.m.last_bound

    def end_dive():
        nonlocal phase
        if phase == "dive" and repair and not repaired:
            start_dive("repair")
        else:
            phase = "full"

    def on_reject(p_):
        """After a rejection: in the full model, start the dives (once each); in the repair dive, demote the
        allowed inexact variant with the largest error estimate (forbidden in this dive only; the GPU-max + repair order of gfxc.baselines gpu_max_rep, with the MILP choosing the best plan among what is left)."""
        if phase == "full":
            if not dived and orc.suspects:
                start_dive("dive")
            elif repair and not repaired:
                start_dive("repair")
        elif phase == "dive":
            dive_rej[0] += 1
            if dive_max is not None and dive_rej[0] >= dive_max:
                end_dive()         # the suspects do not explain the rejections: on to the repair dive
        elif phase == "repair":
            cand = [(problem.steps[i].variants[v].err_est, vkey(i, v)) for (i, v) in bt.x
                    if not problem.steps[i].variants[v].exact and vkey(i, v) not in demoted]
            if cand:
                demoted.add(max(cand)[1])
            else:
                end_dive()

    if orc is not None and orc.rejected:
        add_seeds()                # the shared oracle already rejected plans: a hard search, seed it at once
    if orc is not None and orc.suspects:
        start_dive("dive")
    while True:
        if tl_stop:
            break
        if orc is None and len(accepted) >= k:
            break
        if orc is not None and phase == "full" and kth_ok():
            break
        if orc is not None and work.exhausted():
            break
        nb_enter()
        saved = []
        if phase == "nbhd":
            nb_rows(True)
        if phase in ("dive", "repair", "nbhd"):
            for key in (orc.suspects if phase == "dive" else demoted if phase == "repair" else nb["tabu"]):
                for xi in cls_x.get(key, ()):
                    saved.append((xi, bt.m.ub[xi]))
                    bt.m.ub[xi] = 0.0
        try:
            # primary optimum first; the oracle sees its inexact set before the tie-break solve, so a rejected
            # candidate costs one MILP solve, not two
            xs = bt.m.solve(prim, work.solve_time(time_limit))
            work.solves += 1
            if xs is None:
                if bt.m.last_status != 2 and phase == "nbhd":
                    nb_leave()     # the neighbourhood only orders the work: a solver limit there ends it, not the search
                    continue
                if bt.m.last_status != 2:            # solver limit / error: nothing proven from here
                    work.hit = work.hit or (_limit_hit(bt.m.last_limit) if bt.m.last_status == 1 else "solver_error")
                    break
                if phase == "nbhd":
                    nb_leave()     # nothing in the neighbourhood beats the incumbent
                    continue
                if phase != "full":
                    end_dive()
                    continue
                complete = True
                break
            val = sum(c * xs[i] for i, c in prim)
            exact = bt.m.last_status == 0          # F5: False = an incumbent of a limited solve
            if bt.m.last_status == 1 and not TL_CONTINUE:
                tl_stop = True     # stop rule (TL_CONTINUE): this incumbent is the search's last candidate
                work.hit = work.hit or _limit_hit(bt.m.last_limit)
            if phase == "full":
                v_ = proven_bound(xs)
                if v_ is not None and (lb is None or v_ * sc >= lb):
                    lb, lb_key = v_ * sc, (v_ * sc, -INF)
                if orc is not None and kth_ok():
                    break
            elif phase == "repair" and accepted and val * sc >= accepted[0][2][0]:
                end_dive()         # the demotion dive can no longer beat the best accepted plan
                continue
            p = _extract(bt, xs, problem)
            if st["first_plan"] is None:
                st["first_plan"] = p
            if orc is not None:
                work.candidates += 1
                ok = orc(p)
                S_ = orc.inexact_set(p)
                trace.append((phase, float(val * sc), len(S_), ok, S_))
                if not ok:
                    if not evaluate(problem, p).feasible:
                        raise AssertionError("MILP returned a plan the evaluator rejects")
                    sync_cuts()            # the rejected set and, at the first rejection, the singleton cuts
                    add_seeds()
                    if phase == "nbhd":
                        nb_reject(p)
                    else:
                        on_reject(p)
                    continue
            if tl_stop:
                xs2 = None         # stop rule: no further solve after the time limit (the tie-break of an
                                   # unproven primary is as hard as the primary; vww1 ra8p1: limited 24/24 times)
            else:
                r = bt.m.row(prim, hi=val + 1e-7 * max(1.0, abs(val)))
                xs2 = bt.m.solve(sec, work.solve_time(time_limit), proof=False)
                work.solves += 1
                bt.m.rows.pop(r)
        finally:
            for xi, u in saved:
                bt.m.ub[xi] = u
            if nb["rows"] is not None:
                nb_rows(False)
        if xs2 is not None:
            p = _extract(bt, xs2, problem)
        met = evaluate(problem, p)
        if not met.feasible:  # model/evaluator mismatch: never hide it
            raise AssertionError(f"MILP returned a plan the evaluator rejects: {met.reason}")
        key = _primary_and_secondary(objective, met)
        if phase == "full" and exact:
            lb_key = key
            if orc is not None and kth_ok():
                break
        if orc is not None and not orc(p):     # the tie-break moved to another inexact set, which the oracle rejects
            sync_cuts()
            add_seeds()
            if phase == "nbhd":
                nb_reject(p)
            else:
                on_reject(p)
            continue
        accepted.append((p, met, key))
        accepted.sort(key=lambda t: t[2])
        # the model's own latency of the plan with the level choice it solved with (evaluate() re-chooses the
        # levels for the plan's Plan.levels objective, which can be slower: gfxc.plan.edp caps on this one)
        xs_u = xs2 if xs2 is not None else xs
        t_model[p.ident()] = float(xs_u[bt.T]) / bt.ts
        _nogood(bt, p)
        if phase == "nbhd":        # an improvement: re-centre on the best accepted plan
            nb["accepted"] += 1
            A = orc.inexact_set(accepted[0][0])
            nb["done"].add(A)
            nb.update(centre=A, best=accepted[0][2][0], rej=0)
        if phase == "repair":
            end_dive()             # one accepted plan per demotion dive
        if orc is not None and len(accepted) >= k:
            set_cutoff()
            if phase not in ("full", "nbhd"):
                end_dive()
            if not prove:
                break
    out = [(p, m) for p, m, _ in accepted[:k]]
    # F5: a primary solve that ended at a time / iteration limit or a solver error proves nothing; without an
    # oracle the result is then proven only where the bounds prove it
    unproven = bt.m.unproven
    slim = None if not unproven else (_limit_hit("time" if "time" in bt.m.limits or not bt.m.limits else "nodes")
                                      if all(x == 1 for x in unproven) else "solver_error")
    if orc is not None:
        top1 = complete or (bool(accepted) and lb_key is not None and _le(accepted[0][2], lb_key))
        st.update(status="optimal" if top1 else "best_found", topk_proven=complete or kth_ok(),
                  bound=lb if not complete else (accepted[0][2][0] if accepted else None),
                  hit=None if (complete or kth_ok()) else (work.hit or slim))
    elif slim is not None:
        top1 = bool(accepted) and lb_key is not None and _le(accepted[0][2], lb_key)
        kk = len(accepted) >= k and lb_key is not None and _le(accepted[k - 1][2], lb_key)
        st.update(status="optimal" if top1 else "best_found", topk_proven=kk, bound=lb, hit=None if kk else slim)
    if slim is not None and st["status"] != "optimal":
        work.hit = work.hit or slim
    st.update(t_model=t_model, solver_unproven=list(unproven), solver_retries=bt.m.retries,
              candidates=work.candidates - c0, solves=work.solves - s0, trace=trace,
              accuracy_rejections=(len(orc.rejected) - r0) if orc else 0,
              rejected_plans=orc.rejected[r0:] if orc else [], vars=len(bt.m.names), rows=len(bt.m.rows),
              accepted_plans=[(p, m) for p, m, _ in accepted],     # archive: every plan it accepted
              nbhd={"entered": nb["entered"], "accepted": nb["accepted"]},
              levels_exact=bt.levels_exact)
    if stats is not None:
        stats.update(st)
    return out


def milp_value(problem: Problem, plan: Plan, objective: str = "energy"):
    """Debug helper: the MILP's own T, C, E for a fixed plan (forces x, g, g_b). Returns SI (T, C, E)."""
    plan = plan.normalized(problem)
    allowed = [[c] for c in plan.choices]
    bt = _build(problem, allowed, None, None, gate=plan.gated)
    if bt is None:
        return None
    if plan.gated:
        if bt.Gm is None:
            return None
        bt.m.row([(bt.Gm, 1.0)], 1.0, 1.0)
    elif bt.Gm is not None:
        bt.m.row([(bt.Gm, 1.0)], 0.0, 0.0)
    for (i, v, mem), zi in bt.z.items():
        bt.m.row([(zi, 1.0)], float(mem == plan.mem[i]), float(mem == plan.mem[i]))
    for i, gi in enumerate(bt.g):
        bt.m.row([(gi, 1.0)], float(plan.gpu_on[i]), float(plan.gpu_on[i]))
    bt.m.row([(bt.gb, 1.0)], float(plan.between_on), float(plan.between_on))
    xs = bt.m.solve([(bt.E, 1.0)])
    if xs is None:
        return None
    return xs[bt.T] / bt.ts, xs[bt.C] / bt.ts, xs[bt.E] / bt.es
