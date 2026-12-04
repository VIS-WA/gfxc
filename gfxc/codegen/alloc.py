"""Live-range buffer allocation for the generated arenas (follow-up).

Every buffer a plan uses (tensors, cross-memory copies, GPU input planes, accumulators, LUT palettes) gets a lifetime
in program points of the generated run():

  point 0        the input memcpy into the model-input buffer
  point i + 1    step i: its copies, pack, GPU list (submit .. wait), combine / CPU kernel
  point n + 1    the output memcpy

A buffer is live from the point that first writes it to the last point that reads it, both inclusive. Step
granularity is deliberately coarse: everything a step touches is live for the whole step, so a step's output never
shares bytes with its inputs or copies, and a GPU list that reads planes / tensors asynchronously (submit .. wait,
both inside the step) is covered without modelling the engine's timing. PERSISTENT buffers (zero-point padded GPU
input planes: borders are written once by gfx_conv_init and never again; LUT palettes) are live at every point,
including init.

Two buffers may share bytes iff they are in the same arena and their lifetimes are disjoint. Offsets are found by
greedy first-fit over a few deterministic orders (largest first, longest-lived first, ...), keeping the smallest arena;
an arena still above its live peak is then searched alone (best-fit placement, fixed-seed perturbed orders, then a
node-limited exact MILP) and only a strictly smaller layout replaces it; `check` re-verifies the result
independently. `live_peak` (the most bytes live at any one point) is the lower bound any allocator can reach; the
arena minus that is fragmentation.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

ALIGN = 32                     # every buffer starts on 32 B (RGBA planes need 8 B strides; caches/DAXI lines)
FOREVER = 1 << 30              # persistent buffers: [-1, FOREVER]


def aligned(n: int, a: int = ALIGN) -> int:
    return (int(n) + a - 1) // a * a


@dataclass
class Buf:
    name: str
    arena: str                 # "gpu" (engine-visible memory) / "cpu"
    size: int                  # bytes the code uses
    first: int                 # first point written (-1: init / persistent)
    last: int                  # last point read (FOREVER: persistent)
    kind: str = "tensor"       # tensor | copy | input | planes | acc | lut
    offset: int = -1
    ctype: str = "int8_t"
    note: str = ""
    align: int = ALIGN         # start and size granule (ESP32-P4 engine arena: 128 B cache lines, M22)

    @property
    def span(self) -> int:
        return aligned(self.size, self.align)

    @property
    def persistent(self) -> bool:
        return self.first < 0 or self.last >= FOREVER

    def overlaps_time(self, o: "Buf") -> bool:
        return self.first <= o.last and o.first <= self.last

    def overlaps_space(self, o: "Buf") -> bool:
        return self.offset < o.offset + o.span and o.offset < self.offset + self.span


def _first_fit(bufs: list[Buf]) -> dict[str, int]:
    top: dict[str, int] = {}
    placed: list[Buf] = []
    for b in bufs:
        busy = sorted((o.offset, o.offset + o.span) for o in placed
                      if o.arena == b.arena and o.overlaps_time(b))
        off, need = 0, b.span
        for lo, hi in busy:
            if off + need <= lo:
                break
            off = max(off, aligned(hi, b.align))
        b.offset = off
        placed.append(b)
        top[b.arena] = max(top.get(b.arena, 0), off + need)
    return top


# within each order, buffers with a coarser alignment go first (Apollo4 LUT palettes on 64 B in a 32 B arena),
# so they do not leave alignment gaps behind finer-aligned ones; boards with one alignment keep their layouts
ORDERS = {
    "persistent,size": lambda b: (not b.persistent, -b.align, -b.span, b.first, b.name),
    "size": lambda b: (-b.align, -b.span, b.first, b.name),
    "persistent,span*size": lambda b: (not b.persistent, -b.align, -(min(b.last, 10**6) - b.first + 1) * b.span,
                                       b.name),
    "first,size": lambda b: (b.first, -b.align, -b.span, b.name),
}


def _lifetime(b: Buf) -> int:
    return min(b.last, 10**6) - b.first + 1


# fragmentation search: when the ORDERS leave an arena above its live peak (e.g. YOLOv8n's FPN, long-lived
# skip tensors placed above short-lived buffers: RA8P1 DTCM 138,240 B for a 119,808 B peak), each such arena is
# searched further, alone (buffers of different arenas never interact):
#  1. the ORDERS with best-fit placement (each buffer takes the smallest gap that holds it, not the lowest), then up
#     to SEARCH_TRIALS orders whose size / size x lifetime keys are perturbed by a fixed-seed generator, stopping at
#     the live peak or after SEARCH_STALL trials without a gain;
#  2. if still above the live peak and the arena has at most EXACT_MAX_PAIRS time-overlapping pairs: the exact
#     problem as a MILP (offsets, one ordering binary per time-overlapping pair, minimise the arena) with HiGHS
#     under a deterministic node limit EXACT_NODES; the wall clock EXACT_SAFETY_S is only a safety net (a solve it
#     stops is discarded, so the result does not depend on machine speed unless that net is hit).
# A layout replaces the incumbent only when its arena is strictly smaller, so an arena never grows and a plan the
# ORDERS already pack keeps its layout byte for byte. Deterministic: depends only on the buffers (in name order).
SEARCH_TRIALS = 1024
SEARCH_STALL = 512
EXACT_MAX_PAIRS = 6000
EXACT_NODES = 2000
EXACT_SAFETY_S = 60.0
SEARCH_SEED = 0x7111


class _Arena:
    """One arena's buffers, indexed, with each buffer's time-overlapping neighbours precomputed (placement trials)."""

    def __init__(self, xs: list[Buf]):
        self.xs = sorted(xs, key=lambda b: b.name)
        n = len(self.xs)
        self.span = [b.span for b in self.xs]
        self.align = [b.align for b in self.xs]
        ev = sorted(range(n), key=lambda i: self.xs[i].first)
        self.nb = [[] for _ in range(n)]
        for k, i in enumerate(ev):                     # sweep by start: j overlaps i iff j starts before i ends
            bi = self.xs[i]
            for j in ev[k + 1:]:
                if self.xs[j].first > bi.last:
                    break
                self.nb[i].append(j)
                self.nb[j].append(i)

    def place(self, order: list[int], best_fit: bool) -> tuple[int, list[int]]:
        off = [-1] * len(self.xs)
        top = 0
        for i in order:
            need, al = self.span[i], self.align[i]
            busy = sorted((off[j], off[j] + self.span[j]) for j in self.nb[i] if off[j] >= 0)
            cur, at, gap = 0, None, None
            for lo, hi in busy:
                if cur + need <= lo:
                    if not best_fit:
                        at = cur
                        break
                    if gap is None or lo - cur < gap:
                        at, gap = cur, lo - cur
                cur = max(cur, aligned(hi, al))
            off[i] = cur if at is None else at
            top = max(top, off[i] + need)
        return top, off

    def search(self, top: int, lb: int) -> tuple[int, list[int] | None]:
        """Best layout found below `top` (the incumbent's arena), (top, None) if none is smaller."""
        best, best_off = top, None
        idx = range(len(self.xs))
        keys = [lambda i, k=k: k(self.xs[i]) for k in ORDERS.values()]
        for key in keys:                               # the ORDERS, best-fit placement
            t, off = self.place(sorted(idx, key=key), True)
            if t < best:
                best, best_off = t, off
        rng, stall = random.Random(SEARCH_SEED), 0
        for _ in range(SEARCH_TRIALS):
            if best <= lb or stall >= SEARCH_STALL:
                break
            u = [rng.random() for _ in idx]
            a = rng.choice((0.1, 0.3, 1.0))
            e = rng.choice((0.0, 0.25, 0.5))
            bf = rng.random() < 0.5
            order = sorted(idx, key=lambda i: (-self.align[i],
                                               -self.span[i] * _lifetime(self.xs[i]) ** e * (1 + a * u[i]), i))
            t, off = self.place(order, bf)
            stall += 1
            if t < best:
                best, best_off, stall = t, off, 0
        return best, best_off

    def exact(self, top: int, lb: int) -> tuple[int, list[int] | None]:
        """Smallest arena below `top` by MILP (node-limited HiGHS), (top, None) if none is found. Offsets in units of
        the finest alignment g: off_i = (align_i / g) y_i, y_i integer; arena H >= off_i + span_i; for every
        time-overlapping pair one binary z picks i below j (off_i + span_i <= off_j + M z) or j below i
        (off_j + span_j <= off_i + M (1 - z)), M = top - g; lb <= H <= top - g."""
        import numpy as np
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import coo_matrix
        n = len(self.xs)
        pairs = [(i, j) for i in range(n) for j in self.nb[i] if i < j]
        if not pairs or len(pairs) > EXACT_MAX_PAIRS:
            return top, None
        g = min(self.align)
        if any(a % g for a in self.align) or top % g or lb % g:
            return top, None
        k = [a // g for a in self.align]               # off_i = g * k_i * y_i
        sp = [s_ // g for s_ in self.span]
        U = top // g - 1                                # strictly smaller than the incumbent
        H = n
        nv = n + 1 + len(pairs)
        r, c, v, lo, hi = [], [], [], [], []
        row = 0
        for i in range(n):                             # k_i y_i + sp_i <= H
            r += [row, row]; c += [i, H]; v += [k[i], -1.0]; lo.append(-np.inf); hi.append(-sp[i]); row += 1
        for q, (i, j) in enumerate(pairs):
            z = n + 1 + q
            r += [row, row, row]; c += [i, j, z]; v += [k[i], -k[j], -U]; lo.append(-np.inf); hi.append(-sp[i])
            row += 1
            r += [row, row, row]; c += [j, i, z]; v += [k[j], -k[i], U]; lo.append(-np.inf); hi.append(U - sp[j])
            row += 1
        A_ = coo_matrix((v, (r, c)), shape=(row, nv)).tocsr()
        lb_v = np.zeros(nv)
        ub_v = np.ones(nv)
        for i in range(n):
            ub_v[i] = max(0, (U - sp[i]) // k[i])
        lb_v[H], ub_v[H] = lb // g, U
        if lb_v[H] > ub_v[H] or any(ub_v[i] < 0 for i in range(n)):
            return top, None
        cost = np.zeros(nv)
        cost[H] = 1.0
        res = milp(cost, constraints=[LinearConstraint(A_, np.array(lo), np.array(hi))], integrality=np.ones(nv),
                   bounds=Bounds(lb_v, ub_v), options={"node_limit": EXACT_NODES, "time_limit": EXACT_SAFETY_S,
                                                       "presolve": True, "mip_rel_gap": 0.0})
        if res.x is None or (res.status == 1 and "time" in str(res.message).lower()):
            return top, None                           # no solution, or stopped by the wall clock (not reproducible)
        off = [int(round(res.x[i])) * k[i] * g for i in range(n)]
        t = max(o + s_ for o, s_ in zip(off, self.span))
        if t >= top or any(o < 0 for o in off):
            return top, None
        for i, j in pairs:                             # never trust a solver tolerance: re-verify every pair
            if off[i] < off[j] + self.span[j] and off[j] < off[i] + self.span[i]:
                return top, None
        return t, off


def arena_lower_bound(xs: list[Buf]) -> int:
    """Most aligned bytes live at one point of these buffers (live_peak of one arena)."""
    pts = sorted({p for b in xs for p in (b.first, b.last) if 0 <= p < FOREVER} | {0})
    return max((sum(b.span for b in xs if b.first <= p <= b.last) for p in pts), default=0)


_CACHE: dict = {}             # assign() results by buffer list: a compile emits the same plan several times (fit
_CACHE_MAX = 256              # loop, accumulator pin, emit_c), and the search must not run again for it


def assign(bufs: list[Buf], search: bool = True) -> dict[str, int]:
    """Set every buffer's offset; returns arena -> bytes (multiple of the buffers' alignment). Best total of the ORDERS
    (ties: the first order); then (search) every arena still above its live peak is searched alone and takes a
    strictly smaller layout if one is found (_Arena.search, _Arena.exact). Deterministic."""
    key = (search, tuple(sorted((b.name, b.arena, b.size, b.first, b.last, b.kind, b.align) for b in bufs)))
    hit = _CACHE.get(key)
    if hit is None:
        hit = _assign([Buf(**{**b.__dict__}) for b in bufs], search)
        if len(_CACHE) >= _CACHE_MAX:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[key] = hit
    off, out = hit
    for b in bufs:
        b.offset = off[b.name]
    return dict(out)


def _assign(bufs: list[Buf], search: bool) -> tuple[dict[str, int], dict[str, int]]:
    best, best_top = None, None
    for key in ORDERS.values():
        trial = [Buf(**{**b.__dict__}) for b in bufs]
        top = _first_fit(sorted(trial, key=key))
        if best_top is None or sum(top.values()) < sum(best_top.values()):
            best, best_top = {b.name: b.offset for b in trial}, top
    for b in bufs:
        b.offset = best[b.name]
    out = {a: best_top.get(a, 0) for a in sorted({b.arena for b in bufs})}
    if search:
        for a in out:
            xs = [b for b in bufs if b.arena == a]
            lb = arena_lower_bound(xs)
            if out[a] <= lb:
                continue
            ar = _Arena(xs)
            t, off = ar.search(out[a], lb)
            if t > lb:
                t2, off2 = ar.exact(t, lb)
                if off2 is not None:
                    t, off = t2, off2
            if off is not None:
                for b, o in zip(ar.xs, off):
                    b.offset = o
                out[a] = t
    return {b.name: b.offset for b in bufs}, out


def check(bufs: list[Buf]) -> list[str]:
    """Independent check of an assignment: aligned, non-negative, and no two buffers share bytes while both live."""
    errs = []
    for b in bufs:
        if b.offset < 0 or b.offset % b.align:
            errs.append(f"{b.name}: offset {b.offset}")
        if b.first > b.last:
            errs.append(f"{b.name}: lifetime {b.first}..{b.last}")
    by = {}
    for b in bufs:
        by.setdefault(b.arena, []).append(b)
    for xs in by.values():
        xs = sorted(xs, key=lambda b: b.offset)
        for i, a in enumerate(xs):
            for c in xs[i + 1:]:
                if c.offset >= a.offset + a.span:
                    break
                if a.overlaps_time(c):
                    errs.append(f"{a.name} [{a.offset},+{a.size}) pts {a.first}..{a.last} overlaps {c.name} "
                                f"[{c.offset},+{c.size}) pts {c.first}..{c.last}")
    return errs


def points(bufs: list[Buf]) -> list[int]:
    return sorted({p for b in bufs for p in (b.first, b.last) if 0 <= p < FOREVER} | {0})


def live_at(bufs: list[Buf], p: int, arena: str | None = None) -> list[Buf]:
    return [b for b in bufs if b.first <= p <= b.last and (arena is None or b.arena == arena)]


def live_peak(bufs: list[Buf]) -> dict[str, tuple[int, int]]:
    """arena -> (most aligned bytes live at one point, that point): the lower bound for any allocator."""
    out = {}
    pts = points(bufs)
    for a in sorted({b.arena for b in bufs}):
        best = (0, 0)
        for p in pts:
            s = sum(b.span for b in live_at(bufs, p, a))
            if s > best[0]:
                best = (s, p)
        out[a] = best
    return out


@dataclass
class MemReport:
    """What one plan's generated code holds in each arena (bytes)."""
    arena: dict = field(default_factory=dict)          # allocated arena size (live-range allocator)
    no_reuse: dict = field(default_factory=dict)       # every buffer separately (the old emitter)
    live_peak: dict = field(default_factory=dict)      # lower bound: most bytes live at one point
    peak_point: dict = field(default_factory=dict)
    persistent: dict = field(default_factory=dict)     # planes + palettes (live all the time)
    list_bytes_model: float = 0.0                      # command-list bytes, cost model (conv_list_bytes etc.)
    list_heap_model: float = 0.0                       # their list-heap bytes as a gated plan's heap holds them
    lists: list = field(default_factory=list)          # recorded bytes per command list (cost model), creation order
    list_ops: list = field(default_factory=list)       # engine ops recorded per command list (same order)

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def report(bufs: list[Buf], arena: dict) -> MemReport:
    r = MemReport(arena=dict(arena))
    for a in sorted({b.arena for b in bufs}):
        xs = [b for b in bufs if b.arena == a]
        r.no_reuse[a] = sum(b.span for b in xs)
        r.persistent[a] = sum(b.span for b in xs if b.persistent)
    for a, (s, p) in live_peak(bufs).items():
        r.live_peak[a], r.peak_point[a] = s, p
    return r


def planner_peaks(problem, plan) -> dict:
    """The planner's own capacity accounting for one plan (gfxc.plan.timeline.mem_usage / residency): {"usage": per
    step {memory: bytes}, "peak": {memory: (bytes, step)}, "static": {memory: bytes}, "residency": [(key, memory,
    first step, last step, bytes)], "reserved": {memory: bytes}, "capacity": {memory: bytes}}. Usage = the chosen
    variants' static_bytes (GPU input planes, LUT palettes, command-list bytes) for the whole frame, plus step p's
    work_bytes (GPU accumulators) at p, plus every buffer of `residency` live at p: step outputs, graph inputs and
    copies into other memories, each rounded up to the board's mem_align (reserved bytes not included)."""
    from ..plan.timeline import _run_chain, _run_dag, mem_usage, residency, resolved
    tot, why, out_mem = (_run_chain if problem.edges is None else _run_dag)(problem, plan)
    if tot is None:
        raise ValueError(why)
    use = mem_usage(problem, plan, out_mem)
    static = {}
    for v in resolved(problem, plan):
        if v.memory is not None:
            static[v.memory] = static.get(v.memory, 0) + v.static_bytes
    peak = {}
    for m in sorted({k for u in use for k in u}):
        p = max(range(len(use)), key=lambda i: use[i].get(m, 0))
        peak[m] = (int(use[p].get(m, 0)), p)
    b = problem.board
    return {"usage": [{k: int(v) for k, v in u.items()} for u in use], "peak": peak,
            "static": {k: int(v) for k, v in static.items()},
            "residency": [tuple(r) for r in residency(problem, plan, out_mem)],
            "reserved": {k: int(v) for k, v in b.mem_reserved.items()},
            "capacity": {k: int(v) for k, v in b.mem_capacity.items()}}


# ---------------------------------------------------------------- NemaGFX heap (command lists), Apollo4 Plus
# From lib_nema_apollo4p_nemagfx.a (AmbiqSuite R4.3.0) disassembly: nema_cl_create() takes a 1024 B buffer from the
# graphics heap; a full list is extended by nema_extend_bound_cl with nema_cl_create_sized(1024) plus a 40 B list
# struct from nema_host_malloc, and the old chunk ends in a jump (two 8 B commands). tsi_malloc_pool rounds every
# request up to 16 B (min 16) and adds a 16 B block header; the pool itself takes 32 B; nema_hal.c allocates a
# 1024 B ring buffer. Bytes per recorded op: the cost table's record_bytes (profiler).
NEMA_CHUNK, NEMA_JUMP, NEMA_CL_STRUCT, NEMA_RING, TSI_HDR, TSI_POOL = 1024, 16, 40, 1024, 16, 32


def tsi_block(n: int) -> int:
    return TSI_HDR + max(16, (int(n) + 15) // 16 * 16)


def nema_list_heap(nbytes: float) -> int:
    """Graphics-heap bytes one expandable list of `nbytes` recorded bytes occupies (chunks + extension structs)."""
    chunks = max(1, -(-int(round(nbytes)) // (NEMA_CHUNK - NEMA_JUMP)))
    return chunks * tsi_block(NEMA_CHUNK) + (chunks - 1) * tsi_block(NEMA_CL_STRUCT)


def nema_heap(list_bytes: list[float]) -> int:
    """Graphics heap one plan needs: pool header + ring buffer + every recorded list (lists of one plan coexist)."""
    return TSI_POOL + tsi_block(NEMA_RING) + sum(nema_list_heap(b) for b in list_bytes)


# Heap size an image links (nema_hal.c tsi_buffer, VMEM_SIZE): the board harnesses' rule (boards/apollo4p/ /
# ranking_a2_1m/make_ranking_a2.py:99-129, HEAP_MARGIN / HEAP_SLACK: NemaGFX internals beyond lists + ring are not
# modelled) rounded up to 4 KB, and never below the board's default heap (the planner reserves that much).
NEMA_HEAP_MARGIN, NEMA_HEAP_SLACK, NEMA_VMEM_ALIGN = 1.10, 16384, 4096


def nema_vmem(list_bytes: list[float], default: int = 0) -> int:
    """VMEM bytes (NemaGFX graphics heap) an image needs to record lists of these recorded bytes: nema_heap x margin +
    slack, 4 KB aligned, at least `default` (the board descriptor's memory.<engine memory>.engine_heap_bytes)."""
    need = nema_heap(list_bytes) * NEMA_HEAP_MARGIN + NEMA_HEAP_SLACK
    return max(int(default), -(-int(need) // NEMA_VMEM_ALIGN) * NEMA_VMEM_ALIGN)


# ---------------------------------------------------------------- D/AVE display-list heap, RA8P1 (M28)
# gfx_dave.c records every list into d2_newrenderbuffer(1024, 1024): pages of 1024 display-list entries from the BSP
# heap (malloc; DRW_CFG_CUSTOM_MALLOC 0). Measured heap in use after each plan's init on the board
# (boards/renesas_ra8p1/ rank_*_96m_111[57].log, R lines heap_used): 4,992 B before the first
# list, 21,204 B per list of one page, 20,516 B per further page (MNIST CNN 1 / 2 lists: 26,196 / 47,400 B; CIFAR-10 CNN cpu_free
# 14 lists 322,364 B; vww2 cpu_free 18 lists 448,212 B; a1pool 4 lists 89,808 B). Entries per op: the pages those
# runs needed bound it to (1.597, 1.855] (vww2: lists of 641-650 ops took 2 pages, 546 one; CIFAR-10 CNN: 1,074 ops 2 pages,
# 552 one); the upper end is used [inferred, 3 runs].
DAVE_BASE, DAVE_LIST_FIRST, DAVE_PAGE, DAVE_PAGE_ENTRIES, DAVE_ENTRIES_PER_OP = 4992, 21204, 20516, 1024, 1.855


def dave_list_heap(ops: int) -> int:
    pages = max(1, -(-int(round(ops * DAVE_ENTRIES_PER_OP)) // DAVE_PAGE_ENTRIES))
    return DAVE_LIST_FIRST + (pages - 1) * DAVE_PAGE


def dave_heap(list_ops: list[int], default: int = 0) -> int:
    """BSP heap bytes the D/AVE lists of one plan need (model above) x NEMA_HEAP_MARGIN + slack, 4 KB aligned, at
    least `default` (the project's heap, BSP_CFG_HEAP_BYTES 256 KB, held in the descriptor's reserved bytes)."""
    if not list_ops:
        return int(default)
    need = (DAVE_BASE + sum(dave_list_heap(n) for n in list_ops)) * NEMA_HEAP_MARGIN + NEMA_HEAP_SLACK
    return max(int(default), -(-int(need) // NEMA_VMEM_ALIGN) * NEMA_VMEM_ALIGN)


def host_list_bytes(stats: dict, per_op: dict) -> list[float]:
    """Recorded bytes per list from the host backend's op classes (host main prints clK=fill,mac_full,mac_lean,lut,
    other) and bytes per op {fill, mac_full, mac_lean, lut, other}."""
    out = []
    for k in sorted((k for k in stats if k.startswith("cl") and k[2:].isdigit()), key=lambda k: int(k[2:])):
        f, mf, ml, lu, ot = map(int, stats[k].split(","))
        out.append(f * per_op["fill"] + mf * per_op["mac_full"] + ml * per_op["mac_lean"] + lu * per_op["lut"]
                   + ot * per_op["other"])
    return out
