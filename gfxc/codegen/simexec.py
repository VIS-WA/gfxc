"""Plan executor in simulation ("the gfxc.sim model" of a generated plan).

CPU steps run the op's numpy reference (bit-exact to the TFLite/CMSIS-NN integer kernels, flavor tflm). GPU conv
steps run the recipe program (gfxc.lower: pack, one P.blend mac per tap-table entry in table order, combine) on
the board's bit-exact engine simulator; the generated C uses the same ConvPlan tables and the runtime's identical
pack/combine, so the simulated values are the C values. GPU LUT steps run one P.lut on the tensor bytes viewed as an
L8 image, as the generated code records it; GPU PAD steps one P.fill + P.copy per sample on L8 views (pad_gpu); GPU
GPU SiLU steps (gpu_silu) one P.lut of the composed table over the
x bytes, and their elided LOGISTIC (silu_fused) produces no tensor (None: a step reading it would fail loudly); GPU
ABSDIFF steps the absdiff.satsub recipe program (offset bytes, two sat-subs and an add, lane-wise, so the engine view
shape does not change the values); GPU POOL steps the avgpool.bilinear_2to1 recipe program (4-channel u8 planes, one
2:1 bilinear resample per plane; the generated code stacks the planes of a chunk in one blit, H even, so no output
row mixes two planes). The leading axis is the sample axis. Variants gpu / gpu_batched / gpu_chained / gpu_inlut give
identical numbers (images are independent; the engine input pack moves the same bytes as the CPU pack); their
gamma = 1 twins <v>_g1 run the same recipe program on the gamma 1 tables (gfxc.lower GAMMA1_MODE).
"""
from __future__ import annotations

import numpy as np

from .. import ops, sim
from ..board import Board
from ..ir import NP_DTYPE, Graph
from ..lower import GAMMA1_MODE, engine_for, run_recipe
from ..reference import prepare
from ..board import UNIT_SEP
from .lower import StepInfo, is_g1, split_unit, unit_step


def l8_shape(nbytes: int, row: int) -> tuple[int, int]:
    """2-D L8 view (w, h) of a contiguous byte tensor: rows of `row` bytes if 8-byte aligned, else the largest
    multiple-of-8 divisor <= 1024 of the byte count rounded up to 8. w is always a multiple of 8 and w * h may exceed
    nbytes by up to 7 bytes; the LUT step's input and output buffers are allocated with that slack (emit.plan_buffers), the extra
    bytes are looked up and never read as tensor data."""
    if row % 8 == 0 and nbytes % row == 0 and row <= 1024:
        return row, nbytes // row
    n8 = -(-nbytes // 8) * 8
    for w in range(min(1024, n8) // 8 * 8, 7, -8):
        if n8 % w == 0:
            return w, n8 // w
    return n8, 1                                       # unreachable: 8 divides n8


def lut565_palette(table: np.ndarray) -> np.ndarray:
    """ESP32-P4 byte-output LUT palette (runtime gfx_ppa_lut565_entry): ARGB words with A 255, R 0,
    G[4:2] = T[7:5], B[7:3] = T[4:0], so the RGB565 output pixel's low byte is T."""
    t = np.asarray(table, np.int64) & 0xFF
    return 0xFF000000 | ((t >> 5) & 7) << 10 | (t & 31) << 3


def lut_gpu(table: np.ndarray, x: np.ndarray, eng, tr, out_dtype=np.int8, unpack: int = 0) -> np.ndarray:
    """The generated code's LUT pass over x's bytes as an L8 view. unpack 2 (ESP32-P4): the engine writes
    RGB565 pixels from the lut565_palette and the CPU takes their low bytes (gfx_ppa_lut_unpack)."""
    n = x.shape[0]
    flat = x.reshape(n, -1).view(np.uint8)
    nb = flat.shape[1]
    w, h = l8_shape(nb, x.shape[-1] * (x.shape[-2] if x.ndim >= 3 else 1))
    if w * h != nb:                                      # the view's slack bytes past the tensor (l8_shape)
        flat = np.concatenate([flat, np.zeros((n, w * h - nb), np.uint8)], 1)
    src = flat.reshape(n, h, w)                          # the generated code's L8 view
    if unpack == 2:
        px = eng.run({"prim": "P.lut", "src": [src], "dst": np.zeros(src.shape, np.uint16),
                      "params": {"palette": lut565_palette(table), "src_fmt": "L8", "dst_fmt": "RGB565"}}, trace=tr)
        out = (np.asarray(px) & 0xFF).astype(np.uint8)  # little-endian low byte of each pixel
    elif unpack:
        raise ValueError(f"lut_gpu: no unpack rule for {unpack} bytes per pixel")
    else:
        out = eng.run({"prim": "P.lut", "src": [src], "dst": np.zeros_like(src),
                       "params": {"table": table.astype(np.int64), "src_fmt": "L8", "dst_fmt": "L8"}}, trace=tr)
    out = out.reshape(n, -1)[:, :nb]
    return out.reshape(x.shape).view(out_dtype)      # the output tensor's type (uint8 LUT steps were int8)


PAD_BATCHED = True     # pad_gpu simulates all samples per call (the engines broadcast leading axes); False = per sample


def pad_gpu(s: StepInfo, g: Graph, x: np.ndarray, eng, tr) -> np.ndarray:
    """gpu_pad as the generated code records it: per sample an L8 image of the output rows (Wo*C bytes wide), P.fill
    with the pad byte, P.copy of the input rows (W*C bytes) into the interior rectangle; both in column strips of at
    most GPU_L8_MAX_W bytes (l8_strips)."""
    from .lower import gpu_pad_geometry, l8_strips
    (h, w, c, pt, pb, pl, pr, _, _), _ = gpu_pad_geometry(s.op, g)
    y = g.t(s.out)
    val = int(s.op.attrs.get("value", y.quant.zp if y.quant is not None else 0)) & 0xFF
    n = x.shape[0]
    src = np.ascontiguousarray(x).view(np.uint8).reshape(n, h, w * c)
    oh, ow = h + pt + pb, (w + pl + pr) * c
    if PAD_BATCHED:                  # the samples as the batch axis of each call (one call per strip, every sample)
        d = np.zeros((n, oh, ow), np.uint8)
        for o, sw in l8_strips(ow):
            d = eng.run({"prim": "P.fill", "src": [], "dst": d,
                         "params": {"value": val, "x": o, "y": 0, "w": sw, "h": oh, "dst_fmt": "L8"}}, trace=tr)
        for o, sw in l8_strips(w * c):
            d = eng.run({"prim": "P.copy", "src": [np.ascontiguousarray(src[:, :, o:o + sw])], "dst": d,
                         "params": {"x": pl * c + o, "y": pt, "w": sw, "h": h, "src_fmt": "L8", "dst_fmt": "L8"}},
                        trace=tr)
        return d.reshape((n,) + tuple(y.shape[1:])).view(x.dtype)
    out = []
    for i in range(n):
        d = np.zeros((oh, ow), np.uint8)
        for o, sw in l8_strips(ow):
            d = eng.run({"prim": "P.fill", "src": [], "dst": d,
                         "params": {"value": val, "x": o, "y": 0, "w": sw, "h": oh, "dst_fmt": "L8"}}, trace=tr)
        for o, sw in l8_strips(w * c):
            d = eng.run({"prim": "P.copy", "src": [np.ascontiguousarray(src[i][:, o:o + sw])], "dst": d,
                         "params": {"x": pl * c + o, "y": pt, "w": sw, "h": h, "src_fmt": "L8", "dst_fmt": "L8"}},
                        trace=tr)
        out.append(d)
    return np.stack(out).reshape((n,) + tuple(y.shape[1:])).view(x.dtype)


def run_variant(g: Graph, s: StepInfo, vname: str, board: Board, xs: list, eng, strict: bool,
                progs: dict | None = None) -> tuple:
    """-> (y, status) of one GPU variant on its activation inputs xs (s.ins order). progs: optional lowered-program
    cache (gfxc.lower.run_recipe) for repeated runs on one graph. A secondary engine unit's variant (L1,
    <name>@<unit>) runs on the unit's own step, descriptor view and simulator."""
    if UNIT_SEP in vname:
        us, b = unit_step(s, vname)
        ub = board.unit(split_unit(vname)[1])
        return run_variant(g, us, b, ub, xs, engine_for(ub, strict), strict, progs)
    v = next(v for v in s.variants if v.name == vname)
    x = xs[0]
    if v.engine != "cpu":                      # the emitted surfaces (one sample; lower() checks the compile batch)
        from .lower import engine_limits, limit_check      # must fit the board's engine
        why = limit_check(s, v, g, 1, engine_limits(board))
        if why:
            raise sim.LimitError(f"{s.op.name} {vname}: {why}")
    if v.impl == "absdiff":
        rec = next(r for r in ops.get(s.op.type).recipes if r.name == v.recipe)
        r = run_recipe(rec, s.op, g, board, list(xs), strict, eng, progs)
        return r.y.reshape((-1,) + tuple(g.t(s.out).shape[1:])), r.status
    if v.impl in ("conv", "pool", "maxpool"):  # gpu_inlut: same values as gpu (the engine pack only moves bytes)
        rec = next(r for r in ops.get(s.op.type).recipes if r.name == v.recipe)
        gm = GAMMA1_MODE if v.impl == "conv" and is_g1(vname) else None   # twin: the gamma 1 tables
        r = run_recipe(rec, s.op, g, board, [x], strict, eng, progs, gamma_mode=gm)
        return r.y.reshape((-1,) + tuple(g.t(s.out).shape[1:])), r.status
    if v.impl == "lerp":                       # ESP32-P4 option B: phase planes, blend-rule chains, combine
        from . import lerp as LP
        return LP.simulate(s.lerp, x), "measured"   # rules.ppa_srcover = the measured blend table
    if v.impl == "none":                       # silu_fused: no work, no output (only gpu_silu reads past it)
        return None, "measured"
    tr = sim.Trace()
    if v.impl == "blit":                       # crop / resize blits as the generated code records them
        from .preproc import simulate
        return simulate(s.blit, x, g.t(s.out).shape, eng, board.engine, tr, NP_DTYPE[g.t(s.out).dtype]), tr.status
    if v.impl == "pad":
        return pad_gpu(s, g, x, eng, tr), tr.status
    if s.lut_in is not None:                   # gpu_silu: the LUT reads x (s.lut_in), not the elided sigmoid
        x = xs[s.ins.index(s.lut_in)]
    return lut_gpu(s.table, x, eng, tr, NP_DTYPE[g.t(s.out).dtype], unpack=s.lut_unpack), tr.status


def run_plan(g: Graph, steps: list[StepInfo], choices: list[str], board: Board, feeds: np.ndarray,
             strict: bool = True, keep: bool = False):
    """choices[i] = variant name of step i; feeds: the input array (one graph input) or a list in g.inputs order.
    Returns (output, weakest simulator status[, all tensor values]); output is the array of the one graph output,
    or a list in g.outputs order when the graph has several."""
    prepare(g)
    eng = engine_for(board, strict)
    status = ["measured"]
    vals = {n: t.data for n, t in g.tensors.items() if t.is_const}
    feeds = feeds if isinstance(feeds, (list, tuple)) else [feeds]
    if len(feeds) != len(g.inputs):
        raise ValueError(f"{len(feeds)} feeds for {len(g.inputs)} graph inputs")
    vals.update(zip(g.inputs, feeds))
    for s, ch in zip(steps, choices):
        v = next(v for v in s.variants if v.name == ch)
        if v.impl == "cpu":
            xs = [vals[n] if n else None for n in s.op.inputs]
            vals[s.out] = ops.get(s.op.type).ref(s.op, g, xs)[0]
        else:
            vals[s.out], st = run_variant(g, s, ch, board, [vals[n] for n in s.ins], eng, strict)
            status.append(st)
    out = vals[g.outputs[0]] if len(g.outputs) == 1 else [vals[n] for n in g.outputs]
    st = sim.worst_status(status)
    return (out, st, vals) if keep else (out, st)


def step_error(g: Graph, s: StepInfo, vname: str, board: Board, ref_vals: dict, strict: bool = True) -> dict:
    """Simulate one GPU variant in isolation on the step's reference input (the gfxc.simcheck per-recipe check);
    error vs the reference output."""
    eng = engine_for(board, strict)
    y, st = run_variant(g, s, vname, board, [ref_vals[n] for n in s.ins], eng, strict)
    if y is None:                              # silu_fused: no output of its own (gpu_silu carries the values)
        return {"mean_abs_lsb": 0.0, "max_abs_lsb": 0, "mismatch_rate": 0.0, "status": st}
    d = np.abs(y.astype(np.int64) - ref_vals[s.out].astype(np.int64))
    return {"mean_abs_lsb": float(d.mean()), "max_abs_lsb": int(d.max()), "mismatch_rate": float((d > 0).mean()),
            "status": st}
