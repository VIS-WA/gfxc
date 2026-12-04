"""Recipe lowering: op + recipe + board -> a program of engine primitive calls (gfxc.sim contract,
) and host steps, executable on the per-board engine simulator.

A program is a list of steps over named buffers:
  {"prim": "P.blend", "params": {...}, "src": [names], "dst": name, "out": name}   engine call; result -> bufs[out]
  {"cpu": "label", "fn": callable(bufs)}                                            host step (pack, combine, ...)
Inputs are bound as bufs["in0"], bufs["in1"] (activation inputs, batch on axis 0); the program leaves the op output
(op dtype, NHWC) in bufs["y"]. Engine buffers carry the batch (and channel-group) as leading axes, which the
simulators broadcast; one call then stands for one draw per image and group on the board (`draws` counts both).

Value convention on the engine: 8-bit offset bytes u = x + 128 for int8 tensors (u = x for uint8), i.e. the runtime's
u8 = int8 ^ 0x80. Convolution and depthwise follow the C runtime exactly (compiler/runtime/src/gfx_layers.c): phase-plane
geometry (s*s phase planes per source plane, PH = ho-1+ceil(k/s), PW = (wo-1+ceil(k/s)) rounded up to even,
AW = wo rounded up to even), pack with the pad value 128 + zp_in, one MAC draw per (group, sign, source plane, tap)
with four lane coefficients, and the combine y = clamp(zp_out + ((bias + gmul*(P - N) + 2^(shift-1)) >> shift)).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Callable

import numpy as np

from . import sim
from .ir import NP_DTYPE, Graph, Op
from .ops.ml import _pair, finish, out_and_pad
from .quant import DTYPE_RANGE

I64 = np.int64
COMBINE_SHIFT = 8


class NotLowerable(Exception):
    """The recipe cannot be lowered for this op instance (reason in the message)."""


@dataclass
class Program:
    steps: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)
    fused: list = field(default_factory=list)   # [(i0, i1, fn)]: steps i0..i1-1 may run as fn (see execute)

    def prim(self, prim, params, src, dst, out=None, mult=1):
        self.steps.append({"prim": prim, "params": dict(params), "src": list(src), "dst": dst, "out": out or dst,
                           "mult": int(mult)})

    def cpu(self, label: str, fn: Callable):
        self.steps.append({"cpu": label, "fn": fn})

    @property
    def n_engine_calls(self):
        return sum(1 for s in self.steps if "prim" in s)


@dataclass
class RunResult:
    y: np.ndarray
    status: str                      # weakest evidence of the semantics used (gfxc.sim vocabulary)
    draws: int                       # engine draws per image (leading axes counted once per group/image... see doc)
    calls: int
    statuses: dict


def engine_for(board, strict: bool = True):
    """Simulator for a gfxc.board.Board, with the descriptor's multiply rule. A schema-1 board (several engines)
    and its unit views pick the simulator by the view's engine name, a one-engine board by the board name."""
    key = board.name if getattr(board, "unit_key", None) is None else board.engine
    if board.engine in ("ppa", "dma2d"):          # DMA2D (STM32N6 unit): the PPA blend model, its own rules
        return sim.get_engine(key, strict=strict, descriptor=ppa_descriptor(board))
    rr = board.value("caps.blend.mul_const.rule")
    desc = {"rounding_rule": rr} if rr else None
    return sim.get_engine(key, strict=strict, descriptor=desc)


STATUS_WORD = {"M": "measured", "D": "documented", "I": "inferred", "U": "unmeasured"}


def ppa_descriptor(board) -> dict:
    """ESP32-P4 PPA simulator parameters from the board descriptor (gfxc.sim.ppa): revision, lerp / resample rules
    with their evidence status, colour-key inclusivity, RGB565 expansion."""
    d = {"engine": {"name": "ppa"}, "rev": board.value("engine.rev")}
    for key, name in (("caps.blend.lerp.rule", "lerp"), ("caps.resample.rule", "resample")):
        f = board.get(key)
        if f is not None and f.value:
            d[f"{name}_rule"] = f.value
            d[f"{name}_status"] = STATUS_WORD.get(f.status, "unmeasured")
    f = board.get("caps.format.rgb565_read")
    if f is not None and f.value:
        d["rgb565_expand"] = "replicate" if f.value == "bit_replicate" else str(f.value)
        d["rgb565_status"] = STATUS_WORD.get(f.status, "unmeasured")
    return d


def backend_call(engine, prim: str, params: dict, srcs: list, dst):
    """Engine-specific realisation of an engine-neutral call, as the C runtime backends do (gfx_hal.h ops).
    D/AVE has no measured colour fill: gfx_fill in runtime/dave/gfx_dave.c is a texop blend with c1 = c2 = value
    over the destination as its own texture, so P.fill is lowered the same way here."""
    if engine.name == "dave2d" and prim == "P.fill" and "blend" not in params:
        v = params.get("value", params.get("color"))
        q = {k: x for k, x in params.items() if k not in ("value", "color", "color_word", "value_word")}
        q.update(texop="blend", p1=v, p2=v, blend=("one", "zero"))
        q.setdefault("src_fmt", q.get("dst_fmt", "native32"))
        return "P.blend", q, [dst]
    return prim, params, srcs


FUSED = True          # execute() runs fused blocks (Program.fused) on engines that support them; False = draw by draw


def execute(prog: Program, engine, inputs: list[np.ndarray], strict: bool = True, fused: bool | None = None) -> RunResult:
    """Run a program on an engine simulator. A fused block (i0, i1, fn) of prog.fused stands for steps i0..i1-1:
    fn(engine, bufs, strict) runs them at once and returns (trace of one draw, number of draws, sum of mult) with
    every draw of the block having that trace, or None (engine cannot: the steps run one by one). Results, status,
    draws, calls and statuses equal the draw-by-draw run (tests/test_sim_fused.py)."""
    bufs: dict = {f"in{i}": x for i, x in enumerate(inputs)}
    statuses: dict = {}
    draws = calls = 0
    worst = []
    blocks = {b[0]: b for b in prog.fused} if (FUSED if fused is None else fused) else {}
    i, steps = 0, prog.steps
    while i < len(steps):
        blk = blocks.get(i)
        if blk is not None:
            res = blk[2](engine, bufs, strict)
            if res is not None:
                tr, n, mult = res
                calls += n
                draws += tr.draws * mult
                worst.append(tr.status)
                for e in tr.entries:
                    statuses.setdefault(e.semantic.status, set()).add(e.semantic.id)
                i = blk[1]
                continue
        st = steps[i]
        i += 1
        if "cpu" in st:
            st["fn"](bufs)
            continue
        prim, params, srcs = backend_call(engine, st["prim"], st["params"], [bufs[n] for n in st["src"]],
                                          bufs[st["dst"]])
        call = {"prim": prim, "params": params, "src": srcs, "dst": bufs[st["dst"]]}
        out, tr = engine.run_traced(call, strict=strict)
        bufs[st["out"]] = out
        calls += 1
        draws += tr.draws * st["mult"]
        worst.append(tr.status)
        for e in tr.entries:
            statuses.setdefault(e.semantic.status, set()).add(e.semantic.id)
    return RunResult(bufs["y"], sim.worst_status(worst), draws, calls, statuses)


# ================================================================ value helpers
def to_u8(x, dtype: str):
    x = np.asarray(x)
    if dtype == "int8":
        return (x.astype(I64) + 128).astype(np.uint8)
    if dtype == "uint8":
        return x.astype(np.uint8)
    raise NotLowerable(f"engine path needs 8-bit tensors, got {dtype}")


def from_u8(u, dtype: str):
    u = np.asarray(u).astype(I64)
    if dtype == "int8":
        return (u - 128).astype(np.int8)
    return u.astype(np.uint8)


def pack32(u: np.ndarray, maxw: int = 1024):
    """[N, ...] bytes -> (N, R, Wd, 4) uint8 planes (4 consecutive bytes per pixel, zero padded)."""
    n = u.shape[0]
    flat = u.reshape(n, -1)
    tot = flat.shape[1]
    px = -(-tot // 4)
    wd = min(px, maxw)
    rows = -(-px // wd)
    out = np.zeros((n, rows * wd * 4), np.uint8)
    out[:, :tot] = flat
    return out.reshape(n, rows, wd, 4)


def pack8(u: np.ndarray, maxw: int = 1024):
    """[N, ...] bytes -> (N, R, Wd) uint8 plane, Wd <= maxw (zero padded)."""
    n = u.shape[0]
    flat = u.reshape(n, -1)
    tot = flat.shape[1]
    wd = min(tot, maxw)
    rows = -(-tot // wd)
    out = np.zeros((n, rows * wd), np.uint8)
    out[:, :tot] = flat
    return out.reshape(n, rows, wd)


def unpack32(p: np.ndarray, shape: tuple):
    n = p.shape[0]
    tot = int(np.prod(shape[1:]))
    return p.reshape(n, -1)[:, :tot].reshape((n,) + tuple(shape[1:]))


def planes_c4(u: np.ndarray):
    """[N, H, W, C] -> (N, G, H, W, 4): channel 4g+j in lane j (zero padded)."""
    n, h, w, c = u.shape
    G = -(-c // 4)
    out = np.zeros((n, h, w, 4 * G), np.uint8)
    out[..., :c] = u
    return out.reshape(n, h, w, G, 4).transpose(0, 3, 1, 2, 4).copy(), G


def unplanes_c4(p: np.ndarray, c: int):
    n, G, h, w, _ = p.shape
    return p.transpose(0, 2, 3, 1, 4).reshape(n, h, w, 4 * G)[..., :c]


def _act_ins(op: Op, g: Graph):
    return [g.t(n) for n in op.inputs if n and not g.t(n).is_const]


def _lanes(word: int):
    return [(int(word) >> (8 * j)) & 255 for j in range(4)]


def _mul_rule(board):
    r = board.value("caps.blend.mul_const.rule")
    if r in ("shr8_cplus1", "nema_c1_shr8"):
        return "nema"
    if r in ("floor_div255", "dave_floor255"):
        return "dave"
    raise NotLowerable(f"board {board.name} has no constant multiply rule ({r!r})")


def coef_for(ratio: Fraction, rule: str) -> int:
    """Engine coefficient byte approximating multiplication by `ratio` (0 <= ratio <= 1); -1 = skip (zero)."""
    if rule == "nema":                                   # (x*(c+1))>>8: k = c+1 in 1..256
        k = int(np.floor(ratio * 256 + Fraction(1, 2)))
        return min(k, 256) - 1 if k > 0 else -1
    c = int(np.floor(ratio * 255 + Fraction(1, 2)))      # floor(x*c/255): c in 1..255
    return min(c, 255) if c > 0 else -1


def mac_max(c: int, rule: str) -> int:
    """the largest accumulator increment one MAC with coefficient byte c can add (input byte 255): NEMA
    (255 (c+1)) >> 8, D/AVE floor(255 c / 255); both equal c for c in 0..255. -1 (skipped) adds 0."""
    if c < 0:
        return 0
    return (255 * (c + 1)) >> 8 if rule == "nema" else (255 * c) // 255


def nosat_fit(coef_o: np.ndarray, cand: list, rule: str) -> int:
    """make a no-saturation channel's rounded coefficients keep their claim. Rounding each M|w|/gamma to a
    byte (coef_for) can raise the P or N sum of per-tap maximum increments (mac_max, input byte 255 on every tap of
    that sign) past 255, where the engine's min(255, acc + term) would clip. Per sign, while the sum exceeds 255,
    lower by 1 the largest coefficient; ties go to the tap whose coefficient was rounded up the most (largest
    c - r on the rule's scale), then to the first tap in (src, ky, kx) order. A D/AVE coefficient lowered to 0 becomes
    -1 (skipped, as coef_for would give). NEMA never needs it: c = round(256 r) - 1 sums to at most
    256 + n/2 - n <= 255 for n >= 2 taps with sum r <= 1; D/AVE c = round(255 r) can exceed 255 by up to n/2.
    coef_o [src, kh, kw] (the channel's coefficients, edited in place); cand [(idx, w, r)] its nonzero taps.
    Returns the number of unit decrements made."""
    scale = 256 if rule == "nema" else 255
    n_dec = 0
    for neg in (False, True):
        taps = [(idx, r) for idx, wv, r in cand if (wv < 0) == neg]
        tot = sum(mac_max(int(coef_o[idx]), rule) for idx, _ in taps)
        while tot > 255:
            def key(t):
                i, (idx, r) = t
                c = int(coef_o[idx])
                return (-c, -(Fraction(c + (rule == "nema"), scale) - r), i)
            _, (idx, _) = min(enumerate(taps), key=key)
            c = int(coef_o[idx])
            nc = c - 1
            if nc == 0 and rule != "nema":
                nc = -1
            tot += mac_max(nc, rule) - mac_max(c, rule)
            coef_o[idx] = nc
            n_dec += 1
    return n_dec


def rnd_half_up(v: Fraction) -> int:
    return int(np.floor(v + Fraction(1, 2)))


# ================================================================ convolution (runtime-compatible)
@dataclass
class ConvPlan:
    kind: str            # conv | dw
    kh: int
    kw: int
    s: int
    pt: int
    pl: int
    h: int
    w: int
    cin: int
    ho: int
    wo: int
    cout: int
    mult: int
    zp_in: int
    zp_out: int
    act_min: int
    act_max: int
    shift: int
    bias: np.ndarray     # [cout] Q(shift), without zp_out
    gmul: np.ndarray     # [cout] Q(shift)
    taps: np.ndarray     # [n, 6] (g, src, ky, kx, neg, coef word)

    @property
    def G(self):
        return -(-self.cout // 4)

    @property
    def nsrc(self):
        return self.cin if self.kind == "conv" else (1 if self.cin == 1 else self.G)

    @property
    def PH(self):
        return self.ho - 1 + -(-self.kh // self.s)

    @property
    def PW(self):
        return (self.wo - 1 + -(-self.kw // self.s) + 1) & ~1

    @property
    def AW(self):
        return (self.wo + 1) & ~1


GAMMA_MODES = ("ge1", "nosat", "min", "input")
DEFAULT_GAMMA_MODE = "input"         # "min" on sparse inputs; dense ones: attrs[GAMMA_DENSE_ATTR], else "nosat"
GAMMA_DENSE_ATTR = "gamma_dense"     # "min" | "nosat", the dense-input gamma chosen on the calibration data
GAMMA1_MODE = "ge1"                  # the hand-written code's gamma = 1 coefficients (p1_sim.py gpu_coefs with
                                     # gamma 1, p1w1.c) wherever max M|w| <= 1; best-effort variant <name>_g1
FLOOR_BIAS_MODES = ("half", "floor", "expect", "none")
DEFAULT_FLOOR_BIAS_MODE = "expect"   # expected engine error per tap from the input's byte statistics
# ops whose output bytes come from their input bytes without new arithmetic sign (data movement, pooling,
# resampling, requantisation, pixel conversion); conv_input_class looks through them to the op that made the values
INPUT_CLASS_PASS = frozenset({"PAD", "MIRROR_PAD", "RESHAPE", "STRIDED_SLICE", "TRANSPOSE", "CONCATENATION",
                              "RESIZE_BILINEAR", "RESIZE_NEAREST_NEIGHBOR", "MAX_POOL_2D", "AVERAGE_POOL_2D", "MEAN",
                              "QUANTIZE", "COLOR_CONVERT", "RGB565_UNPACK"})
IN_HIST_ATTR = "in_hist"             # [cin, 256] int64 counts of the input's offset bytes u (calibration set)


def conv_input_class(op: Op, g: Graph) -> str:
    """'sparse' when the conv input is the non-negative output of an activation: its zero point is the byte
    minimum (u = 128 + zp_in = 0, so real 0 is the smallest code: ReLU / ReLU6 or any clamp at zero) and the values
    were computed by an op of the graph (looking through INPUT_CLASS_PASS ops), not a graph input such as image
    pixels, which are non-negative but dense. 'dense' otherwise (zero-centred activations, model inputs). Sparse
    inputs keep most offset bytes small or 0, so the P / N accumulators rarely saturate with the "min" gamma and a
    zero byte loses nothing to the engine's floor; dense inputs sit near u = 128, where "min" saturates."""
    if 128 + int(op.attrs["in_zp"]) != 0:
        return "dense"
    todo, seen = [op.inputs[0]], set()
    while todo:
        t = todo.pop()
        if t in seen:
            continue
        seen.add(t)
        p = g.producer(t)
        if p is None:                       # graph input (or a constant): data, not an activation
            return "dense"
        if p.type in INPUT_CLASS_PASS:
            todo += [n for n in p.inputs if n and not g.t(n).is_const]
    return "sparse"


def trunc_table(rule: str) -> tuple[np.ndarray, int]:
    """(L, den) with L[c, u] / den = the accumulator LSB the engine's MAC floor drops for byte u and
    coefficient byte c: NEMA (u (c+1)) >> 8 drops (u (c+1)) mod 256 / 256, D/AVE floor(u c / 255) drops
    (u c) mod 255 / 255. Integer table, so the expected loss below is an exact fraction."""
    u = np.arange(256, dtype=I64)
    c = np.arange(256, dtype=I64)[:, None]
    if rule == "nema":
        return (u * (c + 1)) % 256, 256
    return (u * c) % 255, 255


def tap_stats(P_geom: tuple, rule: str, hist: np.ndarray | None, cls: str, off: int):
    """expected input statistics per tap -> fn(src, ky, kx, c) -> (E[floor loss], E[u]) as Fractions, the
    floor loss in accumulator LSB (trunc_table) for coefficient byte c, u the offset byte the tap reads.
    hist [nsrc, 256] counts of the input bytes (calibration set) or None: then a dense input's bytes are taken as
    uniform for the floor (about 1/2 LSB per tap, the old correction) with mean off (zero-centred values), and a
    sparse input's as all 0 (no loss, no mean: most post-activation bytes are 0 or small). Taps that read
    the zero-point padding see u = off = 128 + zp_in, weighted by the share of output positions where that tap lands
    in the padding (from the geometry, so it is exact)."""
    kh, kw, s, pt, pl, H, W, ho, wo = P_geom
    L, den = trunc_table(rule)
    if hist is not None:
        hs = hist.astype(I64)
        tot = hs.sum(1)
        num = hs @ L.T                                      # [nsrc, 256 coefficients] summed loss numerators
        usum = hs @ np.arange(256, dtype=I64)
    ry = np.arange(ho) * s - pt
    rx = np.arange(wo) * s - pl
    cache = {}

    def fn(src, ky, kx, c):
        key = (src, ky, kx, c)
        if key in cache:
            return cache[key]
        ny = int(((ry + ky >= 0) & (ry + ky < H)).sum())
        nx = int(((rx + kx >= 0) & (rx + kx < W)).sum())
        inside = Fraction(ny * nx, ho * wo)
        if hist is not None and tot[src] > 0:
            e_in = Fraction(int(num[src, c]), int(tot[src]) * den)
            u_in = Fraction(int(usum[src]), int(tot[src]))
        elif cls == "dense":
            e_in = Fraction(int(L[c].sum()), 256 * den)
            u_in = Fraction(off)
        else:
            e_in = u_in = Fraction(0)
        v = (inside * e_in + (1 - inside) * Fraction(int(L[c, off]), den), inside * u_in + (1 - inside) * off)
        cache[key] = v
        return v
    return fn


def conv_plan(op: Op, g: Graph, rule: str, gamma_mode: str | None = None, floor_bias: str | None = None) -> ConvPlan:
    """Coefficients, bias and gmul for a TFLite-semantics conv/depthwise on an engine rule ('nema' | 'dave').
    Per output channel gamma (gmul = ceil(256*gamma)) by gamma_mode: "ge1" = max(1, max_t M|w|); "nosat" =
    max(sum of positive M|w|, sum of negative M|w|), so P and N can never saturate; "min" = the smaller
    of the two (no-saturation gamma where it is below the ge1 one); "input" (default) = "min" for a sparse
    input (conv_input_class: its bytes are mostly 0 or small, so "min" does not saturate) and, for a dense one, the
    mode in attrs[GAMMA_DENSE_ATTR] (gfxc.pipeline.choose_dense_gamma: whichever of "min" / "nosat" has the smaller
    error on the calibration data) else "nosat"; every coefficient fits one byte; wherever the no-saturation gamma
    is used ("nosat", and "min" where it picks it) the rounded coefficients are lowered by nosat_fit until each
    sign's sum of per-tap maximum increments is <= 255, so the claim holds bit-exactly;
    coefficient = round(M|w|/gamma) on the rule's scale; bias = round(256 M (b - (128+zp_in) sum w)) plus a
    correction gamma * (expected P deficit - expected N deficit) by floor_bias: "half" = 1/2 accumulator LSB per
    used tap and sign (runtime/tools/gen_vectors.py dave_build, before); "floor" = the expected engine floor
    of each tap (tap_stats); "expect" (default) = the expected difference between the exact product u r and
    the engine's floor(u c) per tap: its floor plus its coefficient's rounding (and a skipped tap's u r) at the tap's
    mean byte, so the combine is unbiased on the calibration data; "none" = no correction. The byte statistics come
    from the op's calibration histogram attrs[IN_HIST_ATTR] (gfxc.pipeline.conv_input_stats, set by best-effort
    compiles); without one, dense inputs are taken as uniform bytes with mean 128 + zp_in and sparse ones as all 0.
    The op attributes gamma_mode / floor_bias override the defaults (the arguments override both)."""
    a = op.attrs
    x, wt, y = g.t(op.inputs[0]), g.t(op.inputs[1]), g.t(op.outputs[0])
    sh, sw = _pair(a.get("stride", 1))
    dh, dw = _pair(a.get("dilation", 1))
    if sh != sw:
        raise NotLowerable(f"non-square stride {(sh, sw)}")
    if (dh, dw) != (1, 1):
        raise NotLowerable("dilation > 1")
    if a.get("rounding", "double") != "double":
        raise NotLowerable("single-rounding requant")
    w = wt.data.astype(I64)
    _, H, W, cin = x.shape
    if op.type in ("DEPTHWISE_CONV_2D", "FIR"):
        kind, (_, kh, kw, co) = "dw", w.shape
        mult = int(a.get("depth_multiplier", co // cin))
        wk = w[0].transpose(2, 0, 1)[:, None]               # [co, 1, kh, kw]
    else:
        kind, (co, kh, kw, ci) = "conv", w.shape
        mult = 1
        if ci != cin:
            raise NotLowerable("grouped convolution")
        wk = w.transpose(0, 3, 1, 2)                        # [co, ci, kh, kw]
    wz = a.get("w_zp", 0)
    if wz:
        raise NotLowerable("non-zero weight zero point")
    ho, pt, _ = out_and_pad(H, kh, sh, 1, a.get("padding", "SAME"))
    wo, pl, _ = out_and_pad(W, kw, sw, 1, a.get("padding", "SAME"))
    b = g.t(op.inputs[2]).data.astype(I64) if len(op.inputs) > 2 and op.inputs[2] else np.zeros(co, I64)
    off = 128 + int(a["in_zp"])
    m0 = np.broadcast_to(np.asarray(a["m0"], I64), (co,))
    shf = np.broadcast_to(np.asarray(a["shift"], I64), (co,))
    G = -(-co // 4)
    coef = np.full(wk.shape, -1, I64)
    bias = np.zeros(co, I64)
    gmul = np.zeros(co, I64)
    mode = gamma_mode or a.get("gamma_mode") or DEFAULT_GAMMA_MODE
    fbm = floor_bias or a.get("floor_bias") or DEFAULT_FLOOR_BIAS_MODE
    if mode not in GAMMA_MODES:
        raise ValueError(f"gamma_mode {mode!r} not in {GAMMA_MODES}")
    if fbm not in FLOOR_BIAS_MODES:
        raise ValueError(f"floor_bias {fbm!r} not in {FLOOR_BIAS_MODES}")
    cls = conv_input_class(op, g) if mode == "input" or fbm in ("floor", "expect") else None
    if mode == "input":
        mode = "min" if cls == "sparse" else (a.get(GAMMA_DENSE_ATTR) or "nosat")
        if mode not in ("min", "nosat"):
            raise ValueError(f"{GAMMA_DENSE_ATTR} {mode!r} not in ('min', 'nosat')")
    stats = None
    if fbm in ("floor", "expect"):
        hist = a.get(IN_HIST_ATTR)
        if hist is not None and np.shape(hist) != (cin, 256):
            hist = None
        stats = tap_stats((kh, kw, sh, pt, pl, H, W, ho, wo), rule, hist, cls, off)
    for o in range(co):
        M = Fraction(int(m0[o]), 1 << (31 - int(shf[o]))) if shf[o] <= 31 else Fraction(int(m0[o]) << int(shf[o] - 31))
        wo_ = wk[o]
        g_ge1 = max(Fraction(1), M * int(np.abs(wo_).max()))                 # max(1, max M|w|)
        g_nosat = max(M * int(wo_[wo_ > 0].sum()), M * int(-wo_[wo_ < 0].sum()),  # P, N <= 255 for any input
                      Fraction(1, 1 << COMBINE_SHIFT))
        if mode == "ge1":
            gam = g_ge1
        elif mode == "nosat":
            gam = g_nosat
        elif mode == "min":                                # no-saturation gamma where it is below the ge1 one
            gam = min(g_ge1, g_nosat)
        gm = max(1, int(np.ceil(gam * (1 << COMBINE_SHIFT))))
        gmul[o] = gm
        gamma = Fraction(gm, 1 << COMBINE_SHIFT)
        npos = nneg = 0
        lp = Fraction(0)                                   # expected P loss - N loss (accumulator LSB)
        cand = []                                          # (idx, wv, r) of the channel's nonzero taps
        for idx in np.ndindex(wk.shape[1:]):
            wv = int(wk[(o,) + idx])
            if wv == 0:
                continue
            r = M * abs(wv) / gamma
            coef[(o,) + idx] = coef_for(r, rule)
            cand.append((idx, wv, r))
        if gam == g_nosat:                                 # the no-saturation claim holds after rounding
            nosat_fit(coef[o], cand, rule)
        for idx, wv, r in cand:
            c = int(coef[(o,) + idx])
            if c >= 0:
                npos += wv > 0
                nneg += wv < 0
            if stats is not None and (c >= 0 or fbm == "expect"):
                src = idx[0] if kind == "conv" else (0 if cin == 1 else o // mult)
                e, eu = stats(src, idx[1], idx[2], max(c, 0))
                if c < 0:                                  # skipped tap: the engine adds 0 for u r
                    e = eu * r
                elif fbm == "expect":                      # + the coefficient's rounding at the tap's mean byte
                    e += eu * (r - (Fraction(c + 1, 256) if rule == "nema" else Fraction(c, 255)))
                lp += e if wv > 0 else -e
        const = M * (int(b[o]) - off * int(wk[o].sum())) * (1 << COMBINE_SHIFT)
        if fbm == "half":
            corr = rnd_half_up(Fraction(gm * (npos - nneg), 2))
        elif fbm in ("floor", "expect"):
            corr = rnd_half_up(gm * lp)
        else:
            corr = 0
        bias[o] = rnd_half_up(const) + corr
    taps = []
    for gg in range(G):
        for neg in (0, 1):
            for src in range(wk.shape[1]):
                for ky in range(kh):
                    for kx in range(kw):
                        cw, used = 0, False
                        for j in range(4):
                            o = 4 * gg + j
                            if o >= co or coef[o, src, ky, kx] < 0:
                                continue
                            if (wk[o, src, ky, kx] < 0) != bool(neg):
                                continue
                            cw |= int(coef[o, src, ky, kx]) << (8 * j)
                            used = True
                        if used:
                            s = src if kind == "conv" else (0 if cin == 1 else gg)
                            taps.append((gg, s, ky, kx, neg, cw))
    return ConvPlan(kind, kh, kw, sh, pt, pl, H, W, cin, ho, wo, co, mult, int(a["in_zp"]), int(a["out_zp"]),
                    int(a["act_min"]), int(a["act_max"]), COMBINE_SHIFT, bias, gmul,
                    np.array(taps, I64).reshape(-1, 6))


def conv_pack(P: ConvPlan, u: np.ndarray) -> np.ndarray:
    """u [N,h,w,cin] offset bytes -> planes (N, nsrc, s*s, PH, PW, 4) uint8 (gfx_conv_pack)."""
    n = u.shape[0]
    s, PH, PW = P.s, P.PH, P.PW
    HP, WP = (P.ho - 1) * s + P.kh, (P.wo - 1) * s + P.kw
    pad = 128 + P.zp_in
    if P.kind == "conv" or P.cin == 1:
        src = np.repeat(u[..., None], 4, axis=-1) if P.kind == "conv" else np.repeat(u[..., :1, None], 4, axis=-1)
        src = src.transpose(0, 3, 1, 2, 4)                                  # (N, nsrc, h, w, 4)
    else:
        G = P.G
        ch = np.minimum(np.arange(4 * G) // P.mult, P.cin - 1)
        valid = np.arange(4 * G) < P.cout
        v = np.where(valid, u[..., ch], pad)                               # (N, h, w, 4G)
        src = v.reshape(n, P.h, P.w, G, 4).transpose(0, 3, 1, 2, 4)
    ns = src.shape[1]
    big = np.full((n, ns, s * PH + s, s * PW + s, 4), pad, np.uint8)
    hh, ww = min(P.h, HP - P.pt), min(P.w, WP - P.pl)
    big[:, :, P.pt:P.pt + hh, P.pl:P.pl + ww] = src[:, :, :hh, :ww]
    planes = np.empty((n, ns, s * s, PH, PW, 4), np.uint8)
    for py in range(s):
        for px in range(s):
            planes[:, :, py * s + px] = big[:, :, py::s, px::s][:, :, :PH, :PW]
    return planes


def conv_combine(P: ConvPlan, acc: np.ndarray) -> np.ndarray:
    """acc (N, G, 2, ho, AW, 4) -> int8 [N, ho, wo, cout] (gfx_conv_combine)."""
    d = acc[:, :, 0].astype(I64) - acc[:, :, 1].astype(I64)               # (N, G, ho, AW, 4)
    d = d[..., :P.wo, :].transpose(0, 2, 3, 1, 4).reshape(acc.shape[0], P.ho, P.wo, 4 * P.G)[..., :P.cout]
    rnd = (1 << P.shift) >> 1
    v = P.zp_out + ((P.bias + P.gmul * d + rnd) >> P.shift)
    return np.clip(v, P.act_min, P.act_max).astype(np.int8)


def conv_program(P: ConvPlan, in_dtype: str, in_lut=None, max_rows: int | None = None) -> Program:
    """max_rows: the engine's rows per draw (gfxc.codegen.lower engine_limits); the
    accumulator clears and MAC draws are recorded in row bands of at most max_rows output rows, as the runtime does
    (runtime/src/gfx_layers.c conv_init: gfx_max_rows bands). Values do not depend on the banding (every draw is
    per pixel); only the engine's surface limits and the draw count see it. None = one band."""
    prog = Program(meta={"plan": P})
    mr = P.ho if not max_rows or max_rows >= P.ho else int(max_rows)
    bands = [(r0, min(mr, P.ho - r0)) for r0 in range(0, P.ho, mr)]

    def pack(b):
        u = in_lut[b["in0"]].astype(np.uint8) if in_lut is not None else to_u8(b["in0"], in_dtype)
        b["planes"] = conv_pack(P, u)
        b["acc"] = np.zeros((u.shape[0], P.G, 2, P.ho, P.AW, 4), np.uint8)
        for gg in range(P.G):
            for neg in (0, 1):
                b[f"acc{gg}{neg}"] = b["acc"][:, gg, neg]
        for si in range(P.nsrc):
            for ph in range(P.s * P.s):
                b[f"pl{si}_{ph}"] = b["planes"][:, si, ph]
    prog.cpu("pack", pack)
    for gg in range(P.G):
        for neg in (0, 1):
            if len(bands) == 1:
                prog.prim("P.fill", {"value": 0, "dst_fmt": "native32"}, [], f"acc{gg}{neg}")
            else:
                for r0, n in bands:
                    prog.prim("P.fill", {"value": 0, "dst_fmt": "native32", "y": r0, "h": n}, [], f"acc{gg}{neg}")
    s = P.s
    i0 = len(prog.steps)
    for gg, src, ky, kx, neg, cw in P.taps:
        ph = (ky % s) * s + kx % s
        for r0, n in bands:
            q = {"mode": "mac", "const": _lanes(cw), "offset": (int(ky // s) + r0, int(kx // s)), "w": P.wo, "h": n,
                 "dst_fmt": "native32", "src_fmt": "native32"}
            if len(bands) > 1:
                q["y"] = r0
            prog.prim("P.blend", q, [f"pl{src}_{ph}"], f"acc{gg}{neg}")
    if len(P.taps):
        blend_steps = prog.steps[i0:]
        prog.fused.append((i0, len(prog.steps), lambda eng, b, strict: conv_mac_fused(P, blend_steps, eng, b, strict)))

    def combine(b):
        acc = np.stack([np.stack([b[f"acc{gg}{neg}"] for neg in (0, 1)], 1) for gg in range(P.G)], 1)
        b["y"] = conv_combine(P, acc)
    prog.cpu("combine", combine)
    return prog


def conv_lockstep(P: ConvPlan):
    """The MAC draws of a ConvPlan regrouped for the fused engine path: one step per (source, ky, kx), in each
    accumulator chain's (group, sign) own draw order, with every chain that has that tap drawing in it (the chains
    are independent buffers, so interleaving them does not change any value). -> [(src, phase, dy, dx, coef (G, 2,
    1, 1, 4) uint16, mask (G, 2, 1, 1, 1) bool or None)], or None when the taps do not admit one common order."""
    shared = P.kind == "conv" or P.cin == 1          # every chain reads source plane `src`; else chain group gg's
    s, G = P.s, P.G
    keys: dict = {}
    last: dict = {}
    for gg, src, ky, kx, neg, cw in P.taps.tolist():
        if not shared and src != gg:
            return None
        k = (src if shared else 0, ky, kx)
        if last.get((gg, neg), (-1,)) >= k:
            return None
        last[(gg, neg)] = k
        keys.setdefault(k, []).append((gg, neg, cw))
    out = []
    for k in sorted(keys):
        coef = np.zeros((G, 2, 1, 1, 4), np.uint16)
        mask = np.zeros((G, 2, 1, 1, 1), bool)
        for gg, neg, cw in keys[k]:
            coef[gg, neg, 0, 0] = _lanes(cw)
            mask[gg, neg] = True
        src, ky, kx = k
        if ky // s + P.ho > P.PH or kx // s + P.wo > P.PW:
            return None                                  # window leaves the plane: out-of-range semantics apply
        out.append((src, (ky % s) * s + kx % s, ky // s, kx // s, coef, None if mask.all() else mask))
    return out


FUSED_BLOCK = 1 << 18      # accumulator elements per fused block (uint16: 512 KiB): the per-step arrays stay in L2


def conv_mac_fused(P: ConvPlan, blend_steps: list, eng, b: dict, strict: bool):
    """The MAC draws of conv_program as Engine.mac_chain calls over blocks of samples (execute's fused block);
    None = run them draw by draw."""
    if not getattr(eng, "fused_mac", False):
        return None
    cache = P.__dict__.setdefault("_fused", {})
    if "lockstep" not in cache:
        cache["lockstep"] = conv_lockstep(P)
    lk = cache["lockstep"]
    if lk is None:
        return None
    key = (type(eng), eng.name)
    if key not in cache:
        cache[key] = [(src, ph, dy, dx, eng.mac_coef(coef, mask)) for src, ph, dy, dx, coef, mask in lk]
    lkm = cache[key]
    st = blend_steps[0]                    # trace of one draw (every draw of the block has the same semantics)
    prim, params, srcs = backend_call(eng, st["prim"], st["params"], [b[n] for n in st["src"]], b[st["dst"]])
    _, tr = eng.run_traced({"prim": prim, "params": params, "src": srcs, "dst": b[st["dst"]]}, strict=strict)
    G, ho, wo = P.G, P.ho, P.wo
    acc = np.stack([np.stack([b[f"acc{gg}{neg}"] for neg in (0, 1)], 1) for gg in range(G)], 1)  # (N,G,2,ho,AW,4)
    pl = b["planes"]                                                                              # (N,nsrc,ss,PH,PW,4)
    shared = P.kind == "conv" or P.cin == 1
    n = acc.shape[0]
    nb = max(1, FUSED_BLOCK // (G * 2 * ho * wo * 4))
    for n0 in range(0, n, nb):
        sl = slice(n0, n0 + nb)
        steps = [(pl[sl, src, ph, dy:dy + ho, dx:dx + wo][:, None, None] if shared else
                  pl[sl, :, ph, dy:dy + ho, dx:dx + wo][:, :, None], m) for src, ph, dy, dx, m in lkm]
        acc[sl, ..., :ho, :wo, :] = eng.mac_chain(acc[sl, ..., :ho, :wo, :], steps)
    for gg in range(G):
        for neg in (0, 1):
            b[f"acc{gg}{neg}"] = acc[:, gg, neg]
    return tr, len(blend_steps), sum(s_["mult"] for s_ in blend_steps)


def lower_mac_conv(op: Op, g: Graph, board, gamma_mode: str | None = None) -> Program:
    rule = _mul_rule(board)
    P = conv_plan(op, g, rule, gamma_mode)
    if g.t(op.outputs[0]).dtype != "int8":
        raise NotLowerable("conv output must be int8")
    from .codegen.lower import engine_limits
    prog = conv_program(P, g.t(op.inputs[0]).dtype, max_rows=engine_limits(board)[1] if hasattr(board, "engine")
                        else None)
    yshape = g.t(op.outputs[0]).shape

    def fix(b):
        b["y"] = b["y"].reshape((-1,) + tuple(yshape[1:]))
    prog.cpu("reshape", fix)
    return prog


def lower_im2col(op: Op, g: Graph, board) -> Program:
    """Engine: one shifted copy per tap of the zero-point padded input (exact byte moves); CPU: GEMM + requant."""
    a = op.attrs
    x, wt = g.t(op.inputs[0]), g.t(op.inputs[1])
    co, kh, kw, ci = wt.shape
    if _pair(a.get("stride", 1)) != (1, 1) or _pair(a.get("dilation", 1)) != (1, 1):
        raise NotLowerable("im2col recipe: stride 1, dilation 1 only")
    _, H, W, _ = x.shape
    ho, pt, pb = out_and_pad(H, kh, 1, 1, a.get("padding", "SAME"))
    wo, pl, pr = out_and_pad(W, kw, 1, 1, a.get("padding", "SAME"))
    pad = 128 + int(a["in_zp"])
    prog = Program()

    def pack(b):
        u = to_u8(b["in0"], x.dtype)
        n = u.shape[0]
        up = np.full((n, H + pt + pb, W + pl + pr, ci), pad, np.uint8)
        up[:, pt:pt + H, pl:pl + W] = u
        b["padp"], b["G"] = planes_c4(up)                     # (N, G, HP, WP, 4)
        for ky in range(kh):
            for kx in range(kw):
                b[f"col{ky}_{kx}"] = np.zeros((n, b["G"], ho, wo, 4), np.uint8)
    prog.cpu("pack", pack)
    G = -(-ci // 4)
    for ky in range(kh):
        for kx in range(kw):
            prog.prim("P.copy", {"offset": (ky, kx), "w": wo, "h": ho, "dst_fmt": "native32", "src_fmt": "native32"},
                      ["padp"], f"col{ky}_{kx}", mult=G)

    def gemm(b):
        wf = wt.data.astype(np.float64)
        n = b["in0"].shape[0]
        acc = np.zeros((n, ho, wo, co), np.float64)
        for ky in range(kh):
            for kx in range(kw):
                cols = unplanes_c4(b[f"col{ky}_{kx}"], ci).astype(np.float64) - pad
                acc += cols @ wf[:, ky, kx, :].T
        accq = np.rint(acc).astype(I64)
        if len(op.inputs) > 2 and op.inputs[2]:
            accq = accq + g.t(op.inputs[2]).data.astype(I64)
        from .ops.ml import _requant_conv
        b["y"] = finish(_requant_conv(accq, op), op, g)
    prog.cpu("gemm+requant", gemm)
    return prog


# ================================================================ table lookup
def lower_lut(op: Op, g: Graph, board) -> Program:
    from . import ops
    d = ops.get(op.type)
    xt, yt = g.t(op.inputs[0]), g.t(op.outputs[0])
    if xt.dtype not in ("int8", "uint8") or yt.dtype not in ("int8", "uint8"):
        raise NotLowerable("LUT needs 8-bit in and out")
    tab = op.attrs.get("_table")
    if tab is None:
        tab = d.table(op, g)
    tab = np.asarray(tab, I64)
    tab_u = tab + (128 if yt.dtype == "int8" else 0)          # index = u (x - dtype_min), entry = output u
    src_fmt = "I8" if board.engine == "dave2d" else "L8"
    prog = Program()

    def pack(b):
        u = to_u8(b["in0"], xt.dtype)
        b["idx"] = pack8(u)                                    # (N, R, Wd) L8/I8 index plane, Wd <= 1024
        b["lout"] = np.zeros(b["idx"].shape + (4,), np.uint8)
    prog.cpu("pack", pack)
    prog.prim("P.lut", {"table": tab_u, "src_fmt": src_fmt, "dst_fmt": "native32"}, ["idx"], "lout")

    def unpack(b):
        v = b["lout"][..., 0]
        b["y"] = from_u8(v.reshape(v.shape[0], -1)[:, :xt.size // xt.shape[0]].reshape(b["in0"].shape), yt.dtype)
    prog.cpu("unpack lane 0", unpack)
    return prog


# ================================================================ elementwise
def _ew_inputs(op, g):
    ins = [g.t(n) for n in op.inputs[:2]]
    return ins, g.t(op.outputs[0])


def _bind_ew(prog: Program, op: Op, g: Graph, names=("a", "b")):
    ins, y = _ew_inputs(op, g)

    def pack(bf):
        k = 0
        arrs = []
        for t in ins:
            if t.is_const:
                arrs.append(t.data)
            else:
                arrs.append(bf[f"in{k}"])
                k += 1
        n = max(a.shape[0] for a in arrs if a.ndim == len(y.shape))
        full = (n,) + tuple(y.shape[1:])
        for nm, t, arr in zip(names, ins, arrs):
            bf[nm] = pack32(np.ascontiguousarray(np.broadcast_to(to_u8(arr, t.dtype), full)))
        bf["_shape"] = full
        bf["z"] = np.zeros_like(bf[names[0]])
    prog.cpu("pack", pack)


def _unbind(prog: Program, buf: str, dtype: str):
    def unpack(bf):
        bf["y"] = from_u8(unpack32(bf[buf], bf["_shape"]), dtype)
    prog.cpu("unpack", unpack)


N32 = {"dst_fmt": "native32", "src_fmt": "native32"}


def lower_add_sat_u8(op, g, board):
    _, y = _ew_inputs(op, g)
    prog = Program()
    _bind_ew(prog, op, g)
    prog.prim("P.blend", dict(N32, mode="add"), ["b"], "a", "s")
    _unbind(prog, "s", y.dtype)
    return prog


def lower_add_offset_int8(op, g, board):
    a = op.attrs
    _, y = _ew_inputs(op, g)
    K = 128 - (int(a["out_zp"]) - int(a["z1"]) - int(a["z2"]))
    prog = Program()
    _bind_ew(prog, op, g)
    if K <= 0:                                                   # y = sat(sat(u1 + |K|) + u2)
        prog.prim("P.fill", dict(N32, value=min(-K, 255)), [], "z", "k")
        prog.prim("P.blend", dict(N32, mode="add"), ["k"], "a", "t")
        if -K > 255:
            prog.prim("P.fill", dict(N32, value=-K - 255), [], "z", "k2")
            prog.prim("P.blend", dict(N32, mode="add"), ["k2"], "t", "t")
        prog.prim("P.blend", dict(N32, mode="add"), ["b"], "t", "r")
    else:                                                        # y = sat(sat0(u1 - K) + u2) - sat0(K - u1)
        prog.prim("P.fill", dict(N32, value=min(K, 255)), [], "z", "k")
        prog.prim("P.rop", dict(N32, kind="satsub"), ["a", "k"], "z", "p")
        prog.prim("P.rop", dict(N32, kind="satsub"), ["k", "a"], "z", "q")
        if K > 255:
            prog.prim("P.fill", dict(N32, value=K - 255), [], "z", "k2")
            prog.prim("P.blend", dict(N32, mode="add"), ["k2"], "q", "q")
        prog.prim("P.blend", dict(N32, mode="add"), ["b"], "p", "s")
        prog.prim("P.rop", dict(N32, kind="satsub"), ["s", "q"], "z", "r")
    _unbind(prog, "r", y.dtype)
    return prog


def _affine_const(op, g, gains, zps):
    """u_out = Cst + sum g_i u_i for y = zo + sum g_i (x_i - z_i), u = x + 128 (int8)."""
    y = g.t(op.outputs[0])
    off_y = 128 if y.dtype == "int8" else 0
    cst = off_y + op.attrs["out_zp"]
    for gi, zi, t in zip(gains, zps, [g.t(n) for n in op.inputs[:2]]):
        offi = 128 if t.dtype == "int8" else 0
        cst -= gi * (zi + offi)
    return cst


def lower_add_rescale_mac(op, g, board):
    rule = _mul_rule(board)
    t1, t2 = (g.t(n) for n in op.inputs[:2])
    y = g.t(op.outputs[0])
    g1 = Fraction(float(t1.quant.s)) / Fraction(float(y.quant.s))
    g2 = Fraction(float(t2.quant.s)) / Fraction(float(y.quant.s))
    if not (0 < g1 <= 1 and 0 < g2 <= 1):
        raise NotLowerable(f"gains {float(g1):.3f}, {float(g2):.3f} outside (0, 1]")
    cst = _affine_const(op, g, (g1, g2), (op.attrs["z1"], op.attrs["z2"]))
    prog = Program()
    _bind_ew(prog, op, g)
    c0 = rnd_half_up(cst + Fraction(1, 2) * 2)                  # + 0.5 per floored MAC term (two terms)
    prog.prim("P.fill", dict(N32, value=int(np.clip(c0, 0, 255))), [], "z", "acc")
    for nm, gi in (("a", g1), ("b", g2)):
        c = coef_for(gi, rule)
        if c >= 0:
            prog.prim("P.blend", dict(N32, mode="mac", const=c), [nm], "acc", "acc")
    if c0 < 0:
        prog.prim("P.fill", dict(N32, value=min(-c0, 255)), [], "z", "k")
        prog.prim("P.rop", dict(N32, kind="satsub"), ["acc", "k"], "z", "acc")
    _unbind(prog, "acc", y.dtype)
    return prog


def lower_mul_const(op, g, board):
    rule = _mul_rule(board)
    ins, y = _ew_inputs(op, g)
    ci = 0 if ins[0].is_const else 1
    ct, xt = ins[ci], ins[1 - ci]
    cval = np.asarray(ct.data).reshape(-1)
    if cval.size != 1:
        raise NotLowerable("per-lane constants not lowered yet")
    prog = Program()
    if op.attrs.get("rule"):
        c = int(cval[0])                                         # rule semantics: y = rule(x, c) on raw bytes
        if xt.dtype != "uint8":
            raise NotLowerable("rule multiply needs uint8")

        def pack(bf):
            bf["a"] = pack32(bf["in0"])
            bf["_shape"] = bf["in0"].shape
            bf["z"] = np.zeros_like(bf["a"])
        prog.cpu("pack", pack)
        prog.prim("P.blend", dict(N32, mode="mac", const=c), ["a"], "z", "acc")
        _unbind(prog, "acc", y.dtype)
        return prog
    a = op.attrs
    zc = a["z2"] if ci == 1 else a["z1"]
    zx = a["z1"] if ci == 1 else a["z2"]
    M = Fraction(int(a["m"]), 1 << (31 - int(a["sh"]))) if a["sh"] <= 31 else Fraction(int(a["m"]) << (int(a["sh"]) - 31))
    gain = M * (int(cval[0]) - zc)
    if not (0 < gain <= 1):
        raise NotLowerable(f"constant gain {float(gain):.3f} outside (0, 1]")
    offx = 128 if xt.dtype == "int8" else 0
    cst = (128 if y.dtype == "int8" else 0) + a["out_zp"] - gain * (zx + offx) + Fraction(1, 2)
    c0 = rnd_half_up(cst)

    def pack(bf):
        bf["a"] = pack32(to_u8(bf["in0"], xt.dtype))
        bf["_shape"] = bf["in0"].shape
        bf["z"] = np.zeros_like(bf["a"])
    prog.cpu("pack", pack)
    prog.prim("P.fill", dict(N32, value=int(np.clip(c0, 0, 255))), [], "z", "acc")
    c = coef_for(gain, rule)
    if c >= 0:
        prog.prim("P.blend", dict(N32, mode="mac", const=c), ["a"], "acc", "acc")
    if c0 < 0:
        prog.prim("P.fill", dict(N32, value=min(-c0, 255)), [], "z", "k")
        prog.prim("P.rop", dict(N32, kind="satsub"), ["acc", "k"], "z", "acc")
    _unbind(prog, "acc", y.dtype)
    return prog


def lower_mul_tensor(op, g, board):
    ins, y = _ew_inputs(op, g)
    prog = Program()
    _bind_ew(prog, op, g)
    prog.prim("P.blend", dict(N32, mode="mul_tensor"), ["a"], "b", "t")    # ((u1+1)*u2)>>8
    if op.attrs.get("rule"):
        _unbind(prog, "t", y.dtype)
        return prog
    a = op.attrs
    M = float(a["m"]) * 2.0 ** (int(a["sh"]) - 31)
    off1 = 128 + int(a["z1"]) if ins[0].dtype == "int8" else int(a["z1"])
    off2 = 128 + int(a["z2"]) if ins[1].dtype == "int8" else int(a["z2"])

    def combine(bf):                                              # CPU: rebuild (u1-off1)(u2-off2) from T ~ u1*u2/256
        sh = bf["_shape"]
        T = unpack32(bf["t"], sh).astype(np.float64)
        u1 = unpack32(bf["a"], sh).astype(np.float64)
        u2 = unpack32(bf["b"], sh).astype(np.float64)
        prod = 256 * T - u2 + 128 - off2 * u1 - off1 * u2 + off1 * off2
        v = a["out_zp"] + np.sign(M * prod) * np.floor(np.abs(M * prod) + 0.5)
        lo, hi = a["act_min"], a["act_max"]
        bf["y"] = np.clip(v, lo, hi).astype(NP_DTYPE[y.dtype])
    prog.cpu("combine", combine)
    return prog


# ================================================================ pooling and resize (channel-group planes)
def _bind_c4(prog: Program, op: Op, g: Graph):
    xt = g.t(op.inputs[0])

    def pack(bf):
        p, G = planes_c4(to_u8(bf["in0"], xt.dtype))
        bf["x"], bf["G"] = p, G
    prog.cpu("pack", pack)


def _out_c4(prog: Program, op: Op, g: Graph, buf: str, post=None):
    yt = g.t(op.outputs[0])

    def unpack(bf):
        v = bf[buf]
        if post is not None:
            v = post(v)
        bf["y"] = from_u8(unplanes_c4(v, yt.shape[-1]), yt.dtype)
    prog.cpu("unpack", unpack)


def _pool_geom(op, g):
    a = op.attrs
    fh, fw = _pair(a["filter"])
    sh, sw = _pair(a.get("stride", a["filter"]))
    _, H, W, C = g.t(op.inputs[0]).shape
    ho, pt, _ = out_and_pad(H, fh, sh, 1, a.get("padding", "VALID"))
    wo, pl, _ = out_and_pad(W, fw, sw, 1, a.get("padding", "VALID"))
    return fh, fw, sh, sw, H, W, C, ho, wo, pt, pl


def lower_maxpool(op, g, board, gpu_decimate: bool):
    fh, fw, sh, sw, H, W, C, ho, wo, pt, pl = _pool_geom(op, g)
    if (pt, pl) != (0, 0) and op.attrs.get("padding") != "VALID":
        if out_and_pad(H, fh, sh, 1, "SAME")[1:] != (0, 0):
            raise NotLowerable("max pool with padding")
    G = -(-C // 4)
    prog = Program()
    _bind_c4(prog, op, g)
    if gpu_decimate:
        dh, dw = ho, wo
        step = {"step": (sh, sw)} if (sh, sw) != (1, 1) else {}
    else:
        dh, dw = (ho - 1) * sh + 1, (wo - 1) * sw + 1
        step = {}

    def alloc(bf):
        n = bf["x"].shape[0]
        bf["z"] = np.zeros((n, bf["G"], dh, dw, 4), np.uint8)
    prog.cpu("alloc", alloc)
    first = True
    for ky in range(fh):
        for kx in range(fw):
            prog.prim("P.copy", dict(N32, offset=(ky, kx), w=dw, h=dh, **step), ["x"], "z", "t", mult=G)
            if first:
                prog.cpu("m=t", lambda bf: bf.__setitem__("m", bf["t"]))
                first = False
            else:
                prog.prim("P.rop", dict(N32, kind="max"), ["t", "m"], "z", "m", mult=G)
    post = None if gpu_decimate else (lambda v: v[..., ::sh, ::sw, :][..., :ho, :wo, :])
    _out_c4(prog, op, g, "m", post)
    return prog


def lower_maxpool_phase(op, g, board):
    """maxpool.satsub_phase: the generated code's gfx_mpool_* (gfxc.codegen.lower maxpool_pack /
    maxpool_schedule / maxpool_unpack): CPU phase planes, in-place running max m = sat(m + (a (-) m)) per schedule
    step on the engine (P.rop satsub [a, m] + P.blend add), CPU unpack with the clamp. The engine chunks of the
    runtime (blk blocks each) run as one call with the chunks on a leading axis (a shorter last chunk zero padded;
    only its own rows are written back)."""
    from .codegen.lower import engine_limits, gpu_maxpool_geometry, maxpool_pack, maxpool_schedule, maxpool_unpack
    yt = g.t(op.outputs[0])
    lim = engine_limits(board)
    geo1, why = gpu_maxpool_geometry(op, g, 1, lim)
    if geo1 is None:
        raise NotLowerable(why)
    n_steps = len(maxpool_schedule(dict(geo1, NB=1, blk=1)))     # steps per chunk (any batch)
    prog = Program()
    st = {}

    def pack(bf):
        geo, why_ = gpu_maxpool_geometry(op, g, bf["in0"].shape[0], lim, stack_limit=False)   # samples as batch
        if geo is None:
            raise NotLowerable(why_)
        st["geo"] = geo
        st["P"] = maxpool_pack(geo, np.ascontiguousarray(bf["in0"]))
        sched = maxpool_schedule(geo)
        nc = -(-geo["NB"] // geo["blk"])
        assert len(sched) == nc * n_steps
        st["sched"] = [sched[c * n_steps:(c + 1) * n_steps] for c in range(nc)]
    prog.cpu("pack", pack)

    def views(i):
        def f(bf):
            NB, Hp, P = st["geo"]["NB"], st["geo"]["Hp"], st["P"]
            ms, as_, sls = [], [], []
            for ch in st["sched"]:
                k0, nr, (pm, xm, ym, wm, hm), (pa, xa, ya, wa, ha) = ch[i]
                rm, ra = (pm * NB + k0) * Hp + ym, (pa * NB + k0) * Hp + ya
                sls.append((slice(rm, rm + hm), slice(xm, xm + wm)))
                ms.append(P[rm:rm + hm, xm:xm + wm])
                as_.append(P[ra:ra + ha, xa:xa + wa])
            hmax = max(m.shape[0] for m in ms)
            pad = lambda v: np.concatenate([v, np.zeros((hmax - v.shape[0],) + v.shape[1:], np.uint8)])
            bf["m"], bf["a"] = np.stack([pad(m) for m in ms]), np.stack([pad(a) for a in as_])
            bf["z"] = np.zeros_like(bf["m"])
            st["sls"] = sls
        return f

    def back(bf):
        for c, sl in enumerate(st["sls"]):
            st["P"][sl] = bf["m2"][c, :sl[0].stop - sl[0].start]

    for i in range(n_steps):
        prog.cpu("views", views(i))
        prog.prim("P.rop", dict(N32, kind="satsub"), ["a", "m"], "z", "t")
        prog.prim("P.blend", dict(N32, mode="add"), ["t"], "m", "m2")
        prog.cpu("write back", back)
    prog.cpu("unpack", lambda bf: bf.__setitem__("y", maxpool_unpack(st["geo"], st["P"], NP_DTYPE[yt.dtype])))
    prog.meta["maxpool_steps"] = n_steps
    return prog


def lower_avgpool_bilinear(op, g, board):
    fh, fw, sh, sw, H, W, C, ho, wo, pt, pl = _pool_geom(op, g)
    G = -(-C // 4)
    prog = Program()
    _bind_c4(prog, op, g)
    prog.cpu("alloc", lambda bf: bf.__setitem__("z", np.zeros(bf["x"].shape[:2] + (ho, wo, 4), np.uint8)))
    prog.prim("P.resample", dict(N32, filter="bilinear", src_rect=(0, 0, 2 * ho, 2 * wo)), ["x"], "z", "r", mult=G)
    _out_c4(prog, op, g, "r")
    return prog


def planes_c3(u: np.ndarray):
    """[N, H, W, C] -> (N, G, H, W, 3): channel 3g+j in byte j of an RGB888 pixel (zero padded), the PPA layout
    (runtime gfx_c3_from_nhwc)."""
    n, h, w, c = u.shape
    G = -(-c // 3)
    out = np.zeros((n, h, w, 3 * G), np.uint8)
    out[..., :c] = u
    return out.reshape(n, h, w, G, 3).transpose(0, 3, 1, 2, 4).copy(), G


def unplanes_c3(p: np.ndarray, c: int):
    n, G, h, w, _ = p.shape
    return p.transpose(0, 2, 3, 1, 4).reshape(n, h, w, 3 * G)[..., :c]


def lower_avgpool_srm_box2(op, g, board):
    """ESP32-P4: 2x2/2 average pool as SRM scale 0.5 over RGB888 3-channel group planes (box2_rnd)."""
    fh, fw, sh, sw, H, W, C, ho, wo, pt, pl = _pool_geom(op, g)
    if (fh, fw, sh, sw) != (2, 2, 2, 2) or (pt, pl) != (0, 0):
        raise NotLowerable("srm_box2 pool needs 2x2 stride 2 VALID")
    xt, yt = g.t(op.inputs[0]), g.t(op.outputs[0])
    G = -(-C // 3)
    prog = Program()

    def pack(bf):
        bf["x"], bf["G"] = planes_c3(to_u8(bf["in0"], xt.dtype))
    prog.cpu("pack", pack)
    prog.cpu("alloc", lambda bf: bf.__setitem__("z", np.zeros(bf["x"].shape[:2] + (ho, wo, 3), np.uint8)))
    prog.prim("P.resample", dict(src_fmt="RGB888", dst_fmt="RGB888", scale=(0.5, 0.5),
                                 src_rect=(0, 0, 2 * ho, 2 * wo)), ["x"], "z", "r", mult=G)
    prog.cpu("unpack", lambda bf: bf.__setitem__("y", from_u8(unplanes_c3(bf["r"], yt.shape[-1]), yt.dtype)))
    return prog


def lower_avgpool_mac(op, g, board):
    rule = _mul_rule(board)
    fh, fw, sh, sw, H, W, C, ho, wo, pt, pl = _pool_geom(op, g)
    G = -(-C // 4)
    n = fh * fw
    c = coef_for(Fraction(1, n), rule)
    dh, dw = (ho - 1) * sh + 1, (wo - 1) * sw + 1
    prog = Program()
    _bind_c4(prog, op, g)
    prog.cpu("alloc", lambda bf: bf.__setitem__("z", np.zeros(bf["x"].shape[:2] + (dh, dw, 4), np.uint8)))
    prog.prim("P.fill", dict(N32, value=0), [], "z", "acc", mult=G)
    for ky in range(fh):
        for kx in range(fw):
            prog.prim("P.blend", dict(N32, mode="mac", const=c, offset=(ky - pt, kx - pl), w=dw, h=dh),
                      ["x"], "acc", "acc", mult=G)
    _out_c4(prog, op, g, "acc", lambda v: v[..., ::sh, ::sw, :][..., :ho, :wo, :])
    return prog


def lower_resize(op, g, board, filt: str):
    _, H, W, C = g.t(op.inputs[0]).shape
    _, ho, wo, _ = g.t(op.outputs[0]).shape
    G = -(-C // 4)
    prog = Program()
    _bind_c4(prog, op, g)
    prog.cpu("alloc", lambda bf: bf.__setitem__("z", np.zeros(bf["x"].shape[:2] + (ho, wo, 4), np.uint8)))
    prog.prim("P.resample", dict(N32, filter=filt), ["x"], "z", "r", mult=G)
    _out_c4(prog, op, g, "r")
    return prog


def lower_resize_nn_decimate(op, g, board):
    _, H, W, C = g.t(op.inputs[0]).shape
    _, ho, wo, _ = g.t(op.outputs[0]).shape
    if H % ho or W % wo or op.attrs.get("align_corners"):
        raise NotLowerable("not an integer decimation")
    ry, rx = H // ho, W // wo
    hp = bool(op.attrs.get("half_pixel_centers"))
    off = (ry // 2, rx // 2) if hp else (0, 0)
    G = -(-C // 4)
    prog = Program()
    _bind_c4(prog, op, g)
    prog.cpu("alloc", lambda bf: bf.__setitem__("z", np.zeros(bf["x"].shape[:2] + (ho, wo, 4), np.uint8)))
    prog.prim("P.copy", dict(N32, step=(ry, rx), offset=off, w=wo, h=ho), ["x"], "z", "r", mult=G)
    _out_c4(prog, op, g, "r")
    return prog


def lower_cconv(op, g, board):
    rule = op.attrs.get("rule", "bt601_q8")
    prog = Program()

    def pack(bf):
        x = bf["in0"]
        rgba = np.full(x.shape[:3] + (4,), 255, np.uint8)
        rgba[..., :3] = x[..., :3]
        bf["x"] = rgba
        bf["z"] = np.zeros(x.shape[:3], np.uint8)
    prog.cpu("pack", pack)
    prog.prim("P.cconv", {"rule": rule, "dst_fmt": "L8", "src_fmt": "native32"}, ["x"], "z", "l")
    prog.cpu("unpack", lambda bf: bf.__setitem__("y", bf["l"][..., None].astype(np.uint8)))
    return prog


def lower_view(op, g, board):
    prog = Program()
    shp = g.t(op.outputs[0]).shape
    prog.cpu("view", lambda bf: bf.__setitem__("y", bf["in0"].reshape((bf["in0"].shape[0],) + tuple(shp[1:]))))
    return prog


def lower_sub_offset_int8(op, g, board):
    a = op.attrs
    _, y = _ew_inputs(op, g)
    K = int(a["out_zp"]) - int(a["z1"]) + int(a["z2"]) + 128
    if K > 255:
        raise NotLowerable(f"offset K = {K} > 255")
    prog = Program()
    _bind_ew(prog, op, g)
    prog.prim("P.rop", dict(N32, kind="satsub"), ["a", "b"], "z", "p")      # max(0, u1 - u2)
    prog.prim("P.rop", dict(N32, kind="satsub"), ["b", "a"], "z", "n")      # max(0, u2 - u1)
    if K >= 0:
        prog.prim("P.fill", dict(N32, value=K), [], "z", "k")
        prog.prim("P.blend", dict(N32, mode="add"), ["k"], "p", "t")         # sat(P + K)
        prog.prim("P.rop", dict(N32, kind="satsub"), ["t", "n"], "z", "r")   # - N (sat 0)
    else:
        prog.prim("P.fill", dict(N32, value=-K), [], "z", "k")
        prog.prim("P.rop", dict(N32, kind="satsub"), ["p", "k"], "z", "r")   # P - |K| (sat 0); N > 0 gives 0
    _unbind(prog, "r", y.dtype)
    return prog


def lower_absdiff(op, g, board):
    _, y = _ew_inputs(op, g)
    prog = Program()
    _bind_ew(prog, op, g)
    prog.prim("P.rop", dict(N32, kind="satsub"), ["a", "b"], "z", "p")
    prog.prim("P.rop", dict(N32, kind="satsub"), ["b", "a"], "z", "n")
    prog.prim("P.blend", dict(N32, mode="add"), ["n"], "p", "r")

    def unpack(bf):
        v = unpack32(bf["r"], bf["_shape"])
        bf["y"] = v.astype(NP_DTYPE[y.dtype])
    prog.cpu("unpack", unpack)
    return prog


def lower_pad(op, g, board):
    xt, yt = g.t(op.inputs[0]), g.t(op.outputs[0])
    p = op.attrs["paddings"]
    (pt, pb), (pl, pr) = p[1], p[2]
    _, H, W, C = xt.shape
    zp = op.attrs.get("value", yt.quant.zp if yt.quant is not None else 0)
    uz = int(zp) + (128 if yt.dtype == "int8" else 0)
    G = -(-C // 4)
    prog = Program()
    _bind_c4(prog, op, g)
    prog.cpu("alloc", lambda bf: bf.__setitem__("z", np.zeros(bf["x"].shape[:2] + (H + pt + pb, W + pl + pr, 4),
                                                              np.uint8)))
    prog.prim("P.fill", dict(N32, value=uz), [], "z", "o", mult=G)
    prog.prim("P.copy", dict(N32, x=pl, y=pt, w=W, h=H), ["x"], "o", "o", mult=G)
    _out_c4(prog, op, g, "o")
    return prog


def lower_rgb565(op, g, board):
    chan = sim.get_engine(board.name).chan
    prog = Program()

    def pack(bf):
        bf["x"] = bf["in0"][..., 0].astype(np.uint16)
        bf["z"] = np.zeros(bf["x"].shape + (4,), np.uint8)
    prog.cpu("pack", pack)
    prog.prim("P.copy", {"src_fmt": "RGB565", "dst_fmt": "native32"}, ["x"], "z", "o")
    prog.cpu("drop alpha", lambda bf: bf.__setitem__("y", np.stack([bf["o"][..., chan[k]] for k in "RGB"], -1)))
    return prog


def lower_lerp_chain(op, g, board, rule: str = "ppa_srcover"):
    """ESP32-P4 option B: the codegen plan (gfxc.codegen.lerp) run as one CPU-side program step (phase planes,
    table-driven blend chains, integer combine): the same values the generated code produces. rule: the blend rule
    of every pass (STM32N6 DMA2D recipes *.lerp_chain_d2d: lerp_floor255)."""
    from .codegen import lerp as LP
    if LP.why_not(op, g):
        raise NotLowerable(LP.why_not(op, g))
    p = LP.plan(op, g)
    p.rule = rule
    prog = Program()
    prog.cpu("lerp chains", lambda bf: bf.__setitem__("y", LP.simulate(p, bf["in0"])))
    prog.meta["lerp_passes"] = p.n_passes
    return prog


def _preproc_program(op, g, board):
    """blit recipes: the code generator's blit plan (gfxc.codegen.preproc) as a program."""
    from .codegen.preproc import program
    return program(op, g, board)


def lower_unsupported(op, g, board):
    raise NotLowerable("no simulator for this recipe's primitive (PPA stub)")


LOWERINGS = {
    "conv2d.mac_blend": lower_mac_conv, "dwconv.mac_blend": lower_mac_conv, "conv1d.mac_blend": lower_mac_conv,
    "fir.mac_blend": lower_mac_conv, "conv2d.im2col_copy": lower_im2col,
    "add.sat_u8": lower_add_sat_u8, "add.offset_int8": lower_add_offset_int8, "add.rescale_mac": lower_add_rescale_mac,
    "mul.const_mac": lower_mul_const, "mul.tensor": lower_mul_tensor,
    "avgpool.bilinear_2to1": lower_avgpool_bilinear, "avgpool.dave_bl2": lower_avgpool_bilinear,
    "avgpool.mac": lower_avgpool_mac,
    "avgpool.srm_box2": lower_avgpool_srm_box2, "avgpool.srm_box2_tflite": lower_avgpool_srm_box2,
    "maxpool.satsub_gpu": lambda o, g, b: lower_maxpool(o, g, b, True),
    "maxpool.satsub_cpu_decimate": lambda o, g, b: lower_maxpool(o, g, b, False),
    "maxpool.satsub_phase": lower_maxpool_phase,
    "threshold.colorkey": lower_unsupported,
    "resize_bilinear.resample": lambda o, g, b: lower_resize(o, g, b, "bilinear"),
    "resize_nn.point_decimate": lower_resize_nn_decimate,
    "resize_nn.resample": lambda o, g, b: lower_resize(o, g, b, "point"),
    "color_convert.cconv": lower_cconv, "reshape.view": lower_view,
    "sub.offset_int8": lower_sub_offset_int8, "absdiff.satsub": lower_absdiff, "pad.fill_copy": lower_pad,
    "rgb565_unpack.copy": lower_rgb565,
    "strided_slice.copy": lambda o, g, b: _preproc_program(o, g, b),
    "resize_bilinear.srm_box2": lambda o, g, b: _preproc_program(o, g, b),
    "conv2d.lerp_chain": lower_lerp_chain, "dwconv.lerp_chain": lower_lerp_chain,
    "conv2d.lerp_chain_d2d": lambda o, g, b: lower_lerp_chain(o, g, b, "lerp_floor255"),
    "dwconv.lerp_chain_d2d": lambda o, g, b: lower_lerp_chain(o, g, b, "lerp_floor255"),
}


def lowering_for(recipe_name: str):
    if recipe_name.endswith(".lut"):
        return lower_lut
    return LOWERINGS.get(recipe_name)


def run_recipe(recipe, op: Op, g: Graph, board, inputs: list[np.ndarray], strict: bool = True,
               engine=None, progs: dict | None = None, gamma_mode: str | None = None) -> RunResult:
    """progs: optional cache of lowered programs {(recipe name, id(op), board name, gamma_mode): Program} owned by the
    caller, for callers that run the same op many times on one unchanged graph (the accuracy oracle). gamma_mode:
    conv coefficient mode passed to the recipe's lowering (lower_mac_conv), e.g. GAMMA1_MODE for the gamma 1
    twins; None = the lowering's default (the op's gamma_mode attribute, else DEFAULT_GAMMA_MODE)."""
    if recipe.lower is None:
        raise NotLowerable(f"{recipe.name} has no lowering")
    key = (recipe.name, id(op), board.name, gamma_mode)
    prog = progs.get(key) if progs is not None else None
    if prog is None:
        prog = recipe.lower(op, g, board) if gamma_mode is None else recipe.lower(op, g, board, gamma_mode)
        if progs is not None:
            progs[key] = prog
    eng = engine if engine is not None else engine_for(board, strict)
    return execute(prog, eng, inputs, strict)
