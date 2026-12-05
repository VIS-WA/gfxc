"""Recipe library: application op -> engine primitive sequences (catalogue section 5 + verify corrections + later
board measurements). Data, not code paths: each recipe states its steps, board needs, preconditions and class.

Evidence keys used in `src`: measurement records; catalogue =.
`measured_on` lists engines on which the recipe's class was measured end to end (others: by algebra/inference).
"""
from __future__ import annotations

import numpy as np

from .ops import add_recipe, all_ops, get
from .prims import Blend, CConv, Copy, Cpu, Fill, Lut, Resample, Rop
from .quant import real_multiplier
from .recipe import Exactness as X
from .recipe import Need, Pre, Recipe, Step

MAX_TERMS = 72          # GPU-suited layers have output sums of about 9-72 terms (8-bit accumulators)
MIN_PLANE = 14          # plane >= 14x14 (per-blit fixed cost dominates below)
MAX_WEIGHT_GAIN = 2.0   # weights about 1-2x the requantisation step


# ================================================================ precondition helpers: fn(op, g) -> (ok, detail)
def _acts(op, g):
    return [g.t(n) for n in list(op.inputs) + list(op.outputs) if n and not g.t(n).is_const]


def eight_bit(op, g):
    bad = [f"{t.name}:{t.dtype}" for t in _acts(op, g) if t.dtype not in ("int8", "uint8")]
    return (not bad, "all activations 8-bit" if not bad else f"non 8-bit: {', '.join(bad)}")


def _kernel(op, g):
    w = g.t(op.inputs[1]).shape
    if op.type in ("DEPTHWISE_CONV_2D", "FIR"):
        return w[1], w[2], 1                               # [1,KH,KW,Co]: one input channel per output
    return w[1], w[2], w[3]                                # [Co,KH,KW,Ci]


def terms_le(n):
    def f(op, g):
        kh, kw, ci = _kernel(op, g)
        t = kh * kw * ci
        return t <= n, f"{t} terms per output (KH*KW*Cin) {'<=' if t <= n else '>'} {n}"
    return f


def plane_ge(n):
    def f(op, g):
        h, w = g.t(op.outputs[0]).shape[1:3]
        return min(h, w) >= n or h == 1, f"output plane {h}x{w} {'>=' if min(h, w) >= n else '<'} {n}x{n}"
    return f


def not_pointwise(op, g):
    kh, kw, _ = _kernel(op, g)
    return (kh * kw > 1, "spatial kernel" if kh * kw > 1 else "1x1 pointwise: no tap reuse, long channel sums")


def weight_gain_le(x):
    def f(op, g):
        a = op.attrs
        if "m0" not in a:
            return True, "no requant parameters"
        w = g.t(op.inputs[1]).data.astype(np.int64)
        axis = 3 if op.type in ("DEPTHWISE_CONV_2D", "FIR") else 0
        wmax = np.abs(np.moveaxis(w, axis, 0).reshape(w.shape[axis], -1)).max(1)
        m = np.array([real_multiplier(q, s) for q, s in zip(a["m0"], a["shift"])])
        gmax = float((np.broadcast_to(m, wmax.shape) * wmax).max())
        return gmax <= x, f"max per-term gain |w|*M = {gmax:.2f} {'<=' if gmax <= x else '>'} {x}"
    return f


def stride_is(s):
    def f(op, g):
        st = op.attrs.get("stride", 1)
        st = (st, st) if np.isscalar(st) else tuple(st)
        return tuple(st) == (s, s), f"stride {tuple(st)}"
    return f


def full_act_range(op, g):
    y = g.t(op.outputs[0])
    lo, hi = {"int8": (-128, 127), "uint8": (0, 255)}.get(y.dtype, (None, None))
    ok = op.attrs.get("act_min", lo) == lo and op.attrs.get("act_max", hi) == hi
    return ok, "no fused clamp" if ok else "fused activation clamp"


def same_quant(op, g):
    x, y = g.t(op.inputs[0]), g.t(op.outputs[0])
    ok = (x.quant is None) == (y.quant is None) and (x.quant is None or (x.quant.s == y.quant.s and
                                                                          x.quant.zp == y.quant.zp))
    return ok, "output quantisation = input" if ok else "output quantisation differs from the input"


def pool_half_up(op, g):
    x = g.t(op.inputs[0])
    r = op.attrs.get("rounding", "away")
    ok = x.dtype == "uint8" or r == "half_up"
    return ok, f"{x.dtype}, rounding {r}" + ("" if ok else " (TFLite half away from zero: use the best-effort twin)")


def pool_is(k, s, pad="VALID"):
    def f(op, g):
        a = op.attrs
        fl = tuple(a["filter"]) if not np.isscalar(a["filter"]) else (a["filter"],) * 2
        st = tuple(a.get("stride", fl)) if not np.isscalar(a.get("stride", 1)) else (a["stride"],) * 2
        ok = fl == (k, k) and st == (s, s) and a.get("padding", "VALID") == pad
        return ok, f"filter {fl} stride {st} {a.get('padding', 'VALID')}"
    return f


def valid_or_covering(op, g):
    a = op.attrs
    return a.get("padding", "VALID") == "VALID", f"padding {a.get('padding', 'VALID')}"


def equal_scales(op, g):
    ts = [g.t(op.inputs[0]), g.t(op.inputs[1]), g.t(op.outputs[0])]
    if any(t.quant is None for t in ts):
        return True, "unquantised (plain integer add)"
    s = [t.quant.s for t in ts]
    return s[0] == s[1] == s[2], f"scales {s}"


def uint8_pure_add(op, g):
    ts = [g.t(op.inputs[0]), g.t(op.inputs[1]), g.t(op.outputs[0])]
    if any(t.dtype != "uint8" for t in ts):
        return False, "needs uint8 tensors"
    z = [t.quant.zp if t.quant else 0 for t in ts]
    return z[2] == z[0] + z[1], f"zero points {z} (pure addition needs zo = z1 + z2)"


def int8_ops(op, g):
    ok = all(t.dtype == "int8" for t in _acts(op, g))
    return ok, "int8" if ok else "needs int8"


def one_const_input(op, g):
    c = [n for n in op.inputs[:2] if g.t(n).is_const]
    if len(c) != 1:
        return False, "needs exactly one constant operand"
    t = g.t(c[0])
    ok = t.size == 1 or (t.shape[-1] <= 4 and t.size == t.shape[-1])
    return ok, f"constant {t.shape} ({'scalar or <= 4 per-lane values' if ok else 'too many distinct constants'})"


def two_act_inputs(op, g):
    ok = not any(g.t(n).is_const for n in op.inputs[:2])
    return ok, "two activation operands" if ok else "one operand constant"


def integer_downscale(op, g):
    hi, wi = g.t(op.inputs[0]).shape[1:3]
    ho, wo = g.t(op.outputs[0]).shape[1:3]
    ok = hi % ho == 0 and wi % wo == 0 and not op.attrs.get("align_corners", False)
    return ok, f"{hi}x{wi} -> {ho}x{wo}" + ("" if ok else " (not an integer decimation)")


def square_stride_no_dilation(op, g):
    st = op.attrs.get("stride", 1)
    st = (st, st) if np.isscalar(st) else tuple(st)
    dl = op.attrs.get("dilation", 1)
    dl = (dl, dl) if np.isscalar(dl) else tuple(dl)
    ok = st[0] == st[1] and dl == (1, 1)
    return ok, f"stride {st}, dilation {dl}"


def _mult(a):
    from fractions import Fraction
    return Fraction(int(a["m"]), 1 << (31 - int(a["sh"]))) if int(a["sh"]) <= 31 else Fraction(int(a["m"]) << (int(a["sh"]) - 31))


def const_gain_ok(op, g):
    if op.attrs.get("rule"):
        return True, f"rule {op.attrs['rule']}"
    c = [n for n in op.inputs[:2] if g.t(n).is_const]
    if len(c) != 1 or "m" not in op.attrs:
        return False, "no constant operand / requant"
    ci = op.inputs.index(c[0])
    zc = op.attrs["z2"] if ci == 1 else op.attrs["z1"]
    vals = np.asarray(g.t(c[0]).data).reshape(-1).astype(np.int64)
    gains = [_mult(op.attrs) * (int(v) - zc) for v in vals]
    ok = all(0 < gg <= 1 for gg in gains)
    return ok, f"gain {float(max(gains)):.3f}" + ("" if ok else " outside (0, 1]")


def add_gains_ok(op, g):
    t1, t2, y = g.t(op.inputs[0]), g.t(op.inputs[1]), g.t(op.outputs[0])
    if any(t.quant is None for t in (t1, t2, y)):
        return False, "unquantised"
    g1, g2 = t1.quant.s / y.quant.s, t2.quant.s / y.quant.s
    ok = 0 < g1 <= 1 and 0 < g2 <= 1
    return ok, f"gains {g1:.3f}, {g2:.3f}" + ("" if ok else " outside (0, 1]")


def sub_offset_ok(op, g):
    a = op.attrs
    if "z1" not in a:
        return False, "no zero points"
    K = int(a["out_zp"]) - int(a["z1"]) + int(a["z2"]) + 128
    return K <= 255, f"K = {K}"


def lerp_plan_ok(op, g):
    from .codegen.lerp import why_not
    w = why_not(op, g)
    return not w, w or "ok"


def spatial_pad(op, g):
    p = op.attrs.get("paddings", [])
    ok = len(p) == 4 and tuple(p[0]) == (0, 0) and tuple(p[3]) == (0, 0)
    return ok, f"paddings {p}"


def three_channels(op, g):
    c = g.t(op.inputs[0]).shape[-1]
    return c == 3, f"{c} input channels"


def _spatial_crop(op, g):
    from .codegen.preproc import crop_geometry
    geo, why = crop_geometry(op, g)
    return geo is not None, why or "spatial crop"


def _box2_bilinear(op, g):
    from .codegen.preproc import bilinear_box2_exact
    return bilinear_box2_exact(op, g)


# ================================================================ needs
BLEND, LUT, COPY, RESAMPLE, CCONV = (Need("primitives.P.blend"), Need("primitives.P.lut"), Need("primitives.P.copy"),
                                     Need("primitives.P.resample"), Need("primitives.P.cconv"))
ADD, MULC, MULT = Need("caps.blend.add"), Need("caps.blend.mul_const.rule"), Need("caps.blend.mul_tensor.rule")
SATSUB, LANES4 = Need("caps.blend.satsub"), Need("lanes.per_pixel", "has", 4)
MAXMIN = Need("caps.compare.kind", "has", "satsub_minmax")
PRE8 = Pre("8-bit activations", eight_bit)
CONV_PRE = [PRE8, Pre("square stride, dilation 1 (runtime geometry)", square_stride_no_dilation),
            Pre(f"<= {MAX_TERMS} terms before saturation", terms_le(MAX_TERMS), True, ""),
            Pre(f"plane >= {MIN_PLANE}x{MIN_PLANE}", plane_ge(MIN_PLANE), False, ""),
            Pre(f"weight gain <= {MAX_WEIGHT_GAIN}", weight_gain_le(MAX_WEIGHT_GAIN), False, ""),
            Pre("spatial kernel (pointwise sums cannot use 8-bit accumulators)", not_pointwise, True, "")]


def _mac_conv(op, name, src, measured_on, notes=""):
    return Recipe(
        name, op,
        steps=[Step(Fill(dst="acc_p, acc_n", value=0, fmt="RGBA8888"), "per group of 4 output channels"),
               Step(Blend(src="x[ic]", dst="acc_p|acc_n", mode="mac", const="|w[oc..oc+3, ky, kx, ic]|",
                          offset="(ky, kx)", step="stride", fmt="RGBA8888"),
                    "per (group of 4 out ch, sign, input ch, tap) with nonzero weight"),
               Step(Cpu(fn="combine: (P - N) * gamma + bias -> requant, NHWC"))],
        needs=[BLEND, MULC, ADD, LANES4], pre=CONV_PRE, exactness=X.BEST_EFFORT, src=src, notes=notes,
        measured_on=tuple(measured_on), tags=("mac", "accumulate"))


def build():
    R = []
    # ---------------------------------------------------------------- convolutions (best-effort MAC accumulation)
    R.append(_mac_conv("CONV_2D", "conv2d.mac_blend", "(MNIST CNN 7.4x CMSIS, 98.18 %), (RA8P1 35 blits)",
                       ("nema_pico", "dave2d"), "per-term rounding by the engine rule; 8-bit P/N saturate"))
    R.append(Recipe(
        "conv2d.im2col_copy", "CONV_2D",
        steps=[Step(Copy(src="x", dst="cols[tap]", offset="(ky, kx)", step="stride"), "per tap"),
               Step(Cpu(fn="GEMM (CMSIS-NN) + requant"))],
        needs=[COPY], pre=[PRE8, Pre("stride 1 (stride 2 had 1,188 edge mismatches)", stride_is(1), True, ""),
                           Pre("spatial kernel (1x1 im2col is the input itself)", not_pointwise),
                           Pre("dilation 1", square_stride_no_dilation)],
        exactness=X.EXACT, src="(MNIST CNN conv1 0 mismatches; person detection layer 0 stride 2 failed)", measured_on=("nema_pico",),
        notes="exact: the engine only moves bytes"))
    R.append(_mac_conv("DEPTHWISE_CONV_2D", "dwconv.mac_blend", "(CIFAR-10 CNN 12 GPU layers), (RA8P1 1.0-1.86x)",
                       ("nema_pico", "dave2d")))
    # ESP32-P4 PPA (option B, gfxc.codegen.lerp): convex lerp chains on the fixed-alpha blend, exact rule
    for opn, nm in (("CONV_2D", "conv2d.lerp_chain"), ("DEPTHWISE_CONV_2D", "dwconv.lerp_chain")):
        R.append(Recipe(
            nm, opn,
            steps=[Step(Cpu(fn="phase planes: u8 input, 3 output columns per RGB888 pixel, 3*sx x sy phases")),
                   Step(Copy(src="Q[c,q,r] @ (m, mr)", dst="acc[o,sign]"), "per chain: first tap"),
                   Step(Blend(src="Q[c,q,r] @ (m, mr)", dst="acc[o,sign]", mode="lerp", const="stick-breaking alpha"),
                        "per further tap with nonzero weight (ascending |w|)"),
                   Step(Cpu(fn="combine: (G_P y_P - G_N y_N + C) >> sh, clamp, NHWC"))],
            needs=[BLEND, Need("caps.blend.lerp.rule", "eq", "ppa_srcover")],
            pre=[PRE8, Pre("lerp-chain plan (dilation 1, spatial kernel, constant weights)", lerp_plan_ok)],
            exactness=X.BEST_EFFORT, src="option B (estimate; blend rule ppa_srcover = measured table)",
            measured_on=("ppa",), tags=("lerp",),
            notes="per-pass blend rounding (rule ppa_srcover) and 8-bit alpha quantisation"))
    # STM32N6 DMA2D (): the same lerp chains on the DMA2D's fixed-alpha blend, rule floor((a f + (255-a) b)
    # / 255) (rules.lerp_floor255, measured exhaustively)
    for opn, nm in (("CONV_2D", "conv2d.lerp_chain_d2d"), ("DEPTHWISE_CONV_2D", "dwconv.lerp_chain_d2d")):
        R.append(Recipe(
            nm, opn,
            steps=[Step(Cpu(fn="phase planes: u8 input, 3 output columns per RGB888 pixel, 3*sx x sy phases")),
                   Step(Copy(src="Q[c,q,r] @ (m, mr)", dst="acc[o,sign]"), "per chain: first tap"),
                   Step(Blend(src="Q[c,q,r] @ (m, mr)", dst="acc[o,sign]", mode="lerp", const="stick-breaking alpha"),
                        "per further tap with nonzero weight (ascending |w|)"),
                   Step(Cpu(fn="combine: (G_P y_P - G_N y_N + C) >> sh, clamp, NHWC"))],
            needs=[BLEND, Need("caps.blend.lerp.rule", "eq", "lerp_floor255")],
            pre=[PRE8, Pre("lerp-chain plan (dilation 1, spatial kernel, constant weights)", lerp_plan_ok)],
            exactness=X.BEST_EFFORT, src="(gfxc.codegen.lerp with rule lerp_floor255)",
            measured_on=("dma2d",), tags=("lerp",),
            notes="per-pass blend rounding (rule lerp_floor255) and 8-bit alpha quantisation"))
    R.append(_mac_conv("CONV_1D", "conv1d.mac_blend", "(A4 HAR 3.0x, whole model)", ("nema_pico",)))
    R.append(_mac_conv("FIR", "fir.mac_blend", "catalogue s5 (one shifted MAC blit per tap)", ()))

    # ---------------------------------------------------------------- elementwise add
    R.append(Recipe("add.sat_u8", "ADD", steps=[Step(Blend(src="x2", dst="x1->y", mode="add"))], needs=[BLEND, ADD],
                    pre=[PRE8, Pre("uint8 pure addition", uint8_pure_add), Pre("equal scales", equal_scales),
                         Pre("no fused clamp", full_act_range)],
                    exactness=X.EXACT, src="RES:16, (NEMA); c=255 MAC (D/AVE)",
                    measured_on=("nema_pico", "dave2d"), notes="y = min(255, x1 + x2)"))
    R.append(Recipe(
        "add.offset_int8", "ADD",
        steps=[Step(Fill(dst="K", value="128 - (zo - z1 - z2)")),
               Step(Blend(src="K", dst="p", mode="satsub"), "p = u1 - K (sat 0)"),
               Step(Blend(src="u1", dst="q", mode="satsub"), "q = K - u1 (sat 0)"),
               Step(Blend(src="u2", dst="p", mode="add"), "r = sat(p + u2)"),
               Step(Blend(src="q", dst="r", mode="satsub"), "y = r - q (sat 0)")],
        needs=[BLEND, ADD, SATSUB], pre=[Pre("int8", int8_ops), Pre("equal scales", equal_scales),
                                         Pre("no fused clamp", full_act_range)],
        exactness=X.EXACT, src="algebra over measured satsub and add; not run end to end",
        notes="offset bytes u = q + 128: y = clamp(u1 + u2 - K, 0, 255); K < 0: y = sat(sat(u1 - K) + u2); K > 255: q saturates (one more add)"))
    R.append(Recipe("add.rescale_mac", "ADD",
                    steps=[Step(Fill(dst="acc", value="0")), Step(Blend(src="x1", dst="acc", mode="mac", const="g1")),
                           Step(Blend(src="x2", dst="acc", mode="mac", const="g2"))],
                    needs=[BLEND, MULC, ADD], pre=[PRE8, Pre("gains in (0, 1]", add_gains_ok)], exactness=X.BEST_EFFORT,
                    src="catalogue s5 (gains <= 1, engine rounding)", notes="different input scales"))

    # ---------------------------------------------------------------- multiply
    R.append(Recipe("mul.const_mac", "MUL",
                    steps=[Step(Fill(dst="y", value=0)), Step(Blend(src="x", dst="y", mode="mac", const="c"))],
                    needs=[BLEND, MULC], pre=[PRE8, Pre("one constant operand", one_const_input),
                                              Pre("gain in (0, 1] (or engine rule)", const_gain_ok)],
                    exactness=X.EXACT_BY_RULE, rule_key="caps.blend.mul_const.rule",
                    src="(NEMA), (D/AVE)", measured_on=("nema_pico", "dave2d"),
                    notes="gain <= 1 per pass; exact only if the CPU reference uses the engine rule"))
    R.append(Recipe("mul.tensor", "MUL", steps=[Step(Blend(src="x1", dst="x2->y", mode="mul_tensor"))],
                    needs=[BLEND, MULT], pre=[PRE8, Pre("two activation operands", two_act_inputs)],
                    exactness=X.EXACT_BY_RULE, rule_key="caps.blend.mul_tensor.rule", src="",
                    measured_on=("nema_pico",)))

    # ---------------------------------------------------------------- pooling
    R.append(Recipe("avgpool.bilinear_2to1", "AVERAGE_POOL_2D",
                    steps=[Step(Resample(filter="bilinear", scale=(0.5, 0.5)))],
                    needs=[RESAMPLE, Need("caps.resample.rule", "eq", "w4_7_9_2to1")],
                    pre=[PRE8, Pre("2x2 stride 2 VALID", pool_is(2, 2))], exactness=X.BEST_EFFORT,
                    src=", RES:18 ((7a+9b)>>4, max error 17)", measured_on=("nema_pico",),
                    notes="rule must be modelled in training"))
    # RA8P1 D/AVE 2D: 2:1 bilinear (coordinate 2k + 0.5) = per-axis floor((p + q) / 2), on
    # stacked 4-channel group planes like the NEMA recipe; the floor means differ from the rounded CPU average pool by
    # -1 LSB wherever the 2x2 sum leaves a remainder of 2 or 3 (about half the windows): best-effort only
    R.append(Recipe("avgpool.dave_bl2", "AVERAGE_POOL_2D",
                    steps=[Step(Resample(filter="bilinear", scale=(0.5, 0.5)))],
                    needs=[RESAMPLE, Need("caps.resample.rule", "eq", "dave_bl2_2to1")],
                    pre=[PRE8, Pre("2x2 stride 2 VALID", pool_is(2, 2))], exactness=X.BEST_EFFORT,
                    src="(D/AVE per-axis floor mean, exhaustive)", measured_on=("dave2d",),
                    notes="floor of the 2x2 mean in u8 offset bytes; CPU pools round half up / half away from zero"))
    # ESP32-P4 PPA: SRM scale 0.5 = rounded 2x2 box mean (a+b+c+d+2)>>2 on RGB888 3-channel group
    # planes (u8-offset bytes): floor((s + 2) / 4) = gfxc rounding half_up exactly; TFLite int8 (half away from zero)
    # differs by +1 only for negative sums = 2 mod 4, hence the best-effort twin.
    R.append(Recipe("avgpool.srm_box2", "AVERAGE_POOL_2D",
                    steps=[Step(Cpu(fn="pack NHWC -> RGB888 3-channel planes (u8 offset)")),
                           Step(Resample(filter="box2", scale=(0.5, 0.5))),
                           Step(Cpu(fn="unpack planes -> NHWC"))],
                    needs=[RESAMPLE, Need("caps.resample.rule", "eq", "box2_rnd")],
                    pre=[PRE8, Pre("2x2 stride 2 VALID", pool_is(2, 2)), Pre("no fused clamp", full_act_range),
                         Pre("same in/out quantisation", same_quant),
                         Pre("rounding half up (uint8, or the plain-C reference pool)", pool_half_up)],
                    exactness=X.EXACT, src="(box2_rnd), ops/ml.py ref_avgpool", measured_on=("esp32p4_ppa",),
                    notes="ESP32-P4 SRM; RGB888 planes so the alpha lane is not used"))
    R.append(Recipe("avgpool.srm_box2_tflite", "AVERAGE_POOL_2D",
                    steps=[Step(Cpu(fn="pack NHWC -> RGB888 3-channel planes (u8 offset)")),
                           Step(Resample(filter="box2", scale=(0.5, 0.5))),
                           Step(Cpu(fn="unpack planes -> NHWC"))],
                    needs=[RESAMPLE, Need("caps.resample.rule", "eq", "box2_rnd")],
                    pre=[PRE8, Pre("2x2 stride 2 VALID", pool_is(2, 2)), Pre("no fused clamp", full_act_range),
                         Pre("same in/out quantisation", same_quant)],
                    exactness=X.BEST_EFFORT, src="; TFLite int8 rounds half away from zero",
                    measured_on=("esp32p4_ppa",),
                    notes="int8 half-away pools: +1 LSB where the window sum is negative and = 2 mod 4"))
    R.append(Recipe("avgpool.mac", "AVERAGE_POOL_2D",
                    steps=[Step(Fill(dst="acc", value=0)),
                           Step(Blend(src="x", dst="acc", mode="mac", const="~255/n", offset="(ky, kx)", step="stride"),
                                "per tap"),
                           Step(Cpu(fn="none (or GPU point decimation)"))],
                    needs=[BLEND, MULC, ADD], pre=[PRE8], exactness=X.BEST_EFFORT, src="catalogue s5 (D/AVE, inferred)"))
    R.append(Recipe(
        "maxpool.satsub_gpu", "MAX_POOL_2D",
        steps=[Step(Copy(src="x", dst="m", offset="(0, 0)")),
               Step(Blend(src="x", dst="m", mode="satsub", offset="(ky, kx)"), "per tap: d = x_tap - m (sat 0)"),
               Step(Blend(src="d", dst="m", mode="add"), "m = sat(m + d) = max"),
               Step(Copy(src="m", dst="y", step="stride", offset="phase")), ],
        needs=[BLEND, ADD, SATSUB, MAXMIN, Need("caps.resample.point_decimation_exact", "eq", True)],
        pre=[PRE8, Pre("VALID padding", valid_or_covering), Pre("no fused clamp", full_act_range)],
        exactness=X.EXACT, src="(max/min), (2:1 point decimation, phase select)",
        measured_on=("nema_pico",), notes="fully on the engine"))
    R.append(Recipe(
        "maxpool.satsub_cpu_decimate", "MAX_POOL_2D",
        steps=[Step(Copy(src="x", dst="m")),
               Step(Blend(src="x", dst="m", mode="satsub", offset="(ky, kx)"), "per tap"),
               Step(Blend(src="d", dst="m", mode="add"), "per tap"),
               Step(Cpu(fn="decimate m[::s, ::s]"))],
        needs=[BLEND, ADD, SATSUB, MAXMIN],
        pre=[PRE8, Pre("VALID padding", valid_or_covering), Pre("no fused clamp", full_act_range)],
        exactness=X.EXACT, src="algebra; satsub measured (NEMA), (D/AVE)",
        measured_on=("nema_pico",), notes="decimation on the CPU (D/AVE decimation unmeasured)"))

    R.append(Recipe(
        "maxpool.satsub_phase", "MAX_POOL_2D",
        steps=[Step(Cpu(fn="pack NHWC -> 4-channel u8 phase planes (pad = u8 0)")),
               Step(Blend(src="x[shift]", dst="t", mode="satsub"), "per step: t = x_shift - m (sat 0)"),
               Step(Blend(src="t", dst="m", mode="add"), "m = sat(m + t) = max (in place, doubling windows)"),
               Step(Cpu(fn="unpack phase plane (0, 0) -> NHWC, fused clamp"))],
        needs=[BLEND, ADD, SATSUB], pre=[PRE8], exactness=X.EXACT,
        src="; satsub measured (NEMA), (D/AVE); max = b + (a (-) b)",
        measured_on=("nema_pico", "dave2d"),
        notes="any window / stride / VALID or SAME; no engine decimation (CPU phase planes)"))

    # ---------------------------------------------------------------- unary 8-bit ops: one generic LUT recipe each
    for name, d in sorted(all_ops().items()):
        if d.table is not None:
            R.append(Recipe(f"{name.lower()}.lut", name, steps=[Step(Lut(src="x", dst="y", table="op table", lanes=1))],
                            needs=[LUT, Need("caps.lut.entries", "ge", 256)], pre=[PRE8], exactness=X.EXACT,
                            src=", RES:13 (NEMA); (D/AVE, 256 entries)", measured_on=("nema_pico", "dave2d"),
                            notes="any unary 8-bit op is a 256-entry table; up to 4 tables per pass"))
    R.append(Recipe("threshold.colorkey", "THRESHOLD", steps=[Step(Rop(kind="colorkey_range", args="[T, 255]"))],
                    needs=[Need("caps.compare.kind", "has", "colorkey_range")], pre=[PRE8], exactness=X.BEST_EFFORT,
                    src="(inclusivity undocumented)"))

    # ---------------------------------------------------------------- resize
    R.append(Recipe("resize_bilinear.resample", "RESIZE_BILINEAR", steps=[Step(Resample(filter="bilinear", scale="out/in"))],
                    needs=[RESAMPLE, Need("caps.resample.filters", "has", "bilinear")], pre=[PRE8],
                    exactness=X.BEST_EFFORT, src="RES:80, (with RGB565->grey: 29x)", measured_on=("nema_pico",),
                    notes="engine weights differ from TFLite 10-bit weights"))
    R.append(Recipe("resize_nn.point_decimate", "RESIZE_NEAREST_NEIGHBOR",
                    steps=[Step(Copy(src="x", dst="y", step="in/out", offset="phase"))],
                    needs=[COPY, Need("caps.resample.point_decimation_exact", "eq", True)],
                    pre=[PRE8, Pre("integer decimation", integer_downscale)], exactness=X.EXACT,
                    src="(2:1 and 4:1, any phase)", measured_on=("nema_pico",)))
    R.append(Recipe("resize_nn.resample", "RESIZE_NEAREST_NEIGHBOR", steps=[Step(Resample(filter="nearest", scale="out/in"))],
                    needs=[RESAMPLE, Need("caps.resample.filters", "has", "nearest")], pre=[PRE8],
                    exactness=X.BEST_EFFORT, src="sample model (NEMA) vs TFLite float index"))

    # the PPA SRM 0.5 box mean equals TFLite's uint8 2:1 half-pixel bilinear resize exactly (per-instance proof
    # gfxc.codegen.preproc.bilinear_box2_exact on the reference's own weights)
    R.append(Recipe("resize_bilinear.srm_box2", "RESIZE_BILINEAR", steps=[Step(Resample(filter="box2", scale=(0.5, 0.5)))],
                    needs=[RESAMPLE, Need("caps.resample.rule", "eq", "box2_rnd")],
                    pre=[PRE8, Pre("RGB input", three_channels), Pre("uint8 2:1 half-pixel (reference taps 2k, 2k+1 at 1/2)",
                                                                     _box2_bilinear)],
                    exactness=X.EXACT, src="(box2_rnd); reference weights 512/1024 at 2:1 half-pixel",
                    measured_on=("esp32p4_ppa",), notes="; codegen gpu_resize (gfxc.codegen.preproc)"))
    # a unit-stride spatial crop is a byte move: one engine copy of the crop rectangle per sample
    R.append(Recipe("strided_slice.copy", "STRIDED_SLICE", steps=[Step(Copy(src="x", dst="y", offset="(top, left)"))],
                    needs=[COPY], pre=[PRE8, Pre("unit strides, whole channel axis", _spatial_crop)],
                    exactness=X.EXACT, src="copy PROTO:16-17 / (NEMA), (D/AVE), TRM p.2265 (PPA)",
                    measured_on=("nema_pico", "dave2d"), notes="; codegen gpu_copy (gfxc.codegen.preproc)"))

    # ---------------------------------------------------------------- colour conversion
    R.append(Recipe("color_convert.cconv", "COLOR_CONVERT", steps=[Step(CConv(rule="board cconv rule"))],
                    needs=[CCONV, Need("caps.cconv.modes")], pre=[PRE8, Pre("RGB input", three_channels)],
                    exactness=X.EXACT_BY_RULE, rule_key="caps.cconv.modes", src="RES:19, (NEMA)",
                    measured_on=("nema_pico",), notes="exact only if the op's rule is the engine's"))

    # ---------------------------------------------------------------- subtract / |a-b| / pad / RGB565
    R.append(Recipe(
        "sub.offset_int8", "SUB",
        steps=[Step(Blend(src="u2", dst="P", mode="satsub"), "P = u1 - u2 (sat 0)"),
               Step(Blend(src="u1", dst="N", mode="satsub"), "N = u2 - u1 (sat 0)"),
               Step(Fill(dst="K", value="zo - z1 + z2 + 128")),
               Step(Blend(src="K", dst="P", mode="add"), "K >= 0: y = sat(P + K) - N; K < 0: y = P - |K|")],
        needs=[BLEND, ADD, SATSUB],
        pre=[PRE8, Pre("int8", int8_ops), Pre("equal scales", equal_scales), Pre("no fused clamp", full_act_range),
             Pre("offset K <= 255", sub_offset_ok)],
        exactness=X.EXACT, src="algebra over measured satsub and add; exactly one of P, N is non-zero"))
    R.append(Recipe(
        "absdiff.satsub", "ABSDIFF",
        steps=[Step(Blend(src="b", dst="P", mode="satsub"), "a - b (sat 0)"),
               Step(Blend(src="a", dst="N", mode="satsub"), "b - a (sat 0)"),
               Step(Blend(src="N", dst="P", mode="add"), "|a - b| (one term is 0)")],
        needs=[BLEND, ADD, SATSUB], pre=[PRE8], exactness=X.EXACT,
        src="|a-b| = satsub(a,b) + satsub(b,a); satsub measured exact (NEMA), (D/AVE)"))
    R.append(Recipe("pad.fill_copy", "PAD",
                    steps=[Step(Fill(dst="y", value="zero point")), Step(Copy(src="x", dst="y", offset="(-pt, -pl)"))],
                    needs=[COPY, Need("primitives.P.fill")], pre=[PRE8, Pre("spatial padding only", spatial_pad)],
                    exactness=X.EXACT, src="fill (texop c1=c2), copy PROTO:16-17 /",
                    measured_on=("nema_pico", "dave2d")))
    R.append(Recipe("rgb565_unpack.copy", "RGB565_UNPACK",
                    steps=[Step(Copy(src="x", dst="rgba", src_fmt="RGB565", fmt="RGBA8888")),
                           Step(Cpu(fn="drop alpha lane"))],
                    needs=[COPY, Need("caps.format.rgb565_read", "eq", "bit_replicate")], pre=[],
                    exactness=X.EXACT, src="NEMA RGB565 read bit-replicated, measured (c565 2048/2048)",
                    measured_on=("nema_pico",)))

    # ---------------------------------------------------------------- layout
    R.append(Recipe("reshape.view", "RESHAPE", steps=[], needs=[], pre=[], exactness=X.EXACT, src="no data movement",
                    tags=("view",)))
    for r in R:
        get(r.op)                                           # op must exist
        add_recipe(r)


build()


def _attach_lowerings():
    """Every recipe gets its lowering (gfxc.lower); a recipe without one fails loudly in tests."""
    from . import lower
    from .ops import all_ops
    for d in all_ops().values():
        for r in d.recipes:
            r.lower = lower.lowering_for(r.name)


_attach_lowerings()
