"""ML ops: CPU references bit-exact to the TFLite int8 reference kernels (reference_integer_ops / reference_ops).

All kernels take the batch from the input array (graph shapes say N=1; a sweep may feed N images at once).
Integer parameters (multipliers, zero points, activation range) live in op.attrs and are derived once by the op's
`prepare` from tensor scales with TFLite's Prepare arithmetic; hand-built graphs may set them directly.
"""
from __future__ import annotations

import math

import numpy as np

from ..ir import NP_DTYPE, Graph, Op
from ..quant import DTYPE_RANGE, act_range, mbqm, mbqm_single, quantize_multiplier, rdbpot, srdhm
from . import OpDef, register

I64 = np.int64


# ================================================================ shared helpers
def out_dtype(g: Graph, op: Op, k=0) -> str:
    return g.t(op.outputs[k]).dtype


def finish(acc, op: Op, g: Graph, k=0):
    """+ out zero point, clamp to the activation range, cast to the output dtype."""
    a = op.attrs
    y = np.clip(acc + a["out_zp"], a["act_min"], a["act_max"])
    return y.astype(NP_DTYPE[out_dtype(g, op, k)])


def _lazy(a: dict, key: str, fn):
    """a.setdefault(key, fn()) without evaluating fn when the key is set (hand-built graphs may lack quant)."""
    if key not in a:
        a[key] = fn()


def bcast_inputs(op: Op, g: Graph, xs):
    """activation operands of an elementwise op with a lower rank than the output (SINet's squeeze-excite MUL
    [1, 12] x [1, 64, 64, 12]) get unit axes after their batch axis, so numpy broadcasts them as TFLite does (by the
    trailing axes of the graph shapes; the arrays carry the batch first)."""
    r = len(g.t(op.outputs[0]).shape)
    out = []
    for n, x in zip(op.inputs, xs):
        if x is not None and n and not g.t(n).is_const and len(g.t(n).shape) < r:
            x = np.asarray(x)
            x = x.reshape((x.shape[0],) + (1,) * (r - len(g.t(n).shape)) + x.shape[1:])
        out.append(x)
    return out


def _pair(v):
    return (int(v), int(v)) if np.isscalar(v) else (int(v[0]), int(v[1]))


def out_and_pad(in_size: int, k: int, stride: int, dil: int, padding: str):
    """TFLite ComputeOutSize + ComputePaddingWithOffset -> (out, pad_before, pad_after)."""
    eff = (k - 1) * dil + 1
    if padding == "SAME":
        out = (in_size + stride - 1) // stride
    elif padding == "VALID":
        out = (in_size + stride - eff) // stride
    else:
        raise ValueError(padding)
    total = max((out - 1) * stride + eff - in_size, 0)
    if padding == "VALID":
        return out, 0, 0
    return out, total // 2, total - total // 2


def taps(xp, kh, kw, sh, sw, dh, dw, ho, wo):
    """Yield (ky, kx, view [N,Ho,Wo,C]) of the padded input for each filter tap."""
    for ky in range(kh):
        for kx in range(kw):
            y0, x0 = ky * dh, kx * dw
            yield ky, kx, xp[:, y0:y0 + sh * (ho - 1) + 1:sh, x0:x0 + sw * (wo - 1) + 1:sw, :]


def _zp_shift_pad(x, zp, ph, pw, dtype=np.float64):
    """x - zp as float (exact for 8-bit data), zero-padded (zero == input zero point == skipped tap in TFLite)."""
    xs = x.astype(dtype)
    xs -= dtype(zp)
    return np.pad(xs, ((0, 0), ph, pw, (0, 0)))


F32_EXACT = float(1 << 24)        # float32 holds every integer of magnitude <= 2^24 exactly


def _acc_dtype(x, zp, w_abs_sum: float):
    """float32 when every partial sum of the accumulation is an integer of magnitude < 2^24, so float32 sums are
    exact in any order: |partial sum| <= max|x - zp| * max over output channels of sum |w - w_zp|;
    otherwise float64 (exact below 2^53, as before)."""
    info = np.iinfo(x.dtype) if np.issubdtype(x.dtype, np.integer) else None
    if info is None:
        return np.float64
    xb = max(abs(int(info.max) - int(zp)), abs(int(info.min) - int(zp)))
    return np.float32 if xb * w_abs_sum < F32_EXACT else np.float64


def conv_multipliers(s_in: float, w_scales, s_out: float, n: int):
    """PopulateConvolutionQuantizationParams: eff = double(s_in) * double(s_w[c]) / double(s_out)."""
    ws = np.broadcast_to(np.asarray(w_scales, np.float32), (n,))
    mq = [quantize_multiplier(float(s_in) * float(w) / float(s_out)) for w in ws]
    return [m for m, _ in mq], [s for _, s in mq]


def _prepare_common(op: Op, g: Graph, n_out_ch: int):
    a = op.attrs
    x, w, y = g.t(op.inputs[0]), g.t(op.inputs[1]), g.t(op.outputs[0])
    if "m0" not in a:
        a["m0"], a["shift"] = conv_multipliers(x.quant.s, w.quant.scale, y.quant.s, n_out_ch)
    _lazy(a, "in_zp", lambda: x.quant.zp)
    _lazy(a, "w_zp", lambda: int(w.quant.zero_point[0]) if w.quant is not None else 0)
    _lazy(a, "out_zp", lambda: y.quant.zp)
    if "act_min" not in a:
        a["act_min"], a["act_max"] = act_range(a.get("activation", "NONE"), y.quant.s, y.quant.zp, y.dtype)


def _requant_conv(acc, op: Op):
    """attrs.rounding: "double" (default; TFLM, CMSIS-NN, LiteRT conv) | "single" (TFLITE_SINGLE_ROUNDING; LiteRT FC)."""
    a = op.attrs
    f = mbqm_single if a.get("rounding", "double") == "single" else mbqm
    return f(acc, np.asarray(a["m0"], I64), np.asarray(a["shift"], I64))


def _bias(xs, op, n):
    b = xs[2] if len(xs) > 2 and xs[2] is not None else None
    return np.zeros(n, I64) if b is None else b.astype(I64)


# ================================================================ CONV_2D
def prepare_conv2d(op: Op, g: Graph):
    _prepare_common(op, g, g.t(op.inputs[1]).shape[0])


def conv2d_acc(x, w, op: Op):
    """int64 accumulators [N,Ho,Wo,Co] of sum w*(x - in_zp) (no bias). w: [Co,KH,KW,Ci] int8."""
    a = op.attrs
    co, kh, kw, ci = w.shape
    sh, sw = _pair(a.get("stride", 1))
    dh, dw = _pair(a.get("dilation", 1))
    n, h, wd, c = x.shape
    groups = c // ci
    if groups != 1:
        raise NotImplementedError("grouped CONV_2D")
    ho, pt, pb = out_and_pad(h, kh, sh, dh, a.get("padding", "SAME"))
    wo, pl, pr = out_and_pad(wd, kw, sw, dw, a.get("padding", "SAME"))
    wf = w.astype(np.float64) - a.get("w_zp", 0)
    ft = _acc_dtype(x, a["in_zp"], float(np.abs(wf).reshape(co, -1).sum(1).max(initial=0)))
    wf = wf.astype(ft)
    xp = _zp_shift_pad(x, a["in_zp"], (pt, pb), (pl, pr), ft)
    acc = np.zeros((n, ho, wo, co), ft)
    for ky, kx, v in taps(xp, kh, kw, sh, sw, dh, dw, ho, wo):
        acc += v @ wf[:, ky, kx, :].T                         # exact: integer partial sums below 2^24 / 2^53
    return np.rint(acc).astype(I64)


def ref_conv2d(op: Op, g: Graph, xs):
    x, w = xs[0], xs[1]
    acc = conv2d_acc(x, w, op) + _bias(xs, op, w.shape[0])
    return [finish(_requant_conv(acc, op), op, g)]


register(OpDef("CONV_2D", ref_conv2d, "ml", prepare_conv2d,
               doc="2-D convolution, int8 per-channel (TFLite reference_integer_ops::ConvPerChannel)"))


# ================================================================ DEPTHWISE_CONV_2D
def prepare_dwconv(op: Op, g: Graph):
    _prepare_common(op, g, g.t(op.inputs[1]).shape[3])


def ref_dwconv(op: Op, g: Graph, xs):
    x, w = xs[0], xs[1]
    a = op.attrs
    _, kh, kw, co = w.shape
    n, h, wd, ci = x.shape
    mult = int(a.get("depth_multiplier", co // ci))
    sh, sw = _pair(a.get("stride", 1))
    dh, dw = _pair(a.get("dilation", 1))
    ho, pt, pb = out_and_pad(h, kh, sh, dh, a.get("padding", "SAME"))
    wo, pl, pr = out_and_pad(wd, kw, sw, dw, a.get("padding", "SAME"))
    wf = w[0].astype(np.float64) - a.get("w_zp", 0)
    ft = _acc_dtype(x, a["in_zp"], float(np.abs(wf).sum((0, 1)).max(initial=0)))
    wf = wf.astype(ft)
    xp = _zp_shift_pad(x, a["in_zp"], (pt, pb), (pl, pr), ft)
    if mult != 1:
        xp = np.repeat(xp, mult, axis=-1)                      # output channel oc reads input channel oc // mult
    acc = np.zeros((n, ho, wo, co), ft)
    tmp = np.empty_like(acc)
    for ky, kx, v in taps(xp, kh, kw, sh, sw, dh, dw, ho, wo):
        np.multiply(v, wf[ky, kx], out=tmp)                   # exact: integer partial sums below 2^24 / 2^53
        acc += tmp
    acc = np.rint(acc).astype(I64) + _bias(xs, op, co)
    return [finish(_requant_conv(acc, op), op, g)]


register(OpDef("DEPTHWISE_CONV_2D", ref_dwconv, "ml", prepare_dwconv,
               doc="depthwise 2-D convolution, int8 per-channel (reference_integer_ops::DepthwiseConvPerChannel)"))


# ================================================================ TRANSPOSE_CONV
def tconv_pads(op: Op, g: Graph) -> tuple[int, int]:
    """(pad_top, pad_left) of TFLite TransposeConv: ComputePaddingHeightWidth run on the OUTPUT size as the forward
    conv's input (LiteRT transpose_conv.cc, TFLM transpose_conv.cc), dilation 1."""
    a = op.attrs
    w, y = g.t(op.inputs[1]), g.t(op.outputs[0])
    sh, sw = _pair(a.get("stride", 1))
    return (out_and_pad(int(y.shape[1]), int(w.shape[1]), sh, 1, a.get("padding", "SAME"))[1],
            out_and_pad(int(y.shape[2]), int(w.shape[2]), sw, 1, a.get("padding", "SAME"))[1])


def prepare_tconv(op: Op, g: Graph):
    _prepare_common(op, g, g.t(op.inputs[1]).shape[0])


def ref_tconv(op: Op, g: Graph, xs):
    """reference_integer_ops::TransposeConv: scatter sum (x - in_zp) * w into the output grid (in-bounds only), +
    bias, per-channel MultiplyByQuantizedMultiplier (attrs.rounding), + out_zp, clamp."""
    a = op.attrs
    x, w = xs[0].astype(I64) - a["in_zp"], xs[1].astype(I64)
    yt = g.t(op.outputs[0])
    n, h, wd, ci = x.shape
    co, kh, kw, _ = w.shape
    ho, wo = int(yt.shape[1]), int(yt.shape[2])
    sh, sw = _pair(a.get("stride", 1))
    pt, pl = tconv_pads(op, g)
    acc = np.zeros((n, ho, wo, co), I64)
    for ky in range(kh):
        oy = np.arange(h) * sh - pt + ky
        my = (oy >= 0) & (oy < ho)
        for kx in range(kw):
            ox = np.arange(wd) * sw - pl + kx
            mx = (ox >= 0) & (ox < wo)
            part = x[:, my][:, :, mx] @ w[:, ky, kx, :].T          # [n, h', w', co]
            acc[:, oy[my][:, None], ox[mx][None, :], :] += part
    acc = acc + _bias(xs, op, co)
    return [finish(_requant_conv(acc, op), op, g)]


register(OpDef("TRANSPOSE_CONV", ref_tconv, "ml", prepare_tconv,
               doc="transposed convolution, int8 per-channel weights [Co, KH, KW, Ci] "
                   "(reference_integer_ops::TransposeConv); inputs [x, w, bias]"))


# ================================================================ FULLY_CONNECTED
def prepare_fc(op: Op, g: Graph):
    _prepare_common(op, g, g.t(op.inputs[1]).shape[0])


def ref_fc(op: Op, g: Graph, xs):
    x, w = xs[0], xs[1]
    a = op.attrs
    co, d = w.shape
    xf = x.reshape(-1, d).astype(np.float64) - a["in_zp"]
    acc = np.rint(xf @ (w.astype(np.float64) - a.get("w_zp", 0)).T).astype(I64) + _bias(xs, op, co)
    y = finish(_requant_conv(acc, op), op, g)
    yshape = g.t(op.outputs[0]).shape
    return [y.reshape((-1,) + tuple(yshape[1:]))]


register(OpDef("FULLY_CONNECTED", ref_fc, "ml", prepare_fc,
               doc="fully connected, int8 per-tensor or per-channel weights (reference_integer_ops::FullyConnected)"))


# ================================================================ ADD
def prepare_add(op: Op, g: Graph):
    a = op.attrs
    t1, t2, y = g.t(op.inputs[0]), g.t(op.inputs[1]), g.t(op.outputs[0])
    if "m1" not in a:
        a["left_shift"] = 15 if y.dtype == "int16" else 20
        s1, s2, so = np.float32(t1.quant.s), np.float32(t2.quant.s), np.float32(y.quant.s)
        twice_max = 2.0 * float(max(s1, s2))                  # 2 * std::max(float, float) -> double
        a["m1"], a["sh1"] = quantize_multiplier(float(s1) / twice_max)
        a["m2"], a["sh2"] = quantize_multiplier(float(s2) / twice_max)
        a["mo"], a["sho"] = quantize_multiplier(twice_max / float(np.float32((1 << a["left_shift"]) * so)))
    _lazy(a, "z1", lambda: t1.quant.zp)
    _lazy(a, "z2", lambda: t2.quant.zp)
    _lazy(a, "out_zp", lambda: y.quant.zp)
    if "act_min" not in a:
        a["act_min"], a["act_max"] = act_range(a.get("activation", "NONE"), y.quant.s, y.quant.zp, y.dtype)


def ref_add(op: Op, g: Graph, xs):
    a = op.attrs
    xs = bcast_inputs(op, g, xs)
    v1 = (xs[0].astype(I64) - a["z1"]) << a["left_shift"]
    v2 = (xs[1].astype(I64) - a["z2"]) << a["left_shift"]
    s2 = -1 if op.type == "SUB" else 1
    raw = mbqm(v1, a["m1"], a["sh1"]) + s2 * mbqm(v2, a["m2"], a["sh2"])
    return [finish(mbqm(raw, a["mo"], a["sho"]), op, g)]


register(OpDef("ADD", ref_add, "ml", prepare_add, elementwise=True,
               doc="elementwise add with rescaling, broadcast (reference_integer_ops::Add, left_shift 20)"))
register(OpDef("SUB", ref_add, "ml", prepare_add, elementwise=True,
               doc="elementwise subtract with rescaling, broadcast (TFLite sub: add arithmetic, second term negated)"))


# ================================================================ MUL
def prepare_mul(op: Op, g: Graph):
    a = op.attrs
    if a.get("rule"):
        return
    t1, t2, y = g.t(op.inputs[0]), g.t(op.inputs[1]), g.t(op.outputs[0])
    if "m" not in a:
        real = np.float32(t1.quant.s) * np.float32(t2.quant.s) / np.float32(y.quant.s)   # float math as in mul.cc
        a["m"], a["sh"] = quantize_multiplier(float(real))
    _lazy(a, "z1", lambda: t1.quant.zp)
    _lazy(a, "z2", lambda: t2.quant.zp)
    _lazy(a, "out_zp", lambda: y.quant.zp)
    if "act_min" not in a:
        a["act_min"], a["act_max"] = act_range(a.get("activation", "NONE"), y.quant.s, y.quant.zp, y.dtype)


def ref_mul(op: Op, g: Graph, xs):
    a = op.attrs
    if a.get("rule"):                     # CPU reference adopts an engine rule (exact-by-rule recipes), uint8 bytes
        from .. import rules
        x1, x2 = (np.asarray(v).astype(I64) for v in xs[:2])
        if any(g.t(n).is_const for n in op.inputs[:2]):
            fn = rules.rule("mul_const", a["rule"])
            xv, c = (x2, x1) if g.t(op.inputs[0]).is_const else (x1, x2)
            y = fn(xv, c)
        else:
            y = rules.rule("mul_tensor", a["rule"])(x1, x2)
        return [np.clip(y, 0, 255).astype(NP_DTYPE[out_dtype(g, op)])]
    xs = bcast_inputs(op, g, xs)
    p = (xs[0].astype(I64) - a["z1"]) * (xs[1].astype(I64) - a["z2"])
    return [finish(mbqm(p, a["m"], a["sh"]), op, g)]


register(OpDef("MUL", ref_mul, "ml", prepare_mul, elementwise=True,
               doc="elementwise multiply with rescaling, broadcast (reference_integer_ops::Mul)"))


# ================================================================ pooling
def prepare_pool(op: Op, g: Graph):
    a = op.attrs
    y = g.t(op.outputs[0])
    _lazy(a, "out_zp", lambda: y.quant.zp if y.quant else 0)
    if "act_min" not in a:
        if y.quant is None:
            a["act_min"], a["act_max"] = DTYPE_RANGE[y.dtype]
        else:
            a["act_min"], a["act_max"] = act_range(a.get("activation", "NONE"), y.quant.s, y.quant.zp, y.dtype)


def _pool_windows(x, op: Op, fill):
    a = op.attrs
    fh, fw = _pair(a["filter"])
    sh, sw = _pair(a.get("stride", a["filter"]))
    n, h, w, c = x.shape
    ho, pt, pb = out_and_pad(h, fh, sh, 1, a.get("padding", "VALID"))
    wo, pl, pr = out_and_pad(w, fw, sw, 1, a.get("padding", "VALID"))
    xp = np.pad(x.astype(I64), ((0, 0), (pt, pb), (pl, pr), (0, 0)), constant_values=fill)
    valid = np.pad(np.ones((1, h, w, 1), I64), ((0, 0), (pt, pb), (pl, pr), (0, 0)))
    return taps(xp, fh, fw, sh, sw, 1, 1, ho, wo), taps(valid, fh, fw, sh, sw, 1, 1, ho, wo)


def ref_avgpool(op: Op, g: Graph, xs):
    tx, tv = _pool_windows(xs[0], op, 0)
    acc = cnt = 0
    for (_, _, v), (_, _, m) in zip(tx, tv):
        acc = acc + v
        cnt = cnt + m
    half = cnt // 2
    a = op.attrs
    if a.get("rounding", "away") == "half_up":                # plain C (boards/.../src/nn.c cpu_pool2): floor((s+n/2)/n)
        q = (acc + half) // cnt
    else:                                                     # TFLite / CMSIS-NN: round half away from zero
        num = np.where(acc > 0, acc + half, acc - half)
        q = np.sign(num) * (np.abs(num) // cnt)               # C truncating division
    return [np.clip(q, a["act_min"], a["act_max"]).astype(NP_DTYPE[out_dtype(g, op)])]


def ref_maxpool(op: Op, g: Graph, xs):
    tx, _ = _pool_windows(xs[0], op, -(1 << 40))
    m = None
    for _, _, v in tx:
        m = v if m is None else np.maximum(m, v)
    a = op.attrs
    return [np.clip(m, a["act_min"], a["act_max"]).astype(NP_DTYPE[out_dtype(g, op)])]


register(OpDef("AVERAGE_POOL_2D", ref_avgpool, "ml", prepare_pool,
               doc="average pool, int8 (reference_integer_ops::AveragePool: round half away from zero; attrs.rounding "
                   "'half_up' = the plain-C reference, gfxc.reference.apply_flavor)"))
register(OpDef("MAX_POOL_2D", ref_maxpool, "ml", prepare_pool, doc="max pool (reference_integer_ops::MaxPool)"))


# ================================================================ RESHAPE
def ref_reshape(op: Op, g: Graph, xs):
    shp = g.t(op.outputs[0]).shape
    return [xs[0].reshape((xs[0].shape[0],) + tuple(shp[1:]))]


register(OpDef("RESHAPE", ref_reshape, "layout", doc="reshape (data unchanged; batch kept)"))


# ================================================================ CONCATENATION
def ref_concat(op: Op, g: Graph, xs):
    """Join along attrs.axis (>= 1; the batch axis stays free). 8-bit inputs are copied unchanged: TFLM and LiteRT
    concatenate int8 without rescaling (the importer checks that every input has the output's quantisation)."""
    y = g.t(op.outputs[0])
    n = max(np.shape(v)[0] for v in xs)                 # constant inputs repeat for every sample
    xs = [np.broadcast_to(v, (n,) + np.shape(v)[1:]) if np.shape(v)[0] != n else v for v in xs]
    return [np.concatenate(xs, axis=int(op.attrs["axis"])).astype(NP_DTYPE[y.dtype])]


register(OpDef("CONCATENATION", ref_concat, "layout",
               doc="concatenate along attrs.axis (not the batch axis); equal input/output quantisation, no rescale"))


# ================================================================ STRIDED_SLICE
def ref_strided_slice(op: Op, g: Graph, xs):
    """attrs begin / size / stride per axis (resolved by the importer; positive strides, batch axis whole). 8-bit data
    is copied unchanged (TFLite StridedSlice; equal input / output quantisation)."""
    a = op.attrs
    sl = (slice(None),) + tuple(slice(b, b + (n - 1) * st + 1, st) for b, n, st in
                                zip(a["begin"][1:], a["size"][1:], a["stride"][1:]))
    y = g.t(op.outputs[0])                    # UNPACK slices drop their unit axis (output shape)
    return [np.ascontiguousarray(xs[0][sl]).reshape((xs[0].shape[0],) + tuple(y.shape[1:]))
            .astype(NP_DTYPE[out_dtype(g, op)])]


register(OpDef("STRIDED_SLICE", ref_strided_slice, "layout",
               doc="strided slice with constant begin / size / stride (positive strides, batch axis whole), no rescale"))


# ================================================================ MIRROR_PAD
def mirror_index(n: int, before: int, after: int, mode: str) -> np.ndarray:
    """Source index of every output position along one axis (TFLite mirror_pad.cc GetInputDimension: REFLECT
    excludes the edge, SYMMETRIC repeats it); == numpy pad modes reflect / symmetric."""
    return np.pad(np.arange(n), (before, after), mode="reflect" if mode == "REFLECT" else "symmetric")


def ref_mirror_pad(op: Op, g: Graph, xs):
    a = op.attrs
    x = xs[0]
    for k, (p0, p1) in enumerate(a["paddings"]):
        if k and (p0 or p1):
            x = np.take(x, mirror_index(x.shape[k], p0, p1, a["mode"]), axis=k)
    return [np.ascontiguousarray(x).astype(NP_DTYPE[out_dtype(g, op)])]


register(OpDef("MIRROR_PAD", ref_mirror_pad, "layout",
               doc="mirror padding (attrs.paddings, attrs.mode REFLECT / SYMMETRIC), batch axis unpadded, no rescale"))


# ================================================================ TRANSPOSE
def ref_transpose(op: Op, g: Graph, xs):
    """attrs.perm with perm[0] == 0 (the batch axis stays). 8-bit data is copied unchanged (TFLite Transpose; equal
    input / output quantisation)."""
    perm = [int(p) for p in op.attrs["perm"]]
    if perm[0] != 0:
        raise NotImplementedError(f"TRANSPOSE permutation {perm} moves the batch axis")
    return [np.ascontiguousarray(np.transpose(xs[0], perm)).astype(NP_DTYPE[out_dtype(g, op)])]


register(OpDef("TRANSPOSE", ref_transpose, "layout",
               doc="permute the non-batch axes (attrs.perm, perm[0] = 0), no rescale"))


# ================================================================ MEAN
def mean_params(in_scale: float, out_scale: float, count: int) -> tuple[int, int]:
    """(multiplier, shift) of reference_ops::QuantizedMeanOrSum (TFLM reduce_common.cc / LiteRT reduce.cc, CMSIS-NN
    arm_mean_s8 caller): QuantizeMultiplier(double(in_scale) / double(out_scale)), then 1/count folded in:
    s = min(floor(log2 count), 32, 31 + shift); m = (int64(m) << s) / count (C truncation); shift -= s."""
    m, sh = quantize_multiplier(float(np.float32(in_scale)) / float(np.float32(out_scale)))
    s = min(int(count).bit_length() - 1, 32, 31 + sh)
    return int((m << s) // count), sh - s


def prepare_mean(op: Op, g: Graph):
    a = op.attrs
    x, y = g.t(op.inputs[0]), g.t(op.outputs[0])
    if "m" not in a:
        cnt = int(np.prod([x.shape[k] for k in a["axes"]], dtype=np.int64))
        a["count"] = cnt
        if a.get("sum") or op.type == "SUM":     # SUM = QuantizedMeanOrSum(compute_sum): no 1/count fold
            a["sum"] = True
            a["m"], a["sh"] = quantize_multiplier(float(np.float32(x.quant.s)) / float(np.float32(y.quant.s)))
        else:
            a["m"], a["sh"] = mean_params(x.quant.s, y.quant.s, cnt)
    _lazy(a, "in_zp", lambda: int(x.quant.zp))
    _lazy(a, "out_zp", lambda: int(y.quant.zp))
    if "act_min" not in a:
        a["act_min"], a["act_max"] = DTYPE_RANGE[y.dtype]


def ref_mean(op: Op, g: Graph, xs):
    """sum over attrs.axes (int32), - in_zp * count, MultiplyByQuantizedMultiplier (the int32 overload: double
    rounding, also in the LiteRT build, checked on BUILTIN_REF), + out_zp, clamp. Output shape = the output tensor's."""
    a = op.attrs
    y = g.t(op.outputs[0])
    acc = xs[0].astype(I64).sum(axis=tuple(a["axes"])) - a["in_zp"] * a["count"]
    rq = mbqm_single if a.get("rounding") == "single" else mbqm      # SUM in the litert flavour
    out = finish(rq(acc, a["m"], a["sh"]), op, g)
    return [out.reshape((xs[0].shape[0],) + tuple(y.shape[1:]))]


register(OpDef("MEAN", ref_mean, "ml", prepare_mean,
               doc="mean over constant non-batch axes, 8 bit (reference_ops::QuantizedMeanOrSum, 1/count folded)"))
register(OpDef("SUM", ref_mean, "ml", prepare_mean,
               doc="sum over constant non-batch axes, 8 bit, requantised (reference_ops::QuantizedMeanOrSum with "
                   "compute_sum)"))


# ================================================================ REDUCE_MAX
def prepare_reduce_max(op: Op, g: Graph):
    a = op.attrs
    if "act_min" not in a:
        a["act_min"], a["act_max"] = DTYPE_RANGE[out_dtype(g, op)]


def ref_reduce_max(op: Op, g: Graph, xs):
    """Maximum of the raw 8-bit values over attrs.axes (non-batch), no rescale (TFLM reduce_common.cc
    EvalMinMaxHelper: ReduceGeneric / arm_reduce_max_s8 with equal input and output quantisation)."""
    y = g.t(op.outputs[0])
    v = xs[0].max(axis=tuple(op.attrs["axes"]))
    return [v.reshape((xs[0].shape[0],) + tuple(y.shape[1:])).astype(NP_DTYPE[y.dtype])]


register(OpDef("REDUCE_MAX", ref_reduce_max, "ml", prepare_reduce_max,
               doc="maximum over constant non-batch axes, 8 bit, equal quantisation (no rescale)"))


# ================================================================ GATHER (from GATHER_ND with constant indices)
def ref_gather(op: Op, g: Graph, xs):
    """Slices of attrs.axis (>= 1) picked by the constant attrs.indices: a byte copy, no rescale."""
    a = op.attrs
    if int(a["axis"]) < 1:
        raise NotImplementedError("GATHER along the batch axis")
    return [np.ascontiguousarray(np.take(xs[0], np.asarray(a["indices"], np.int64), axis=int(a["axis"])))
            .astype(NP_DTYPE[out_dtype(g, op)])]


register(OpDef("GATHER", ref_gather, "layout",
               doc="constant-index gather along one non-batch axis (attrs.axis, attrs.indices), no rescale "
                   "(TFLite GATHER_ND with [n, 1] constant indices)"))


# ================================================================ unary 8-bit ops = 256-entry tables
def lut_apply(x, table, dtype_in: str, out_dtype_: str):
    idx = x.astype(I64) - DTYPE_RANGE[dtype_in][0]
    return np.asarray(table)[idx].astype(NP_DTYPE[out_dtype_])


def _unary_ref(table_fn):
    def ref(op: Op, g: Graph, xs):
        tab = op.attrs.get("_table")
        if tab is None:
            tab = op.attrs["_table"] = table_fn(op, g)
        return [lut_apply(xs[0], tab, g.t(op.inputs[0]).dtype, out_dtype(g, op))]
    return ref


def _in_values(dtype):
    lo, hi = DTYPE_RANGE[dtype]
    return np.arange(lo, hi + 1, dtype=I64)


# ---- LOGISTIC: two flavours
#   lut:    float LUTPopulate with 1/(1+expf(-x)) (LiteRT int8 reference kernel; checked vs BUILTIN_REF)
#   fixed:  reference_integer_ops::Logistic, gemmlowp fixed point (TFLM / heliaRT; checked vs gemmlowp C++)
def _sat_shl(x, e):
    thr = (1 << (31 - e)) - 1
    return np.where(x > thr, (1 << 31) - 1, np.where(x < -thr, -(1 << 31), x << e))


def _wrap32(x):
    return ((x + (1 << 31)) & 0xFFFFFFFF) - (1 << 31)


def _exp_on_negative_values_q4(a, ib=4):
    """gemmlowp exp_on_negative_values for FixedPoint<int32, ib> (ib <= 5), raw int64 arrays -> F0 raw."""
    fb = 31 - ib
    one_quarter = 1 << (fb - 2)
    mask = one_quarter - 1
    amq = _wrap32((a & mask) - one_quarter)
    x = _wrap32(_sat_shl(amq, ib) + (1 << 28))                # Rescale<0> then + 1/8
    x2 = srdhm(x, x)
    x3 = srdhm(x2, x)
    x4 = srdhm(x2, x2)
    x4_4 = rdbpot(x4, 2)
    poly = rdbpot(_wrap32(srdhm(_wrap32(x4_4 + x3), 715827883) + x2), 1)
    c = 1895147668
    result = _wrap32(c + srdhm(c, _wrap32(x + poly)))
    remainder = _wrap32(amq - a)
    for e, mul in ((-2, 1672461947), (-1, 1302514674), (0, 790015084), (1, 290630308), (2, 39332535), (3, 720401),
                   (4, 242)):
        if ib > e:
            bit = (remainder & (1 << (fb + e))) != 0
            result = np.where(bit, srdhm(result, mul), result)
    return np.where(a == 0, (1 << 31) - 1, result)


def _one_over_one_plus_x(a):
    """gemmlowp one_over_one_plus_x_for_x_in_0_1, F0 raw -> F0 raw."""
    s = a + ((1 << 31) - 1)
    half = np.where(s >= 0, (s + 1) // 2, -((-(s - 1)) // 2))  # RoundingHalfSum, C truncation
    x = _wrap32(1515870810 + srdhm(half, -1010580540))
    for _ in range(3):
        hx = srdhm(half, x)
        omh = _wrap32((1 << 29) - hx)
        x = _wrap32(x + _sat_shl(srdhm(x, omh), 2))
    return _sat_shl(x, 1)


def logistic_fixed_q4(a):
    """gemmlowp logistic(FixedPoint<int32,4>) -> FixedPoint<int32,0> raw."""
    pos = a > 0
    absa = np.where(pos, a, -a)
    rp = _one_over_one_plus_x(_exp_on_negative_values_q4(-absa))
    rn = _wrap32(((1 << 31) - 1) - rp)
    return np.where(a == 0, 1 << 30, np.where(pos, rp, rn))


def table_logistic(op: Op, g: Graph):
    x, y = g.t(op.inputs[0]), g.t(op.outputs[0])
    v = _in_values(x.dtype)
    if op.attrs.get("kernel", "lut") == "lut":
        with np.errstate(over="ignore"):                         # expf overflow -> inf -> 0, as in C
            return _float_table(lambda f: np.float32(1.0) / (np.float32(1.0) + np.exp(-f)), x, y)
    if x.dtype not in ("int8", "uint8") or y.dtype != x.dtype:
        raise NotImplementedError(f"fixed-point LOGISTIC {x.dtype} -> {y.dtype} (8-bit, same type only)")
    # reference_integer_ops::Logistic (int8) and reference_ops::Logistic (uint8) differ only in the output offset
    # (-128 / 0) and range; the uint8 form also maps the rounded 256 to 255 (the clip)
    lo, hi = DTYPE_RANGE[y.dtype]
    ib = 4
    mult, lshift = quantize_multiplier(float(x.quant.s) * float(1 << (31 - ib)))
    radius = math.floor(1.0 * ((1 << ib) - 1) * (1 << (31 - ib)) / (1 << lshift))
    d = v - x.quant.zp
    q4 = mbqm(d, mult, lshift)
    out = rdbpot(logistic_fixed_q4(q4), 31 - 8)
    out = np.clip(out + lo, lo, hi)
    return np.where(d <= -radius, lo, np.where(d >= radius, hi, out))


def _float_table(fn, x, y):
    """TFLite LUTPopulate (float32): q = clamp(round(fn(s_in*(v-zp_in)) / s_out) + zp_out)."""
    v = _in_values(x.dtype)
    deq = np.float32(x.quant.s) * (v - x.quant.zp).astype(np.float32)
    tr = fn(deq.astype(np.float32)).astype(np.float32)
    resc = tr * (np.float32(1.0) / np.float32(y.quant.s))
    q = np.sign(resc) * np.floor(np.abs(resc) + np.float32(0.5))     # std::round in float
    lo, hi = DTYPE_RANGE[y.dtype]
    return np.clip(q.astype(I64) + y.quant.zp, lo, hi)


register(OpDef("LOGISTIC", _unary_ref(table_logistic), "ml", table=table_logistic, elementwise=True,
               doc="sigmoid, int8; attrs.kernel = lut (LiteRT) | fixed (TFLM gemmlowp)"))


# ---- RELU family (reference_ops::ReluX with requantisation)
def table_relu(op: Op, g: Graph):
    x, y = g.t(op.inputs[0]), g.t(op.outputs[0])
    v = _in_values(x.dtype)
    m, s = quantize_multiplier(float(np.float32(x.quant.s) / np.float32(y.quant.s)))
    lo, hi = act_range(op.attrs.get("act", "RELU"), y.quant.s, y.quant.zp, y.dtype)
    return np.clip(y.quant.zp + mbqm(v - x.quant.zp, m, s), lo, hi)


register(OpDef("RELU", _unary_ref(table_relu), "ml", table=table_relu, elementwise=True,
               doc="ReLU with requantisation (reference_ops::ReluX); attrs.act = RELU | RELU6 | RELU_N1_TO_1"))


def _ref_relu6_table(op, g):
    op.attrs.setdefault("act", "RELU6")
    return table_relu(op, g)


register(OpDef("RELU6", _unary_ref(_ref_relu6_table), "ml", table=_ref_relu6_table, elementwise=True,
               doc="ReLU6 with requantisation"))


# ---- SOFTMAX int8 (reference_ops::Softmax fixed point, beta from options; TFLM / TFLite reference)
def prepare_softmax(op: Op, g: Graph):
    a = op.attrs
    if "in_mult" not in a:
        x = g.t(op.inputs[0])
        ib = 5
        real = min(float(a.get("beta", 1.0)) * float(x.quant.s) * float(1 << (31 - ib)), float((1 << 31) - 1))
        a["in_mult"], a["in_lshift"] = quantize_multiplier(real)
        a["diff_min"] = -math.floor(1.0 * ((1 << ib) - 1) * (1 << (31 - ib)) / (1 << a["in_lshift"]))


def _clz32(x):
    x = np.asarray(x, I64) & 0xFFFFFFFF
    n = np.full(x.shape, 32, I64)
    nz = x > 0
    n[nz] = 31 - np.floor(np.log2(x[nz].astype(np.float64))).astype(I64)
    # guard float rounding near powers of two
    hi = (np.int64(1) << (31 - n)) 
    fix = nz & (x < hi)
    n[fix] += 1
    return n


def ref_softmax(op: Op, g: Graph, xs):
    a = op.attrs
    x = xs[0].astype(I64)
    y = g.t(op.outputs[0])
    diff = x - x.max(axis=-1, keepdims=True)
    ok = diff >= a["diff_min"]
    resc = srdhm(diff << a["in_lshift"], a["in_mult"])
    e = _exp_on_negative_values_q4(resc, ib=5)
    acc = np.where(ok, rdbpot(e, 12), 0).sum(axis=-1, keepdims=True)
    acc = _wrap32(acc)
    hr = _clz32(acc)
    nbou = 12 - hr
    shifted = _wrap32(((acc & 0xFFFFFFFF) << hr & 0xFFFFFFFF) - (1 << 31))
    scale = _one_over_one_plus_x(shifted)
    lo, hi = DTYPE_RANGE[y.dtype]
    out = rdbpot(srdhm(scale, e), nbou + 31 - 8) + lo
    out = np.where(ok, np.clip(out, lo, hi), lo)
    return [out.astype(NP_DTYPE[y.dtype])]


register(OpDef("SOFTMAX", ref_softmax, "ml", prepare_softmax,
               doc="softmax int8 -> int8 (scale 1/256, zp -128), reference_ops::Softmax gemmlowp fixed point"))


# ---- ABS (TFLite elementwise Abs, int8 / uint8 with rescale)
def table_abs(op: Op, g: Graph):
    x, y = g.t(op.inputs[0]), g.t(op.outputs[0])
    v = _in_values(x.dtype)
    d = np.abs(v - x.quant.zp)
    if float(np.float32(x.quant.s)) != float(np.float32(y.quant.s)):
        m, s = quantize_multiplier(float(np.float32(x.quant.s)) / float(np.float32(y.quant.s)))
        d = mbqm(d, m, s)
    lo, hi = DTYPE_RANGE[y.dtype]
    return np.clip(d + y.quant.zp, lo, hi)


register(OpDef("ABS", _unary_ref(table_abs), "ml", table=table_abs, elementwise=True,
               doc="|x| with rescaling (TFLite Abs int8)"))


# ---- LEAKY_RELU (reference_ops::QuantizeLeakyRelu; TFLM leaky_relu_common.cc / LiteRT activations.cc Prepare)
def table_leaky_relu(op: Op, g: Graph):
    """x >= zp_in: identity rescale, else alpha rescale; both multipliers from float32 scale arithmetic
    (double(s_in * alpha / s_out), double(s_in / s_out)), MultiplyByQuantizedMultiplier, clamp to the type range."""
    x, y = g.t(op.inputs[0]), g.t(op.outputs[0])
    v = _in_values(x.dtype) - x.quant.zp
    s_in, s_out = np.float32(x.quant.s), np.float32(y.quant.s)
    alpha = np.float32(op.attrs.get("alpha", 0.2))
    ma, sa = quantize_multiplier(float(np.float32(np.float32(s_in * alpha) / s_out)))
    mi, si = quantize_multiplier(float(np.float32(s_in / s_out)))
    out = y.quant.zp + np.where(v >= 0, mbqm(v, mi, si), mbqm(v, ma, sa))
    lo, hi = DTYPE_RANGE[y.dtype]
    return np.clip(out, lo, hi)


register(OpDef("LEAKY_RELU", _unary_ref(table_leaky_relu), "ml", table=table_leaky_relu, elementwise=True,
               doc="leaky ReLU, int8 / uint8 (reference_ops::QuantizeLeakyRelu); attrs.alpha"))


# ---- MINIMUM / MAXIMUM (LiteRT maximum_minimum.cc / TFLM maximum_minimum.cc: reference_ops::
# MaximumMinimumBroadcastSlow on the raw 8-bit values; no quantisation parameter is read, so none is required equal)
def prepare_minmax(op: Op, g: Graph):
    a = op.attrs
    if "act_min" not in a:
        a["act_min"], a["act_max"] = DTYPE_RANGE[out_dtype(g, op)]


def table_minmax(op: Op, g: Graph):
    """One activation and a scalar constant (importer: attrs.bound, the raw constant byte): min / max per value."""
    v = _in_values(g.t(op.inputs[0]).dtype)
    b = int(op.attrs["bound"])
    return np.minimum(v, b) if op.type == "MINIMUM" else np.maximum(v, b)


_minmax_table_ref = _unary_ref(table_minmax)


def ref_minmax(op: Op, g: Graph, xs):
    if len(op.inputs) == 1:
        return _minmax_table_ref(op, g, xs)
    f = np.minimum if op.type == "MINIMUM" else np.maximum
    xs = bcast_inputs(op, g, xs)
    return [f(xs[0].astype(I64), xs[1].astype(I64)).astype(NP_DTYPE[out_dtype(g, op)])]


for _n in ("MINIMUM", "MAXIMUM"):
    register(OpDef(_n, ref_minmax, "ml", prepare_minmax, table=table_minmax, elementwise=True,
                   doc=f"elementwise {_n.lower()} of raw 8-bit values, broadcast (no rescale); with a scalar constant "
                       "operand a unary table (attrs.bound)"))


# ---- PRELU (reference_ops::BroadcastPrelu4DSlow): d = x - zp_in; d >= 0: MBQM(d, m1, s1), else
# MBQM(d * (alpha - zp_alpha), m2, s2); + zp_out, clamp to the type range. m1 = QM(s_in / s_out), m2 = QM(s_in s_alpha /
# s_out): TFLM prelu_common.cc in double arithmetic (attrs.scale_math "double"), LiteRT activations.cc PreluPrepare in
# float32 (C float operands, "float"); the importer picks it by flavour.
def prepare_prelu(op: Op, g: Graph):
    a = op.attrs
    x, al, y = g.t(op.inputs[0]), g.t(op.inputs[1]), g.t(op.outputs[0])
    if "m1" not in a:
        si, sa, so = np.float32(x.quant.s), np.float32(al.quant.s), np.float32(y.quant.s)
        if a.get("scale_math", "double") == "float":
            r1, r2 = float(np.float32(si / so)), float(np.float32(np.float32(si * sa) / so))
        else:
            r1, r2 = float(si) / float(so), float(si) * float(sa) / float(so)
        a["m1"], a["sh1"] = quantize_multiplier(r1)
        a["m2"], a["sh2"] = quantize_multiplier(r2)
    _lazy(a, "in_zp", lambda: int(x.quant.zp))
    _lazy(a, "alpha_zp", lambda: int(al.quant.zp))
    _lazy(a, "out_zp", lambda: int(y.quant.zp))
    if "act_min" not in a:
        a["act_min"], a["act_max"] = DTYPE_RANGE[y.dtype]


def ref_prelu(op: Op, g: Graph, xs):
    a = op.attrs
    xs = bcast_inputs(op, g, xs)
    d = xs[0].astype(I64) - a["in_zp"]
    al = np.asarray(xs[1]).astype(I64) - a["alpha_zp"]
    out = np.where(d >= 0, mbqm(d, a["m1"], a["sh1"]), mbqm(d * al, a["m2"], a["sh2"]))
    return [finish(out, op, g)]


register(OpDef("PRELU", ref_prelu, "ml", prepare_prelu, elementwise=True,
               doc="parametric ReLU with a constant per-tensor-quantised alpha, broadcast "
                   "(reference_ops::BroadcastPrelu4DSlow)"))


# ---- HARD_SWISH (reference_ops::HardSwish<int8>, int16 fixed point; TFLM hard_swish_common.cc / LiteRT Prepare)
def _i16(x):
    return ((np.asarray(x, I64) + 32768) & 0xFFFF) - 32768


def _cdiv(a, d: int):
    """C integer division (truncation toward zero), d > 0."""
    a = np.asarray(a, I64)
    return np.sign(a) * (np.abs(a) // d)


def _srdhm16(a, b):
    """gemmlowp::SaturatingRoundingDoublingHighMul<int16>."""
    a, b = np.asarray(a, I64), np.asarray(b, I64)
    ab = a * b
    r = _i16(_cdiv(ab + np.where(ab >= 0, 1 << 14, 1 - (1 << 14)), 1 << 15))
    return np.where((a == b) & (a == -32768), 32767, r)


def _sdhm16(a, b):
    """reference_ops::SaturatingDoublingHighMul (int16, rounds toward zero)."""
    a, b = np.asarray(a, I64), np.asarray(b, I64)
    return np.where((a == b) & (a == -32768), 32767, _i16(_cdiv(a * b, 1 << 15)))


def _sat_shl16(a, n: int):
    return np.clip(np.asarray(a, I64) * (1 << n), -32768, 32767)


def _rdbpot16(x, e: int):
    """gemmlowp::RoundingDivideByPOT<int16>: every intermediate is int16, so the mask wraps for e >= 16."""
    x = np.asarray(x, I64)
    mask = int(_i16((1 << e) - 1))
    rem = _i16(x & mask)
    thr = _i16((mask >> 1) + (x < 0))
    return _i16((x >> e) + (rem > thr))


def _down_scale_16(m: int) -> int:
    """DownScaleInt32ToInt16Multiplier."""
    if m >= (1 << 31) - 1 - (1 << 15):
        return 32767
    return (m + (1 << 15)) >> 16


def table_hard_swish(op: Op, g: Graph):
    """x * relu6(x + 3) / 6 in TFLite's int16 fixed point. Multipliers from float32 scale arithmetic:
    hires = s_in / 128, output = hires / s_out (exponent must be <= 0), reluish = hires / (3 / 32768)."""
    x, y = g.t(op.inputs[0]), g.t(op.outputs[0])
    if x.dtype != "int8" or y.dtype != "int8":
        raise NotImplementedError("HARD_SWISH implemented for int8")
    hires = np.float32(np.float32(1.0 / 128.0) * np.float32(x.quant.s))
    mo, eo = quantize_multiplier(float(np.float32(hires / np.float32(y.quant.s))))
    mr, er = quantize_multiplier(float(np.float32(hires / np.float32(3.0 / 32768.0))))
    if eo > 0:
        raise ValueError(f"{op.name}: HARD_SWISH output multiplier exponent {eo} > 0 (TFLite Prepare rejects it)")
    mo16, mr16 = _down_scale_16(mo), _down_scale_16(mr)
    v = _in_values(x.dtype) - x.quant.zp
    hi_in = _i16(v * 128)
    pre_out = _srdhm16(hi_in, mo16)
    r = hi_in
    if er > 0:
        r = _sat_shl16(r, er - 1)
    r = _srdhm16(r, mr16)
    if er > 0:
        r = _sat_shl16(r, 1)
    if er < 0:
        r = _rdbpot16(r, -er)
    r = (r + (1 << 15)) >> 1
    out = _i16(_rdbpot16(_sdhm16(r, pre_out), -eo) + y.quant.zp)
    lo, hi = DTYPE_RANGE[y.dtype]
    return np.clip(out, lo, hi)


register(OpDef("HARD_SWISH", _unary_ref(table_hard_swish), "ml", table=table_hard_swish, elementwise=True,
               doc="hard swish x * relu6(x + 3) / 6, int8 (reference_ops::HardSwish int16 fixed point)"))


# ---- TANH: two flavours, as LOGISTIC
#   fixed:  reference_integer_ops::Tanh, gemmlowp tanh on FixedPoint<int32, 4> (TFLM / heliaRT tanh.cc); the output
#           quantisation is implied (1/128, 0) as in TFLM, whatever the tensor says
#   lut:    float LUTPopulate with tanhf (LiteRT int8 reference kernel)
def _one_minus_x_over_one_plus_x(a):
    """gemmlowp one_minus_x_over_one_plus_x_for_x_in_0_1, F0 raw -> F0 raw."""
    s = a + ((1 << 31) - 1)
    half = np.where(s >= 0, (s + 1) // 2, -((-(s - 1)) // 2))  # RoundingHalfSum, C truncation
    x = _wrap32(1515870810 + srdhm(half, -1010580540))       # F2: 48/17 - 32/17 * half
    for _ in range(3):
        hx = srdhm(half, x)
        omh = _wrap32((1 << 29) - hx)
        x = _wrap32(x + _sat_shl(srdhm(x, omh), 2))
    return _sat_shl(_wrap32(x - (1 << 29)), 2)               # Rescale<0>(x - F2::One())


def tanh_fixed_q4(a):
    """gemmlowp tanh(FixedPoint<int32,4>) -> FixedPoint<int32,0> raw; -tanh(-|a|) via exp on FixedPoint<int32,5>
    (ExactMulByPot<1> keeps the raw value)."""
    neg = a < 0
    n = np.where(neg, a, -a)
    t = _one_minus_x_over_one_plus_x(_exp_on_negative_values_q4(n, ib=5))
    return np.where(a == 0, 0, np.where(neg, -t, t))


def table_tanh(op: Op, g: Graph):
    x, y = g.t(op.inputs[0]), g.t(op.outputs[0])
    v = _in_values(x.dtype)
    if op.attrs.get("kernel", "lut") == "lut":
        return _float_table(np.tanh, x, y)
    assert x.dtype == "int8" and y.dtype == "int8", "fixed-point TANH implemented for int8"
    ib = 4
    mult, lshift = quantize_multiplier(float(x.quant.s) * float(1 << (31 - ib)))
    radius = math.floor(1.0 * ((1 << ib) - 1) * (1 << (31 - ib)) / (1 << lshift))
    d = v - x.quant.zp
    out = np.clip(rdbpot(tanh_fixed_q4(mbqm(d, mult, lshift)), 31 - 7), -128, 127)
    return np.where(d <= -radius, -128, np.where(d >= radius, 127, out))


register(OpDef("TANH", _unary_ref(table_tanh), "ml", table=table_tanh, elementwise=True,
               doc="tanh, int8; attrs.kernel = lut (LiteRT) | fixed (TFLM gemmlowp)"))


# ---- EXP: LiteRT exp.cc int8 / uint8 = LUTPopulate with std::exp (float32). TFLM's EXP is float32 only
# (heliaRT v1.21.2 micro/kernels/exp.cc Prepare), so both flavours use LiteRT's table (as uint8 RESIZE_BILINEAR).
def table_exp(op: Op, g: Graph):
    x, y = g.t(op.inputs[0]), g.t(op.outputs[0])
    with np.errstate(over="ignore", invalid="ignore"):          # expf overflow -> inf -> INT64_MIN cast -> lo (x86)
        return _float_table(lambda f: np.exp(f).astype(np.float32), x, y)


register(OpDef("EXP", _unary_ref(table_exp), "ml", table=table_exp, elementwise=True,
               doc="exp, 8 bit; LiteRT's float table (TFLM has no integer EXP)"))


# ---- DIV: only the fused float form DEQUANTIZE -> DIV -> QUANTIZE of the importer (attrs.kernel "float"):
# a = float(double(s_a) * (qa - zp_a)), b likewise (reference_ops::Dequantize), r = a / b in float32 with the fused
# activation clamped in float (reference_ops::Div / BroadcastDivSlow, CalculateActivationRange), then AffineQuantize:
# round(r / float(s_out)) half away from zero (TfLiteRound = std::round) + zp_out, clamp. A non-finite quotient
# (b == 0; TFLite's float -> int cast is undefined there) gives the output type's minimum, as the host build of LiteRT
# and gfxc's QUANTIZE do.
F32_ACT = {"NONE": (-np.inf, np.inf), "RELU": (0.0, np.inf), "RELU6": (0.0, 6.0), "RELU_N1_TO_1": (-1.0, 1.0)}


def round_away_f32(q):
    """std::round on float32 values, exact (no |q| + 0.5 rounding error): floor(|q|) + (frac >= 0.5), signed."""
    q = np.asarray(q, np.float32)
    aq = np.abs(q)
    f = np.floor(aq)
    r = f + ((aq - f) >= np.float32(0.5)).astype(np.float32)
    return np.where(q < 0, -r, r).astype(np.float32)


def prepare_div(op: Op, g: Graph):
    a = op.attrs
    if a.get("kernel") != "float":
        raise NotImplementedError("8-bit DIV (only the fused float form DEQUANTIZE -> DIV -> QUANTIZE)")
    if "act_min" not in a:
        a["act_min"], a["act_max"] = DTYPE_RANGE[out_dtype(g, op)]


def div_float_values(op: Op, g: Graph, x1, x2):
    """The float quotient after the fused activation (float32 array, broadcast)."""
    t1, t2 = g.t(op.inputs[0]), g.t(op.inputs[1])
    a1 = (np.float64(float(t1.quant.s)) * (np.asarray(x1).astype(np.float64) - t1.quant.zp)).astype(np.float32)
    a2 = (np.float64(float(t2.quant.s)) * (np.asarray(x2).astype(np.float64) - t2.quant.zp)).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (a1 / a2).astype(np.float32)
    lo, hi = F32_ACT[op.attrs.get("activation", "NONE")]
    return np.minimum(np.maximum(r, np.float32(lo)), np.float32(hi)).astype(np.float32)


def ref_div(op: Op, g: Graph, xs):
    xs = bcast_inputs(op, g, xs)
    y = g.t(op.outputs[0])
    r = div_float_values(op, g, xs[0], xs[1])
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        q = (r / np.float32(y.quant.s)).astype(np.float32)
    fin = np.isfinite(q)
    q = round_away_f32(np.where(fin, np.clip(q, -4096, 4096), 0))
    v = np.where(fin, q.astype(I64) + y.quant.zp, op.attrs["act_min"])
    return [np.clip(v, op.attrs["act_min"], op.attrs["act_max"]).astype(NP_DTYPE[y.dtype])]


register(OpDef("DIV", ref_div, "ml", prepare_div, elementwise=True,
               doc="a / b of two 8-bit tensors through float32 (fused DEQUANTIZE -> DIV -> QUANTIZE), broadcast"))


# ---- PAD (constant padding with the output zero point, TFLite PAD for quantized tensors)
def ref_pad(op: Op, g: Graph, xs):
    x = xs[0]
    pads = [tuple(int(v) for v in p) for p in op.attrs["paddings"]]
    if pads[0] != (0, 0):
        raise NotImplementedError("PAD on the batch axis")
    y = g.t(op.outputs[0])
    val = op.attrs.get("value", y.quant.zp if y.quant is not None else 0)
    return [np.pad(x, pads, constant_values=val).astype(NP_DTYPE[y.dtype])]


register(OpDef("PAD", ref_pad, "layout", doc="constant pad (value = output zero point for quantized tensors)"))


# ---- QUANTIZE / DEQUANTIZE (float <-> int8 boundary, and int8 requantize)
def ref_quantize(op: Op, g: Graph, xs):
    x, y = g.t(op.inputs[0]), g.t(op.outputs[0])
    lo, hi = DTYPE_RANGE[y.dtype]
    if x.dtype == "float32":                       # AffineQuantize: round(val / scale) in float32 + zp
        q = xs[0].astype(np.float32) / np.float32(y.quant.s)
        r = np.sign(q) * np.floor(np.abs(q) + np.float32(0.5))
        return [np.clip(r.astype(I64) + y.quant.zp, lo, hi).astype(NP_DTYPE[y.dtype])]
    m, s = quantize_multiplier(float(x.quant.s) / float(y.quant.s))   # Requantize
    v = mbqm(xs[0].astype(I64) - x.quant.zp, m, s) + y.quant.zp
    return [np.clip(v, lo, hi).astype(NP_DTYPE[y.dtype])]


def ref_dequantize(op: Op, g: Graph, xs):
    x = g.t(op.inputs[0])
    return [(np.float64(float(x.quant.s)) * (xs[0].astype(np.float64) - x.quant.zp)).astype(np.float32)]


register(OpDef("QUANTIZE", ref_quantize, "ml", doc="float32 -> int8/uint8 (AffineQuantize) or 8-bit requantize"))
register(OpDef("DEQUANTIZE", ref_dequantize, "ml", doc="int8/uint8 -> float32: float(double(scale) * (q - zp))"))
