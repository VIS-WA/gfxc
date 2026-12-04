"""Image ops. RESIZE_* follow the TFLite reference kernels; LUT, THRESHOLD and COLOR_CONVERT have no TFLite
builtin and are defined here (integer, deterministic)."""
from __future__ import annotations

import numpy as np

from ..ir import NP_DTYPE, Graph, Op
from ..quant import DTYPE_RANGE
from .. import rules
from . import OpDef, register
from .ml import _in_values, _unary_ref, lut_apply, out_dtype  # noqa: F401

I64 = np.int64


# ================================================================ LUT: explicit 256-entry table
def table_lut(op: Op, g: Graph):
    t = np.asarray(op.attrs["table"], I64)
    assert t.shape == (256,), "LUT table must have 256 entries (indexed by x - dtype_min)"
    return t


register(OpDef("LUT", _unary_ref(table_lut), "image", table=table_lut, elementwise=True,
               doc="8-bit table lookup: y = table[x - dtype_min] (activations, gamma, normalisation)"))


# ================================================================ THRESHOLD
def table_threshold(op: Op, g: Graph):
    a = op.attrs
    v = _in_values(g.t(op.inputs[0]).dtype)
    return np.where(v >= a["thresh"], a.get("hi", 255), a.get("lo", 0))


register(OpDef("THRESHOLD", _unary_ref(table_threshold), "image", table=table_threshold, elementwise=True,
               doc="y = hi if x >= thresh else lo"))


# ================================================================ RESIZE_BILINEAR (reference_ops::ResizeBilinearInteger)
def _scale10(insz, outsz, align):
    if align and outsz > 1:
        return ((1 << 10) * (insz - 1) + (outsz - 1) // 2) // (outsz - 1)
    return ((1 << 10) * insz + outsz // 2) // outsz


def _interp10(n_out, scale10, half_pixel, insz):
    v = np.arange(n_out, dtype=I64)
    sv = v * scale10 + scale10 // 2 - (1 << 9) if half_pixel else v * scale10
    lo = np.maximum(np.sign(sv) * (np.abs(sv) // 1024), 0)                       # C truncation then max 0
    t = sv + (1 << 10) - 1
    hi = np.minimum(np.sign(t) * (np.abs(t) // 1024), insz - 1)
    return sv, lo, hi


def resize_float_axis(n_out: int, insz: int, align: bool, hp: bool):
    """reference_ops::ResizeBilinear (float32 path) along one axis: (lower index, upper index, frac = scaled - lower)
    as float32, exactly as the C++ computes them (ComputeInterpolationValues)."""
    f32 = np.float32
    scale = f32(insz - 1) / f32(n_out - 1) if align and n_out > 1 else f32(insz) / f32(n_out)
    v = np.arange(n_out).astype(f32)
    sv = ((v + f32(0.5)) * scale - f32(0.5)).astype(f32) if hp else (v * scale).astype(f32)
    lo = np.maximum(np.floor(sv).astype(I64), 0)
    hi = np.minimum(np.ceil(sv).astype(I64), insz - 1)
    return lo, hi, (sv - lo.astype(f32)).astype(f32)


def _resize_bilinear_float(x, ho, wo, align, hp):
    """LiteRT's uint8 RESIZE_BILINEAR: the float32 reference_ops::ResizeBilinear<uint8_t> with + 0.5 and truncation
    (TFLM has no uint8 resize; int8 uses ResizeBilinearInteger). Checked bit-exact against LiteRT."""
    f32 = np.float32
    y0, y1, dy = resize_float_axis(ho, x.shape[1], align, hp)
    x0, x1, dx = resize_float_axis(wo, x.shape[2], align, hp)
    dy, dx = dy[None, :, None, None], dx[None, None, :, None]
    wy, wx = (f32(1) - dy).astype(f32), (f32(1) - dx).astype(f32)
    xf = x.astype(f32)
    v = (xf[:, y0][:, :, x0] * wy * wx + xf[:, y1][:, :, x0] * dy * wx + xf[:, y0][:, :, x1] * wy * dx
         + xf[:, y1][:, :, x1] * dy * dx + f32(0.5)).astype(f32)
    return v.astype(I64)                                     # static_cast<uint8_t>: truncation (v >= 0)


def ref_resize_bilinear(op: Op, g: Graph, xs):
    x = xs[0]
    a = op.attrs
    n, h, w, c = x.shape
    ho, wo = g.t(op.outputs[0]).shape[1:3]
    align, hp = bool(a.get("align_corners", False)), bool(a.get("half_pixel_centers", False))
    if a.get("kernel") == "float":
        return [_resize_bilinear_float(x, ho, wo, align, hp).astype(NP_DTYPE[out_dtype(g, op)])]
    sy, y0, y1 = _interp10(ho, _scale10(h, ho, align), hp, h)
    sx, x0, x1 = _interp10(wo, _scale10(w, wo, align), hp, w)
    fy = (sy - 1024 * y0)[None, :, None, None]
    fx = (sx - 1024 * x0)[None, None, :, None]
    xi = x.astype(I64)
    g00 = xi[:, y0][:, :, x0]
    g10 = xi[:, y1][:, :, x0]
    g01 = xi[:, y0][:, :, x1]
    g11 = xi[:, y1][:, :, x1]
    o20 = g00 * (1024 - fy) * (1024 - fx) + g10 * fy * (1024 - fx) + g01 * (1024 - fy) * fx + g11 * fy * fx
    rnd = np.where(o20 > 0, 1 << 19, -(1 << 19))
    s = o20 + rnd
    out = np.sign(s) * (np.abs(s) // (1 << 20))
    return [out.astype(NP_DTYPE[out_dtype(g, op)])]


register(OpDef("RESIZE_BILINEAR", ref_resize_bilinear, "image",
               doc="bilinear resize, 8-bit (reference_ops::ResizeBilinearInteger, 10-bit weights); attrs.kernel = "
                   "float: LiteRT's float32 uint8 kernel (imported uint8 models)"))


# ================================================================ RESIZE_NEAREST_NEIGHBOR
def _nn_index(n_out, insz, align, hp):
    f32 = np.float32
    scale = f32(insz - 1) / f32(n_out - 1) if (align and n_out > 1) else f32(insz) / f32(n_out)
    off = f32(0.5) if hp else f32(0.0)
    v = (np.arange(n_out).astype(f32) + off) * scale
    if align:
        idx = (np.sign(v) * np.floor(np.abs(v) + f32(0.5))).astype(I64)
    else:
        idx = np.floor(v).astype(I64)
    idx = np.minimum(idx, insz - 1)
    return np.maximum(idx, 0) if hp else idx


def ref_resize_nn(op: Op, g: Graph, xs):
    x = xs[0]
    a = op.attrs
    ho, wo = g.t(op.outputs[0]).shape[1:3]
    align, hp = bool(a.get("align_corners", False)), bool(a.get("half_pixel_centers", False))
    iy = _nn_index(ho, x.shape[1], align, hp)
    ix = _nn_index(wo, x.shape[2], align, hp)
    return [x[:, iy][:, :, ix].astype(NP_DTYPE[out_dtype(g, op)])]


register(OpDef("RESIZE_NEAREST_NEIGHBOR", ref_resize_nn, "image",
               doc="nearest-neighbour resize (reference_ops::ResizeNearestNeighbor)"))


# ================================================================ COLOR_CONVERT (RGB888 -> grey)
def ref_color_convert(op: Op, g: Graph, xs):
    x = xs[0]
    fn = rules.rule("cconv", op.attrs.get("rule", "bt601_q8"))
    y = fn(x[..., 0], x[..., 1], x[..., 2])[..., None]
    return [y.astype(NP_DTYPE[out_dtype(g, op)])]


register(OpDef("COLOR_CONVERT", ref_color_convert, "image",
               doc="RGB888 [N,H,W,3] uint8 -> grey [N,H,W,1]; attrs.rule = a gfxc.rules.CCONV rule id "
                   "(the CPU reference adopts that rule; default bt601_q8)"))


# ================================================================ ABSDIFF (|a - b| of two 8-bit tensors in the same quantisation)
def ref_absdiff(op: Op, g: Graph, xs):
    a, b = (g.t(n) for n in op.inputs[:2])
    if a.dtype != b.dtype or (a.quant and b.quant and (a.quant.s, a.quant.zp) != (b.quant.s, b.quant.zp)):
        raise ValueError("ABSDIFF needs both inputs in the same dtype and quantisation")
    d = np.abs(xs[0].astype(I64) - xs[1].astype(I64))
    return [np.minimum(d, 255).astype(NP_DTYPE[out_dtype(g, op)])]


register(OpDef("ABSDIFF", ref_absdiff, "image", elementwise=True,
               doc="|a - b| for two 8-bit tensors with the same scale/zero point; output uint8 in the same scale, "
                   "zero point 0, saturating at 255"))


# ================================================================ RGB565 unpack
def ref_rgb565(op: Op, g: Graph, xs):
    v = xs[0][..., 0].astype(I64)
    r, gg, b = rules.expand5((v >> 11) & 31), rules.expand6((v >> 5) & 63), rules.expand5(v & 31)
    return [np.stack([r, gg, b], -1).astype(np.uint8)]


register(OpDef("RGB565_UNPACK", ref_rgb565, "image",
               doc="uint16 RGB565 [N,H,W,1] -> uint8 RGB888 [N,H,W,3], 5/6-bit fields bit-replicated "
                   "((v<<3)|(v>>2), (v<<2)|(v>>4))"))
