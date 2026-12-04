"""Signal ops. A 1-D signal is an NHWC tensor with H = 1 ([N, 1, W, C]); TFLite expresses 1-D convolution as
CONV_2D / DEPTHWISE_CONV_2D with a 1 x K filter, and so does the reference here (same integer semantics)."""
from __future__ import annotations

import numpy as np

from ..ir import NP_DTYPE, Graph, Op
from ..quant import DTYPE_RANGE
I64 = np.int64
from . import OpDef, register
from .ml import prepare_conv2d, prepare_dwconv, ref_conv2d, ref_dwconv


def _check_1d(op: Op, g: Graph):
    assert g.t(op.inputs[0]).shape[1] == 1 and g.t(op.inputs[1]).shape[1] == 1, f"{op.type} needs H = 1 and KH = 1"


def ref_conv1d(op: Op, g: Graph, xs):
    _check_1d(op, g)
    return ref_conv2d(op, g, xs)


def ref_fir(op: Op, g: Graph, xs):
    _check_1d(op, g)
    return ref_dwconv(op, g, xs)


register(OpDef("CONV_1D", ref_conv1d, "signal", prepare_conv2d,
               doc="1-D convolution over W, input [N,1,W,Ci], filter [Co,1,K,Ci] (CONV_2D semantics)"))
register(OpDef("FIR", ref_fir, "signal", prepare_dwconv,
               doc="per-channel FIR filter, input [N,1,W,C], taps [1,1,K,C] (DEPTHWISE_CONV_2D semantics)"))


# ================================================================ IIR biquad (CPU only: a recurrence has no exact 2D-engine form)
def ref_biquad(op: Op, g: Graph, xs):
    """Direct form I per channel along W, integer: acc = b0 x[n] + b1 x[n-1] + b2 x[n-2] - a1 y[n-1] - a2 y[n-2]
    (Q`shift` coefficients, int64), y[n] = clamp(round-half-up(acc / 2^shift)) to the output dtype; zero initial state.
    Input/output values are the raw 8-bit codes minus their zero points (zp added back on output)."""
    a = op.attrs
    x, y = g.t(op.inputs[0]), g.t(op.outputs[0])
    b0, b1, b2 = (int(v) for v in a["b"])
    a1, a2 = (int(v) for v in a["a"])
    sh = int(a.get("shift", 14))
    zi = x.quant.zp if x.quant else 0
    zo = y.quant.zp if y.quant else 0
    lo, hi = DTYPE_RANGE[y.dtype]
    xv = xs[0].astype(I64) - zi                          # [N, 1, W, C]
    n, h, w, c = xv.shape
    out = np.zeros_like(xv)
    x1 = x2 = y1 = y2 = np.zeros((n, h, c), I64)
    rnd = (1 << sh) >> 1
    for t in range(w):
        x0 = xv[:, :, t]
        acc = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        y0 = np.clip((acc + rnd) >> sh, lo - zo, hi - zo)
        out[:, :, t] = y0
        x2, x1, y2, y1 = x1, x0, y1, y0
    return [(out + zo).astype(NP_DTYPE[y.dtype])]


register(OpDef("BIQUAD", ref_biquad, "signal",
               doc="IIR biquad per channel along W (direct form I, Q-shift integer coefficients b0..b2, a1, a2); "
                   "CPU only: the feedback has no exact form on an 8-bit saturating 2D engine"))
