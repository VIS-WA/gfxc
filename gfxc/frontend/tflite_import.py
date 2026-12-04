"""TFLite (int8) flatbuffer -> gfxc IR. Uses the `tflite` flatbuffer bindings (pip package `tflite`).

Integer parameters are derived at import with TFLite's Prepare arithmetic (gfxc.reference.prepare), so the CPU
references only see integers.

`flavor` picks the runtime whose integer semantics the CPU reference reproduces:
  "tflm"   (default) TFLite Micro / CMSIS-NN / heliaRT, i.e. what runs on the boards: double rounding in every
           requantisation, LOGISTIC = gemmlowp fixed point (reference_integer_ops::Logistic).
  "litert" LiteRT 2.2.0 BUILTIN_REF: FULLY_CONNECTED uses single rounding, LOGISTIC uses the float table.
Both were checked bit-exact: tflm against CMSIS-NN v6.0.0 MNIST CNN logits and gemmlowp C++, litert against the interpreter.
The FC rounding changes some outputs (MNIST CNN: 5/500 logit rows); the two LOGISTIC algorithms produced identical tables
on every quantisation tested so far.
"""
from __future__ import annotations

import numpy as np
import tflite

from ..errors import ModelError, UnsupportedModelError
from ..ir import NP_DTYPE, Graph, Op
from ..reference import prepare

TYPES = {tflite.TensorType.INT8: "int8", tflite.TensorType.UINT8: "uint8", tflite.TensorType.INT16: "int16",
         tflite.TensorType.INT32: "int32", tflite.TensorType.FLOAT32: "float32"}
ACT = {tflite.ActivationFunctionType.NONE: "NONE", tflite.ActivationFunctionType.RELU: "RELU",
       tflite.ActivationFunctionType.RELU6: "RELU6", tflite.ActivationFunctionType.RELU_N1_TO_1: "RELU_N1_TO_1"}
PAD = {tflite.Padding.SAME: "SAME", tflite.Padding.VALID: "VALID"}
OPNAME = {v: k for k, v in vars(tflite.BuiltinOperator).items() if not k.startswith("_")}
TYPENAME = {v: k for k, v in vars(tflite.TensorType).items() if not k.startswith("_")}


def _opts(op, cls):
    o = cls()
    t = op.BuiltinOptions()
    o.Init(t.Bytes, t.Pos)
    return o


def _attrs(name: str, op) -> dict:
    if name in ("CONV_2D", "DEPTHWISE_CONV_2D"):
        o = _opts(op, tflite.Conv2DOptions if name == "CONV_2D" else tflite.DepthwiseConv2DOptions)
        a = dict(padding=PAD[o.Padding()], stride=(o.StrideH(), o.StrideW()),
                 dilation=(o.DilationHFactor(), o.DilationWFactor()), activation=ACT[o.FusedActivationFunction()])
        if name == "DEPTHWISE_CONV_2D":
            a["depth_multiplier"] = o.DepthMultiplier()
        return a
    if name in ("AVERAGE_POOL_2D", "MAX_POOL_2D"):
        o = _opts(op, tflite.Pool2DOptions)
        return dict(padding=PAD[o.Padding()], stride=(o.StrideH(), o.StrideW()),
                    filter=(o.FilterHeight(), o.FilterWidth()), activation=ACT[o.FusedActivationFunction()])
    if name == "FULLY_CONNECTED":
        o = _opts(op, tflite.FullyConnectedOptions)
        return dict(activation=ACT[o.FusedActivationFunction()], keep_num_dims=bool(o.KeepNumDims()))
    if name in ("ADD", "MUL", "SUB"):
        if op.BuiltinOptions() is None:
            return {"activation": "NONE"}
        o = _opts(op, {"ADD": tflite.AddOptions, "MUL": tflite.MulOptions, "SUB": tflite.SubOptions}[name])
        return dict(activation=ACT[o.FusedActivationFunction()])
    if name == "SOFTMAX":
        if op.BuiltinOptions() is None:
            return {"beta": 1.0}
        return {"beta": float(_opts(op, tflite.SoftmaxOptions).Beta())}
    if name in ("RESIZE_BILINEAR", "RESIZE_NEAREST_NEIGHBOR"):
        if op.BuiltinOptions() is None:
            return {}
        o = _opts(op, tflite.ResizeBilinearOptions if name == "RESIZE_BILINEAR" else tflite.ResizeNearestNeighborOptions)
        return dict(align_corners=bool(o.AlignCorners()), half_pixel_centers=bool(o.HalfPixelCenters()))
    if name == "CONCATENATION":
        o = _opts(op, tflite.ConcatenationOptions)
        return dict(axis=int(o.Axis()), activation=ACT[o.FusedActivationFunction()])
    if name in ("MEAN", "SUM", "REDUCE_MAX"):
        return {"keep_dims": bool(_opts(op, tflite.ReducerOptions).KeepDims()) if op.BuiltinOptions() is not None
                else False}
    if name == "DIV":
        return {"activation": ACT[_opts(op, tflite.DivOptions).FusedActivationFunction()]
                if op.BuiltinOptions() is not None else "NONE"}
    if name == "STRIDED_SLICE":
        o = _opts(op, tflite.StridedSliceOptions)
        return dict(begin_mask=o.BeginMask(), end_mask=o.EndMask(), ellipsis_mask=o.EllipsisMask(),
                    new_axis_mask=o.NewAxisMask(), shrink_axis_mask=o.ShrinkAxisMask(), offset=bool(o.Offset()))
    if name == "TRANSPOSE_CONV":
        o = _opts(op, tflite.TransposeConvOptions)
        return dict(padding=PAD[o.Padding()], stride=(o.StrideH(), o.StrideW()),
                    activation=ACT[o.FusedActivationFunction()])
    if name == "MIRROR_PAD":
        o = _opts(op, tflite.MirrorPadOptions)
        return {"mode": "REFLECT" if o.Mode() == tflite.MirrorPadMode.REFLECT else "SYMMETRIC"}
    if name in ("PACK", "UNPACK"):
        o = _opts(op, tflite.PackOptions if name == "PACK" else tflite.UnpackOptions)
        return dict(axis=int(o.Axis()), n=int(o.ValuesCount() if name == "PACK" else o.Num()))
    if name == "LEAKY_RELU":
        return {"alpha": float(_opts(op, tflite.LeakyReluOptions).Alpha()) if op.BuiltinOptions() is not None else 0.0}
    return {}


SUPPORTED = {"PAD", "QUANTIZE", "DEQUANTIZE", "ABS", "SUB", "SOFTMAX", "CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED", "ADD", "MUL", "AVERAGE_POOL_2D", "MAX_POOL_2D",
             "RESHAPE", "LOGISTIC", "RELU", "RELU6", "RESIZE_BILINEAR", "RESIZE_NEAREST_NEIGHBOR",
             "LEAKY_RELU", "HARD_SWISH", "CONCATENATION", "TANH", "MEAN", "STRIDED_SLICE", "TRANSPOSE",
             "MINIMUM", "MAXIMUM", "PRELU", "TRANSPOSE_CONV", "SPLIT", "SPLIT_V", "UNPACK", "PACK",
             "MIRROR_PAD", "BATCH_TO_SPACE_ND", "REDUCE_MAX", "SUM", "EXP", "DIV", "SHAPE", "GATHER_ND"}
# multi-output / multi-input layout ops rewritten at import into single-output steps (STRIDED_SLICE,
# RESHAPE, CONCATENATION); the IR keeps one output per step
REWRITE = ("SPLIT", "SPLIT_V", "UNPACK", "PACK")
# inputs that are shape operands, not data (dropped from the IR op)
SHAPE_INPUTS = {"RESHAPE": 1, "RESIZE_BILINEAR": 1, "RESIZE_NEAREST_NEIGHBOR": 1}


# sum_rounding: TFLM SUM = QuantizedMeanOrSum(compute_sum) with the int32 MultiplyByQuantizedMultiplier
# (double rounding; heliaRT: arm_mean_s8); LiteRT 2.2.0's optimized int8 SUM rounds once (300 random single-op cases,
# 0 / 3000 outputs differ) and its BUILTIN_REF SUM returns constants, so the litert flavour follows the optimized kernel
FLAVORS = {"tflm": {"fc_rounding": "double", "logistic": "fixed", "prelu_scale": "double", "sum_rounding": "double"},
           "litert": {"fc_rounding": "single", "logistic": "lut", "prelu_scale": "float", "sum_rounding": "single"}}


def _read(path_or_bytes) -> tuple[bytes, str]:
    if isinstance(path_or_bytes, (bytes, bytearray)):
        return bytes(path_or_bytes), "model"
    try:
        with open(path_or_bytes, "rb") as f:
            return f.read(), str(path_or_bytes).rsplit("/", 1)[-1]
    except FileNotFoundError:
        raise ModelError(f"model file {path_or_bytes} not found") from None
    except OSError as e:
        raise ModelError(f"cannot read model file {path_or_bytes}: {e.strerror or e}") from None


def _op_label(i: int, nm: str, outs) -> str:
    return f"layer {i} {nm}" + (f" (output '{outs[0]}')" if len(outs) else "")


def load(path_or_bytes, name: str | None = None, flavor: str = "tflm") -> Graph:
    """Import an int8 TFLite model. Raises ModelError / UnsupportedModelError (gfxc.errors) with one line naming the
    problem and the layer for inputs gfxc cannot compile."""
    fl = FLAVORS[flavor]
    buf, fname = _read(path_or_bytes)
    if len(buf) < 8 or buf[4:8] != b"TFL3":
        raise ModelError(f"{fname}: not a TFLite flatbuffer (no 'TFL3' file identifier)")
    try:
        m = tflite.Model.GetRootAsModel(buf, 0)
        nsg = m.SubgraphsLength()
    except Exception as e:                                    # corrupt flatbuffer
        raise ModelError(f"{fname}: cannot parse the TFLite flatbuffer ({e})") from None
    if nsg != 1:
        raise UnsupportedModelError(f"{fname}: the model has {nsg} subgraphs; only single-subgraph models are "
                                    "supported (no control flow such as WHILE / IF / CALL_ONCE, one signature)")
    sg = m.Subgraphs(0)
    g = Graph(name or fname)
    try:
        return _load_graph(m, sg, g, fl, flavor, fname)
    except (ModelError, MemoryError, KeyboardInterrupt):
        raise
    except Exception as e:                                    # anything else the importer trips on: name the file
        raise ModelError(f"{fname}: cannot import the model ({type(e).__name__}: {e})") from e


def _same_quant(g: Graph, a: str, b: str) -> bool:
    q = lambda t: (None, None) if t.quant is None else (float(t.quant.s), int(t.quant.zp))
    return q(g.t(a)) == q(g.t(b))


def _import_mean(g: Graph, ins, outs, attrs, fl, fname, lab, nm="MEAN"):
    """MEAN / SUM / REDUCE_MAX over constant non-batch axes, 8-bit -> 8-bit. MEAN and SUM:
    reference_ops::QuantizedMeanOrSum (sum, minus zp * count, requantised by input_scale / output_scale; MEAN folds
    1/count into the multiplier, SUM does not: TFLM reduce_common.cc compute_sum). REDUCE_MAX: the raw maximum, so the
    output quantisation must equal the input's (TFLM reduce_common.cc EvalMinMaxHelper checks it). -> [data input]."""
    x, y, ax = g.t(ins[0]), g.t(outs[0]), g.t(ins[1]) if len(ins) > 1 and ins[1] else None
    if ax is None or not ax.is_const:
        raise UnsupportedModelError(f"{fname}: {lab}: the reduction axes come from a computed tensor; only constant "
                                    "axes are supported")
    r = len(x.shape)
    axes = sorted({int(v) + (r if int(v) < 0 else 0) for v in np.asarray(ax.data).reshape(-1)})
    if not axes or axes[0] <= 0 or axes[-1] >= r:
        raise UnsupportedModelError(f"{fname}: {lab}: {nm} over axes {axes} of a rank-{r} tensor; only non-batch "
                                    "axes are supported")
    if x.dtype not in ("int8", "uint8") or y.dtype != x.dtype or x.quant is None or y.quant is None:
        raise UnsupportedModelError(f"{fname}: {lab}: {nm} is supported for quantized 8-bit tensors only "
                                    f"({x.dtype} -> {y.dtype})")
    if nm == "REDUCE_MAX" and not _same_quant(g, ins[0], outs[0]):
        raise UnsupportedModelError(f"{fname}: {lab}: REDUCE_MAX output quantisation differs from the input's "
                                    "(TFLM requires them equal; no rescale)")
    keep = [d for k, d in enumerate(x.shape) if k not in axes]
    if int(np.prod(keep)) != y.size:
        raise UnsupportedModelError(f"{fname}: {lab}: {nm} output {list(y.shape)} does not match the reduced input")
    attrs["axes"] = axes                         # double rounding in both flavours: LiteRT 2.2.0 BUILTIN_REF matches
    if nm == "SUM":
        attrs["sum"] = True
        attrs["rounding"] = fl["sum_rounding"]
    return ins[:1]


def _import_strided_slice(g: Graph, ins, outs, attrs, fname, lab):
    """STRIDED_SLICE with constant begin / end / strides, positive strides, no ellipsis / new-axis masks, shrink masks
    on non-batch axes (size 1, axis dropped from the output shape) and the batch axis whole; resolved to per-axis begin / size / stride (TFLite's StartForAxis / StopForAxis clamping).
    8-bit data is copied without rescaling (output quantisation must equal the input's). -> [data input]."""
    x, y = g.t(ins[0]), g.t(outs[0])
    cs = [g.t(n) if n else None for n in ins[1:4]]
    if len(cs) != 3 or any(c is None or not c.is_const for c in cs):
        raise UnsupportedModelError(f"{fname}: {lab}: begin / end / strides must be constant tensors")
    for k in ("ellipsis_mask", "new_axis_mask"):
        if attrs.pop(k):
            raise UnsupportedModelError(f"{fname}: {lab}: STRIDED_SLICE with a non-zero {k} is not supported")
    shrink = attrs.pop("shrink_axis_mask")         # shrunk axes keep one element and leave the output shape
    if attrs.pop("offset"):
        raise UnsupportedModelError(f"{fname}: {lab}: STRIDED_SLICE with offset=true is not supported")
    if not _same_quant(g, ins[0], outs[0]) or x.dtype != y.dtype:
        raise UnsupportedModelError(f"{fname}: {lab}: STRIDED_SLICE output quantisation differs from the input's "
                                    "(no rescale)")
    r = len(x.shape)
    bv, ev, sv = (np.asarray(c.data).astype(np.int64).reshape(-1).tolist() for c in cs)
    bm, em = attrs.pop("begin_mask"), attrs.pop("end_mask")
    if not (len(bv) == len(ev) == len(sv) == r):
        raise UnsupportedModelError(f"{fname}: {lab}: STRIDED_SLICE needs begin / end / strides for all {r} axes")
    begin, size, stride = [], [], []
    for i, d in enumerate(x.shape):
        st = sv[i]
        if st <= 0:
            raise UnsupportedModelError(f"{fname}: {lab}: STRIDED_SLICE stride {st} on axis {i}; only positive "
                                        "strides are supported")
        if shrink >> i & 1:                          # TFLite StopForAxis: start + 1 (end / end_mask ignored)
            b = 0 if bm >> i & 1 else bv[i] + (d if bv[i] < 0 else 0)
            if not 0 <= b < d:
                raise UnsupportedModelError(f"{fname}: {lab}: STRIDED_SLICE shrinks axis {i} at {bv[i]}, outside 0..{d - 1}")
            begin.append(b), stride.append(1), size.append(1)
            continue
        b = 0 if bm >> i & 1 else bv[i] + (d if bv[i] < 0 else 0)
        e = d if em >> i & 1 else ev[i] + (d if ev[i] < 0 else 0)
        b, e = min(max(b, 0), d), min(max(e, 0), d)
        begin.append(b), stride.append(st), size.append(max(0, -(-(e - b) // st)))
    kept = [n for k, n in enumerate(size) if not shrink >> k & 1]
    if shrink & 1 or tuple(kept) != tuple(y.shape) or begin[0] != 0 or stride[0] != 1 or size[0] != x.shape[0]:
        raise UnsupportedModelError(f"{fname}: {lab}: STRIDED_SLICE resolves to {size} (output {list(y.shape)}); "
                                    "the batch axis must stay whole")
    attrs.update(begin=begin, size=size, stride=stride)
    return ins[:1]


def _import_transpose(g: Graph, ins, outs, attrs, fname, lab):
    """TRANSPOSE with a constant permutation, 8-bit data copied without rescaling (TFLite Transpose; output
    quantisation must equal the input's). The batch axis must stay in place: checked after _fold_batch, which may
    prepend an axis to the permutation. -> [data input]."""
    x, y = g.t(ins[0]), g.t(outs[0])
    p = g.t(ins[1]) if len(ins) > 1 and ins[1] else None
    if p is None or not p.is_const:
        raise UnsupportedModelError(f"{fname}: {lab}: the permutation comes from a computed tensor; only a constant "
                                    "permutation is supported")
    r = len(x.shape)
    perm = [int(v) for v in np.asarray(p.data).reshape(-1)]
    if sorted(perm) != list(range(r)):
        raise UnsupportedModelError(f"{fname}: {lab}: permutation {perm} is not a permutation of the {r} axes")
    if x.dtype not in ("int8", "uint8") or y.dtype != x.dtype or not _same_quant(g, ins[0], outs[0]):
        raise UnsupportedModelError(f"{fname}: {lab}: TRANSPOSE is supported for 8-bit tensors with equal input and "
                                    f"output quantisation ({x.dtype} -> {y.dtype})")
    if tuple(x.shape[k] for k in perm) != tuple(y.shape):
        raise UnsupportedModelError(f"{fname}: {lab}: TRANSPOSE output shape {list(y.shape)} does not match the "
                                    f"permuted input {[x.shape[k] for k in perm]}")
    attrs["perm"] = perm
    return ins[:1]


def _import_minmax(g: Graph, ins, outs, attrs, nm, fname, lab):
    """MINIMUM / MAXIMUM on 8-bit tensors of one type (raw values, no rescale: the TFLite kernels read no quantisation
    parameter). A scalar constant operand -> one input + attrs.bound (a unary 256-entry table); otherwise two operands
    (at most one constant), broadcast. -> inputs."""
    ts, y = [g.t(n) for n in ins[:2]], g.t(outs[0])
    if len(ins) != 2 or any(t.dtype not in ("int8", "uint8") or t.dtype != y.dtype for t in ts):
        raise UnsupportedModelError(f"{fname}: {lab}: {nm} is supported for two 8-bit operands of the output type")
    cst = [k for k in (0, 1) if ts[k].is_const]
    if len(cst) == 2:
        raise UnsupportedModelError(f"{fname}: {lab}: {nm} of two constants is not supported")
    if cst and ts[cst[0]].size == 1:
        attrs["bound"] = int(np.asarray(ts[cst[0]].data).reshape(-1)[0])
        return [ins[1 - cst[0]]]
    return ins[:2]


def _import_prelu(g: Graph, ins, outs, attrs, fl, fname, lab):
    """PRELU with a constant, per-tensor-quantised alpha broadcast to the input (TFLite requires per-tensor alpha
    quantisation), 8-bit tensors of one type. -> [x, alpha]."""
    x, al, y = g.t(ins[0]), g.t(ins[1]), g.t(outs[0])
    if not al.is_const:
        raise UnsupportedModelError(f"{fname}: {lab}: PRELU alpha comes from a computed tensor; only constant alpha "
                                    "is supported")
    if any(t.dtype not in ("int8", "uint8") or t.dtype != x.dtype for t in (al, y)) or \
            any(t.quant is None or not t.quant.per_tensor for t in (x, al, y)):
        raise UnsupportedModelError(f"{fname}: {lab}: PRELU is supported for per-tensor quantised 8-bit tensors of "
                                    "one type")
    try:
        if np.broadcast_shapes(tuple(x.shape), tuple(al.shape)) != tuple(y.shape) or tuple(x.shape) != tuple(y.shape):
            raise ValueError
    except ValueError:
        raise UnsupportedModelError(f"{fname}: {lab}: PRELU alpha {list(al.shape)} does not broadcast to the input "
                                    f"{list(x.shape)}") from None
    attrs["scale_math"] = fl["prelu_scale"]
    return ins[:2]


def _import_transpose_conv(g: Graph, ins, outs, attrs, fname, lab):
    """TRANSPOSE_CONV [output_shape, weights, x, (bias)] -> IR inputs [x, weights, bias]: constant output shape equal
    to the output tensor's, int8 activations, int8 weights [Co, KH, KW, Ci] quantised per output channel (axis 0)
    or per tensor with zero point 0, optional int32 bias."""
    if len(ins) < 3:
        raise UnsupportedModelError(f"{fname}: {lab}: TRANSPOSE_CONV needs output_shape, weights and input")
    osh, w, x, y = g.t(ins[0]), g.t(ins[1]), g.t(ins[2]), g.t(outs[0])
    b = g.t(ins[3]) if len(ins) > 3 and ins[3] else None
    if not osh.is_const or [int(v) for v in np.asarray(osh.data).reshape(-1)] != list(y.shape):
        raise UnsupportedModelError(f"{fname}: {lab}: TRANSPOSE_CONV output_shape must be a constant equal to the "
                                    f"output tensor's {list(y.shape)}")
    if x.dtype != "int8" or y.dtype != "int8" or w.dtype != "int8" or not w.is_const or len(w.shape) != 4:
        raise UnsupportedModelError(f"{fname}: {lab}: TRANSPOSE_CONV is supported for int8 activations and constant "
                                    f"int8 [Co, KH, KW, Ci] weights ({x.dtype} -> {y.dtype}, weights {w.dtype})")
    if w.quant is None or np.any(w.quant.zero_point != 0) or (not w.quant.per_tensor and w.quant.axis != 0):
        raise UnsupportedModelError(f"{fname}: {lab}: TRANSPOSE_CONV weights need zero point 0 and per-tensor or "
                                    "per-output-channel (axis 0) scales")
    if b is not None and (b.dtype != "int32" or not b.is_const):
        raise UnsupportedModelError(f"{fname}: {lab}: TRANSPOSE_CONV bias must be a constant int32 tensor")
    if x.shape[-1] != w.shape[3] or y.shape[-1] != w.shape[0]:
        raise UnsupportedModelError(f"{fname}: {lab}: TRANSPOSE_CONV channel counts do not match the weights")
    return [ins[2], ins[1], ins[3] if b is not None else ""]


def _split_grouped_conv(g: Graph, nm: str, ins, outs, attrs, i: int) -> None:
    """Grouped CONV_2D (XLSR: 32 input channels, 4 groups) -> per group: STRIDED_SLICE of its input channels, an
    ordinary CONV_2D with its filters / bias / per-channel scales, then one CONCATENATION along the channels. Each
    output channel sums over its own group's input channels and is requantised by its own multiplier, exactly as
    TFLite's grouped ConvPerChannel (filter_input_depth < input depth); slices and the concatenation copy bytes with
    unchanged quantisation."""
    x, w, y = g.t(ins[0]), g.t(ins[1]), g.t(outs[0])
    b = g.t(ins[2]) if len(ins) > 2 and ins[2] else None
    cin, cw, co = x.shape[-1], w.shape[-1], w.shape[0]
    G = cin // cw
    cog = co // G
    qx = (x.quant.scale, x.quant.zero_point) if x.quant is not None else (None, 0)
    qy = (y.quant.scale, y.quant.zero_point) if y.quant is not None else (None, 0)
    parts = []
    for k in range(G):
        sl = g.tensor(f"{outs[0]}#g{k}_in", tuple(x.shape[:-1]) + (cw,), x.dtype, qx[0], qx[1])
        g.op("STRIDED_SLICE", [ins[0]], [sl], name=f"{nm.lower()}_{i}_g{k}_slice",
             begin=[0] * (len(x.shape) - 1) + [k * cw], size=list(x.shape[:-1]) + [cw],
             stride=[1] * len(x.shape))
        wq = w.quant
        ws = wq.scale if wq.per_tensor else wq.scale[k * cog:(k + 1) * cog]
        wz = wq.zero_point if wq.per_tensor else wq.zero_point[k * cog:(k + 1) * cog]
        wk = g.const(f"{ins[1]}#g{k}", w.data[k * cog:(k + 1) * cog], w.dtype, ws, wz, wq.axis)
        bk = ""
        if b is not None:
            bq = b.quant
            bs = None if bq is None else (bq.scale if bq.per_tensor else bq.scale[k * cog:(k + 1) * cog])
            bz = 0 if bq is None else (bq.zero_point if bq.per_tensor else bq.zero_point[k * cog:(k + 1) * cog])
            bk = g.const(f"{ins[2]}#g{k}", b.data[k * cog:(k + 1) * cog], b.dtype, bs, bz)
        yk = g.tensor(f"{outs[0]}#g{k}", tuple(y.shape[:-1]) + (cog,), y.dtype, qy[0], qy[1])
        g.op(nm, [sl, wk, bk], [yk], name=f"{nm.lower()}_{i}_g{k}", **dict(attrs))
        parts.append(yk)
    g.op("CONCATENATION", parts, [outs[0]], name=f"{nm.lower()}_{i}_concat", axis=len(y.shape) - 1)


def _rewrite_layout(g: Graph, nm: str, ins, outs, attrs, i: int, fname: str, lab: str) -> None:
    """SPLIT / SPLIT_V -> one STRIDED_SLICE per output (channel or row ranges, axis from the constant operand);
    UNPACK -> one STRIDED_SLICE per output (size 1 on the axis, the output drops it) or, for one output, a RESHAPE;
    PACK -> a RESHAPE (one input) or a RESHAPE per input (unit axis inserted) + CONCATENATION on that axis.
    8-bit data is copied unchanged, so every tensor must carry the input's quantisation. The batch axis cannot be
    split or stacked (only one value on it)."""
    q = lambda t: (None, None) if t.quant is None else (float(t.quant.s), int(t.quant.zp))
    data = [n for n in ins if n and not g.t(n).is_const]
    ts = [g.t(n) for n in data + list(outs)]
    if any(t.dtype not in ("int8", "uint8") or t.dtype != ts[0].dtype or q(t) != q(ts[0]) for t in ts):
        raise UnsupportedModelError(f"{fname}: {lab}: {nm} is supported for 8-bit tensors with one quantisation "
                                    "(no rescale)")
    if nm in ("SPLIT", "SPLIT_V"):
        xn = ins[1] if nm == "SPLIT" else ins[0]
        an = ins[0] if nm == "SPLIT" else ins[2]
        x, at = g.t(xn), g.t(an)
        if not at.is_const:
            raise UnsupportedModelError(f"{fname}: {lab}: {nm} axis must be constant")
        r = len(x.shape)
        ax = int(np.asarray(at.data).reshape(-1)[0])
        ax += r if ax < 0 else 0
        sizes = [int(g.t(o).shape[ax]) for o in outs]
        if ax <= 0 or ax >= r or sum(sizes) != x.shape[ax]:
            raise UnsupportedModelError(f"{fname}: {lab}: {nm} along axis {ax} of {list(x.shape)} (outputs "
                                        f"{sizes}); only non-batch axes are supported")
        off = 0
        for k, (o, sz) in enumerate(zip(outs, sizes)):
            begin, size = [0] * r, list(x.shape)
            begin[ax], size[ax] = off, sz
            g.op("STRIDED_SLICE", [xn], [o], name=f"{nm.lower()}_{i}_{k}", begin=begin, size=size, stride=[1] * r)
            off += sz
        return
    if nm == "UNPACK":
        x = g.t(ins[0])
        r = len(x.shape)
        ax = attrs["axis"] + (r if attrs["axis"] < 0 else 0)
        if len(outs) == 1 and x.shape[ax] == 1:
            g.op("RESHAPE", [ins[0]], [outs[0]], name=f"unpack_{i}")
            return
        if ax <= 0:
            raise UnsupportedModelError(f"{fname}: {lab}: UNPACK along the batch axis of {list(x.shape)}")
        for k, o in enumerate(outs):
            begin, size = [0] * r, list(x.shape)
            begin[ax], size[ax] = k, 1
            g.op("STRIDED_SLICE", [ins[0]], [o], name=f"unpack_{i}_{k}", begin=begin, size=size, stride=[1] * r)
        return
    y = g.t(outs[0])                                     # PACK
    r = len(y.shape)
    ax = attrs["axis"] + (r if attrs["axis"] < 0 else 0)
    if len(ins) == 1:
        g.op("RESHAPE", [ins[0]], [outs[0]], name=f"pack_{i}")
        return
    if ax <= 0 or any(g.t(n).is_const for n in ins):
        raise UnsupportedModelError(f"{fname}: {lab}: PACK of {len(ins)} tensors along the batch axis or of "
                                    "constants is not supported")
    parts = []
    for k, n in enumerate(ins):
        t = g.t(n)
        sh = tuple(t.shape[:ax]) + (1,) + tuple(t.shape[ax:])
        pn = g.tensor(f"{outs[0]}#p{k}", sh, t.dtype, None if t.quant is None else t.quant.scale,
                      0 if t.quant is None else t.quant.zero_point)
        g.op("RESHAPE", [n], [pn], name=f"pack_{i}_{k}")
        parts.append(pn)
    g.op("CONCATENATION", parts, [outs[0]], name=f"pack_{i}", axis=ax)


# ---------------------------------------------------------------- rewrites
def _strided_slice_const(x: np.ndarray, b, e, st, bm: int, em: int, shrink: int) -> np.ndarray:
    """TFLite StridedSlice (StartForAxis / StopForAxis, positive and negative strides, shrink axes) on a constant."""
    sl, drop = [], []
    for i, d in enumerate(x.shape):
        s_ = int(st[i])
        if shrink >> i & 1:
            k = 0 if bm >> i & 1 else int(b[i]) + (d if int(b[i]) < 0 else 0)
            sl.append(slice(k, k + 1, 1)); drop.append(i)
            continue
        if bm >> i & 1:
            lo = 0 if s_ > 0 else d - 1
        else:
            lo = int(b[i]) + (d if int(b[i]) < 0 else 0)
            lo = min(max(lo, 0), d) if s_ > 0 else min(max(lo, -1), d - 1)
        if em >> i & 1:
            hi = d if s_ > 0 else -1
        else:
            hi = int(e[i]) + (d if int(e[i]) < 0 else 0)
            hi = min(max(hi, 0), d) if s_ > 0 else min(max(hi, -1), d - 1)
        sl.append(slice(lo, None if hi < 0 else hi, s_))
    return np.squeeze(x[tuple(sl)], axis=tuple(drop)) if drop else x[tuple(sl)]


FOLDABLE = ("SHAPE", "STRIDED_SLICE", "PACK", "RESHAPE", "CONCATENATION")


def _fold_const(g: Graph, nm: str, ins, outs, attrs) -> bool:
    """shape arithmetic whose inputs are all known at compile time is evaluated here and its output becomes a
    constant (Keras Reshape layers write SHAPE -> STRIDED_SLICE(shrink) -> PACK -> RESHAPE, e.g. the ST arc-fault
    models): SHAPE of a tensor with a static shape, and STRIDED_SLICE / PACK / RESHAPE / CONCATENATION of int32
    constants. True when folded (no IR op)."""
    if nm not in FOLDABLE or len(outs) != 1:
        return False
    y = g.t(outs[0])
    if nm == "SHAPE":
        if y.dtype != "int32" or not ins or not ins[0]:
            return False
        y.data = np.asarray(g.t(ins[0]).shape, np.int32).reshape(y.shape)
        return True
    data = [n for n in ins if n]
    if y.dtype != "int32" or not data or not all(g.t(n).is_const for n in data):
        return False
    xs = [np.asarray(g.t(n).data) for n in data]
    if nm == "STRIDED_SLICE":
        if len(xs) != 4 or attrs.get("ellipsis_mask") or attrs.get("new_axis_mask") or attrs.get("offset"):
            return False
        v = _strided_slice_const(xs[0], *(c.reshape(-1) for c in xs[1:]), attrs["begin_mask"], attrs["end_mask"],
                                 attrs["shrink_axis_mask"])
    elif nm == "PACK":
        v = np.stack(xs, axis=attrs["axis"])
    elif nm == "RESHAPE":
        v = xs[0]
    else:
        v = np.concatenate([np.atleast_1d(a) for a in xs], axis=attrs["axis"])
    if v.size != y.size:
        return False
    y.data = v.astype(np.int32).reshape(y.shape)
    return True


def _byte_copy_check(g: Graph, nm: str, xn: str, yn: str, fname: str, lab: str) -> None:
    x, y = g.t(xn), g.t(yn)
    if x.dtype not in ("int8", "uint8") or y.dtype != x.dtype or not _same_quant(g, xn, yn):
        raise UnsupportedModelError(f"{fname}: {lab}: {nm} is supported for 8-bit tensors with equal input and output "
                                    f"quantisation ({x.dtype} -> {y.dtype})")


def _like(g: Graph, name: str, shape, src: str) -> str:
    """New activation tensor with src's dtype and quantisation."""
    t = g.t(src)
    q = t.quant
    return g.tensor(name, tuple(shape), t.dtype, None if q is None else q.scale, 0 if q is None else q.zero_point,
                    0 if q is None else q.axis)


def _squeeze_transpose(g: Graph, ins, outs, attrs, i: int, fname: str, lab: str) -> bool:
    """a TRANSPOSE that moves the unit batch axis of a batch-1 input (SESR: [1, H, W, 4] perm [3, 1, 2, 0] ->
    [4, H, W, 1], SINet: perm [3, 0, 1, 2]) permutes the same bytes as the transpose of the other axes with the
    batch axis kept first: TRANSPOSE(perm' = [0] + the other axes in order) into [1, ...], then a RESHAPE to the
    output's shape (whose leading axis _fold_batch then treats as rows). True when rewritten."""
    x = g.t(ins[0])
    p = g.t(ins[1]) if len(ins) > 1 and ins[1] else None
    if p is None or not p.is_const or not x.shape or x.shape[0] != 1:
        return False
    perm = [int(v) for v in np.asarray(p.data).reshape(-1)]
    if sorted(perm) != list(range(len(x.shape))) or perm[0] == 0:
        return False
    _byte_copy_check(g, "TRANSPOSE", ins[0], outs[0], fname, lab)
    rest = [k for k in perm if k != 0]
    pp = [0] + rest
    if pp == list(range(len(pp))):                   # only unit axes move: the bytes stay in place
        g.op("RESHAPE", [ins[0]], [outs[0]], name=f"transpose_{i}")
        return True
    tmp = _like(g, f"{outs[0]}#sq", [1] + [x.shape[k] for k in rest], ins[0])
    g.op("TRANSPOSE", [ins[0]], [tmp], name=f"transpose_{i}", perm=pp)
    g.op("RESHAPE", [tmp], [outs[0]], name=f"transpose_{i}_rs")
    return True


def _rewrite_b2s(g: Graph, ins, outs, i: int, fname: str, lab: str) -> None:
    """BATCH_TO_SPACE_ND with constant block [b1..bM] and crops, output batch 1 (TFLite BatchToSpaceND:
    out[0, h*b1 + i, w*b2 + j, c] = in[i*b2 + j, h, w, c] - crops) = RESHAPE [1, b1..bM, s1..sM, rest] -> TRANSPOSE
    [0, s1, b1, ..., sM, bM, rest] -> RESHAPE [1, s1*b1, ..., rest] -> STRIDED_SLICE when cropped. A byte permutation:
    equal quantisation, no rescale. The input's leading axis (b1*..*bM) is not a batch; _fold_batch handles it."""
    if len(ins) < 3 or not g.t(ins[1]).is_const or not g.t(ins[2]).is_const:
        raise UnsupportedModelError(f"{fname}: {lab}: BATCH_TO_SPACE_ND block shape and crops must be constant")
    _byte_copy_check(g, "BATCH_TO_SPACE_ND", ins[0], outs[0], fname, lab)
    x, y = g.t(ins[0]), g.t(outs[0])
    if ins[0] in g.inputs:
        raise UnsupportedModelError(f"{fname}: {lab}: BATCH_TO_SPACE_ND of a graph input (its leading axis is the "
                                    "batch gfxc runs over)")
    blk = [int(v) for v in np.asarray(g.t(ins[1]).data).reshape(-1)]
    crops = np.asarray(g.t(ins[2]).data).astype(np.int64).reshape(-1, 2).tolist()
    M, r = len(blk), len(x.shape)
    nb = int(np.prod(blk))
    if M < 1 or r < M + 1 or len(crops) != M or min(blk) < 1 or x.shape[0] != nb or not y.shape or y.shape[0] != 1:
        raise UnsupportedModelError(f"{fname}: {lab}: BATCH_TO_SPACE_ND block {blk} on {list(x.shape)} -> "
                                    f"{list(y.shape)}: only an output batch of 1 is supported")
    sp, rest = list(x.shape[1:M + 1]), list(x.shape[M + 1:])
    full = [s_ * b_ for s_, b_ in zip(sp, blk)]
    out = [f - c0 - c1 for f, (c0, c1) in zip(full, crops)]
    if [1] + out + rest != list(y.shape) or min(min(c) for c in crops) < 0:
        raise UnsupportedModelError(f"{fname}: {lab}: BATCH_TO_SPACE_ND output {list(y.shape)} does not match block "
                                    f"{blk} and crops {crops} on {list(x.shape)}")
    r1 = _like(g, f"{outs[0]}#b2s_in", [1] + blk + sp + rest, ins[0])
    g.op("RESHAPE", [ins[0]], [r1], name=f"batch_to_space_nd_{i}_in")
    perm = [0] + [a for k in range(M) for a in (1 + M + k, 1 + k)] + list(range(1 + 2 * M, 1 + 2 * M + len(rest)))
    tr = _like(g, f"{outs[0]}#b2s_tr", [1] + [a for k in range(M) for a in (sp[k], blk[k])] + rest, ins[0])
    g.op("TRANSPOSE", [r1], [tr], name=f"batch_to_space_nd_{i}", perm=perm)
    if not any(c0 or c1 for c0, c1 in crops):
        g.op("RESHAPE", [tr], [outs[0]], name=f"batch_to_space_nd_{i}_out")
        return
    r2 = _like(g, f"{outs[0]}#b2s_full", [1] + full + rest, ins[0])
    g.op("RESHAPE", [tr], [r2], name=f"batch_to_space_nd_{i}_out")
    nr = 1 + M + len(rest)
    g.op("STRIDED_SLICE", [r2], [outs[0]], name=f"batch_to_space_nd_{i}_crop",
         begin=[0] + [c0 for c0, _ in crops] + [0] * len(rest), size=list(y.shape), stride=[1] * nr)


def _rewrite_gather_nd(g: Graph, ins, outs, i: int, fname: str, lab: str) -> None:
    """GATHER_ND with constant indices of depth 1 ([n, 1]: out[k] = params[idx[k]], e.g. SINet's RGB -> BGR
    channel flip on a transposed input) -> one GATHER along axis 0 (a byte index copy; _fold_batch shifts the axis
    when axis 0 is not the batch). Deeper index tuples are not supported."""
    x, idx, y = g.t(ins[0]), g.t(ins[1]), g.t(outs[0])
    if not idx.is_const:
        raise UnsupportedModelError(f"{fname}: {lab}: GATHER_ND indices come from a computed tensor; only constant "
                                    "indices are supported")
    _byte_copy_check(g, "GATHER_ND", ins[0], outs[0], fname, lab)
    iv = np.asarray(idx.data).astype(np.int64)
    if iv.ndim != 2 or iv.shape[1] != 1 or iv.min() < 0 or iv.max() >= x.shape[0] or \
            [iv.shape[0]] + list(x.shape[1:]) != list(y.shape):
        raise UnsupportedModelError(f"{fname}: {lab}: GATHER_ND indices {list(iv.shape)} on {list(x.shape)}: only "
                                    "constant [n, 1] indices (whole slices along axis 0) are supported")
    g.op("GATHER", [ins[0]], [outs[0]], name=f"gather_nd_{i}", axis=0, indices=iv[:, 0].tolist())


def _import_div(g: Graph, ins, outs, attrs, fname, lab):
    """DIV: float32 operands are accepted here only to be fused with their DEQUANTIZE producers and QUANTIZE consumer
    (_fuse_float_div); 8-bit DIV is not implemented (TFLM has it, no candidate model uses it). -> inputs."""
    ts = [g.t(n) for n in ins[:2] + outs[:1]]
    if len(ins) != 2 or any(t.dtype != "float32" for t in ts):
        raise UnsupportedModelError(f"{fname}: {lab}: DIV is supported only on float32 tensors between DEQUANTIZE and "
                                    "QUANTIZE (8-bit DIV is not implemented)")
    return ins[:2]


def _fuse_float_div(g: Graph, fname: str) -> None:
    """DEQUANTIZE(a), DEQUANTIZE(b) -> DIV (float32) -> QUANTIZE (MoveNet's soft-argmax normalisation) becomes
    one DIV step on the 8-bit tensors with the float arithmetic of the three TFLite kernels (attrs.kernel "float"):
    float(double(s_a) * (a - zp_a)) / float(double(s_b) * (b - zp_b)), the fused activation, then AffineQuantize
    (round(v / s_out) + zp_out). The float tensors disappear from the graph (no 4-byte activations in the arena)."""
    for d in [o for o in g.ops if o.type == "DIV"]:
        prods = [g.producer(n) for n in d.inputs]
        cons = g.consumers(d.outputs[0])
        ok = (all(p is not None and p.type == "DEQUANTIZE" and len(g.consumers(p.outputs[0])) == 1 and
                  p.outputs[0] not in g.outputs and g.t(p.inputs[0]).dtype in ("int8", "uint8") for p in prods)
              and len(cons) == 1 and cons[0].type == "QUANTIZE" and d.outputs[0] not in g.outputs
              and g.t(cons[0].outputs[0]).dtype in ("int8", "uint8") and len(set(d.inputs)) == 2)
        if not ok:
            raise UnsupportedModelError(f"{fname}: layer {d.name} (DIV): float32 DIV is supported only as DEQUANTIZE "
                                        "-> DIV -> QUANTIZE on 8-bit tensors (each float tensor used once)")
        q = cons[0]
        fused = Op("DIV", [p.inputs[0] for p in prods], [q.outputs[0]], dict(d.attrs, kernel="float"), d.name)
        drop = set(map(id, prods + [q]))
        g.ops = [fused if o is d else o for o in g.ops if id(o) not in drop]
        for n in [p.outputs[0] for p in prods] + d.outputs:
            del g.tensors[n]


FOLD_OPS = ("RESHAPE", "TRANSPOSE", "GATHER")              # ops that may carry a tensor whose leading axis is not the batch


def _fold_batch(g: Graph, fname: str) -> None:
    """Batch-1 models whose RESHAPE moves image rows into the leading axis (depth-to-space written as RESHAPE /
    TRANSPOSE / RESHAPE, e.g. [1, 128, 128, 48] -> [128, 128, 12, 4]): gfxc treats axis 0 as the batch, so every such
    activation gets a leading axis of 1 prepended ([1, 128, 128, 12, 4]) and the TRANSPOSEs on it shift their
    permutation by one. Data and byte order are unchanged (the model's batch is 1). Only RESHAPE and TRANSPOSE may
    touch such a tensor (also GATHER, whose axis shifts by one), and it may not be a graph input or output.
    Then every TRANSPOSE must keep axis 0."""
    if all(len(g.t(n).shape) and g.t(n).shape[0] == 1 for n in g.inputs):
        acts = {n for o in g.ops for n in o.inputs + o.outputs if n and not g.t(n).is_const}
        fold = {n for n in acts if len(g.t(n).shape) and g.t(n).shape[0] != 1}
        grow = bool(fold)
        while grow:                                    # a TRANSPOSE keeps rank: fold both of its sides together
            grow = False
            for o in g.ops:
                if o.type in ("TRANSPOSE", "GATHER"):
                    side = {o.inputs[0], o.outputs[0]}
                    if side & fold and not side <= fold:
                        fold |= side
                        grow = True
        for n in sorted(fold):
            if n in g.inputs or n in g.outputs:
                raise UnsupportedModelError(f"{fname}: graph input / output '{n}' {list(g.t(n).shape)} has a leading "
                                            "axis other than the batch of 1")
            bad = [o for o in g.ops if (n in o.inputs or n in o.outputs) and o.type not in FOLD_OPS]
            if bad:
                raise UnsupportedModelError(f"{fname}: layer {bad[0].name} ({bad[0].type}) reads or writes '{n}' "
                                            f"{list(g.t(n).shape)}, whose leading axis is not the batch; only "
                                            f"{' / '.join(FOLD_OPS)} may")
        for n in fold:
            g.t(n).shape = (1,) + tuple(g.t(n).shape)
        for o in g.ops:
            if o.type == "TRANSPOSE" and o.inputs[0] in fold:
                o.attrs["perm"] = [0] + [p + 1 for p in o.attrs["perm"]]
            if o.type == "GATHER" and o.inputs[0] in fold:
                o.attrs["axis"] = int(o.attrs["axis"]) + 1
    for o in g.ops:
        if o.type == "TRANSPOSE" and o.attrs["perm"][0] != 0:
            raise UnsupportedModelError(f"{fname}: layer {o.name} (TRANSPOSE): permutation {o.attrs['perm']} moves "
                                        "the batch axis; only permutations of the non-batch axes are supported")
        if o.type == "GATHER" and int(o.attrs["axis"]) == 0:
            raise UnsupportedModelError(f"{fname}: layer {o.name} (GATHER_ND): gathers along the batch axis")


def _load_graph(m, sg, g: Graph, fl: dict, flavor: str, fname: str) -> Graph:
    def user(k: int) -> str:                                  # first layer reading / writing tensor index k
        for i in range(sg.OperatorsLength()):
            op = sg.Operators(i)
            if k in op.InputsAsNumpy() or k in op.OutputsAsNumpy():
                oc = m.OperatorCodes(op.OpcodeIndex())
                nm = OPNAME.get(max(oc.BuiltinCode(), oc.DeprecatedBuiltinCode()), "?")
                return f", used by {_op_label(i, nm, [names[j] for j in op.OutputsAsNumpy() if j < len(names)])}"
        return ""
    names = []
    for i in range(sg.TensorsLength()):
        t = sg.Tensors(i)
        nm = (t.Name() or b"").decode() or f"t{i}"
        if nm in g.tensors:
            nm = f"{nm}#{i}"
        names.append(nm)
        dt = TYPES.get(t.Type())
        b = m.Buffers(t.Buffer())
        if t.Type() == tflite.TensorType.INT64 and b is not None and b.DataLength():
            v = np.frombuffer(b.DataAsNumpy().tobytes(), np.int64)   # int64 constants (GATHER_ND indices,
            if v.size and np.abs(v).max() < 2 ** 31:                  # axes) hold small integers: kept as int32
                shape = tuple(int(d) for d in t.ShapeAsNumpy()) if t.ShapeLength() else ()
                g.tensor(nm, shape, "int32", None, 0, 0, v.astype(np.int32).reshape(shape))
                continue
        if dt is None:
            raise UnsupportedModelError(f"{fname}: tensor '{nm}'{user(i)} has data type "
                                        f"{TYPENAME.get(t.Type(), t.Type())}; supported: {', '.join(TYPES.values())}")
        shape = tuple(int(d) for d in t.ShapeAsNumpy()) if t.ShapeLength() else ()
        q = t.Quantization()
        scale = zp = None
        axis = 0
        if q is not None and q.ScaleLength():
            scale = q.ScaleAsNumpy().astype(np.float32)
            zp = q.ZeroPointAsNumpy().astype(np.int64) if q.ZeroPointLength() else np.zeros(scale.size, np.int64)
            axis = q.QuantizedDimension()
        data = None
        b = m.Buffers(t.Buffer())
        if b is not None and b.DataLength():
            data = np.frombuffer(b.DataAsNumpy().tobytes(), NP_DTYPE[dt]).reshape(shape)
        g.tensor(nm, shape, dt, scale, zp if zp is not None else 0, axis, data)
    g.inputs = [names[k] for k in sg.InputsAsNumpy()]  # known to the rewrites below (set again after the ops)
    unsupported = {}                                 # op type -> first layer label
    for i in range(sg.OperatorsLength()):
        op = sg.Operators(i)
        oc = m.OperatorCodes(op.OpcodeIndex())
        code = max(oc.BuiltinCode(), oc.DeprecatedBuiltinCode())
        nm = OPNAME.get(code, f"OP{code}")
        if code == tflite.BuiltinOperator.CUSTOM:
            nm = f"CUSTOM:{(oc.CustomCode() or b'?').decode(errors='replace')}"
        outs = [names[k] for k in op.OutputsAsNumpy()]
        lab = _op_label(i, nm, outs)
        if nm not in SUPPORTED:
            unsupported.setdefault(nm, (i, outs))
            continue
        ins = [names[k] if k >= 0 else "" for k in op.InputsAsNumpy()]
        if nm in SHAPE_INPUTS:
            ins = ins[:SHAPE_INPUTS[nm]]
        if nm not in ("QUANTIZE", "DEQUANTIZE", "RESHAPE", "DIV"):    # DIV: float form fused below
            fl_t = [n for n in ins + outs if n and g.t(n).dtype == "float32"]
            if fl_t:
                raise UnsupportedModelError(f"{fname}: {lab}: tensor '{fl_t[0]}' is float32; gfxc compiles "
                                            "integer-quantized (int8) models: convert with full-integer "
                                            "post-training quantization (QUANTIZE / DEQUANTIZE at the edges are fine)")
        attrs = _attrs(nm, op)
        if _fold_const(g, nm, ins, outs, attrs):         # shape arithmetic on constants (SHAPE ...) folded
            continue
        if nm == "SHAPE":
            raise UnsupportedModelError(f"{fname}: {lab}: SHAPE output '{outs[0]}' could not be folded to a constant")
        if nm == "BATCH_TO_SPACE_ND":                    # RESHAPE + TRANSPOSE + RESHAPE (+ STRIDED_SLICE)
            _rewrite_b2s(g, ins, outs, i, fname, lab)
            continue
        if nm == "GATHER_ND":                            # constant indices -> a GATHER along one axis
            _rewrite_gather_nd(g, ins, outs, i, fname, lab)
            continue
        if nm == "TRANSPOSE" and _squeeze_transpose(g, ins, outs, attrs, i, fname, lab):
            continue
        if nm in REWRITE:                                # several outputs / inputs -> single-output steps
            _rewrite_layout(g, nm, ins, outs, attrs, i, fname, lab)
            continue
        if nm == "PAD":                                  # paddings tensor -> attribute
            pt = g.t(ins[1])
            if not pt.is_const:
                raise UnsupportedModelError(f"{fname}: {lab}: padding amounts come from a computed tensor "
                                            f"('{ins[1]}'); only constant paddings are supported")
            attrs["paddings"] = pt.data.astype(np.int64).reshape(-1, 2).tolist()
            if attrs["paddings"] and tuple(attrs["paddings"][0]) != (0, 0):
                raise UnsupportedModelError(f"{fname}: {lab}: padding on the batch axis is not supported")
            ins = ins[:1]
        if nm == "CONV_2D" and len(ins) > 1 and ins[0] and ins[1]:
            cin, cw = g.t(ins[0]).shape[-1], g.t(ins[1]).shape[-1]
            if cw and cin != cw:
                if cin % cw or g.t(ins[1]).shape[0] % (cin // cw) or not g.t(ins[1]).is_const:
                    raise UnsupportedModelError(f"{fname}: {lab}: grouped convolution ({cin} input channels, filters "
                                                f"over {cw}) with a channel count that does not split into groups")
                _split_grouped_conv(g, nm, ins, outs, _attrs(nm, op), i)      # per-group convs + concat
                continue
        if nm == "CONCATENATION":
            yt = g.t(outs[0])
            ax = attrs["axis"] + (len(yt.shape) if attrs["axis"] < 0 else 0)
            if ax <= 0 or ax >= len(yt.shape):
                raise UnsupportedModelError(f"{fname}: {lab}: concatenation along axis {attrs['axis']} of a rank-"
                                            f"{len(yt.shape)} tensor; only non-batch axes are supported")
            if attrs.pop("activation") != "NONE":
                raise UnsupportedModelError(f"{fname}: {lab}: CONCATENATION with a fused activation is not supported")
            q = lambda t: (None, None) if t.quant is None else (float(t.quant.s), int(t.quant.zp))
            diff = [n for n in ins if q(g.t(n)) != q(yt)]
            if diff:
                raise UnsupportedModelError(f"{fname}: {lab}: input '{diff[0]}' has a different quantisation from the "
                                            "output; only equal-quantisation concatenation is supported (no rescale)")
            attrs["axis"] = ax
        if nm == "TANH":
            attrs["kernel"] = fl["logistic"]
        if nm in ("MEAN", "SUM", "REDUCE_MAX"):
            ins = _import_mean(g, ins, outs, attrs, fl, fname, lab, nm)
        if nm == "EXP":                                  # LiteRT's float table (TFLM has no int8 EXP)
            x_, y_ = g.t(ins[0]), g.t(outs[0])
            if x_.dtype != "int8" or y_.dtype != "int8" or x_.quant is None or y_.quant is None:
                raise UnsupportedModelError(f"{fname}: {lab}: EXP is supported for quantized int8 tensors only "
                                            f"({x_.dtype} -> {y_.dtype})")
        if nm == "DIV":
            ins = _import_div(g, ins, outs, attrs, fname, lab)
        if nm == "STRIDED_SLICE":
            ins = _import_strided_slice(g, ins, outs, attrs, fname, lab)
        if nm == "TRANSPOSE":
            ins = _import_transpose(g, ins, outs, attrs, fname, lab)
        if nm in ("MINIMUM", "MAXIMUM"):
            ins = _import_minmax(g, ins, outs, attrs, nm, fname, lab)
        if nm == "PRELU":
            ins = _import_prelu(g, ins, outs, attrs, fl, fname, lab)
        if nm == "TRANSPOSE_CONV":
            ins = _import_transpose_conv(g, ins, outs, attrs, fname, lab)
        if nm == "MIRROR_PAD":                           # constant paddings, batch axis unpadded, no rescale
            pt = g.t(ins[1])
            x_, y_ = g.t(ins[0]), g.t(outs[0])
            if not pt.is_const:
                raise UnsupportedModelError(f"{fname}: {lab}: MIRROR_PAD paddings must be constant")
            pads = np.asarray(pt.data).astype(np.int64).reshape(-1, 2).tolist()
            lim = [d - (attrs["mode"] == "REFLECT") for d in x_.shape]
            if tuple(pads[0]) != (0, 0) or any(max(p) > l for p, l in zip(pads, lim)) or \
                    x_.dtype not in ("int8", "uint8") or y_.dtype != x_.dtype or not _same_quant(g, ins[0], outs[0]):
                raise UnsupportedModelError(f"{fname}: {lab}: MIRROR_PAD {pads} on {list(x_.shape)}: needs 8-bit "
                                            "data of one quantisation, an unpadded batch axis and pads within the "
                                            "mirrored extent")
            attrs["paddings"] = pads
            ins = ins[:1]
        if nm == "LOGISTIC":
            # LiteRT's reference kernel: float LUT for int8, gemmlowp fixed point for uint8 (reference_ops::Logistic);
            # TFLM has no uint8 LOGISTIC, so both flavours use the fixed-point form there
            attrs["kernel"] = "fixed" if g.t(ins[0]).dtype == "uint8" else fl["logistic"]
        if nm == "FULLY_CONNECTED":
            attrs["rounding"] = fl["fc_rounding"]
        if nm == "RESIZE_BILINEAR" and g.t(ins[0]).dtype == "uint8":
            # LiteRT resizes uint8 with its float32 kernel (int8: ResizeBilinearInteger); TFLM has no uint8 resize,
            # so an imported uint8 model gets LiteRT's semantics in both flavours. IR graphs built directly
            # (zoo pipelines) keep the integer kernel.
            attrs["kernel"] = "float"
        g.op(nm, ins, outs, name=f"{nm.lower()}_{i}", **attrs)
    if unsupported:
        what = "; ".join(f"{k} (first at layer {i}{', output ' + repr(o[0]) if o else ''})"
                         for k, (i, o) in unsupported.items())
        raise UnsupportedModelError(f"{fname}: unsupported operator{'s' if len(unsupported) > 1 else ''}: {what}. "
                                    f"Supported: {', '.join(sorted(SUPPORTED))}")
    g.inputs = [names[k] for k in sg.InputsAsNumpy()]
    g.outputs = [names[k] for k in sg.OutputsAsNumpy()]
    g.flavor = flavor
    _fuse_float_div(g, fname)
    _fold_batch(g, fname)
    check_values(g, fname)
    return prepare(g.validate())


ZP_RANGE = {"int8": (-128, 127), "uint8": (0, 255), "int16": (-32768, 32767), "int32": (0, 0)}


def check_values(g: Graph, fname: str) -> None:
    """: reject values the TFLite kernels cannot have: zero points outside the tensor type's range
    (int32 bias zero point must be 0), non-positive / non-finite scales, strides and dilations < 1 (stride 0 crashed
    the reference with ZeroDivisionError)."""
    for n, t in g.tensors.items():
        q = t.quant
        if q is None or t.dtype.startswith("float"):
            continue
        lo, hi = ZP_RANGE.get(t.dtype, (None, None))
        zp = np.asarray(q.zero_point)
        if lo is not None and zp.size and (zp.min() < lo or zp.max() > hi):
            raise ModelError(f"{fname}: tensor '{n}' ({t.dtype}) has zero point {int(zp.min() if zp.min() < lo else zp.max())}"
                             f" outside [{lo}, {hi}]")
        sc = np.asarray(q.scale, np.float64)
        # activations need a finite scale > 0; constants only a finite one (converters write 0 or negative
        # per-channel bias scales, e.g. MCUNet mcunet_320kb_in; the kernels derive multipliers from the activations)
        if sc.size and not (np.all(np.isfinite(sc)) and (t.is_const or np.all(sc > 0))):
            raise ModelError(f"{fname}: tensor '{n}' has a quantisation scale "
                             f"{'that is not finite' if t.is_const else '<= 0 or not finite'}")
    for op in g.ops:
        for k in ("stride", "dilation"):
            v = op.attrs.get(k)
            if v is not None and min(np.atleast_1d(v)) < 1:
                raise ModelError(f"{fname}: {op.name}: {k} {tuple(np.atleast_1d(v).tolist())}; must be >= 1")
