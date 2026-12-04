"""Minimal TFLite flatbuffer writer for int8 models. Copied from boards/apollo4p/ and extended
(ADD, RESIZE_*, LOGISTIC/RELU options, dilation; stride / filter / dilation as an int or (h, w), SOFTMAX beta, RESHAPE
new_shape, operator versions); used to build single-op oracle models for LiteRT checks and, through
gfxc.frontend.tflite_export, whole gfxc IR graphs (the eval zoo's generated gaze stand-in).

    g = Graph()
    x = g.tensor("in", [1, 96, 96, 1], "int8", scale=..., zp=-128)
    w = g.const("w0", w_int8, "int8", scale=[...per channel...], zp=0, qdim=3)
    y = g.tensor("y", [...], "int8", scale, zp)
    g.op("DEPTHWISE_CONV_2D", [x, w, b], [y], padding="SAME", stride=2, depth_multiplier=8)
    open("m.tflite", "wb").write(g.finish([x], [y]))
"""
import numpy as np
import flatbuffers
import tflite
from tflite.BuiltinOperator import BuiltinOperator as BO
from tflite.BuiltinOptions import BuiltinOptions as BOPT
from tflite.TensorType import TensorType as TT
from tflite.Padding import Padding
from tflite.ActivationFunctionType import ActivationFunctionType as AF
import importlib
_m = lambda n: importlib.import_module("tflite." + n)
(Model, SubGraph, Tensor, Buffer, Operator, OperatorCode, QuantizationParameters, Conv2DOptions, DepthwiseConv2DOptions,
 Pool2DOptions, FullyConnectedOptions, MulOptions, AddOptions, ResizeBilinearOptions, ResizeNearestNeighborOptions) = [
    _m(n) for n in ("Model", "SubGraph", "Tensor", "Buffer", "Operator", "OperatorCode", "QuantizationParameters",
                    "Conv2DOptions", "DepthwiseConv2DOptions", "Pool2DOptions", "FullyConnectedOptions", "MulOptions",
                    "AddOptions", "ResizeBilinearOptions", "ResizeNearestNeighborOptions")]
SubOptions = _m("SubOptions")
SoftmaxOptions = _m("SoftmaxOptions")

TYPES = {"int8": (TT.INT8, np.int8), "int32": (TT.INT32, np.int32), "uint8": (TT.UINT8, np.uint8),
         "float32": (TT.FLOAT32, np.float32), "int16": (TT.INT16, np.int16), "float16": (TT.FLOAT16, np.float16),
         "int64": (TT.INT64, np.int64)}


class Graph:
    def __init__(self):
        self.tensors = []            # dicts
        self.buffers = [b""]         # buffer 0 = empty (TFLite convention)
        self.ops = []                # (opname, ins, outs, opts)

    def tensor(self, name, shape, dtype, scale=None, zp=0, qdim=0, data=None):
        buf = 0
        if data is not None:
            arr = np.array(np.asarray(data).astype(TYPES[dtype][1]), order="C")   # 0-d kept
            assert list(arr.shape) == list(shape), (name, arr.shape, shape)
            self.buffers.append(arr.tobytes()); buf = len(self.buffers) - 1
        self.tensors.append(dict(name=name, shape=list(shape), dtype=dtype, scale=scale, zp=zp, qdim=qdim, buf=buf))
        return len(self.tensors) - 1

    def const(self, name, data, dtype, scale=None, zp=0, qdim=0):
        return self.tensor(name, np.asarray(data).shape, dtype, scale, zp, qdim, data)

    def op(self, name, ins, outs, **opts):
        self.ops.append((name, ins, outs, opts))

    # ------------------------------------------------------------------ serialisation
    def finish(self, inputs, outputs, subgraphs: int = 1, versions: dict | None = None,
               description: str = "gfxc tflite_write"):
        """subgraphs > 1 repeats the subgraph (only to test that importers reject multi-subgraph models).
        versions: operator name -> OperatorCode version (default 1; gfxc.frontend.tflite_export writes the versions
        the TFLite converter gives int8 kernels); description: the Model description string."""
        b = flatbuffers.Builder(1 << 20)

        def ivec(start, vals):
            start(b, len(vals))
            for v in reversed(vals):
                b.PrependInt32(int(v))
            return b.EndVector()

        # buffers
        boffs = []
        for data in self.buffers:
            if data:
                b.StartVector(1, len(data), 16)
                b.head = b.head - len(data)
                b.Bytes[b.head:b.head + len(data)] = data
                vec = b.EndVector()
                Buffer.Start(b); Buffer.AddData(b, vec); boffs.append(Buffer.End(b))
            else:
                Buffer.Start(b); boffs.append(Buffer.End(b))
        # tensors
        toffs = []
        for t in self.tensors:
            name = b.CreateString(t["name"])
            shape = ivec(Tensor.StartShapeVector, t["shape"])
            q = None
            if t["scale"] is not None:
                sc = np.atleast_1d(np.asarray(t["scale"], np.float32))
                zp = np.atleast_1d(np.asarray(t["zp"], np.int64))
                if len(zp) == 1 and len(sc) > 1:
                    zp = np.repeat(zp, len(sc))
                QuantizationParameters.StartScaleVector(b, len(sc))
                for v in reversed(sc):
                    b.PrependFloat32(float(v))
                scv = b.EndVector()
                QuantizationParameters.StartZeroPointVector(b, len(zp))
                for v in reversed(zp):
                    b.PrependInt64(int(v))
                zpv = b.EndVector()
                QuantizationParameters.Start(b)
                QuantizationParameters.AddScale(b, scv); QuantizationParameters.AddZeroPoint(b, zpv)
                QuantizationParameters.AddQuantizedDimension(b, t["qdim"])
                q = QuantizationParameters.End(b)
            Tensor.Start(b)
            Tensor.AddShape(b, shape); Tensor.AddType(b, TYPES[t["dtype"]][0]); Tensor.AddBuffer(b, t["buf"])
            Tensor.AddName(b, name)
            if q is not None:
                Tensor.AddQuantization(b, q)
            toffs.append(Tensor.End(b))
        # operator codes
        names = []
        for (n, _, _, _) in self.ops:
            if n not in names:
                names.append(n)
        coffs = []
        for n in names:
            code = getattr(BO, n)
            OperatorCode.Start(b)
            OperatorCode.AddDeprecatedBuiltinCode(b, min(code, 127)); OperatorCode.AddBuiltinCode(b, code)
            OperatorCode.AddVersion(b, int((versions or {}).get(n, 1)))
            coffs.append(OperatorCode.End(b))
        # operators
        ooffs = []
        for (n, ins, outs, o) in self.ops:
            iv = ivec(Operator.StartInputsVector, ins)
            ov = ivec(Operator.StartOutputsVector, outs)
            opt_t, opt = self._options(b, n, o)
            Operator.Start(b)
            Operator.AddOpcodeIndex(b, names.index(n)); Operator.AddInputs(b, iv); Operator.AddOutputs(b, ov)
            if opt is not None:
                Operator.AddBuiltinOptionsType(b, opt_t); Operator.AddBuiltinOptions(b, opt)
            ooffs.append(Operator.End(b))
        # subgraph
        def ovec(start, offs):
            start(b, len(offs))
            for o in reversed(offs):
                b.PrependUOffsetTRelative(o)
            return b.EndVector()
        tv = ovec(SubGraph.StartTensorsVector, toffs)
        opv = ovec(SubGraph.StartOperatorsVector, ooffs)
        inv = ivec(SubGraph.StartInputsVector, inputs)
        outv = ivec(SubGraph.StartOutputsVector, outputs)
        sname = b.CreateString("main")
        SubGraph.Start(b)
        SubGraph.AddTensors(b, tv); SubGraph.AddOperators(b, opv); SubGraph.AddInputs(b, inv)
        SubGraph.AddOutputs(b, outv); SubGraph.AddName(b, sname)
        sg = SubGraph.End(b)
        sgv = ovec(Model.StartSubgraphsVector, [sg] * subgraphs)
        cv = ovec(Model.StartOperatorCodesVector, coffs)
        bv = ovec(Model.StartBuffersVector, boffs)
        desc = b.CreateString(description)
        Model.Start(b)
        Model.AddVersion(b, 3); Model.AddOperatorCodes(b, cv); Model.AddSubgraphs(b, sgv)
        Model.AddDescription(b, desc); Model.AddBuffers(b, bv)
        m = Model.End(b)
        b.Finish(m, file_identifier=b"TFL3")
        return bytes(b.Output())

    @staticmethod
    def _options(b, n, o):
        act = getattr(AF, o.get("act", "NONE"))
        pad = getattr(Padding, o.get("padding", "SAME"))

        def hw(key, default=None):          # an int (square) or (h, w)
            v = o.get(key, default)
            return (int(v), int(v)) if np.isscalar(v) else (int(v[0]), int(v[1]))
        if n == "CONV_2D":
            (sh, sw), (dh, dw) = hw("stride", 1), hw("dilation", 1)
            Conv2DOptions.Start(b); Conv2DOptions.AddPadding(b, pad)
            Conv2DOptions.AddStrideW(b, sw); Conv2DOptions.AddStrideH(b, sh)
            Conv2DOptions.AddFusedActivationFunction(b, act)
            Conv2DOptions.AddDilationWFactor(b, dw); Conv2DOptions.AddDilationHFactor(b, dh)
            return BOPT.Conv2DOptions, Conv2DOptions.End(b)
        if n == "DEPTHWISE_CONV_2D":
            (sh, sw), (dh, dw) = hw("stride", 1), hw("dilation", 1)
            D = DepthwiseConv2DOptions
            D.Start(b); D.AddPadding(b, pad)
            D.AddStrideW(b, sw); D.AddStrideH(b, sh)
            D.AddDepthMultiplier(b, o.get("depth_multiplier", 1)); D.AddFusedActivationFunction(b, act)
            D.AddDilationWFactor(b, dw); D.AddDilationHFactor(b, dh)
            return BOPT.DepthwiseConv2DOptions, D.End(b)
        if n in ("AVERAGE_POOL_2D", "MAX_POOL_2D"):
            (sh, sw), (fh, fw) = hw("stride"), hw("filter")
            P = Pool2DOptions
            P.Start(b); P.AddPadding(b, pad)
            P.AddStrideW(b, sw); P.AddStrideH(b, sh)
            P.AddFilterWidth(b, fw); P.AddFilterHeight(b, fh); P.AddFusedActivationFunction(b, act)
            return BOPT.Pool2DOptions, P.End(b)
        if n == "SOFTMAX":
            SoftmaxOptions.Start(b); SoftmaxOptions.AddBeta(b, float(o.get("beta", 1.0)))
            return BOPT.SoftmaxOptions, SoftmaxOptions.End(b)
        if n == "FULLY_CONNECTED":
            F = FullyConnectedOptions
            F.Start(b); F.AddFusedActivationFunction(b, act); F.AddKeepNumDims(b, bool(o.get("keep_num_dims", False)))
            return BOPT.FullyConnectedOptions, F.End(b)
        if n == "MUL":
            MulOptions.Start(b); MulOptions.AddFusedActivationFunction(b, act)
            return BOPT.MulOptions, MulOptions.End(b)
        if n == "ADD":
            AddOptions.Start(b); AddOptions.AddFusedActivationFunction(b, act)
            return BOPT.AddOptions, AddOptions.End(b)
        if n == "SUB":
            SubOptions.Start(b); SubOptions.AddFusedActivationFunction(b, act)
            return BOPT.SubOptions, SubOptions.End(b)
        if n in ("RESIZE_BILINEAR", "RESIZE_NEAREST_NEIGHBOR"):
            R = ResizeBilinearOptions if n == "RESIZE_BILINEAR" else ResizeNearestNeighborOptions
            R.Start(b); R.AddAlignCorners(b, bool(o.get("align_corners", False)))
            R.AddHalfPixelCenters(b, bool(o.get("half_pixel_centers", False)))
            return (BOPT.ResizeBilinearOptions if n == "RESIZE_BILINEAR" else BOPT.ResizeNearestNeighborOptions), R.End(b)
        if n == "CONCATENATION":
            C = _m("ConcatenationOptions")
            C.Start(b); C.AddAxis(b, int(o.get("axis", -1))); C.AddFusedActivationFunction(b, act)
            return BOPT.ConcatenationOptions, C.End(b)
        if n in ("MEAN", "SUM", "REDUCE_MAX"):
            R = _m("ReducerOptions")
            R.Start(b); R.AddKeepDims(b, bool(o.get("keep_dims", False)))
            return BOPT.ReducerOptions, R.End(b)
        if n == "STRIDED_SLICE":
            S = _m("StridedSliceOptions")
            S.Start(b)
            for k in ("BeginMask", "EndMask", "EllipsisMask", "NewAxisMask", "ShrinkAxisMask"):
                getattr(S, "Add" + k)(b, int(o.get("".join("_" + c.lower() if c.isupper() else c for c in k)[1:], 0)))
            return BOPT.StridedSliceOptions, S.End(b)
        if n == "LEAKY_RELU":
            L = _m("LeakyReluOptions")
            L.Start(b); L.AddAlpha(b, float(o.get("alpha", 0.2)))
            return BOPT.LeakyReluOptions, L.End(b)
        if n == "TRANSPOSE_CONV":
            (sh, sw) = hw("stride", 1)
            T = _m("TransposeConvOptions")
            T.Start(b); T.AddPadding(b, pad); T.AddStrideW(b, sw); T.AddStrideH(b, sh)
            T.AddFusedActivationFunction(b, act)
            return BOPT.TransposeConvOptions, T.End(b)
        if n in ("SPLIT", "SPLIT_V"):
            S = _m("SplitOptions" if n == "SPLIT" else "SplitVOptions")
            S.Start(b); S.AddNumSplits(b, int(o["num_splits"]))
            return (BOPT.SplitOptions if n == "SPLIT" else BOPT.SplitVOptions), S.End(b)
        if n == "PACK":
            P_ = _m("PackOptions")
            P_.Start(b); P_.AddValuesCount(b, int(o["values_count"])); P_.AddAxis(b, int(o.get("axis", 0)))
            return BOPT.PackOptions, P_.End(b)
        if n == "UNPACK":
            U = _m("UnpackOptions")
            U.Start(b); U.AddNum(b, int(o["num"])); U.AddAxis(b, int(o.get("axis", 0)))
            return BOPT.UnpackOptions, U.End(b)
        if n == "MIRROR_PAD":
            M = _m("MirrorPadOptions")
            M.Start(b); M.AddMode(b, 0 if o.get("mode", "REFLECT") == "REFLECT" else 1)
            return BOPT.MirrorPadOptions, M.End(b)
        if n == "DIV":
            D = _m("DivOptions")
            D.Start(b); D.AddFusedActivationFunction(b, act)
            return BOPT.DivOptions, D.End(b)
        if n == "SHAPE":
            S = _m("ShapeOptions")
            S.Start(b); S.AddOutType(b, TT.INT32)
            return BOPT.ShapeOptions, S.End(b)
        if n == "RESHAPE":
            if o.get("new_shape") is None:          # shape from the second (shape) input, as before
                return BOPT.NONE, None
            R = _m("ReshapeOptions")
            ns = [int(v) for v in o["new_shape"]]
            R.StartNewShapeVector(b, len(ns))
            for v in reversed(ns):
                b.PrependInt32(v)
            nsv = b.EndVector()
            R.Start(b); R.AddNewShape(b, nsv)
            return BOPT.ReshapeOptions, R.End(b)
        return BOPT.NONE, None
