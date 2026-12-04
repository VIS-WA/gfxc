"""End-to-end workloads of the example set: sensor pre-processing + a model as ONE gfxc IR graph.

Builders (name -> graph, number of pre-processing steps); the first n_pre ops are the pre-processing, the rest is the
model imported from zoo/models (or zoo/eval/models) with the TFLite importer (flavour tflm). The last pre-processing op
writes the model's own input tensor (same shape, dtype and quantisation), so the joined graph is the model with the
pre-processing in front of it.

  e2e_vww_rgb_qvga      RGB888 QVGA 320x240 -> centre crop 240x240 -> RESIZE_BILINEAR 96x96x3 -> int8 LUT (p - 128)
                        -> MLPerf Tiny VWW MobileNetV1-0.25 (mlperf_tiny_vww_mbv1_025)
  e2e_pd_rgb2grey_qvga  RGB888 QVGA -> centre crop 240x240 -> RESIZE_BILINEAR 96x96x3 -> COLOR_CONVERT grey (BT.601
                        q8) -> int8 LUT -> TFLM person_detect MobileNetV1-0.25 grey (w2_person_detect_fixed)
  e2e_gaze_grey_qqvga   grey QQVGA 160x120 -> centre crop 120x120 -> RESIZE_BILINEAR 96x96 -> int8 LUT ->
                        TinyTrackerS-shaped STAND-IN with RANDOM weights (timing and plan structure only: TinyTracker
                        weights are not published), zoo/eval/models/e2e_gaze_tinytracker_standin.tflite

`gfxc compile <name> ...` builds these graphs by name (gfxc/zoo.py).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from gfxc.ir import Graph

ZOO = Path(__file__).resolve().parents[1]
MODELS = ZOO / "models"


def norm_table(offset: int = 128) -> list[int]:
    """uint8 pixel p -> int8 q = p - offset (MLPerf VWW: scale 1/255 zp -128; TFLM person_detect: scale 2/255 zp -1,
    whose image provider also feeds p - 128)."""
    return np.clip(np.arange(256) - offset, -128, 127).astype(int).tolist()


def load_tflite(name: str) -> Graph:
    from gfxc.pipeline import load_model
    return load_model(str(MODELS / f"{name}.tflite"))


def join(name: str, pre: Graph, pre_out: str, model: Graph) -> tuple[Graph, int]:
    """pre (pre-processing ops; its tensor pre_out stands for the model input) + model -> one graph.
    The model's input tensor replaces pre_out; returns (graph, number of pre-processing steps)."""
    mi = model.inputs[0]
    ti, to = model.t(mi), pre.t(pre_out)
    assert ti.shape == to.shape and ti.dtype == to.dtype, (ti.shape, to.shape, ti.dtype, to.dtype)
    if ti.quant is not None:
        assert to.quant is not None and abs(ti.quant.s - to.quant.s) < 1e-9 and ti.quant.zp == to.quant.zp
    g = Graph(name)
    g.flavor = model.flavor
    for n, t in pre.tensors.items():
        if n != pre_out:
            g.tensors[n] = t
    for n, t in model.tensors.items():
        assert n not in g.tensors, n
        g.tensors[n] = t
    for o in pre.ops:
        o.outputs = [mi if x == pre_out else x for x in o.outputs]
        o.inputs = [mi if x == pre_out else x for x in o.inputs]
        g.ops.append(o)
    g.ops += model.ops
    g.inputs = list(pre.inputs)
    g.outputs = [mi if x == pre_out else x for x in pre.outputs] + list(model.outputs)
    return g.validate(), len(pre.ops)


def _crop_resize_norm(g: Graph, src: str, h: int, w: int, c: int, crop: int, out: int, model_in) -> str:
    """centre crop crop x crop -> bilinear resize out x out (TFLite semantics, half-pixel centres) -> int8 table."""
    top, left = (h - crop) // 2, (w - crop) // 2
    g.tensor("pp/crop", (1, crop, crop, c), "uint8")
    g.op("STRIDED_SLICE", [src], ["pp/crop"], name="pp_crop", begin=[0, top, left, 0], size=[1, crop, crop, c],
         stride=[1, 1, 1, 1])
    g.tensor("pp/small", (1, out, out, c), "uint8")
    g.op("RESIZE_BILINEAR", ["pp/crop"], ["pp/small"], name="pp_resize", align_corners=False, half_pixel_centers=True)
    q = model_in.quant
    g.tensor("pp/x_int8", (1, out, out, c), "int8", scale=float(q.s), zp=int(q.zp))
    g.op("LUT", ["pp/small"], ["pp/x_int8"], name="pp_normalise", table=norm_table())
    return "pp/x_int8"


# ------------------------------------------------------------------ VWW, colour QVGA
def build_vww_rgb_n() -> tuple[Graph, int]:
    m = load_tflite("mlperf_tiny_vww_mbv1_025")
    p = Graph("pre")
    p.inputs = [p.tensor("pp/rgb", (1, 240, 320, 3), "uint8")]
    o = _crop_resize_norm(p, "pp/rgb", 240, 320, 3, 240, 96, m.t(m.inputs[0]))
    p.outputs = [o]
    g, n = join("e2e_vww_rgb_qvga", p, o, m)
    g.outputs = list(m.outputs)
    return g.validate(), n


# ------------------------------------------------------------------ person detect, colour QVGA -> grey
def build_pd_rgb2grey_n() -> tuple[Graph, int]:
    m = load_tflite("w2_person_detect_fixed")
    p = Graph("pre")
    p.inputs = [p.tensor("pp/rgb", (1, 240, 320, 3), "uint8")]
    p.tensor("pp/crop", (1, 240, 240, 3), "uint8")
    p.op("STRIDED_SLICE", ["pp/rgb"], ["pp/crop"], name="pp_crop", begin=[0, 0, 40, 0], size=[1, 240, 240, 3],
         stride=[1, 1, 1, 1])
    p.tensor("pp/small", (1, 96, 96, 3), "uint8")
    p.op("RESIZE_BILINEAR", ["pp/crop"], ["pp/small"], name="pp_resize", align_corners=False, half_pixel_centers=True)
    p.tensor("pp/grey", (1, 96, 96, 1), "uint8")
    p.op("COLOR_CONVERT", ["pp/small"], ["pp/grey"], name="pp_cconv", rule="bt601_q8")
    q = m.t(m.inputs[0]).quant
    p.tensor("pp/x_int8", (1, 96, 96, 1), "int8", scale=float(q.s), zp=int(q.zp))
    p.op("LUT", ["pp/grey"], ["pp/x_int8"], name="pp_normalise", table=norm_table())
    p.outputs = ["pp/x_int8"]
    g, n = join("e2e_pd_rgb2grey_qvga", p, "pp/x_int8", m)
    g.outputs = list(m.outputs)
    return g.validate(), n


# ------------------------------------------------------------------ gaze, grey QQVGA, TinyTrackerS stand-in
# (kind, kernel, stride, out channels); input 96x96x1. TinyTrackerS (arXiv 2308.12313) publishes only: fully
# convolutional backbone of standard + depthwise convs, dense head, 96x96 grey, 85.8k params, 5.3 M MAC, 2 outputs.
TT_LAYERS = [("conv", 3, 2, 16), ("dw", 3, 1, 16), ("pw", 1, 1, 40), ("dw", 3, 2, 40), ("pw", 1, 1, 64),
             ("dw", 3, 2, 64), ("pw", 1, 1, 64), ("dw", 3, 1, 64), ("pw", 1, 1, 64), ("dw", 3, 2, 64),
             ("pw", 1, 1, 30), ("fc", 0, 0, 64), ("fc", 0, 0, 2)]   # 5,324,672 MAC, 85,528 params


# the stand-in as a TFLite file; the pipeline loads it (sha256 checked)
GAZE_TFLITE = ZOO / "eval" / "models" / "e2e_gaze_tinytracker_standin.tflite"
GAZE_TFLITE_SHA256 = "2cef78fdd41daa2ba75beed1f48fde197cdc4bc6eda40cd99aaffa0022c46947"
GAZE_DESCRIPTION = ("gfxc tinytracker_standin(seed 0): TinyTrackerS-shaped stand-in, 96x96x1 int8 "
                    "-> 2 int8, RANDOM weights (numpy default_rng(0)); timing and plan structure only")


def tt_op_names() -> list[str]:
    """The stand-in's op names in graph order (tinytracker_standin's; a TFLite file has unnamed operators)."""
    out, rank4 = [], True
    for i, (kind, _, _, _) in enumerate(TT_LAYERS):
        if kind == "fc" and rank4:
            out.append(f"tt_reshape{i}")
            rank4 = False
        out.append(f"tt_fc{i}" if kind == "fc" else f"tt_dw{i}" if kind == "dw" else f"tt_{kind}{i}")
    return out


def load_gaze_standin() -> Graph:
    """The committed stand-in (GAZE_TFLITE, sha256 checked), op names as tinytracker_standin gives them: the same graph
    as the generator wrote it."""
    import hashlib
    h = hashlib.sha256(GAZE_TFLITE.read_bytes()).hexdigest()
    if h != GAZE_TFLITE_SHA256:
        raise ValueError(f"{GAZE_TFLITE}: sha256 {h[:16]} != {GAZE_TFLITE_SHA256[:16]}")
    from gfxc.pipeline import load_model
    m = load_model(str(GAZE_TFLITE))
    names = tt_op_names()
    assert len(names) == len(m.ops), (len(names), len(m.ops))
    for o, n in zip(m.ops, names):
        o.name = n
    m.name = "tinytrackers_standin"
    return m


def build_gaze_n() -> tuple[Graph, int]:
    m = load_gaze_standin()
    p = Graph("pre")
    p.inputs = [p.tensor("pp/grey", (1, 120, 160, 1), "uint8")]
    o = _crop_resize_norm(p, "pp/grey", 120, 160, 1, 120, 96, m.t(m.inputs[0]))
    p.outputs = [o]
    g, n = join("e2e_gaze_grey_qqvga", p, o, m)
    g.outputs = list(m.outputs)
    g.output_kinds = {"tt/logits": "regression"}   # TinyTrackerS regresses a 2-D gaze point (its 2 outputs)
    return g.validate(), n


def _graph(fn):
    def build() -> Graph:
        return fn()[0]
    build.__name__ = fn.__name__.removesuffix("_n")
    build.__doc__ = f"{fn.__doc__ or fn.__name__} (graph only)"
    return build


build_vww_rgb = _graph(build_vww_rgb_n)
build_pd_rgb2grey = _graph(build_pd_rgb2grey_n)
build_gaze = _graph(build_gaze_n)
# number of leading pre-processing steps per workload (reports split engine steps into pre-processing / model)
N_PRE = {"e2e_vww_rgb_qvga": 3, "e2e_pd_rgb2grey_qvga": 4, "e2e_gaze_grey_qqvga": 3}
