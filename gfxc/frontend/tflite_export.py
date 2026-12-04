"""gfxc IR Graph -> TFLite flatbuffer (int8), the inverse of gfxc.frontend.tflite_import for the ops a plain int8
CNN uses: CONV_2D, DEPTHWISE_CONV_2D, FULLY_CONNECTED, RESHAPE, AVERAGE_POOL_2D, MAX_POOL_2D, ADD, SOFTMAX.
Only standard TFLite builtins are written (gfxc.frontend.tflite_write), so LiteRT and TFLite Micro run the file.

Everything numeric is written as the IR holds it: tensor names and order, shapes, dtypes, int8 weights and int32
biases byte for byte, per-tensor and per-channel scales (the IR keeps float32, the value TFLite stores), zero points
and quantized dimensions. Integer parameters that gfxc.reference.prepare derives (multipliers, shifts) are not
written: TFLite derives them from the scales, and the importer derives them again (same arithmetic).

What the file cannot hold: op names (TFLite operators are unnamed; the importer names them <type>_<index>), the graph
name, Graph.output_kinds and the runtime flavour (tflm double / litert single FC rounding is chosen at import).
export() checks its own output: the importer must give back the same graph up to those, else ExportError.

    from gfxc.frontend.tflite_export import export
    open("m.tflite", "wb").write(export(g, description="..."))
"""
from __future__ import annotations

import numpy as np

from ..errors import ModelError
from ..ir import Graph
from .tflite_write import Graph as TG

# OperatorCode versions the TFLite converter writes for int8 (per-channel) kernels (lite/tools/versioning/op_version.cc)
VERSIONS = {"CONV_2D": 3, "DEPTHWISE_CONV_2D": 3, "FULLY_CONNECTED": 4, "RESHAPE": 1, "AVERAGE_POOL_2D": 2,
            "MAX_POOL_2D": 2, "ADD": 2, "SOFTMAX": 2}
# IR attributes each op keeps in the file (the importer's _attrs); FULLY_CONNECTED rounding is the import flavour's
FILE_ATTRS = {"CONV_2D": {"padding", "stride", "dilation", "activation"},
              "DEPTHWISE_CONV_2D": {"padding", "stride", "dilation", "activation", "depth_multiplier"},
              "FULLY_CONNECTED": {"activation", "keep_num_dims", "rounding"},
              "AVERAGE_POOL_2D": {"padding", "stride", "filter", "activation"},
              "MAX_POOL_2D": {"padding", "stride", "filter", "activation"},
              "ADD": {"activation"}, "SOFTMAX": {"beta"}, "RESHAPE": set()}
FC_ROUNDING = {"tflm": "double", "litert": "single"}


class ExportError(ModelError):
    pass


def _check(g: Graph, flavor: str) -> None:
    from ..ops import get
    for op in g.ops:
        if op.type not in FILE_ATTRS:
            raise ExportError(f"{op.name}: {op.type} is not exported (supported: {', '.join(sorted(FILE_ATTRS))})")
        # attributes a TFLite file cannot carry: anything not in FILE_ATTRS and not derived by the op's prepare
        derived = set(_prepared_keys(op, g, get))
        extra = set(op.attrs) - FILE_ATTRS[op.type] - derived
        if extra:
            raise ExportError(f"{op.name}: attribute(s) {sorted(extra)} have no TFLite field")
        if op.type == "FULLY_CONNECTED" and op.attrs.get("rounding", FC_ROUNDING[flavor]) != FC_ROUNDING[flavor]:
            raise ExportError(f"{op.name}: FULLY_CONNECTED rounding {op.attrs['rounding']!r} is not the {flavor} "
                              f"flavour's ({FC_ROUNDING[flavor]!r}); the importer would change it")
    for n, t in g.tensors.items():
        if t.dtype not in ("int8", "uint8", "int16", "int32"):
            raise ExportError(f"tensor {n}: dtype {t.dtype} is not exported (integer models only)")


def _prepared_keys(op, g: Graph, get) -> list[str]:
    """Attribute keys that gfxc.reference.prepare adds to op (from a copy of the op with only its file attributes)."""
    import copy
    d = get(op.type)
    if d.prepare is None:
        return []
    o = copy.copy(op)
    o.attrs = {k: v for k, v in op.attrs.items() if k in FILE_ATTRS.get(op.type, set())}
    before = set(o.attrs)
    d.prepare(o, g)
    return [k for k in o.attrs if k not in before]


def _hw(v):
    return tuple(int(x) for x in v) if not np.isscalar(v) else (int(v), int(v))


def export(g: Graph, description: str = "gfxc tflite_export", check: bool = True) -> bytes:
    """The TFLite flatbuffer of g (one subgraph). check=True imports the bytes again and raises ExportError unless
    the graph comes back equal (graph_diff with names=False)."""
    flavor = g.flavor or "tflm"
    if flavor not in FC_ROUNDING:
        raise ExportError(f"graph flavour {flavor!r}: export needs tflm or litert semantics")
    _check(g, flavor)
    w = TG()
    idx = {}
    for n, t in g.tensors.items():
        q = t.quant
        scale = None if q is None else [float(s) for s in q.scale]
        zp = 0 if q is None else [int(z) for z in q.zero_point]
        if q is not None and len(scale) == 1:
            scale, zp = scale[0], zp[0]
        idx[n] = w.tensor(n, t.shape, t.dtype, scale=scale, zp=zp, qdim=0 if q is None else int(q.axis),
                          data=t.data)
    for op in g.ops:
        a = op.attrs
        o = {}
        if "activation" in a:
            o["act"] = a["activation"]
        if "padding" in a:
            o["padding"] = a["padding"]
        for k in ("stride", "dilation", "filter"):
            if k in a:
                o[k] = _hw(a[k])
        if op.type == "DEPTHWISE_CONV_2D":
            o["depth_multiplier"] = int(a.get("depth_multiplier", 1))
        if op.type == "FULLY_CONNECTED":
            o["keep_num_dims"] = bool(a.get("keep_num_dims", False))
        if op.type == "SOFTMAX":
            o["beta"] = float(a.get("beta", 1.0))
        if op.type == "RESHAPE":
            o["new_shape"] = list(g.t(op.outputs[0]).shape)
        w.op(op.type, [idx[n] if n else -1 for n in op.inputs], [idx[n] for n in op.outputs], **o)
    buf = w.finish([idx[n] for n in g.inputs], [idx[n] for n in g.outputs],
                   versions={k: VERSIONS[k] for k in {op.type for op in g.ops}}, description=description)
    if check:
        from .tflite_import import load
        d = graph_diff(g, load(buf, flavor=flavor), names=False)
        if d:
            raise ExportError("exported model does not import back to the same graph: " + "; ".join(d[:5]))
    return buf


def _eq(a, b) -> bool:
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        return a.shape == b.shape and a.dtype.kind == b.dtype.kind and np.array_equal(a, b)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_eq(a[k], b[k]) for k in a)
    return type(a) is type(b) and a == b if not isinstance(a, (int, float, np.number)) else a == b


def graph_diff(a: Graph, b: Graph, names: bool = True) -> list[str]:
    """Differences between two IR graphs: tensors (name and order, shape, dtype, quantisation scales bit for bit, zero
    points, axis, constant bytes), ops (type, inputs, outputs, attributes incl. the prepared integers; names when
    names=True), inputs, outputs, flavour. Empty list = equal."""
    d = []
    if list(a.tensors) != list(b.tensors):
        d.append(f"tensor names/order: {list(a.tensors)[:4]}.. vs {list(b.tensors)[:4]}..")
    for n in a.tensors:
        if n not in b.tensors:
            continue
        x, y = a.t(n), b.t(n)
        if x.shape != y.shape or x.dtype != y.dtype:
            d.append(f"{n}: {x.shape} {x.dtype} vs {y.shape} {y.dtype}")
        if (x.quant is None) != (y.quant is None):
            d.append(f"{n}: quantisation present in one graph only")
        elif x.quant is not None:
            if x.quant.scale.tobytes() != y.quant.scale.tobytes() or x.quant.scale.dtype != y.quant.scale.dtype:
                d.append(f"{n}: scales differ")
            if not np.array_equal(x.quant.zero_point, y.quant.zero_point):
                d.append(f"{n}: zero points differ")
            if x.quant.axis != y.quant.axis and x.quant.scale.size > 1:
                d.append(f"{n}: quantized axis {x.quant.axis} vs {y.quant.axis}")
        if (x.data is None) != (y.data is None):
            d.append(f"{n}: constant in one graph only")
        elif x.data is not None and (x.data.dtype != y.data.dtype or x.data.tobytes() != y.data.tobytes()):
            d.append(f"{n}: constant bytes differ")
    if len(a.ops) != len(b.ops):
        d.append(f"{len(a.ops)} vs {len(b.ops)} ops")
    for i, (p, q) in enumerate(zip(a.ops, b.ops)):
        if p.type != q.type or p.inputs != q.inputs or p.outputs != q.outputs:
            d.append(f"op {i}: {p.type} {p.inputs}->{p.outputs} vs {q.type} {q.inputs}->{q.outputs}")
        if not _eq(p.attrs, q.attrs):
            ks = sorted(k for k in set(p.attrs) | set(q.attrs) if not _eq(p.attrs.get(k), q.attrs.get(k)))
            d.append(f"op {i} ({p.name}): attributes differ: {ks}")
        if names and p.name != q.name:
            d.append(f"op {i}: name {p.name} vs {q.name}")
    if a.inputs != b.inputs or a.outputs != b.outputs:
        d.append(f"inputs/outputs {a.inputs}->{a.outputs} vs {b.inputs}->{b.outputs}")
    if (a.flavor or "tflm") != (b.flavor or "tflm"):
        d.append(f"flavour {a.flavor} vs {b.flavor}")
    return d
