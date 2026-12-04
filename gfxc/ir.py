"""Application-graph IR (plain dataclasses).

Tensors are NHWC (signals are N x 1 x W x C). Ops refer to tensors by name, so a graph is plain data that can be
written to JSON and shipped to a batch job. `Graph.ops` is the topologically ordered list of steps (the
compiler plans per step).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

DTYPES = ("int8", "uint8", "int16", "uint16", "int32", "float32")
NP_DTYPE = {"int8": np.int8, "uint8": np.uint8, "int16": np.int16, "uint16": np.uint16, "int32": np.int32,
            "float32": np.float32}


@dataclass
class Quant:
    """Affine quantisation real = scale * (q - zero_point). Per-tensor if len(scale) == 1, else per-channel on `axis`."""
    scale: np.ndarray                    # float32, 1-D
    zero_point: np.ndarray               # int64, 1-D
    axis: int = 0

    def __post_init__(self):
        self.scale = np.atleast_1d(np.asarray(self.scale, np.float32))
        self.zero_point = np.atleast_1d(np.asarray(self.zero_point, np.int64))

    @property
    def per_tensor(self) -> bool:
        return self.scale.size == 1

    @property
    def s(self) -> float:                # per-tensor scale as the float32 value TFLite stores
        assert self.per_tensor, "per-channel quantisation has no single scale"
        return float(self.scale[0])

    @property
    def zp(self) -> int:
        return int(self.zero_point[0])


@dataclass(eq=False)
class Tensor:
    name: str
    shape: tuple[int, ...]
    dtype: str
    quant: Quant | None = None
    data: np.ndarray | None = None       # constant (weights, bias, tables); None for activations

    def __post_init__(self):
        assert self.dtype in DTYPES, self.dtype
        self.shape = tuple(int(d) for d in self.shape)
        if self.data is not None:
            self.data = np.asarray(self.data).astype(NP_DTYPE[self.dtype]).reshape(self.shape)

    @property
    def is_const(self) -> bool:
        return self.data is not None

    @property
    def size(self) -> int:
        return int(np.prod(self.shape))


@dataclass(eq=False)
class Op:
    type: str                            # registered op name, e.g. "CONV_2D", "LUT", "RESIZE_BILINEAR"
    inputs: list[str]
    outputs: list[str]
    attrs: dict[str, Any] = field(default_factory=dict)
    name: str = ""


class GraphError(ValueError):
    pass


@dataclass
class Graph:
    name: str = "graph"
    tensors: dict[str, Tensor] = field(default_factory=dict)
    ops: list[Op] = field(default_factory=list)
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    flavor: str = ""                     # runtime semantics the references follow (frontend.tflite_import.FLAVORS)
    # what graph outputs mean, as the graph's author declares it ({output name: 'KIND[:opt=v,..]'}, gfxc.heads
    # kinds); the relaxed unlabelled check applies it below any --output-kind (e.g. a 2-value gaze regressor that
    # shape inference cannot tell from a 2-class classifier)
    output_kinds: dict = field(default_factory=dict)

    # ---------------------------------------------------------------- building
    def tensor(self, name, shape, dtype, scale=None, zp=0, axis=0, data=None) -> str:
        if name in self.tensors:
            raise GraphError(f"duplicate tensor {name}")
        q = Quant(scale, zp, axis) if scale is not None else None
        self.tensors[name] = Tensor(name, tuple(shape), dtype, q, data)
        return name

    def const(self, name, data, dtype, scale=None, zp=0, axis=0) -> str:
        data = np.asarray(data)
        return self.tensor(name, data.shape, dtype, scale, zp, axis, data)

    def op(self, type, inputs, outputs, name="", **attrs) -> Op:
        o = Op(type, list(inputs), list(outputs), dict(attrs), name or f"{type.lower()}_{len(self.ops)}")
        self.ops.append(o)
        return o

    # ---------------------------------------------------------------- queries
    def t(self, name: str) -> Tensor:
        return self.tensors[name]

    def producer(self, tname: str) -> Op | None:
        for o in self.ops:
            if tname in o.outputs:
                return o
        return None

    def consumers(self, tname: str) -> list[Op]:
        return [o for o in self.ops if tname in o.inputs]

    def act_inputs(self, op: Op) -> list[Tensor]:
        """Non-constant inputs of an op (activations)."""
        return [self.tensors[n] for n in op.inputs if n and not self.tensors[n].is_const]

    # ---------------------------------------------------------------- checks
    def validate(self) -> "Graph":
        """Every op input exists and is a constant, a graph input or produced by an earlier op; single producer."""
        known = set(self.inputs) | {n for n, t in self.tensors.items() if t.is_const}
        produced = set()
        for n in self.inputs + self.outputs:
            if n not in self.tensors:
                raise GraphError(f"graph i/o tensor {n} missing")
        for i, o in enumerate(self.ops):
            for n in o.inputs:
                if not n:
                    continue                                   # optional input left empty (e.g. no bias)
                if n not in self.tensors:
                    raise GraphError(f"step {i} {o.name}: unknown input {n}")
                if n not in known:
                    raise GraphError(f"step {i} {o.name}: input {n} not produced before use (not topological)")
            for n in o.outputs:
                if n not in self.tensors:
                    raise GraphError(f"step {i} {o.name}: unknown output {n}")
                if n in produced or n in self.inputs:
                    raise GraphError(f"step {i} {o.name}: tensor {n} has two producers")
                produced.add(n)
                known.add(n)
        for n in self.outputs:
            if n not in known:
                raise GraphError(f"graph output {n} never produced")
        return self

    def toposort(self) -> "Graph":
        """Reorder ops topologically (stable for already ordered graphs)."""
        ready = set(self.inputs) | {n for n, t in self.tensors.items() if t.is_const}
        todo, out = list(self.ops), []
        while todo:
            for k, o in enumerate(todo):
                if all((not n) or n in ready for n in o.inputs):
                    out.append(todo.pop(k))
                    ready.update(o.outputs)
                    break
            else:
                raise GraphError("graph has a cycle or an unproduced input")
        self.ops = out
        return self

    def summary(self) -> str:
        lines = [f"graph {self.name}: {len(self.ops)} steps, inputs {self.inputs}, outputs {self.outputs}"]
        for i, o in enumerate(self.ops):
            ins = [n for n in o.inputs if n and not self.tensors[n].is_const]
            outs = [f"{n}{list(self.tensors[n].shape)}:{self.tensors[n].dtype}" for n in o.outputs]
            lines.append(f"  {i:3d} {o.type:24s} {o.name:16s} {','.join(ins)} -> {','.join(outs)}")
        return "\n".join(lines)
