"""CPU reference executor: runs a graph with each op's numpy reference (batch = leading axis of the feeds)."""
from __future__ import annotations

import numpy as np

from . import ops
from .ir import NP_DTYPE, Graph


# --baseline selects the exactness reference. cmsis-nn = flavour tflm (TFLM / CMSIS-NN arithmetic, ->
#). plain-c = the arithmetic of the plain-C kernels the boards run (boards/apollo4p/, the MNIST CNN/CIFAR-10 CNN/HAR
# plain paths): identical to tflm (same double-rounded requantisation srdhm + rdbpot in conv/depthwise/pointwise/FC,
# conv1d; max pool; global average pool gap_hwc_u8 rounds half away from zero) except the windowed 2x2 average pool
# cpu_pool2, which rounds half up: (sum + 2) >> 2 on u8-offset storage = floor((s + n/2) / n) on int8 (MNIST CNN CMSIS-NN
# logits match the plain-C golden on 1/500 images for that reason). flavour "plainc" = tflm + that pool rounding.
BASELINE_FLAVOR = {"cmsis-nn": "tflm", "plain-c": "plainc"}


def apply_flavor(g: Graph, flavor: str) -> Graph:
    """Set the reference semantics a flavour changes on top of the importer's (tflm / litert). "plainc": every
    AVERAGE_POOL_2D with a windowed (not 1x1) output rounds half up, as the boards' plain-C pool; global pools keep
    round half away from zero (gap_hwc_u8). Returns g (modified in place)."""
    if flavor == "plainc":
        if g.flavor not in ("", "tflm", "plainc"):
            raise ValueError(f"plain-c reference builds on the tflm flavour, not {g.flavor!r}")
        for op in g.ops:
            if op.type == "AVERAGE_POOL_2D":
                ho, wo = g.t(op.outputs[0]).shape[1:3]
                op.attrs["rounding"] = "half_up" if ho * wo > 1 else "away"
        g.flavor = "plainc"
    elif flavor not in ("tflm", "litert"):
        raise ValueError(f"unknown flavor {flavor!r}")
    return g


def prepare(g: Graph) -> Graph:
    """Derive integer parameters (TFLite Prepare) for every op that has not got them yet. Idempotent."""
    for op in g.ops:
        d = ops.get(op.type)
        if d.prepare is not None:
            try:
                d.prepare(op, g)
            except (NotImplementedError, ValueError) as e:
                raise _op_error(op, e) from e
    return g


def _op_error(op, e: Exception) -> Exception:
    """A reference op's NotImplementedError / ValueError as a user-facing error naming the layer (gfxc.errors)."""
    from .errors import GfxcError, UnsupportedModelError
    if isinstance(e, GfxcError):
        return e
    return UnsupportedModelError(f"layer '{op.name}' ({op.type}): {e or type(e).__name__}")


def run(g: Graph, feeds, keep: bool = False):
    """feeds: list (in g.inputs order) or dict name -> array [N, ...]. Returns list of outputs, or, with keep=True,
    a dict of every tensor value (activations and constants)."""
    prepare(g)
    if not isinstance(feeds, dict):
        feeds = dict(zip(g.inputs, feeds))
    vals = {n: t.data for n, t in g.tensors.items() if t.is_const}
    for n in g.inputs:
        t = g.t(n)
        x = np.asarray(feeds[n])
        if x.shape[1:] != t.shape[1:]:
            raise ValueError(f"feed {n}: shape {x.shape} does not match {t.shape} (batch axis free)")
        if x.dtype != NP_DTYPE[t.dtype]:
            raise ValueError(f"feed {n}: dtype {x.dtype}, expected {t.dtype}")
        vals[n] = x
    for op in g.ops:
        xs = [vals[n] if n else None for n in op.inputs]
        try:
            ys = ops.get(op.type).ref(op, g, xs)
        except NotImplementedError as e:
            raise _op_error(op, e) from e
        for n, y in zip(op.outputs, ys):
            vals[n] = y
    return vals if keep else [vals[n] for n in g.outputs]


def fnv1a(b: np.ndarray) -> int:
    """32-bit FNV-1a over the raw bytes (the per-layer hash used by the board firmware, q3.c fnv)."""
    h = 2166136261
    for x in np.ascontiguousarray(b).view(np.uint8).reshape(-1).tolist():
        h = ((h ^ x) * 16777619) & 0xFFFFFFFF
    return h
