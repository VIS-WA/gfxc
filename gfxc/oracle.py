"""Independent oracle: the LiteRT (TFLite) interpreter with the reference op resolver (BUILTIN_REF).

Optional dependency. Found via `import ai_edge_litert`, or the directory in $GFXC_LITERT_PATH, or the project's
vendored copy (boards/apollo4p/). Tests and sweeps skip oracle checks when it is missing.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

from .paths import board_program as _board_program

_CANDIDATES = [os.environ.get("GFXC_LITERT_PATH", ""),
               str(_board_program("apollo4p") / "host" / ".pylib")]


def _import():
    try:
        from ai_edge_litert.interpreter import Interpreter, OpResolverType
        return Interpreter, OpResolverType
    except ImportError:
        pass
    for c in _CANDIDATES:
        if c and Path(c, "ai_edge_litert").is_dir() and c not in sys.path:
            sys.path.append(c)                       # appended: the venv's own numpy keeps priority
            try:
                from ai_edge_litert.interpreter import Interpreter, OpResolverType
                return Interpreter, OpResolverType
            except ImportError:
                continue
    return None


def available() -> bool:
    return _import() is not None


def run(model: bytes, feeds: list[np.ndarray], resolver: str = "ref", all_tensors: bool = False):
    """Run a single-input/single-output model per batch row. feeds: list of [N, ...] arrays (one per input).
    Returns list of output arrays [N, ...] (or dict name -> [N, ...] for every tensor with all_tensors=True)."""
    imp = _import()
    if imp is None:
        raise RuntimeError("LiteRT not available")
    Interpreter, ORT = imp
    rt = ORT.BUILTIN_REF if resolver == "ref" else ORT.BUILTIN_WITHOUT_DEFAULT_DELEGATES
    it = Interpreter(model_content=model, experimental_op_resolver_type=rt,
                     experimental_preserve_all_tensors=all_tensors)
    it.allocate_tensors()
    ins = it.get_input_details()
    outs = it.get_output_details()
    n = feeds[0].shape[0]
    res: dict = {}
    for i in range(n):
        for d, x in zip(ins, feeds):
            it.set_tensor(d["index"], x[i:i + 1])
        it.invoke()
        if all_tensors:
            for t in it.get_tensor_details():
                try:
                    res.setdefault(t["name"], []).append(it.get_tensor(t["index"])[0].copy())
                except ValueError:
                    pass
        else:
            for d in outs:
                res.setdefault(d["name"], []).append(it.get_tensor(d["index"])[0].copy())
    if all_tensors:
        return {k: np.stack(v) for k, v in res.items() if len(v) == n}
    return [np.stack(res[d["name"]]) for d in outs]
