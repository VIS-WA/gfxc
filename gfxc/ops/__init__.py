"""Op library, extensible by registration.

Each op = CPU reference (numpy, deterministic, batch-vectorised; bit-exact to the TFLite int8 reference kernel where
TFLite has the op) + optional `prepare` (TFLite Prepare: derive integer parameters from tensor scales, stored in
op.attrs) + a list of recipes. Adding an op = one `register(OpDef(...))` call; adding a recipe = `add_recipe`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from ..recipe import Recipe

_REGISTRY: dict[str, "OpDef"] = {}


@dataclass
class OpDef:
    name: str
    ref: Callable                        # ref(op, graph, inputs: list[np.ndarray | None]) -> list[np.ndarray]
    domain: str = "ml"                   # ml | image | signal | layout
    prepare: Callable | None = None      # prepare(op, graph) -> None (fills integer attrs if missing)
    recipes: list[Recipe] = field(default_factory=list)
    doc: str = ""
    table: Callable | None = None        # unary 8-bit ops: table(op, graph) -> 256 outputs indexed by x - dtype_min
    elementwise: bool = False


def register(d: OpDef) -> OpDef:
    if d.name in _REGISTRY:
        raise ValueError(f"op {d.name} already registered")
    _REGISTRY[d.name] = d
    return d


def add_recipe(r: Recipe) -> Recipe:
    get(r.op).recipes.append(r)
    return r


def get(name: str) -> OpDef:
    _load()
    if name not in _REGISTRY:
        raise KeyError(f"op {name!r} not registered (known: {sorted(_REGISTRY)})")
    return _REGISTRY[name]


def all_ops() -> dict[str, OpDef]:
    _load()
    return dict(_REGISTRY)


_loaded = False


def _load():
    global _loaded
    if not _loaded:
        _loaded = True
        from . import ml, image, signal  # noqa: F401  (modules register on import)
        from .. import recipes_lib  # noqa: F401
