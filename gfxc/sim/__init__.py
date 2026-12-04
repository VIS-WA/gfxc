"""Bit-exact numpy simulators of 2D-engine primitives, selectable by board (track SIM).

    from gfxc import sim
    eng = sim.get_engine("apollo4p")                  # NEMA pico; "ra8p1" -> D/AVE 2D; "esp32p4" -> PPA stub
    acc = eng.run({"prim": "P.blend", "params": {"mode": "mac", "const_word": 0x05040302, "offset": (1, 1)},
                   "src": [plane], "dst": acc})
    eng.last_trace.status                              # weakest evidence used: measured/documented/inferred/unmeasured

Strict mode (default) raises UnmeasuredError instead of applying a rule whose rounding is unknown; strict=False
applies an assumed model and reports status "unmeasured" in the trace. Each engine's `semantics()` lists every rule
with its evidence status and source. See base.py for the buffer layout and call parameters.
"""
from .core import (STATUS_ORDER, LimitError, MemoryRuleError, Semantic, SimError, Trace, UnmeasuredError,
                   UnsupportedError, worst_status)
from .nema import NemaPico
from .dave import Dave2D, lerp_trunc0
from .ppa import EspPpa
from .dma2d import Dma2D

ENGINES = {cls.name: cls for cls in (NemaPico, Dave2D, EspPpa, Dma2D)}
_ALIAS = {b: cls for cls in ENGINES.values() for b in cls.boards}


def get_engine(board: str, strict: bool = True, descriptor: dict | None = None):
    """Engine simulator for a board name (apollo4p, ra8p1, esp32p4) or engine name (nema_pico, dave2d, ...).
    A descriptor dict may carry `engine.name` and `rounding_rule`."""
    key = str(board).lower()
    if descriptor and key not in ENGINES and key not in _ALIAS:
        key = str((descriptor.get("engine") or {}).get("name", key)).lower()
    cls = ENGINES.get(key) or _ALIAS.get(key)
    if cls is None:
        raise KeyError(f"no engine simulator for {board!r}; known: {sorted(set(ENGINES) | set(_ALIAS))}")
    return cls(strict=strict, descriptor=descriptor)


def run(call: dict, board: str, strict: bool = True):
    return get_engine(board, strict=strict).run(call)


__all__ = ["get_engine", "run", "ENGINES", "NemaPico", "Dave2D", "EspPpa", "Dma2D", "lerp_trunc0", "Semantic", "Trace",
           "SimError", "UnsupportedError", "UnmeasuredError", "LimitError", "MemoryRuleError", "STATUS_ORDER",
           "worst_status"]
