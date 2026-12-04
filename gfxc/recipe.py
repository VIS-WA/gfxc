"""Recipes: how an application op maps onto engine primitives (descriptions; executed by the simulators).

A recipe = ordered primitive steps (templates with symbolic parameters) + what it needs from the board descriptor
(capabilities) + preconditions on the op (hard: legality; soft: suitability hints for the planner) + an exactness
class (catalogue section 5):

  exact          bit-identical to the op's CPU reference on any board that has the capabilities
  exact-by-rule  bit-identical only if the CPU reference uses the engine's integer rule; the rule is the board
                 descriptor value at `rule_key`, compared with op.attrs[rule_attr]; otherwise best-effort
  best-effort    known or expected deviation (needs the bit-exact simulator + quality budget)

Seam: `lower` (op, graph, board) -> list of concrete primitives is None for description-only recipes; an engine simulator chosen
by the descriptor rules will execute the lowered list.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

from .prims import Prim


class Exactness(str, Enum):
    EXACT = "exact"
    EXACT_BY_RULE = "exact-by-rule"
    BEST_EFFORT = "best-effort"


@dataclass(frozen=True)
class Need:
    """Board capability the recipe needs. key = flattened descriptor key, e.g. 'caps.blend.add'.
    test: 'truthy' (present, not null/false/empty), 'eq' (== value), 'has' (value in list), 'ge' (>= value)."""
    key: str
    test: str = "truthy"
    value: Any = None

    def describe(self) -> str:
        return self.key if self.test == "truthy" else f"{self.key} {self.test} {self.value}"


@dataclass(frozen=True)
class Pre:
    """Precondition on the op. fn(op, graph) -> (ok, detail). hard=False makes it a suitability hint."""
    name: str
    fn: Callable
    hard: bool = True
    src: str = ""


@dataclass(frozen=True)
class Step:
    prim: Prim
    repeat: str = ""                     # e.g. "per (out group of 4, tap, sign)"


@dataclass
class Recipe:
    name: str
    op: str
    steps: list[Step]
    needs: list[Need]
    pre: list[Pre]
    exactness: Exactness
    rule_key: str | None = None          # exact-by-rule: descriptor key holding the engine rule id
    rule_attr: str = "rule"              # op attribute naming the rule the CPU reference uses
    src: str = ""                        # catalogue evidence for the recipe's class
    notes: str = ""
    measured_on: tuple[str, ...] = ()    # engines on which the class was measured end to end
    lower: Callable | None = None        # lowering seam
    tags: tuple[str, ...] = field(default_factory=tuple)

    def describe(self) -> str:
        s = " ; ".join((f"{st.repeat}: " if st.repeat else "") + st.prim.describe() for st in self.steps)
        return f"{self.name} [{self.exactness.value}] {s}"
