"""Shared pieces of the engine simulators: evidence status, semantics records, traces and errors.

Every arithmetic or data-movement rule an engine simulator applies is a `Semantic` with an evidence status:

    measured     reproduced bit-exact on the board (measurement record / experiment / board log cited in `source`)
    documented   stated by a header, manual or driver source, not run on the board
    inferred     derived from measured rules (e.g. the same multiplier applied to another factor), not run
    unmeasured   the rounding or behaviour is not known; the simulator only has an assumed model

A simulator in strict mode (the default) raises `UnmeasuredError` instead of applying an `unmeasured` semantic, so
a compiler running in exact mode can never rely on a guessed rule. Non-strict mode applies the assumed model and
records the status in the trace, so best-effort sweeps can still run and report how much of the result is guessed.
"""
from __future__ import annotations

from dataclasses import dataclass, field

STATUS_ORDER = ("measured", "documented", "inferred", "unmeasured")
_RANK = {s: i for i, s in enumerate(STATUS_ORDER)}


def worst_status(statuses) -> str:
    """Weakest evidence among `statuses` ('measured' if empty)."""
    w = "measured"
    for s in statuses:
        if _RANK[s] > _RANK[w]:
            w = s
    return w


@dataclass(frozen=True)
class Semantic:
    id: str                 # e.g. "nema.blend.mac"
    status: str             # measured | documented | inferred | unmeasured
    rule: str               # formula in words
    source: str             # measurement records / file:line / board log

    def __post_init__(self):
        if self.status not in _RANK:
            raise ValueError(f"bad status {self.status!r} for {self.id}")


@dataclass
class TraceEntry:
    prim: str
    semantic: Semantic
    draws: int = 0          # engine draws (blits/fills) this semantic accounts for (0 = part of a draw)


@dataclass
class Trace:
    entries: list = field(default_factory=list)

    def add(self, prim: str, sem: Semantic, draws: int = 0):
        self.entries.append(TraceEntry(prim, sem, draws))

    @property
    def status(self) -> str:
        return worst_status(e.semantic.status for e in self.entries)

    @property
    def draws(self) -> int:
        return sum(e.draws for e in self.entries)

    def ids(self):
        return [e.semantic.id for e in self.entries]

    def by_status(self):
        out = {}
        for e in self.entries:
            out.setdefault(e.semantic.status, set()).add(e.semantic.id)
        return out


class SimError(Exception):
    """Base class of simulator errors."""


class UnsupportedError(SimError):
    """The engine has no such primitive / mode / format."""


class UnmeasuredError(SimError):
    """Strict mode: the requested behaviour has no measured or documented exact rule."""


class LimitError(SimError):
    """A documented or measured engine limit is violated (size, format, alignment)."""


class MemoryRuleError(LimitError):
    """A memory placement rule is violated (e.g. NEMA same-memory rule)."""
