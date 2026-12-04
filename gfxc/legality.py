"""Legality check: for each step of a graph on a board, which recipes apply and with which exactness class.

Per recipe and step:
  1. board needs: missing/false -> rejected; a needed field with status U -> usable only in best-effort mode and the
     class drops to best-effort (unverified);
  2. hard preconditions on the op -> rejected if any fails; soft ones become hints for the planner;
  3. class on this board: exact | exact-by-rule (resolved to exact if op.attrs[rule_attr] equals the board's rule,
     else best-effort) | best-effort;
  4. evidence: weakest status (M > D > I) among the needed descriptor fields, and whether the recipe was measured
     end to end on this engine.
Quality modes: `exact` keeps recipes whose class is exact AND whose needed fields are all measured (M);
`best-effort` keeps every applicable recipe. The CPU variant is always available.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from . import ops
from .board import STATUS_ORDER, Board
from .ir import Graph, Op
from .recipe import Exactness, Need, Recipe

STATUS_NAME = {"M": "measured", "D": "documented", "I": "inferred", "U": "unknown"}


@dataclass
class Verdict:
    recipe: str
    applicable: bool
    exactness: str = ""                  # class on this board (after rule resolution / unknown downgrade)
    evidence: str = ""                   # weakest needed-field status: M | D | I | U
    measured_here: bool = False          # recipe class measured end to end on this engine
    usable_exact: bool = False           # allowed in exact quality mode
    reasons: list[str] = field(default_factory=list)   # why rejected
    hints: list[str] = field(default_factory=list)     # failed soft preconditions / notes
    steps: list[str] = field(default_factory=list)


@dataclass
class StepReport:
    index: int
    op: str
    name: str
    out_shape: tuple
    verdicts: list[Verdict]

    def usable(self, mode: str) -> list[Verdict]:
        return [v for v in self.verdicts if v.applicable and (mode != "exact" or v.usable_exact)]


def _need(n: Need, board: Board) -> tuple[str, str]:
    """-> ('ok'|'missing'|'unknown', detail)."""
    f = board.get(n.key)
    if f is None:
        return "missing", f"{n.key} not in descriptor"
    if f.status == "U" or n.key in board.unknowns:
        return "unknown", f"{n.key} unknown ({f.src})"
    v = f.value
    if n.test == "truthy":
        ok = v not in (None, False, [], "", "none")
    elif n.test == "eq":
        ok = v == n.value
    elif n.test == "has":
        ok = n.value in v if isinstance(v, list) else v == n.value
    elif n.test == "ge":
        ok = isinstance(v, (int, float)) and v >= n.value
    else:
        raise ValueError(n.test)
    return ("ok", "") if ok else ("missing", f"board {n.key} = {v!r} (needs {n.describe()})")


def check_recipe(r: Recipe, op: Op, g: Graph, board: Board) -> Verdict:
    v = Verdict(r.name, True, steps=[s.prim.describe() + (f" [{s.repeat}]" if s.repeat else "") for s in r.steps])
    worst, unknown = "M", False
    for n in r.needs:
        st, detail = _need(n, board)
        if st == "missing":
            v.applicable = False
            v.reasons.append(detail)
        elif st == "unknown":
            unknown = True
            v.hints.append(detail)
            worst = "U"
        else:
            s = board.get(n.key).status
            if STATUS_ORDER[s] < STATUS_ORDER[worst]:
                worst = s
    for p in r.pre:
        try:
            ok, detail = p.fn(op, g)
        except Exception as e:                       # a precondition that cannot be evaluated counts as failed
            ok, detail = False, f"cannot evaluate: {e}"
        if not ok:
            (v.reasons if p.hard else v.hints).append(f"{p.name}: {detail}" + (f" [{p.src}]" if p.src else ""))
            if p.hard:
                v.applicable = False
    cls = r.exactness
    if cls == Exactness.EXACT_BY_RULE:
        f = board.get(r.rule_key) if r.rule_key else None
        brule = f.value if f is not None else None
        oprule = op.attrs.get(r.rule_attr)
        match = oprule is not None and (oprule in brule if isinstance(brule, list) else oprule == brule)
        cls = Exactness.EXACT if match else Exactness.BEST_EFFORT
        if not match:
            v.hints.append(f"CPU reference rule {oprule!r} != engine rule {brule!r}: best-effort")
    if unknown:
        cls = Exactness.BEST_EFFORT
    v.exactness = cls.value
    v.evidence = worst
    v.measured_here = board.engine in r.measured_on
    v.usable_exact = v.applicable and cls == Exactness.EXACT and worst == "M"
    if r.notes:
        v.hints.append(r.notes)
    return v


def check(g: Graph, board: Board) -> list[StepReport]:
    out = []
    for i, op in enumerate(g.ops):
        d = ops.get(op.type)
        vs = [check_recipe(r, op, g, board) for r in d.recipes]
        out.append(StepReport(i, op.type, op.name, g.t(op.outputs[0]).shape, vs))
    return out


def summary(reports: list[StepReport]) -> dict:
    s = {"steps": len(reports)}
    for mode in ("exact", "bounded"):
        s[f"engine_capable_{mode}"] = sum(1 for r in reports if r.usable(mode) and not
                                          all(v.recipe.endswith(".view") for v in r.usable(mode)))
    return s


def to_dict(reports: list[StepReport], g: Graph, board: Board) -> dict:
    return {"graph": g.name, "board": board.name, "engine": board.engine, "summary": summary(reports),
            "steps": [dict(index=r.index, op=r.op, name=r.name, out_shape=list(r.out_shape),
                           verdicts=[asdict(v) for v in r.verdicts]) for r in reports]}


def format_text(reports: list[StepReport], g: Graph, board: Board, mode: str = "bounded",
                verbose: bool = False) -> str:
    L = [f"{g.name} on {board.name} ({board.engine}), quality mode {mode}; CPU variant always available",
         f"{'#':>3} {'op':24s} {'out':16s} usable recipes [class, evidence, measured here]"]
    for r in reports:
        use = r.usable(mode)
        cells = [f"{v.recipe} [{v.exactness}, {v.evidence}{', M-here' if v.measured_here else ''}]" for v in use]
        L.append(f"{r.index:3d} {r.op:24s} {str(list(r.out_shape)):16s} " + ("; ".join(cells) if cells else "CPU only"))
        if verbose:
            for v in r.verdicts:
                tag = "ok " if v in use else "-- "
                why = "; ".join(v.reasons) if v.reasons else ""
                hints = "; ".join(v.hints)
                L.append(f"      {tag}{v.recipe}: {why}{' | ' if why and hints else ''}{hints}")
    s = summary(reports)
    L.append(f"engine-capable steps: exact {s['engine_capable_exact']}/{s['steps']}, "
             f"bounded {s['engine_capable_bounded']}/{s['steps']}")
    return "\n".join(L)
