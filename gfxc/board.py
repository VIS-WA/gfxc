"""Board descriptors (YAML, one per board; the only per-board compiler input).

Each leaf is {value, src, status}; the loader flattens sections to dotted keys ("caps.blend.add",
"primitives.P.lut", "cost.px_clk.default") and validates: schema, statuses, source tags, primitive ids against the
vocabulary, rule ids against gfxc.rules, and the unknowns list against the U-status leaves.

Two schemas (STM32N6 plan s3a / s4 level L1, more than one 2D engine per board):
  gfxc-board/0  one engine: top-level sections cpu, engine, lanes, primitives, caps, limits, cost, energy [, memory].
  gfxc-board/1  several engines: board-level cpu, energy [, memory] plus `engines: {<unit>: {engine, lanes,
                primitives, caps, limits, cost}}`, each entry exactly the engine sections of schema 0. The FIRST unit
                is the primary engine: the Board itself is its view (its fields use the schema-0 keys, so every
                single-engine code path runs on it unchanged, level L0). Every further unit is a secondary engine,
                reached with Board.unit(<unit>): a Board of the same name whose engine sections are that unit's.
                Unknowns name per-unit keys as "engines.<unit>.<key>" and board-level keys as in schema 0.
A schema-0 file has no secondary units (Board.units == []), so nothing that iterates units changes for it.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .errors import GfxcError

from .prims import VOCAB
from .rules import RULES

SCHEMA = "gfxc-board/0"
SCHEMA_MULTI = "gfxc-board/1"     # several engines per board (module docstring)
STATUS_ORDER = {"M": 3, "D": 2, "I": 1, "U": 0}        # measured > documented > inferred > unknown
SECTIONS = ("cpu", "engine", "lanes", "primitives", "caps", "limits", "cost", "energy")
OPTIONAL_SECTIONS = ("memory",)   # memory.<name>.capacity_bytes / reserved_bytes: placeable memories
ENGINE_SECTIONS = ("engine", "lanes", "primitives", "caps", "limits", "cost")   # per unit in schema 1
UNIT_SEP = "@"                    # variant-name / layout suffix of a secondary unit's variants: gpu_lut@dma2d
# descriptor keys whose value is a rule id (or list of rule ids) of the given kind
RULE_KEYS = {"caps.blend.add": "add", "caps.blend.mul_const.rule": "mul_const", "caps.blend.mul_tensor.rule": "mul_tensor",
             "caps.blend.complement": "complement", "caps.blend.satsub": "satsub", "caps.texop.rule": "texop",
             "caps.lut.index_map": "lut_index", "caps.resample.rule": "resample", "caps.cconv.modes": "cconv",
             "caps.compare.kind": "compare", "caps.blend.lerp.rule": "lerp", "caps.blend.alpha_scale.rule": "alpha_scale"}
REPO = Path(__file__).resolve().parents[1]


class BoardError(GfxcError, ValueError):
    pass


@dataclass
class Field:
    value: Any
    src: str
    status: str


@dataclass
class Board:
    name: str
    title: str
    fields: dict[str, Field]
    unknowns: list[str]
    path: str = ""
    raw: dict = field(default_factory=dict, repr=False)
    unit_key: str | None = None             # schema 1: this view's unit (primary unit on the Board itself)
    _units: dict = field(default_factory=dict, repr=False)     # schema 1: secondary unit -> Board view

    @property
    def units(self) -> list[str]:
        """Secondary engine units in descriptor order ([] for a schema-0 board and for unit views)."""
        return list(self._units)

    def unit(self, key: str | None) -> "Board":
        """The Board as engine unit `key` sees it (None or the primary unit: the Board itself)."""
        if key is None or key == self.unit_key:
            return self
        try:
            return self._units[key]
        except KeyError:
            raise BoardError(f"board {self.name}: no engine unit {key!r} (secondary units: {self.units})") from None

    def get(self, key: str) -> Field | None:
        return self.fields.get(key)

    def value(self, key: str, default=None):
        f = self.fields.get(key)
        return default if f is None or f.value is None else f.value

    @property
    def engine(self) -> str:
        return str(self.value("engine.name", "?"))


def board_dirs() -> list[Path]:
    env = os.environ.get("GFXC_BOARDS")
    return ([Path(p) for p in env.split(os.pathsep)] if env else []) + [REPO / "boards"]


def list_boards() -> list[str]:
    return sorted({p.stem for d in board_dirs() if d.is_dir() for p in d.glob("*.yaml")})


def _flatten(sec: str, d: dict, out: dict, errs: list, prefix: str = ""):
    for k, v in d.items():
        key = f"{sec}.{prefix}{k}"
        if isinstance(v, dict) and "value" in v:
            missing = {"value", "src", "status"} - set(v)
            if missing:
                errs.append(f"{key}: missing {sorted(missing)}")
                continue
            if set(v) - {"value", "src", "status"}:
                errs.append(f"{key}: unexpected fields {sorted(set(v) - {'value', 'src', 'status'})}")
            out[key] = Field(v["value"], str(v["src"] or ""), str(v["status"]))
        elif isinstance(v, dict):
            _flatten(sec, v, out, errs, prefix + f"{k}.")
        else:
            errs.append(f"{key}: leaf must be {{value, src, status}}, got {v!r}")


def validate(raw: dict, name: str) -> tuple[dict[str, Field], list[str]]:
    errs: list[str] = []
    if raw.get("schema") != SCHEMA:
        errs.append(f"schema must be {SCHEMA!r}")
    if raw.get("board") != name:
        errs.append(f"board field {raw.get('board')!r} != file name {name!r}")
    extra = set(raw) - set(SECTIONS) - set(OPTIONAL_SECTIONS) - {"schema", "board", "title", "unknowns"}
    if extra:
        errs.append(f"unknown top-level keys {sorted(extra)}")
    fields: dict[str, Field] = {}
    for sec in SECTIONS:
        if not isinstance(raw.get(sec), dict):
            errs.append(f"missing section {sec}")
            continue
        _flatten(sec, raw[sec], fields, errs)
    for sec in OPTIONAL_SECTIONS:
        if sec in raw:
            if not isinstance(raw[sec], dict):
                errs.append(f"section {sec} must be a mapping")
            else:
                _flatten(sec, raw[sec], fields, errs)
    for k, f in fields.items():
        if f.status not in STATUS_ORDER:
            errs.append(f"{k}: status {f.status!r} not in M/D/I/U")
        if not f.src.strip():
            errs.append(f"{k}: empty src (every value needs a source tag)")
        if (f.status == "U") != (f.value is None):
            errs.append(f"{k}: value null <=> status U (got value {f.value!r}, status {f.status})")
    for k in fields:
        if k.startswith("primitives."):
            pid = k[len("primitives."):]
            if pid not in VOCAB and not pid.startswith("NEW:"):
                errs.append(f"{k}: {pid} is not in the primitive vocabulary {VOCAB}")
            if fields[k].value not in (True, False, "partial", None):
                errs.append(f"{k}: value must be true/false/partial")
    for pid in VOCAB:
        if f"primitives.{pid}" not in fields:
            errs.append(f"primitives.{pid} missing (state false if absent)")
    for k, kind in RULE_KEYS.items():
        f = fields.get(k)
        if f is None or f.value in (None, False):
            continue
        vals = f.value if isinstance(f.value, list) else [f.value]
        for v in vals:
            if v not in RULES[kind]:
                errs.append(f"{k}: rule id {v!r} unknown (gfxc.rules {kind}: {sorted(RULES[kind])})")
    unknowns = list(raw.get("unknowns") or [])
    for u in unknowns:
        if u not in fields:
            errs.append(f"unknowns: {u} is not a descriptor key")
    for k, f in fields.items():
        if f.status == "U" and k not in unknowns:
            errs.append(f"{k}: status U but not listed under unknowns")
    return fields, errs


def _unit_raw(raw: dict, unit: str) -> tuple[dict, list[str]]:
    """Schema-1 descriptor -> the schema-0 descriptor of one unit (board-level sections + the unit's engine sections)
    and the error list of its shape."""
    errs = []
    u = (raw.get("engines") or {}).get(unit)
    if not isinstance(u, dict):
        return {}, [f"engines.{unit} must be a mapping"]
    extra = set(u) - set(ENGINE_SECTIONS)
    if extra:
        errs.append(f"engines.{unit}: unknown keys {sorted(extra)} (allowed {list(ENGINE_SECTIONS)})")
    out = {k: v for k, v in raw.items() if k not in ("engines", "unknowns")}
    out["schema"] = SCHEMA
    out.update({k: u[k] for k in ENGINE_SECTIONS if k in u})
    pre = f"engines.{unit}."
    unk = [k for k in (raw.get("unknowns") or []) if not k.startswith("engines.")]
    unk += [k[len(pre):] for k in (raw.get("unknowns") or []) if k.startswith(pre)]
    out["unknowns"] = unk
    return out, errs


def validate_multi(raw: dict, name: str) -> tuple[dict[str, dict[str, Field]], list[str], dict[str, dict]]:
    """Schema 1: {unit: fields} (schema-0 keys per unit), errors, {unit: schema-0 raw}. Each unit is validated as a
    schema-0 board; unknowns must each belong to a unit or to a board-level section."""
    errs: list[str] = []
    if raw.get("board") != name:
        errs.append(f"board field {raw.get('board')!r} != file name {name!r}")
    extra = set(raw) - {"cpu", "energy", "engines"} - set(OPTIONAL_SECTIONS) - {"schema", "board", "title", "unknowns"}
    if extra:
        errs.append(f"unknown top-level keys {sorted(extra)} (schema {SCHEMA_MULTI}: engine sections go under engines)")
    eng = raw.get("engines")
    if not isinstance(eng, dict) or not eng:
        return {}, errs + ["engines must map at least one unit name to its engine sections"], {}
    units, raws = {}, {}
    for unit in eng:
        if not str(unit).isidentifier() or UNIT_SEP in str(unit):
            errs.append(f"engines.{unit}: unit name must be an identifier")
            continue
        r, e = _unit_raw(raw, unit)
        errs += e
        if not r:
            continue
        f, e = validate(r, name)
        errs += [f"[{unit}] {x}" for x in e]
        units[unit], raws[unit] = f, r
    for u in raw.get("unknowns") or []:
        if u.startswith("engines.") and u.split(".")[1] not in eng:
            errs.append(f"unknowns: {u} names no engine unit")
    return units, errs, raws


# descriptors loaded by path (any descriptor outside the board folders, e.g. an experimental draft under boards/drafts/), by board name: the pipeline
# and cost model look a board up by its name after the compile loaded it by path. Not listed by list_boards() (drafts: GFXC_BOARDS=boards/drafts).
_BY_PATH: dict = {}


def load_board(name_or_path: str) -> Board:
    p = Path(name_or_path)
    if not p.suffix:
        for d in board_dirs():
            if (d / f"{name_or_path}.yaml").is_file():
                p = d / f"{name_or_path}.yaml"
                break
        else:
            if name_or_path not in _BY_PATH:
                raise BoardError(f"board {name_or_path!r} not found (known: {list_boards()})")
            p = _BY_PATH[name_or_path]
    else:
        _BY_PATH[p.stem] = p.resolve()
    raw = yaml.safe_load(p.read_text())
    if isinstance(raw, dict) and raw.get("schema") == SCHEMA_MULTI:
        units, errs, raws = validate_multi(raw, p.stem)
        if errs:
            raise BoardError(f"{p}: " + "; ".join(errs))
        views = {u: Board(p.stem, raw.get("title", p.stem), f, list(raws[u]["unknowns"]), str(p), raw, u)
                 for u, f in units.items()}
        first, *rest = list(views)
        b = views[first]
        b._units = {u: views[u] for u in rest}
        return b
    fields, errs = validate(raw, p.stem)
    if errs:
        raise BoardError(f"{p}: " + "; ".join(errs))
    return Board(p.stem, raw.get("title", p.stem), fields, list(raw.get("unknowns") or []), str(p), raw)
