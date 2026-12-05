"""End-to-end compile: model -> per-step variants -> planner Problem -> PlanReport -> plain C per plan.

    from gfxc.pipeline import compile
    r = compile("zoo/models/a1_w1_mnist_cnn.tflite", board="apollo4p", quality="bounded", out_dir="build/a1")
    r.plans            # cpu_only + the chosen plan per objective (deduplicated), predicted metrics in r.summary()

    python -m gfxc.pipeline compile <model> --board B --objective O[,O..] --quality exact|bounded --out DIR

Steps: (a) legality + lowering give each step its variants (gfxc.codegen.lower), (b) the cost model maps every
variant to CPU/GPU seconds from the profiled cost table and the board energy profile (gfxc.codegen.cost),
(c) gfxc.plan.plan picks per objective (CPU-only guard; best-effort plans are checked by simulating the whole
plan bit-exactly with gfxc.sim on calibration inputs and demoted until the top-1 agreement budget holds),
(d) gfxc.codegen.emit writes the C for all plans.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field, replace
from typing import NamedTuple
from pathlib import Path

import numpy as np

from . import heads as H
from .board import load_board
from .codegen import cost as C
from .codegen import emit as E
from .codegen.alloc import planner_peaks
from .codegen.lower import ENGINE_RULE, CompileError, StepInfo, lower
from .codegen.simexec import run_plan, step_error
from .sim.core import LimitError as SimLimitError
from .ir import NP_DTYPE, Graph
from .plan import KNOWN_OBJECTIVES, OBJECTIVES, Plan, evaluate, plan as run_planner, plan_to_dict
from .plan.planner import WORK_LIMIT, InfeasibleError, SolverError, format_search
from .quality import QUALITIES, argparse_type, canon_quality
from .reference import BASELINE_FLAVOR, apply_flavor
from .reference import run as ref_run
from .refstore import RefStore, sample_elems

ROOT = Path(__file__).resolve().parents[1]
ZOO_REF = ROOT / "zoo" / "ref"


@dataclass
class CompileResult:
    graph: Graph
    board: str
    quality: str
    batch: int
    steps: list[StepInfo]
    problem: object
    report: object
    plans: list[E.PlanSpec]
    calib: np.ndarray                     # [N, ...] for one graph input, else a list in g.inputs order
    out_dir: str | None = None
    files: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    accuracy: dict = field(default_factory=dict)
    baseline: str = "cmsis-nn"            # exactness reference + the CPU-only baseline gains are quoted against
    prefix: str = "gfxc"                  # C symbol prefix of the generated code (emit.apply_prefix)
    cpu_baselines: dict = field(default_factory=dict)   # per objective: both CPU-only baselines (cpu_baselines())
    calib_info: dict = field(default_factory=dict)      # calibration data + accuracy criterion used
    accuracy_test: dict = field(default_factory=dict)   # plan name -> metrics on the held-out test split (real sets)
    oracle: object = None                                # the accuracy check (pipeline.Oracle)
    calib_full: dict = field(default_factory=dict)      # calib_info with the per-split labels / groups (Oracle input)
    calib_test: object = None                            # held-out test inputs of a real set, else None
    extra_warnings: list = field(default_factory=list)   # skipped objectives, demoted variants, margins
    objectives_skipped: dict = field(default_factory=dict)   # objective -> why it was not planned
    energy_model: bool = True                            # False: timing-only board (no energy / edp numbers)
    clock: dict = field(default_factory=dict)            # (S7): cost table and CPU clock the plans assume
    accuracy_test_ok: dict = field(default_factory=dict)  # plan name -> held-out split meets the criterion

    def plan(self, name: str) -> E.PlanSpec:
        return next(p for p in self.plans if p.name == name)

    def summary(self) -> dict:
        return {
            "model": self.graph.name, "board": self.board, "quality": self.quality, "batch": self.batch,
            "prefix": self.prefix,
            "notes": self.notes, "baseline": self.baseline, "reference_flavor": self.graph.flavor,
            "cpu_baselines": self.cpu_baselines,
            "planner": {name: o.search for name, o in self.report.objectives.items()} if self.report else None,
            "steps": [{"index": s.index, "op": s.op.type, "name": s.op.name, "notes": s.notes,
                       "variants": [{"name": v.name, "engine": v.engine, "exact": v.exact, "recipe": v.recipe,
                                     "err_est": v.err_est, "sim": getattr(v, "sim", None),
                                     **({"unit": v.unit} if v.unit else {}), **v.cost}
                                    for v in s.variants]} for s in self.steps],
            "energy_model": self.energy_model, "objectives_skipped": self.objectives_skipped, "clock": self.clock,
            **({"acc_arena": {"split": True, "addr": f"0x{self.acc_addr:08X}",
                              "bytes": max(p.arena.get("GFX_ACC_MEM", 0) for p in self.plans)}}
               if getattr(self, "acc_addr", None) is not None else {}),
            "plans": [{"name": p.name, "objectives": p.objectives, "choices": p.choices, "between_frames_gpu":
                       "on" if p.between_on else "gated", "metrics": self._metrics(p.metrics), "rows": p.rows,
                       "copies": p.copies,
                       "memories_powered": p.powered, "memories_retained": p.retained, "gate_levels": p.gate_levels, "idle_state": p.idle_state,
                       "extrapolated_steps": self.extrapolated_steps(p),
                       "accuracy": self.accuracy.get(p.name), "accuracy_test": self.accuracy_test.get(p.name),
                       "accuracy_test_within_budget": self.accuracy_test_ok.get(p.name),
                       "accuracy_check": self.calib_info,
                       **({"wait": p.wait} if getattr(p, "wait", "poll") != "poll" else {})} for p in self.plans],
            "accuracy_check": self.calib_info,
            "warnings": self.warnings(),
        }

    def extrapolated_steps(self, p) -> list[str]:
        """Steps where plan p differs from the cpu_only plan and either side's cost is extrapolated: the
        predicted gain depends on them (gfxc.plan.margin)."""
        c = next((q for q in self.plans if q.name == "cpu_only"), None)
        if c is None or self.problem is None or p is c:
            return []
        out = []
        for i, st in enumerate(self.problem.steps):
            a = (p.choices[i], p.rows[i].get("memory")) if i < len(p.rows) else (p.choices[i], None)
            b = (c.choices[i], c.rows[i].get("memory")) if i < len(c.rows) else (c.choices[i], None)
            if a == b:
                continue
            try:
                va = next(v for v in st.variants if v.name == a[0]).at(a[1])
                vb = next(v for v in st.variants if v.name == b[0]).at(b[1])
            except (StopIteration, ValueError):
                continue
            if self.problem.margin == "table":        # F4: the parts the problem's margin rule counts
                ea, eb = va.estimated, vb.estimated
            else:
                ea, eb = va.est_err_s > 0, vb.est_err_s > 0
            if ea or eb:
                out.append(st.name)
        return out

    def _metrics(self, m: dict) -> dict:
        """Plan metrics for reports: energy and power are None (n/a) on a board without an energy model."""
        if self.energy_model:
            return m
        return {k: (None if k in ("energy_J", "e_active_J", "avg_power_W", "edp_Js") else v) for k, v in m.items()}

    def warnings(self) -> list[str]:
        """Problems the user must see (CLI prints them as WARNING lines; plans.json 'warnings')."""
        w = self.calib_info.get("warning")
        weak = self.calib_info.get("weak")
        return (([w] if w else []) + ([f"weak accuracy check on the calibration data: {'; '.join(weak)}"] if weak
                                      else []) + list(self.extra_warnings))


def load_model(model, flavor: str = "tflm") -> Graph:
    """flavor tflm | litert (TFLite importer semantics) | plainc (tflm + the boards' plain-C rounding,
    gfxc.reference.apply_flavor; a Graph passed in is copied before its attributes change)."""
    if isinstance(model, Graph):
        if flavor != "plainc":
            return model
        import copy
        return apply_flavor(copy.deepcopy(model), flavor)
    from . import zoo
    if str(model) in zoo.ZOO:
        g = zoo.ZOO[str(model)]()
    else:
        from .frontend.tflite_import import load
        if not Path(str(model)).is_file():
            from .errors import ModelError
            hint = (" (zoo graphs: " + ", ".join(sorted(zoo.ZOO)) + ")") if not str(model).endswith(".tflite") else ""
            raise ModelError(f"model {model} not found: not a file and not a zoo graph name{hint}")
        g = load(str(model), flavor="tflm" if flavor == "plainc" else flavor)
    return apply_flavor(g, flavor) if flavor == "plainc" else g


def _mrow(m) -> dict:
    return dict(latency_ms=m.latency_s * 1e3, energy_uJ=m.energy_J * 1e6, avg_power_mW=m.avg_power_W * 1e3,
                edp_uJms=m.edp_Js * 1e9,
                cpu_busy_ms=m.cpu_busy_s * 1e3)


BASELINE_NAMES = {"plain-c": "plain C", "cmsis-nn": "CMSIS-NN"}
# edp with a frame period: energy_J is the energy per period (idle to the next frame included) and latency_s the
# compute latency, so E * t mixes the two; the idle term grows with the period and the edp plan can change with it
# (exact e2e pipelines, 1.2x / 2x / 10x the CPU-only latency: it changes in 4 of 6 workload x board series)
EDP_PERIOD_WARNING = ("edp with a frame period: energy per frame includes the idle energy up to the period, latency "
                      "is the compute latency, so the plan's E x latency depends on the period; for a per-inference "
                      "energy-delay trade-off compile edp without --frame-period")


def cpu_baselines(res, objectives, frame_period, quality) -> dict:
    """Both CPU-only baselines per objective and the chosen plan's saving vs each, in % of the
    baseline on the objective's primary metric (cpu_free: CPU-busy time). cmsis-nn = the planner's CPU-only reference
    (the compiler's CPU kernels: CMSIS-NN, plus the plain-C average pool under the plain-c reference); plain-c = the
    same CPU-only search with the profiler's plain-C kernel costs (gfxc.baselines.plain_c_problem; nearest-shape
    estimates where a layer shape has no row). Model-predicted."""
    from .baselines import cpu_only_plan, plain_c_problem, saving_pct
    PP, src = plain_c_problem(res.graph, res.board, res.steps, res.batch, frame_period,
                              const_place=getattr(res, "const_place", None), table=getattr(res, "table", None),
                              cpu_arena_psram=getattr(res, "cpu_arena_psram", False))
    est = sum(1 for x in src for v in x["plain_c"].values() if v != "measured")
    out = {}
    # the plain-C CPU-only searches are pure (no oracle): one per objective in worker threads
    from .plan import par
    objs = [o for o in objectives if res.report.objectives.get(o) is not None]
    pcs = dict(zip(objs, par.pmap(lambda o: cpu_only_plan(PP, o, quality), objs)))
    for obj in objectives:
        o = res.report.objectives.get(obj)
        if o is None:          # an energy / edp objective whose plans were dropped (notes:
            continue           # none fits the latency / cpu_free memory decisions) has no result to compare
        chosen, cm = o.chosen[1], o.cpu_only[1]
        pc = pcs[obj]
        pcm = pc[1] if pc and pc[1].feasible else None
        out[obj] = {"selected": res.baseline, "cmsis-nn": _mrow(cm), "plain-c": _mrow(pcm) if pcm else None,
                    "saving_pct": {"cmsis-nn": saving_pct(obj, chosen, cm),
                                   "plain-c": saving_pct(obj, chosen, pcm) if pcm else None},
                    "plain_c_estimated_rows": est}
    return out


def _input_keys(g: Graph, files) -> list[str]:
    return ["input"] if len(g.inputs) == 1 and "input" in files else [f"input_{k}" for k in range(len(g.inputs))]


def calibration(g: Graph, model, calib, n_random: int = 28, seed: int = 0):
    """Calibration inputs: an npz/array given by the caller, else the zoo reference inputs for this model file
    (zoo/ref/<stem>.npz 'input', or 'input_0', 'input_1', ... for several graph inputs) plus seeded random inputs
    (integer inputs: uniform over the dtype; float inputs: uniform over the reference input's range, else [0, 1]);
    n_random=0 keeps only the reference ones. One graph input -> array [N, ...]; several -> list in g.inputs order."""
    ts = [g.t(n) for n in g.inputs]
    if calib is not None:
        if isinstance(calib, (str, Path)):
            try:
                d = np.load(calib)
            except (OSError, ValueError) as e:
                raise CalibrationError(f"--calib {calib}: cannot read it as an .npz ({e})") from None
            keys = _input_keys(g, d.files)
            miss = [k for k in keys if k not in d.files]
            if miss and len(ts) == 1:
                miss = ["'input'"]
            if miss:
                has = ", ".join(d.files) or "nothing"
                raise CalibrationError(f"--calib {calib}: no array {', '.join(miss)} (has {has}; the graph has "
                                       f"{len(ts)} input(s): 'input', or 'input_0', ...)")
            xs = [d[k] for k in keys]
        else:
            xs = list(calib) if len(ts) > 1 else [np.asarray(calib)]
        out = []
        for x, t in zip(xs, ts):                    # (M30): user data errors are one-line user errors
            x = np.asarray(x)
            want = tuple(t.shape[1:])
            if x.ndim != len(t.shape) or tuple(x.shape[1:]) != want:
                raise CalibrationError(f"calibration input for '{t.name}' has shape {list(x.shape)}; expected "
                                       f"[N, {', '.join(map(str, want))}]")
            dt = NP_DTYPE[t.dtype]
            if np.issubdtype(dt, np.integer) and x.dtype.kind not in "iub":
                if not np.all(np.isfinite(x)) or not np.array_equal(x, np.round(x)):
                    raise CalibrationError(f"calibration input for '{t.name}' holds non-integer values; give the "
                                           f"quantised {t.dtype} inputs the model takes")
            if np.issubdtype(dt, np.integer) and x.size:
                info = np.iinfo(dt)
                if x.min() < info.min or x.max() > info.max:
                    raise CalibrationError(f"calibration input for '{t.name}' has values outside the {t.dtype} "
                                           f"range [{info.min}, {info.max}]")
            out.append(x.astype(dt))
        return out[0] if len(ts) == 1 else out
    refs = [None] * len(ts)
    if not isinstance(model, Graph):
        p = ZOO_REF / (Path(str(model)).stem + ".npz")
        if p.exists():
            d = np.load(p)
            keys = _input_keys(g, d.files)
            if all(k in d.files for k in keys):
                refs = [d[k] for k in keys]
    rng = np.random.default_rng(seed)
    out = []
    for t, ref in zip(ts, refs):
        dt = NP_DTYPE[t.dtype]
        xs = [ref.astype(dt)] if ref is not None else []
        if n_random:
            shape = (n_random,) + tuple(t.shape[1:])
            if np.issubdtype(dt, np.floating):
                lo, hi = (float(ref.min()), float(ref.max())) if ref is not None and ref.size else (0.0, 1.0)
                xs.append(rng.uniform(lo, hi, shape).astype(dt))
            else:
                info = np.iinfo(dt)
                xs.append(rng.integers(info.min, info.max + 1, shape).astype(dt))
        out.append(np.concatenate(xs).astype(dt))
    return out[0] if len(ts) == 1 else out


# ------------------------------------------------------------------ real calibration sets
CALIB_REPO = ROOT / "zoo" / "calib"
FIDELITY_MAX_LSB = 1          # fidelity criterion: max |error| vs the CPU path, in output LSB, on every real sample
ACC_BUDGET_PTS = 1.0          # option A default best-effort budget (allows up to 3): accuracy (AUC; top-1
                              # disagreement on real unscored inputs) loss vs the CPU path in points
MIN_AGREE_PCT = float(os.environ.get("GFXC_MIN_AGREE", 95.0))   #: top-1 agreement floor with the
                              # CPU path on the calibration data, besides the signed accuracy budget (labelled sets);
                              # CLI --min-agreement, 0 disables
CALIB_MIN_SAMPLES = 20        # a user calibration set smaller than this cannot bound an accuracy loss
CALIB_NEAR_CONST_LSB = 2      # a user set whose inputs vary by at most this many LSB is near-constant (error)
RANDOM_MAX_DISAGREE_PCT = 1.0  # random-input check (no real set): top-1 agreement >= 99 %, independent of the budget
                              # (the liberal budget is about real accuracy points; random inputs are lax)
CRITERIA = {
    "top1": "accuracy on the real calibration split within {b:g} pt of the CPU path (acc_cpu - acc <= {b:g})",
    "auc": "anomaly-detection AUC on the real calibration split within {b:g} pt of the CPU path (AUC %)",
    "agree": "top-1 agreement with the CPU path >= {a:g} % on real (unscored) calibration inputs",
    "fidelity": "max |error| <= " + str(FIDELITY_MAX_LSB) + " output LSB vs the CPU path on every real calibration "
                "input (mean |error|, PSNR reported)",
    "random": "random inputs: top-1 agreement with the CPU path >= {a:g} % (classifiers), else max |error| <= "
              "1 LSB",
    "labelled": "accuracy on the given labelled set within {b:g} pt of the CPU path",
}


def calib_dirs() -> list[Path]:
    """Where real sets are looked up: zoo/calib (committed), then $GFXC_CALIB_DIR when set."""
    ext = os.environ.get("GFXC_CALIB_DIR")
    return [CALIB_REPO] + ([Path(ext).expanduser()] if ext else [])


def real_set_entry(name: str) -> tuple[str, dict] | None:
    """(set name, manifest entry) of the real set made for zoo model / graph `name` (zoo/calib/manifest.yaml)."""
    p = CALIB_REPO / "manifest.yaml"
    if not p.exists():
        return None
    import yaml
    for sname, e in (yaml.safe_load(p.read_text()) or {}).get("sets", {}).items():
        if name in e.get("models", []):
            return sname, e
    return None


def load_real_set(name: str, g: Graph | None = None) -> dict | None:
    """The real set for model `name`, or None when there is none (or its file is not on this machine).
    -> dict(set, entry, path, kind, calib=x, test=x, label_calib/label_test, group_*, group_label); x as calibration()
    returns it (array, or list in g.inputs order for several graph inputs)."""
    hit = real_set_entry(name)
    if hit is None:
        return None
    sname, e = hit
    f = next((d / e["file"] for d in calib_dirs() if (d / e["file"]).exists()), None)
    if f is None:
        return {"set": sname, "entry": e, "missing": True}
    d = np.load(f)
    keys = ["input"] if "input" in d.files else sorted((k for k in d.files if k.startswith("input_")),
                                                       key=lambda k: int(k.split("_")[1]))
    sp = d["split"]
    out = {"set": sname, "entry": e, "path": str(f), "kind": e["kind"], "group_label": None}
    ts = [g.t(n) for n in g.inputs] if g is not None else None
    for part, nm in ((0, "calib"), (1, "test")):
        sel = sp == part
        xs = [d[k][sel] for k in keys]
        if ts is not None:
            xs = [np.asarray(x).astype(NP_DTYPE[t.dtype]) for x, t in zip(xs, ts)]
        out[nm] = xs[0] if len(xs) == 1 else xs
        out[f"label_{nm}"] = d["label"][sel].astype(np.int64) if "label" in d.files else None
        out[f"group_{nm}"] = d["group"][sel].astype(np.int64) if "group" in d.files else None
    if "group_label" in d.files:
        out["group_label"] = d["group_label"].astype(np.int64)
    return out


def check_graph(g: Graph, ref_vals: dict | None = None) -> None:
    """models gfxc must not compile silently. One line, exit 1 (ModelError):
    no operators; a graph input with a static batch > 1 (the generated code runs one sample per call; --batch gives
    several per frame); a tensor whose declared shape differs from the shape the reference computes for it (the C
    buffers are sized from the declared shapes)."""
    from .errors import ModelError
    if not g.ops:
        raise ModelError(f"{g.name}: the model has no operators")
    for op in g.ops:                          # left shifts >= 32 have no defined int32 result in TFLite
        for k in ("shift", "sh", "sh1", "sh2", "sho"):
            v = op.attrs.get(k)
            if v is not None and np.size(v) and int(np.max(v)) > 31:
                raise ModelError(f"{g.name}: {op.name}: requantisation multiplier >= 2^31 (left shift "
                                 f"{int(np.max(v))}): the output scale is too small for the input and weight scales")
    for n in g.inputs:
        sh = g.t(n).shape
        if len(sh) and sh[0] not in (1, -1):
            raise ModelError(f"{g.name}: input '{n}' has a static batch of {sh[0]} (shape {list(sh)}); gfxc compiles "
                             f"batch-1 models (export with batch 1; --batch N runs N inputs per frame)")
    for n, v in (ref_vals or {}).items():
        t = g.tensors.get(n)
        if t is None or t.is_const or v is None or not hasattr(v, "shape"):
            continue
        if tuple(v.shape[1:]) != tuple(t.shape[1:]):
            raise ModelError(f"{g.name}: tensor '{n}' is declared {list(t.shape)} but its producer computes "
                             f"[N, {', '.join(map(str, v.shape[1:]))}]: inconsistent model")


class CalibrationError(CompileError):
    """The calibration data cannot back an accuracy check (unreadable, wrong shape, too small, constant, labels at
    chance); one line, exit 1."""


def _input_lsb(g: Graph, n: str) -> float | None:
    """One quantisation step of graph input n in its own units: 1 for an integer input, the scale of the QUANTIZE that
    reads a float input; None when unknown."""
    if not g.t(n).dtype.startswith("float"):
        return 1.0
    q = next((op for op in g.ops if op.type == "QUANTIZE" and op.inputs and op.inputs[0] == n), None)
    s = None if q is None or g.t(q.outputs[0]).quant is None else np.asarray(g.t(q.outputs[0]).quant.s).reshape(-1)
    return float(s[0]) if s is not None and s.size == 1 and s[0] > 0 else None


def _distinct_samples(xs: list) -> int:
    """Number of distinct samples (all graph inputs of a sample together) of a calibration set."""
    n = len(xs[0])
    rows = np.concatenate([np.ascontiguousarray(a).reshape(n, -1).view(np.uint8) for a in xs], axis=1)
    return int(len(np.unique(rows, axis=0)))


def check_calibration(oracle: "Oracle", info: dict, quality: str, allow_weak: bool = False) -> None:
    """Sanity of the best-effort calibration data before any verdict is
    drawn from it. A user set, labelled or not (agreement and fidelity checks rest on it as much as the accuracy check):
    needs >= CALIB_MIN_SAMPLES distinct samples, must not be constant (every sample identical) or near-constant (no
    element varies by more than CALIB_NEAR_CONST_LSB across the set: one input plus noise). Labelled sets: labels
    must be class indices and the CPU path's accuracy on them above chance (100 / classes + max(2 pt, two binomial
    standard errors)) - else the 'accuracy within the budget' verdict is vacuous (audit: wrong labels gave 'calib acc
    0.0 % (CPU 0.0 %)' and accepted an 8/9-GPU plan). A set that passes but is weak (duplicates, too few samples to
    bound the loss on new inputs within the budget, one class only) gets info['weak'] reasons: the criterion text and
    a warning say so. allow_weak (--allow-weak-calib): the size / constant / distinct guards become weak reasons too."""
    if quality != "bounded":
        return
    kind, n = info.get("kind"), n_samples(oracle.x)
    xs = list(oracle.x) if isinstance(oracle.x, (list, tuple)) else [oracle.x]
    weak = []

    def guard(msg: str):
        if not allow_weak:
            raise CalibrationError(msg)
        weak.append(msg + " (allowed: --allow-weak-calib)")
    if str(info.get("data", "")).startswith("user:"):
        lsb = [_input_lsb(oracle.g, nm) for nm in oracle.g.inputs]
        spread = max((float(np.ptp(np.asarray(a, np.float64), axis=0).max()) / u for a, u in zip(xs, lsb) if u),
                     default=None)
        nd = _distinct_samples(xs)
        if n < CALIB_MIN_SAMPLES:
            guard(f"calibration set has {n} sample(s); the bounded-mode accuracy check needs at least "
                  f"{CALIB_MIN_SAMPLES}")
        elif nd == 1:
            guard(f"calibration set is constant: all {n} samples are identical, so it cannot show how a plan changes "
                  f"the outputs")
        elif spread is not None and spread <= CALIB_NEAR_CONST_LSB:
            guard(f"calibration set is near-constant: no input element varies by more than {spread:g} LSB across its "
                  f"{n} samples, so it cannot show how a plan changes the outputs")
        elif nd < CALIB_MIN_SAMPLES:
            guard(f"calibration set has {nd} distinct samples among {n} ({n - nd} duplicates); the bounded-mode "
                  f"accuracy check needs at least {CALIB_MIN_SAMPLES} distinct")
        if nd < n:
            weak.append(f"{n - nd} of {n} samples are duplicates (the check rests on {nd} distinct inputs)")
        b = (agree_budget(info, oracle.budget) if kind == "agree" else oracle.budget) \
            if kind in ("agree", "labelled") else 1.0
        need = math.ceil(300.0 / max(b, 0.1))
        if nd < need:
            what = (f"agrees with the CPU path on all of them can disagree on up to {300.0 / nd:.1f} % of new "
                    f"inputs (95 % upper bound, rule of three), more than the {b:g} pt budget"
                    if kind in ("agree", "labelled") and not info.get("_heads") else
                    f"passes every output's rule on all of them can fail it on up to {300.0 / nd:.1f} % "
                    if info.get("_heads") else                     # per-output rules
                    f"stays within {FIDELITY_MAX_LSB} LSB on all of them can exceed it on up to {300.0 / nd:.1f} % "
                    f"of new inputs (95 % upper bound, rule of three)")
            weak.append(f"only {nd} distinct samples: even a plan that {what}; >= {need} samples bound it")
        if oracle.simple and kind in ("agree", "labelled"):
            k_ref = len(np.unique(oracle.ref_pred))
            if k_ref < 2:
                weak.append("the CPU path predicts one class on every sample: changes between other classes are "
                            "not seen")
    lab = info.get("_label")
    if kind in ("top1", "labelled") and lab is not None and oracle.simple:
        k = int(np.prod(oracle.store.meta[oracle.out_names[0]][0], dtype=np.int64))
        k = 2 if k == 1 and oracle.bin_thr is not None else k        # one sigmoid / logit value: binary labels 0 / 1
        if lab.min() < 0 or lab.max() >= k:
            raise CalibrationError(f"calibration labels must be class indices 0..{k - 1} (found {int(lab.min())}.."
                                   f"{int(lab.max())})")
        acc = float((oracle.ref_pred == lab).mean() * 100)
        p = 1.0 / k
        thr = 100 * p + max(2.0, 200 * float(np.sqrt(p * (1 - p) / n)))
        if acc <= thr:
            raise CalibrationError(f"the CPU-only program scores {acc:.1f} % on the labelled calibration set, at "
                                   f"chance level ({100 * p:.1f} % for {k} classes; needs > {thr:.1f} %): wrong labels "
                                   f"or inputs not preprocessed as the model expects")
        if kind == "labelled" and len(np.unique(lab)) < 2:
            weak.append(f"the labels cover one of {k} classes")
    if weak:
        info["weak"] = weak


class MissingCalibrationError(CompileError):
    """Best-effort compile of a model whose real calibration set is listed in zoo/calib/manifest.yaml but is not on
    this machine (v2 plan D3: never fall back to random inputs silently)."""


RANDOM_WARNING = ("bounded-mode plans NOT checked on real data: the accuracy check used random inputs ({why}), which "
                  "is a weak check (plans that pass it can lose several accuracy points on real inputs); give real "
                  "data with --calib data.npz")


def calibration_set(g: Graph, model, calib=None, quality: str = "bounded", n_random: int = 28, seed: int = 0,
                    allow_random: bool = False):
    """Calibration inputs of the accuracy check and the description of the data and criterion used.

    calib: None / "auto" -> best-effort: the model's real set (zoo/calib/manifest.yaml) when it exists on this
    machine, its calibration split; exact mode and models without a real set: the zoo reference inputs + n_random
    random inputs (calibration()). "real" requires the real set; "random" forces the random inputs; an npz path or
    arrays are used as given ('label' in the npz -> accuracy criterion).
    A best-effort "auto" compile whose real set is listed but not on this machine raises MissingCalibrationError
    unless allow_random (then: random inputs, with the warning in info).
    -> (x, x_test or None, info); info: data, set, path, kind, n, n_test, real_data, warning (best-effort on random
    inputs), criterion text and the per-split labels / groups the metrics need (under '_' keys, not serialised)."""
    name = g.name if isinstance(model, Graph) or str(model) in _zoo_graphs() else Path(str(model)).stem
    if calib is None or (isinstance(calib, str) and calib in ("auto", "real", "random")):
        mode = "auto" if calib is None else calib
        rs = None
        if mode == "real" or (mode == "auto" and quality == "bounded"):
            rs = load_real_set(name, g)
            if rs is not None and rs.get("missing"):
                where = ", ".join(str(d) for d in calib_dirs())
                if mode == "real":
                    raise MissingCalibrationError(f"real calibration set '{rs['set']}' ({rs['entry']['file']}) for "
                                                  f"{name} not found in {where}")
                if not allow_random:
                    raise MissingCalibrationError(
                        f"real calibration set '{rs['set']}' for {name} is not on this machine (looked for "
                        f"{rs['entry']['file']} in {where}). Bounded-mode plans are accuracy-checked on it. Fix: set "
                        f"GFXC_CALIB_DIR to the folder holding {rs['entry']['file']}, or pass --calib <file.npz>, or "
                        f"accept a weak check on random inputs with --allow-random-calib")
                rs = None
            if rs is None and mode == "real":
                raise CompileError(f"no real calibration set for {name} (zoo/calib/manifest.yaml)")
        if rs is not None:
            e = rs["entry"]
            info = {"data": f"real:{rs['set']}", "set": rs["set"], "path": rs["path"], "kind": rs["kind"],
                    "real_data": True,
                    "n": n_samples(rs["calib"]), "n_test": n_samples(rs["test"]),
                    "source": e.get("source"), "licence": e.get("licence"), "preprocessing": e.get("preprocessing"),
                    "_label": rs["label_calib"], "_label_test": rs["label_test"], "_group": rs["group_calib"],
                    "_group_test": rs["group_test"], "_group_label": rs["group_label"],
                    "min_agree_pct": MIN_AGREE_PCT}
            if rs["kind"] == "auc":
                info["n_clips"] = int(len(np.unique(rs["group_calib"])))
                info["n_clips_test"] = int(len(np.unique(rs["group_test"])))
            return rs["calib"], rs["test"], info
        x = calibration(g, model, None, n_random, seed)
        hit = real_set_entry(name)
        why = ("exact mode: bit-exactness check" if quality == "exact" and mode == "auto" else
               "requested" if mode == "random" else
               f"real set {hit[0]} not on this machine, random allowed" if hit else "no real set for this model")
        info = {"data": "random", "kind": "random", "n": n_samples(x), "n_test": 0, "n_random": n_random, "why": why,
                "real_data": False}
        if quality == "bounded":
            info["warning"] = RANDOM_WARNING.format(why=why)
        return x, None, info
    x = calibration(g, model, calib, n_random, seed)
    labels = None
    if isinstance(calib, (str, Path)) and "label" in np.load(calib).files:
        labels = np.load(calib)["label"].reshape(-1)
        if len(labels) != n_samples(x):
            raise CalibrationError(f"--calib {calib}: {len(labels)} labels for {n_samples(x)} inputs")
        if labels.dtype.kind == "f" and not np.array_equal(labels, np.round(labels)):
            raise CalibrationError(f"--calib {calib}: labels must be integer class indices")
        labels = labels.astype(np.int64)
    info = {"data": f"user:{calib}" if isinstance(calib, (str, Path)) else "user:arrays", "n": n_samples(x),
            "n_test": 0, "real_data": True, "_label": labels, "min_agree_pct": MIN_AGREE_PCT}
    if labels is not None and label_output(g):
        info["kind"] = "labelled"
    elif labels is not None:              #: say that the labels are not what is applied
        info["kind"] = "fidelity"
        info["_label"] = None
        info["why"] = ("labels given but unused: the output is not one class-score vector (dequantized through "
                       "shape-only ops at most), so top-1 accuracy is undefined")
    elif classifier_output(g):
        info["kind"] = "agree"              # (M18): unlabelled real inputs honour --acc-budget as agreement
    else:
        info["kind"] = "fidelity"           # no top-1 to compare: --acc-budget cannot apply (criterion says so)
        info["why"] = "unlabelled data and the output is not a single class-score vector: --acc-budget does not apply"
    return x, None, info


def classifier_output(g: Graph) -> bool:
    """One integer graph output with more than one element per sample (a class-score vector: top-1 is defined)."""
    if len(g.outputs) != 1:
        return False
    t = g.t(g.outputs[0])
    return not t.dtype.startswith("float") and int(np.prod(t.shape[1:])) > 1


def label_output(g: Graph) -> bool:
    """Labels can score this graph: one output whose compared tensor (score_tensor: the output, or the integer
    tensor a float output was dequantized from through shape-only ops) has more than one element per sample."""
    if len(g.outputs) != 1:
        return False
    n = score_tensor(g, g.outputs[0])
    return n is not None and int(np.prod(g.t(n).shape[1:])) > 1


def _zoo_graphs():
    from . import zoo
    return zoo.ZOO


def _auc_pct(scores: np.ndarray, labels: np.ndarray) -> float:
    """ROC AUC in % (Mann-Whitney U with average ranks for ties); labels 1 = anomaly (higher score)."""
    from scipy.stats import rankdata
    r = rankdata(scores)
    pos = labels == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) * 100) if n1 and n0 else float("nan")


def _deq(g: Graph, n: str, a) -> np.ndarray:
    q = g.t(n).quant
    a = np.asarray(a, np.float64)
    return a if q is None or g.t(n).dtype.startswith("float") else (a - float(q.zp)) * float(q.s)


def real_metrics(g: Graph, x, y, r, info: dict, scales=None, names=None) -> dict:
    """Plan output y vs CPU reference r on inputs x, scored as info['kind'] needs (top1 / auc / agree / fidelity;
    labels and groups from info, keys 'label' / 'group' / 'group_label' or the '_'-prefixed calibration ones).
    names: the tensors y / r hold (Oracle.out_names; default the graph outputs).
    computed as stats_metrics(sample_stats(...)), the per-sample statistics the streaming Oracle accumulates
    batch by batch, so both give the same dict."""
    lab = info.get("label", info.get("_label"))
    grp = info.get("group", info.get("_group"))
    return stats_metrics(g, sample_stats(g, x, y, r, info, scales, names, labels=lab, groups=grp), info, names)


def sample_stats(g: Graph, x, y, r, info: dict, scales=None, names=None, labels=None, groups=None) -> dict:
    """per-sample statistics of plan outputs y vs the CPU reference r on inputs x (rows = samples), from which
    stats_metrics computes real_metrics' dict for any set of samples (stats of batches concatenated in sample order).
    Keys (arrays [n]): size, sum_abs, max_abs (|error| in LSB), eq (bit-exact; outputs compared as several tensors),
    pred_y / pred_r (top-1 class or binary decision, where real_metrics reports top-1), label, sse (squared error,
    fidelity / auc), err_y / err_r + group (auc: per-sample reconstruction error), and "h:<head>|<stat>" from
    gfxc.heads.sample_stats (per-output rules). Integer sums are exact, so metrics equal the one-pass ones."""
    names = names or g.outputs
    kind = info.get("kind")
    st: dict = {}
    if isinstance(y, (list, tuple)) or scales is not None:
        ys, rs = (list(y), list(r)) if isinstance(y, (list, tuple)) else ([y], [r])
        sc = scales or [1.0] * len(ys)
        n = len(ys[0])
        eq = np.ones(n, bool)
        tot, mx, size = np.zeros(n), np.zeros(n), 0
        for a, b, s_ in zip(ys, rs, sc):
            a, b = np.asarray(a), np.asarray(b)
            av = a.view(np.uint8) if a.dtype.kind == "f" else a
            bv = b.view(np.uint8) if b.dtype.kind == "f" else b
            eq &= (av.reshape(n, -1) == bv.reshape(n, -1)).all(1)
            d = np.rint(np.abs(np.asarray(a, np.float64).reshape(n, -1) - np.asarray(b, np.float64).reshape(n, -1))
                        / s_)
            tot += d.sum(1)
            if d.shape[1]:
                mx = np.maximum(mx, d.max(1))
            size += d.shape[1]
        st.update(size=np.full(n, size, np.int64), sum_abs=tot, max_abs=mx, eq=eq)
        if len(ys) == 1 and ys[0].reshape(n, -1).shape[1] > 1 and not ys[0].dtype.kind == "f":
            st["pred_y"] = ys[0].reshape(n, -1).astype(np.int64).argmax(1)
            st["pred_r"] = rs[0].reshape(n, -1).astype(np.int64).argmax(1)
    else:
        n = len(y)
        thr = binary_threshold(g, names[0]) if len(names) == 1 else None
        y2, r2 = y.reshape(n, -1).astype(np.int64), r.reshape(n, -1).astype(np.int64)
        d = np.abs(y2 - r2)
        st.update(size=np.full(n, d.shape[1], np.int64), sum_abs=d.sum(1),
                  max_abs=d.max(1) if d.shape[1] else np.zeros(n, np.int64))
        if y2.shape[1] > 1 or thr is not None:
            st["pred_y"], st["pred_r"] = class_pred(y2, n, thr), class_pred(r2, n, thr)
            if labels is not None and kind in ("top1", "labelled"):
                st["label"] = np.asarray(labels).reshape(-1)
    if kind in ("fidelity", "auc"):
        ys, rs = (list(y), list(r)) if isinstance(y, (list, tuple)) else ([y], [r])
        sc = scales or [1.0] * len(ys)
        sse = np.zeros(n)
        for a, b, s_ in zip(ys, rs, sc):
            dd = (np.asarray(a, np.float64) - np.asarray(b, np.float64)).reshape(n, -1) / s_
            sse += (dd ** 2).sum(1)
        st["sse"] = sse
    if kind == "auc":
        xin = _deq(g, g.inputs[0], x).reshape(n, -1)
        for key, out in (("err_y", y), ("err_r", r)):
            st[key] = ((_deq(g, names[0], out).reshape(n, -1) - xin) ** 2).mean(1)
        st["group"] = np.asarray(groups).reshape(-1)
    if info.get("_heads"):                    # per-output criteria (gfxc.heads) on unlabelled data
        st.update({"h:" + k: v for k, v in H.sample_stats(g, info["_heads"], y, r).items()})
    return st


def stats_take(st: dict, idx) -> dict:
    """Rows idx of per-sample statistics."""
    return {k: v[idx] for k, v in st.items()}


def stats_concat(parts: list[dict]) -> dict:
    """Per-sample statistics of several batches, rows in the order given."""
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]} if parts else {}


def stats_metrics(g: Graph, st: dict, info: dict, names=None) -> dict:
    """real_metrics' dict from sample_stats of a set of samples. Rows must be in sample order for the two
    order-dependent float metrics (auc group means, detection mean IoU); every other metric is an exact sum / count /
    extreme. Labels / groups are the rows' own ('label' / 'group' keys)."""
    n = len(st["size"])
    size = int(np.sum(st["size"]))
    S = st["sum_abs"]
    tot = float(np.sum(S)) if S.dtype.kind == "f" else float(int(np.sum(S)))
    bit_exact = bool(np.all(st["eq"])) if "eq" in st else bool(np.all(st["max_abs"] == 0))
    a = {"n": int(n), "bit_exact": bit_exact, "max_abs_lsb": int(np.max(st["max_abs"])),
         "mean_abs_lsb": tot / size}
    if "pred_y" in st:
        py, pr = st["pred_y"], st["pred_r"]
        a["top1_agree_pct"] = float(np.count_nonzero(py == pr)) / n * 100
        if "label" in st:
            lab = st["label"]
            a["acc_pct"] = float(np.count_nonzero(py == lab)) / n * 100
            a["acc_ref_pct"] = float(np.count_nonzero(pr == lab)) / n * 100
    kind = info.get("kind")
    if kind == "auc":
        grp = st["group"]
        gl = info.get("group_label", info.get("_group_label"))
        ids = np.unique(grp)
        for key, err in (("auc_pct", st["err_y"]), ("auc_ref_pct", st["err_r"])):
            sc = np.array([err[grp == k].mean() for k in ids])
            a[key] = _auc_pct(sc, gl[ids])
        a["n_clips"] = int(len(ids))
    if kind in ("fidelity", "auc"):
        mse = a["mean_sq_lsb"] = float(np.sum(st["sse"])) / max(size, 1)
        a["psnr_db"] = float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))
    if info.get("_heads"):
        a["heads"] = H.evaluate_stats(g, info["_heads"], {k[2:]: v for k, v in st.items() if k.startswith("h:")},
                                      info["_agree_min"])
    return a


def _mean_sq_lsb(y, r, scales=None) -> float:
    ys, rs = (list(y), list(r)) if isinstance(y, (list, tuple)) else ([y], [r])
    sc = scales or [1.0] * len(ys)
    tot, cnt = 0.0, 0
    for a, b, s in zip(ys, rs, sc):
        d = (np.asarray(a, np.float64) - np.asarray(b, np.float64)) / s
        tot += float((d ** 2).sum())
        cnt += d.size
    return tot / max(cnt, 1)


def agree_budget(info: dict, budget: float) -> float:
    """Top-1 disagreement allowed (% of samples): the budget, except on random inputs (RANDOM_MAX_DISAGREE_PCT)."""
    return RANDOM_MAX_DISAGREE_PCT if info.get("kind") == "random" else budget


def agree_floor(info: dict) -> float:
    """top-1 agreement floor (%) with the CPU path that labelled accuracy criteria add to the signed budget
    (a plan can trade wins for losses within the budget yet change many predictions); 0 = none. Agreement-checked
    kinds already bound agreement by the budget; AUC / fidelity outputs have no top-1."""
    return float(info.get("min_agree_pct") or 0.0) if info.get("kind") in ("top1", "labelled") else 0.0


def criterion_text(info: dict, budget: float) -> str:
    if info.get("_heads"):                    # one clause per graph output
        t = H.text(info["_heads"], info["_agree_min"])
        if info.get("weak"):
            t += " [WEAK CHECK: " + "; ".join(info["weak"]) + "]"
        return t
    t = CRITERIA[info["kind"]].format(b=budget, a=100 - agree_budget(info, budget))
    f = agree_floor(info)
    t += f", and top-1 agreement with the CPU path >= {f:g} %" if f > 0 else ""
    if info.get("weak"):                      #: a check that cannot bound the loss says so
        t += " [WEAK CHECK: " + "; ".join(info["weak"]) + "]"
    if info.get("untraced_outputs"):          #: what accept() then applies
        t = (f"outputs bit-exact with the CPU path on every calibration input (float output(s) "
             f"{', '.join(info['untraced_outputs'])} not dequantized from an integer tensor through shape-only ops: "
             f"no LSB to bound an error in)")
    return t


def accept(a: dict, info: dict, budget: float) -> bool:
    """best-effort budget on the calibration-split metrics `a` (real_metrics) for the data kind in info."""
    kind, eps = info.get("kind"), 1e-9
    if info.get("untraced_outputs") and not a.get("bit_exact"):
        return False                     # a float output with no LSB (score_tensor): bit-exact plans only
    if info.get("_heads") and "heads" in a:
        return bool(a["heads"]["pass"])  # every output passes its own kind's rule
    if kind in ("top1", "labelled") and "acc_pct" in a:
        f = agree_floor(info)
        if f > 0 and a.get("top1_agree_pct") is not None and a["top1_agree_pct"] < f - eps:
            return False
        return a["acc_ref_pct"] - a["acc_pct"] <= budget + eps
    if kind == "auc":
        return a["auc_ref_pct"] - a["auc_pct"] <= budget + eps
    if kind == "fidelity":
        return a["max_abs_lsb"] <= FIDELITY_MAX_LSB
    if "top1_agree_pct" in a:                                  # agree, random classifiers
        return 100.0 - a["top1_agree_pct"] <= agree_budget(info, budget) + eps
    return a["max_abs_lsb"] <= 1


SEARCH_ROUNDS = 4          # subset search: compile rounds with failed confirmations before the whole split
UNLABELLED_KINDS = ("random", "agree", "fidelity")   # data kinds judged per output (gfxc.heads)
ORACLE_MEMO_MB = float(os.environ.get("GFXC_ORACLE_MEMO_MB", 768))   # step-memo budget per oracle (0 = off)


class StepMemo:
    """LRU of step outputs for Oracle._run, bounded by the bytes of the arrays it holds."""

    def __init__(self, mb: float):
        from collections import OrderedDict
        self.cap = int(mb * 2 ** 20)
        self.d: OrderedDict = OrderedDict()
        self.bytes = self.peak = 0

    def get(self, k):
        v = self.d.get(k)
        if v is not None:
            self.d.move_to_end(k)
            return v[0]
        return None

    def put(self, k, v, nbytes: int):
        if self.cap <= 0 or nbytes > self.cap:
            return
        if v[0] is not None:
            v[0].flags.writeable = False                   # shared by later runs: in-place writes must fail loudly
        self.d[k] = (v, nbytes)
        self.bytes += nbytes
        while self.bytes > self.cap:
            _, (_, b) = self.d.popitem(last=False)
            self.bytes -= b
        self.peak = max(self.peak, self.bytes)


class Batch(NamedTuple):
    """One batch of a streamed plan simulation (Oracle.stream): the sample indices of the split it covers (in the
    order simulated), their per-sample statistics (sample_stats: rows = idx) and the weakest simulator status."""
    idx: np.ndarray
    stats: dict
    status: str


ORACLE_WORKERS = os.environ.get("GFXC_ORACLE_WORKERS", "auto")   # simulation workers (auto = min(6, CPUs))
PAR_MB = float(os.environ.get("GFXC_PAR_MB", 1280))               # memory of the simulation workers together
WS_BYTES_PER_ELEM = 160          # bytes a simulation holds per element of the largest tensor (D/AVE LUT: ~140)
WORKER_BASE_MB = 128             # a forked worker's own pages (copy-on-write copies of touched objects)


def par_plan(g: Graph, n: int) -> tuple[int, int]:
    """(workers, samples per piece) for simulating n samples of graph g in forked workers within PAR_MB.
    One worker inside a daemonic process (a multiprocessing Pool worker such as eval_zoo / zoosweep jobs), on
    non-fork platforms, or with GFXC_ORACLE_WORKERS=1."""
    import multiprocessing as mp
    if mp.current_process().daemon or not hasattr(os, "fork"):
        return 1, n
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:
        cpus = os.cpu_count() or 1
    w = min(6, cpus) if ORACLE_WORKERS == "auto" else int(ORACLE_WORKERS)
    per = max(1, sample_elems(g) * WS_BYTES_PER_ELEM)
    base = WORKER_BASE_MB * 2 ** 20
    w = max(1, min(w, int(PAR_MB * 2 ** 20 // (base + per))))
    if w <= 1 or n < 2:
        return 1, n
    piece = max(1, min(-(-n // w), int((PAR_MB * 2 ** 20 / w - base) // per)))
    return w, piece


_FORK = None


def _fork_run(i):
    fn, tasks = _FORK
    return fn(tasks[i])


def fork_map(fn, tasks: list, workers: int, consume) -> None:
    """consume(i, fn(tasks[i])) for every task, in task order, fn run in `workers` forked processes (they share the
    parent's memory copy-on-write: reference store, step memo). Results are pickled back."""
    global _FORK
    import multiprocessing as mp
    import warnings
    _FORK = (fn, tasks)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)          # fork with threads: workers run numpy only
            with mp.get_context("fork").Pool(min(workers, len(tasks))) as pool:
                for i, res in enumerate(pool.imap(_fork_run, range(len(tasks)))):
                    consume(i, res)
    finally:
        _FORK = None


def _split_pieces(pieces: list, piece: int) -> list:
    """Cut (selection, tag) pieces into pieces of at most `piece` samples."""
    out = []
    for sub, t in pieces:
        if isinstance(sub, slice):
            for a in range(sub.start, sub.stop, piece):
                out.append((slice(a, min(sub.stop, a + piece)), None))
        else:
            for j in range(0, len(sub), piece):
                out.append((sub[j:j + piece], (t, "p", j)))
    return out


MEMO_BLOCK = 32                  # samples per RowMemo block
_LIBC = []


def malloc_trim() -> None:
    """Hand freed heap pages back to the OS (glibc): the oracle frees many simulation temporaries per check."""
    if not _LIBC:
        try:
            import ctypes
            _LIBC.append(ctypes.CDLL("libc.so.6").malloc_trim)
        except (OSError, AttributeError):
            _LIBC.append(None)
    if _LIBC[0] is not None:
        _LIBC[0](0)


class RowMemo:
    """LRU of step outputs per sample: (key, split, sample index) -> (row, or None when equal to the reference;
    simulator status). Rows live in blocks of MEMO_BLOCK consecutive samples per (key, split) (one array each, so few
    objects and allocations), evicted whole, least recently used first, within `mb` MB. Keyed by sample rather than by
    sample selection, so chunked checks, the final simulate, later re-checks and screen_variants' first-step outputs
    share entries."""

    def __init__(self, mb: float):
        from collections import OrderedDict
        self.cap = int(mb * 2 ** 20)
        self.d: OrderedDict = OrderedDict()             # (k, split, block) -> [data or None, present, same, status, nb]
        self.bytes = self.peak = 0

    def get_rows(self, k, split, idx) -> list:
        out = []
        d, B = self.d, MEMO_BLOCK
        last = None
        for i in idx:
            bk = (k, split, i // B)
            blk = d.get(bk)
            j = i % B
            if blk is None or not blk[1][j]:
                out.append(None)
                continue
            if bk != last:
                d.move_to_end(bk)
                last = bk
            out.append((None if blk[2][j] else blk[0][j], blk[3][j]))
        return out

    def put_rows(self, k, split, idx, y, same, st) -> None:
        if self.cap <= 0:
            return
        B = MEMO_BLOCK
        if self.record is not None and self.rec_bytes < self.rec_cap:
            self.record.append((k, split, list(idx), np.array(y), np.asarray(same).copy(), st))
            self.rec_bytes += y.nbytes
        if self.record is not None:
            return                       # a forked worker: the parent keeps the rows (its pieces never share samples)
        for j, i in enumerate(idx):
            bk = (k, split, i // B)
            blk = self.d.get(bk)
            if blk is None:
                blk = [None, np.zeros(B, bool), np.zeros(B, bool), [None] * B, 1024]
                self.d[bk] = blk
                self.bytes += blk[4]
            r = i % B
            if not same[j]:
                if blk[0] is None:
                    blk[0] = np.empty((B,) + y.shape[1:], y.dtype)
                    blk[4] += blk[0].nbytes
                    self.bytes += blk[0].nbytes
                    if blk[4] > self.cap:              # one block larger than the memo: keep nothing
                        self.bytes -= blk[4]
                        del self.d[bk]
                        continue
                blk[0][r] = y[j]
            blk[1][r], blk[2][r], blk[3][r] = True, bool(same[j]), st
        while self.bytes > self.cap and self.d:
            _, b = self.d.popitem(last=False)
            self.bytes -= b[4]
        self.peak = max(self.peak, self.bytes)

    record = None                                   # list: a forked worker records its new rows for the parent
    rec_bytes = rec_cap = 0

    def put_entries(self, entries) -> None:
        """Rows recorded by a worker: (key, split, sample indices, outputs, same flags, status) per put_rows call."""
        for k, split, ids, y, same, st in entries:
            self.put_rows(k, split, ids, y, same, st)


class Oracle:
    """The best-effort accuracy check on one calibration set: check(problem, plan) -> bool, simulate(choice
    names) -> calibration metrics (cached), test(choice names) -> metrics on the held-out test split (None without
    one). Unpacks as (check, simulate) for gfxc.baselines callers.

    Streaming: the CPU reference of each split is a RefStore (batches in RAM up to GFXC_REF_RAM_MB, the rest
    spilled to disk), plans are simulated batch by batch (stream()) and only per-sample statistics are kept
    (sample_stats; metrics via stats_metrics), so memory does not grow with the activations x set size. Metrics and
    verdicts equal the whole-set computation (tests/test_t0128_stream.py).

    Two exact shortcuts (verdicts and metrics equal run_plan on the whole set, tests/test_calib_real.py):
    * reference reuse: a CPU step whose inputs all equal the CPU reference produces the reference output, so only
      steps downstream of a GPU step are simulated (the rest is read from the reference run);
    * certain rejection: check() simulates the set in chunks and stops as soon as no outcome of the remaining samples
      can meet the budget (accuracy: net losses so far minus the remaining samples the CPU path gets wrong already
      exceed the budget; agreement: disagreements exceed it; fidelity: a sample exceeds the LSB bound). AUC has no
      early stop."""

    CHUNKS = 4

    def __init__(self, g: Graph, steps, bd, x, info: dict, strict: bool, budget: float = ACC_BUDGET_PTS, x_test=None,
                 memo_mb: float | None = None, ref_vals: dict | None = None, output_kinds=None, out_tol=None,
                 ref_store: RefStore | None = None, seq=None, out_criteria: str = "strict"):
        self.g, self.steps, self.bd, self.x, self.info, self.strict = g, steps, bd, x, info, strict
        self.budget, self.x_test = budget, x_test
        #: outputs are compared as the integer tensors they come from (score_tensor), so
        # errors are integer LSB; a float output with no shape-only chain to a DEQUANTIZE is compared bit for bit
        traced = [score_tensor(g, n, steps) for n in g.outputs]
        self.out_names = [t or n for t, n in zip(traced, g.outputs)]
        self.untraced = [n for t, n in zip(traced, g.outputs) if t is None]
        if self.untraced:
            info["untraced_outputs"] = list(self.untraced)
        self.simple = len(self.out_names) == 1 and not g.t(self.out_names[0]).dtype.startswith("float")
        # unlabelled best-effort checks judge every output by its kind (gfxc.heads); None keeps the
        # earlier rule (one output of the kind that rule assumed, no --output-kind / --out-tol): same plans
        self.heads = None
        if not strict and info.get("kind") in UNLABELLED_KINDS:
            try:
                self.heads = H.build(g, self.out_names, classifier_output(g), output_kinds, out_tol,
                                     mode=out_criteria)
            except H.HeadSpecError as e:
                raise CompileError(str(e)) from None
        if self.heads:
            info["_heads"] = self.heads
            info["_agree_min"] = 100.0 - agree_budget(info, budget)
            info["outputs"] = [h.public(info["_agree_min"]) for h in self.heads]
            info["out_criteria"] = out_criteria          # relaxed (default) | strict
        self.scales = None if self.simple else [1.0] * len(self.out_names)
        if ref_store is None:
            ref_store = RefStore(g, None, vals=ref_vals) if ref_vals is not None else RefStore(g, x)
        self.store = ref_store
        self._store_test = None
        self.bin_thr = binary_threshold(g, self.out_names[0]) if self.simple else None
        self.cache: dict[tuple, dict] = {}
        self.cache_test: dict[tuple, dict] = {}
        self.verdicts: dict[tuple, bool] = {}
        self.n_early = 0                                   # check() calls decided before the whole set ran
        self._kid: dict = {}                               # interned tensor names of the step memo (_run)
        self._kinv: dict = {}                              # id -> interned name (_intern)
        self._ksig: dict = {}                              # id -> structural signature (_sig)
        self._progs: dict = {}                             # lowered recipe programs (gfxc.lower.run_recipe)
        self.memo = RowMemo(ORACLE_MEMO_MB if memo_mb is None else memo_mb)
        self.memo_hits = 0
        n = n_samples(x)
        # per-sample class prediction of the CPU path (one class-score output): check order, certain rejection and
        # check_calibration read it instead of the reference output
        self.ref_pred = None
        if self.simple:
            self.ref_pred = np.concatenate([class_pred(self.store.rows(self.out_names[0], slice(a, b)), b - a,
                                                       self.bin_thr) for a, b in self.store.bounds])
        # check() order of the samples: accuracy criteria simulate the samples the CPU path gets wrong first;
        # once they are done no later sample can be a win, so certain rejection needs only net losses > budget.
        # Verdicts and metrics do not depend on the order (statistics are put back in sample order).
        self.order = np.arange(n)
        lab = info.get("_label")
        if info.get("kind") in ("top1", "labelled") and lab is not None and self.simple:
            ok = self.ref_pred == lab
            self.order = np.concatenate([np.flatnonzero(~ok), np.flatnonzero(ok)])
        self.criterion = criterion_text(info, budget)
        # sequential acceptance (gfxc.seqtest; None = the v1.4 check). Best-effort only: exact mode accepts
        # bit-exact plans, which no statistic changes.
        self.seq = None if strict else seq
        self.seq_stats = {"checks": 0, "samples": 0, "early_rejects": 0, "early_samples_saved": 0, "bound_rejects": 0}
        self.seq_log: list[dict] = []
        self._seq_full: dict = {}
        self.confirmed: dict = {}                          # subset search: inexact-variant set -> whole-split verdict
        self.sub_verdicts: dict = {}                       # subset search: plan -> verdict on the search subset
        if self.seq is not None:
            from . import seqtest as Q
            lab = info.get("_label") if info.get("kind") in ("top1", "labelled") else None
            self.seq_order = Q.order(n, lab, self.seq.seed)

    # ------------------------------------------------------------------ reference access (compatibility)
    @property
    def ref_vals(self) -> RefStore:
        """The calibration split's reference (RefStore; as a Mapping it materialises whole tensors)."""
        return self.store

    @property
    def ref_out(self):
        """The CPU reference output(s) of the whole calibration split, materialised (tests, small sets)."""
        return self._outs(self.store)

    def _outs(self, vals):
        return vals[self.out_names[0]] if self.simple else [vals[n] for n in self.out_names]

    def _split(self, split: str):
        """(RefStore, inputs, info for the metrics) of split 'calib' or 'test'."""
        if split == "calib":
            return self.store, self.x, self.info
        if self.x_test is None:
            raise ValueError("no held-out test split")
        if self._store_test is None:
            self._store_test = RefStore(self.g, self.x_test)
        i = self.info
        ti = {"kind": i["kind"], "label": i.get("_label_test"), "group": i.get("_group_test"),
              "group_label": i.get("_group_label"), "_heads": i.get("_heads"), "_agree_min": i.get("_agree_min")}
        return self._store_test, self.x_test, ti

    # ------------------------------------------------------------------ simulation
    def _pieces(self, store: RefStore, sl, tag):
        """Sub-selections of sl (slice or index array) of at most one store batch each: (selection, memo tag).
        Contiguous ranges are cut at the store's batch boundaries (same ranges, same memo entries)."""
        if isinstance(sl, slice):
            a, b, st = sl.indices(store.n)
            if st == 1:
                out = []
                while a < b:
                    e = min(b, (store.batch_of(a) + 1) * store.batch)
                    out.append((slice(a, e), None))
                    a = e
                return out
            sl = np.arange(store.n)[sl]
        idx = np.asarray(sl)
        return [(idx[j:j + store.batch], (tag, j)) for j in range(0, len(idx), store.batch)]

    def _run(self, names, ref_vals=None, sl=slice(None), tag=None):
        """run_plan(g, steps, names, bd, x[sl]) with reference reuse, batch by batch: (output(s) as compile compares
        them, weakest simulator status). ref_vals: a RefStore (default the calibration split's)."""
        from . import sim
        store = self.store if ref_vals is None else ref_vals
        if not isinstance(store, RefStore):
            store = RefStore(self.g, None, vals=store)
        ys, sts = [], []
        for sub, t in self._pieces(store, sl, tag):
            y, st = self._run1(names, store, sub, t)
            ys.append(y)
            sts.append(st)
        if not ys:
            raise ValueError("empty sample selection")
        y = ys[0] if len(ys) == 1 else (np.concatenate(ys) if self.simple else
                                        [np.concatenate([p[k] for p in ys]) for k in range(len(ys[0]))])
        return y, sim.worst_status(sts)

    def _run1(self, names, store: RefStore, sl, tag=None):
        """run_plan on the samples sl (one store batch at most) with reference reuse; ref values read from store.
        -> (output as compile compares it, weakest simulator status).

        Step memo (values identical to run_plan, tests/test_oracle_memo.py): a tensor is named by what made it,
        0 = the reference value, else the interned (step, variant, names of its inputs); a computed output equal to the
        reference on the whole selection is renamed 0 (exact variants, errors that vanish), so later CPU steps read the
        reference. Computed outputs and their simulator status are kept per sample (RowMemo) in an LRU of at
        most memo_mb MB, so candidates that share the upstream choices of a step, and every later selection of the
        same samples, reuse its output; only the samples missing from the memo are simulated."""
        from . import sim
        from .codegen.simexec import run_variant
        from .lower import engine_for
        from . import ops
        g = self.g
        eng = engine_for(self.bd, self.strict)
        status = ["measured"]
        vals, key, refs = {}, {}, {}
        split = id(store)
        idx = np.arange(store.n)[sl] if isinstance(sl, slice) else np.asarray(sl)
        ids = idx.tolist()

        def ref(n):
            if n not in refs:
                refs[n] = store.rows(n, sl)
            return refs[n]

        def get(n):
            return vals[n] if n in vals else ref(n)

        def sub(a, n, m):                                  # rows m of a per-sample value (constants whole)
            return a if a is None or m is None or g.t(n).is_const else a[m]
        for i, (s, ch) in enumerate(zip(self.steps, names)):
            v = next(v for v in s.variants if v.name == ch)
            cpu = v.impl == "cpu"
            ik = tuple(key.get(n, 0) for n in (s.op.inputs if cpu else s.ins) if n)
            if cpu and not any(ik):
                continue                                   # reference inputs -> reference output (read lazily)
            k = self._intern((i, ch, ik))
            hits = self.memo.get_rows(k, split, ids) if s.out in store else [None] * len(ids)
            miss = [j for j, h in enumerate(hits) if h is None]
            r = ref(s.out) if s.out in store else None
            if not miss:
                self.memo_hits += 1
                y, sts = None, {h[1] for h in hits}
            else:
                m = np.asarray(miss)
                mi = None if len(miss) == len(ids) else m          # every sample missing: the inputs as they are
                ins = s.op.inputs if cpu else s.ins
                if cpu:
                    ym, st = ops.get(s.op.type).ref(s.op, g, [sub(get(n), n, mi) if n else None for n in ins])[0], None
                else:
                    ym, st = run_variant(g, s, ch, self.bd, [sub(get(n), n, mi) for n in ins], eng, self.strict,
                                         self._progs)
                sts = {st}
                if ym is None or r is None or ym.dtype != r.dtype or ym.shape[1:] != r.shape[1:] \
                        or len(ym) != len(m):
                    if len(miss) != len(ids):              # no per-sample output: compute the whole selection
                        if cpu:
                            ym, st = ops.get(s.op.type).ref(s.op, g, [get(n) if n else None for n in ins])[0], None
                        else:
                            ym, st = run_variant(g, s, ch, self.bd, [get(n) for n in ins], eng, self.strict,
                                                 self._progs)
                        sts = {st}
                    same = (ym is not None and r is not None and ym.dtype == r.dtype and ym.shape == r.shape
                            and np.array_equal(ym, r))
                    if st is not None:
                        status.append(st)
                    if same:
                        continue
                    key[s.out] = k
                    vals[s.out] = ym
                    continue
                rm = r[m]
                same_rows = (ym.reshape(len(m), -1) == rm.reshape(len(m), -1)).all(1)
                self.memo.put_rows(k, split, [ids[j] for j in miss], ym, same_rows, st)
                if len(miss) == len(ids):
                    y = ym
                else:
                    y = np.array(r)
                    y[m] = ym
                    same_rows_all = np.ones(len(ids), bool)
                    same_rows_all[m] = same_rows
                    hit_j = [j for j, h in enumerate(hits) if h is not None]
                    for j in hit_j:
                        if hits[j][0] is not None:
                            y[j] = hits[j][0]
                    sts |= {hits[j][1] for j in hit_j}
            if y is None:                                  # every row from the memo
                y = np.array(r)
                for j, h in enumerate(hits):
                    if h[0] is not None:
                        y[j] = h[0]
            sts.discard(None)
            status.extend(sts)
            if np.array_equal(y, r):
                continue                                   # equal to the reference: later steps read the reference
            key[s.out] = k
            vals[s.out] = y
        ys = [get(n) for n in self.out_names]
        y = ys[0] if self.simple else ys
        return y, sim.worst_status(status)

    def deposit(self, i: int, ch: str, sl, y, st) -> None:
        """Put the output y (samples sl of the calibration split) of step i's variant ch on reference inputs into the
        step memo, as _run1 would have stored it (screen_variants)."""
        s = self.steps[i]
        if y is None or s.out not in self.store:
            return
        r = self.store.rows(s.out, sl)
        if y.dtype != r.dtype or y.shape != r.shape:
            return
        k = self._intern((i, ch, tuple(0 for n in s.ins if n)))
        ids = (np.arange(self.store.n)[sl] if isinstance(sl, slice) else np.asarray(sl)).tolist()
        same = (y.reshape(len(ids), -1) == r.reshape(len(ids), -1)).all(1)
        self.memo.put_rows(k, id(self.store), ids, y, same, st)

    def stream(self, names, split: str = "calib", sel=None, tag=None):
        """Simulate plan `names` on the samples sel of a split ('calib' / 'test'; sel: slice or index array, default
        all, in order) batch by batch. Yields Batch(idx, stats, status) per piece of at most one reference batch: the
        per-sample statistics of sample_stats (pred_y / pred_r / label, sum_abs / max_abs / size, sse, err_y / err_r,
        'h:<head>|...' per output rule), no outputs. A consumer may stop at any batch; the step memo stays valid and no
        plan cache is written (simulate / check / test do that). stats_metrics(g, stats_concat([...]), info) gives
        real_metrics' dict for the samples seen (rows in sample order)."""
        store, x, info = self._split(split)
        sel = slice(0, store.n) if sel is None else sel
        pieces = self._pieces(store, sel, tag)
        nsel = sum((p.stop - p.start) if isinstance(p, slice) else len(p) for p, _ in pieces)
        w, piece = par_plan(self.g, nsel)
        if w > 1:
            pieces = _split_pieces(pieces, piece)
        if w > 1 and len(pieces) > 1:                  # 2.4: pieces in forked workers, memo rows merged back
            out = []
            # the step keys every worker inherits at the fork: a pool worker runs several pieces, and the keys it
            # interned for an earlier piece are its own (the parent numbers them when it merges), so each piece's
            # result names all keys above this base, not only those new since the piece started (v1.4.1 fix)
            self._kid_fork = len(self._kid)
            fork_map(lambda p: self._batch_in_worker(names, store, x, info, p), pieces, w,
                     lambda i, res: out.append(self._merge_worker(res)))
            yield from out
            return
        for sub, t in pieces:
            yield self._batch(names, store, x, info, sub, t)

    def _batch(self, names, store, x, info, sub, t=None) -> Batch:
        lab = info.get("label", info.get("_label"))
        grp = info.get("group", info.get("_group"))
        y, st = self._run1(names, store, sub, t)
        idx = np.arange(store.n)[sub] if isinstance(sub, slice) else np.asarray(sub)
        r = self._outs(store.view(sub))
        xb = samples(x, sub) if self.info.get("kind") == "auc" else None
        return Batch(idx, sample_stats(self.g, xb, y, r, info, self.scales, self.out_names,
                                       labels=None if lab is None else lab[sub],
                                       groups=None if grp is None else grp[sub]), st)

    def _batch_in_worker(self, names, store, x, info, piece):
        """Forked worker: one piece's Batch, the step keys it interned and the memo rows it computed."""
        sub, t = piece
        k0 = self._kid_fork                        # keys shared with the parent (all pieces of this pool)
        h0 = self.memo_hits
        self.memo.record, self.memo.rec_bytes = [], 0
        self.memo.rec_cap = int(PAR_MB * 2 ** 20 // 4)
        b = self._batch(names, store, x, info, sub, t)
        new = sorted(((kid, key) for key, kid in self._kid.items() if kid > k0))
        rows = [(e[0], self._sig(e[0])) + tuple(e[1:]) for e in self.memo.record]     # each row names its step
        return b, new, rows, self.memo_hits - h0

    _kid_fork = 0

    def _intern(self, key: tuple) -> int:
        """Id of a step-memo tensor name (step index, variant name, ids of its inputs; 0 = the reference value)."""
        k = self._kid.get(key)
        if k is None:
            k = self._kid[key] = len(self._kid) + 1
            self._kinv[k] = key
        return k

    def _sig(self, k: int) -> int:
        """Structural signature of interned tensor k: a hash of (step, variant, signatures of its inputs), the same in
        every process whatever the numbering (forked workers share the hash seed)."""
        v = self._ksig.get(k)
        if v is None:
            i, ch, ik = self._kinv[k]
            v = self._ksig[k] = hash((i, ch, tuple(self._sig(c) if c else 0 for c in ik)))
        return v

    def _merge_worker(self, res) -> Batch:
        """Parent: re-intern a worker's new step keys (its ids above the shared ones are its own) and keep its rows.
        Re-interning is idempotent, so a key a pool worker reports again with a later piece maps to the same id."""
        b, new, rows, hits = res
        remap = {}
        for kid, (i, ch, ik) in new:
            ikp = tuple(remap.get(c, c) for c in ik)
            remap[kid] = self._intern((i, ch, ikp))
        out = []
        for e in rows:                     # structural guard: the row's step under the parent's id is the worker's
            k = remap.get(e[0], e[0])
            if k not in self._kinv or self._sig(k) != e[1]:
                raise RuntimeError(f"oracle worker memo row for step key {e[0]} (parent id {k}) names another step "
                                   f"in the parent: worker / parent step keys out of step (internal error)")
            out.append((k,) + tuple(e[2:]))
        self.memo.put_entries(out)
        self.memo_hits += hits
        return b

    def metrics(self, batches, split: str = "calib") -> dict:
        """real_metrics' dict of the samples of some Batches (stream()), put in sample order."""
        from . import sim
        bs = list(batches)
        st = stats_concat([b.stats for b in bs])
        idx = np.concatenate([b.idx for b in bs])
        if len(idx) > 1 and np.any(np.diff(idx) < 0):
            st = stats_take(st, np.argsort(idx, kind="stable"))
        return dict(stats_metrics(self.g, st, self._split(split)[2], self.out_names),
                    sim_status=sim.worst_status([b.status for b in bs]))

    def simulate(self, names) -> dict:
        key = tuple(names)
        if key not in self.cache:
            self.cache[key] = self.metrics(self.stream(key, "calib"))
            malloc_trim()
        return self.cache[key]

    def test(self, names) -> dict | None:
        if self.x_test is None:
            return None
        key = tuple(names)
        if key not in self.cache_test:
            self.cache_test[key] = dict(self.metrics(self.stream(key, "test"), "test"), split="test")
            malloc_trim()
        return self.cache_test[key]

    def _certain_reject(self, stats: dict, n_done: int) -> bool:
        """Can no outcome of the remaining samples bring the whole-set metric within the budget? stats: the
        per-sample statistics of the first n_done samples in check order (self.order)."""
        kind, n = self.info.get("kind"), n_samples(self.x)
        lim = self.budget * n / 100 + 1e-9                   # budget in samples
        if kind == "auc":
            return False
        rest = self.order[n_done:]
        a = stats_metrics(self.g, stats, {k: v for k, v in self.info.items() if k != "kind"}, self.out_names)
        if kind in ("top1", "labelled") and "acc_pct" in a:
            f = agree_floor(self.info)
            if f > 0 and (100.0 - a["top1_agree_pct"]) * n_done / 100 > (100.0 - f) * n / 100 + 1e-9:
                return True                                                # floor: disagreements so far exceed it
            lab = self.info.get("_label")
            ref_ok = self.ref_pred == lab
            net = int(np.count_nonzero(stats["pred_r"] == stats["label"])) - int(
                np.count_nonzero(stats["pred_y"] == stats["label"]))       # losses - wins so far
            return net - int((~ref_ok[rest]).sum()) > lim                  # later wins <= the CPU path's misses
        if self.untraced and not a["bit_exact"]:
            return True                                              # untraced float output: bit-exact only
        if self.heads:                                               # per-output rules
            return H.certain_fail(a["heads"], n_done, n, self._det_cpu())
        if kind == "fidelity":
            return a["max_abs_lsb"] > FIDELITY_MAX_LSB
        if "top1_agree_pct" in a:                                    # agree, random classifiers
            return (100.0 - a["top1_agree_pct"]) * n_done / 100 > agree_budget(self.info, self.budget) * n / 100 + 1e-9
        return a["max_abs_lsb"] > 1

    def _det_cpu(self) -> dict | None:
        """Whole-set CPU detection count per detection group of the calibration split (early reject)."""
        if not self.heads or not any(h.kind == "detection" for h in self.heads):
            return None
        if getattr(self, "_det_cpu_n", None) is None:
            tot: dict = {}
            for a, b in self.store.bounds:
                for k, v in H.det_cpu_counts(self.g, self.heads, self._outs(self.store.view(slice(a, b)))).items():
                    tot[k] = tot.get(k, 0) + v
            self._det_cpu_n = tot
        return self._det_cpu_n

    def check(self, problem, p) -> bool:
        key = tuple(problem.steps[i].variants[j].name for i, j in enumerate(p.choices))
        if self.seq is not None and self.seq.check == "seq" and self.info.get("kind") != "auc":
            return self._check_seq(key)
        if key in self.cache:
            return accept(self.cache[key], self.info, self.budget)
        if key not in self.verdicts:
            n = n_samples(self.x)
            step = max(16, -(-n // self.CHUNKS))
            if self.info.get("kind") == "auc" or step >= n:
                self.verdicts[key] = accept(self.simulate(key), self.info, self.budget)
            else:
                bs = []
                ident = bool((self.order == np.arange(n)).all())
                for k0 in range(0, n, step):
                    sel = slice(k0, k0 + step) if ident else self.order[k0:k0 + step]
                    bs.extend(self.stream(key, "calib", sel, ("o", k0, k0 + step)))
                    done = min(n, k0 + step)
                    if done < n and self._certain_reject(stats_concat([b.stats for b in bs]), done):
                        self.n_early += 1
                        self.verdicts[key] = False
                        break
                else:
                    self.cache[key] = self.metrics(bs)          # back in sample order
                    self.verdicts[key] = accept(self.cache[key], self.info, self.budget)
                malloc_trim()
        return self.verdicts[key]

    def _final_verdict(self, key) -> bool:
        """Whole-split verdict of the sequential test: the v1.4 rule (pipeline.accept) on cache[key]; rule bound also
        needs every criterion statistic's upper bound within its limit (real data only; random inputs: point)."""
        ok = accept(self.cache[key], self.info, self.budget)
        if ok and self.seq.rule == "bound" and self.info.get("real_data"):
            ok, why = self._seq_state(key).final_bound_ok(self.seq.alpha)
            if not ok:
                self.seq_stats["bound_rejects"] += 1
                self.seq_log.append({"verdict": False, "at": n_samples(self.x), "why": why})
        return ok

    def _seq_state(self, key):
        """Criterion statistics of plan `key` over the whole split (streamed again when the verdict is asked after
        simulate(), which keeps metrics only)."""
        from . import seqtest as Q
        st = self._seq_full.get(key)
        if st is None:
            st = Q.SeqState(self.seq.loss == "net")
            for b in self.stream(key, "calib"):
                st.update(Q.terms(self, b.stats))
            self._seq_full[key] = st
        return st

    def inexact_sig(self, names) -> tuple:
        """The plan's inexact choices ((step, variant name), ...): exact variants are bit-identical to the reference,
        so a verdict depends only on these (gfxc.plan.milp.AccuracyOracle keys its cuts the same way)."""
        return tuple((i, n) for i, (s, n) in enumerate(zip(self.steps, names))
                     if not next(v for v in s.variants if v.name == n).exact)

    def confirm(self, names) -> bool:
        """subset search: the whole-split verdict of an emitted plan (the sequential test without the subset;
        the metrics are cached, so the final accuracy report reuses them)."""
        key = tuple(names)
        ok = self._check_seq(key, whole=True)
        self.seq_stats["confirms"] = self.seq_stats.get("confirms", 0) + 1
        self.seq_stats["confirm_fails"] = self.seq_stats.get("confirm_fails", 0) + (not ok)
        self.confirmed[self.inexact_sig(names)] = ok
        return ok

    def _check_seq(self, key, whole: bool = False) -> bool:
        """sequential acceptance (gfxc.seqtest) on the streamed per-sample statistics (Oracle.stream):
        looks of growing size over a fixed stratified order; interim rejection on a lower confidence bound (or the
        subset point estimate) or the v1.4 certain rejection; acceptance only on the whole split (rule point = the
        v1.4 verdict; rule bound = also every upper bound within its limit). Subset search (search=N < n, not
        `whole`): the same test on the first N samples, the rule applied to them; emitted plans are confirmed later
        (confirm)."""
        from . import seqtest as Q
        cfg, n = self.seq, n_samples(self.x)
        m = n if (whole or not cfg.search or cfg.search >= n) else cfg.search
        if m < n:
            sig = self.inexact_sig(key)
            if sig in self.confirmed:
                return self.confirmed[sig]
            if key in self.sub_verdicts:
                return self.sub_verdicts[key]
        else:
            if key in self.verdicts:
                return self.verdicts[key]
            if key in self.cache:
                self.verdicts[key] = self._final_verdict(key)
                return self.verdicts[key]
        lk = Q.looks(m, cfg.first, cfg.subset if cfg.interim == "point" else None)
        a_int = Q.spend(cfg.alpha_reject, [k / m for k in lk[:-1]], cfg.rho) + [0.0]
        st, bs, k0 = Q.SeqState(self.seq.loss == "net"), [], 0
        self.seq_stats["checks"] += 1
        for li, k1 in enumerate(lk):
            new = list(self.stream(key, "calib", self.seq_order[k0:k1], ("q", k0, k1)))
            bs.extend(new)
            for b in new:
                st.update(Q.terms(self, b.stats))
            self.seq_stats["samples"] += k1 - k0
            k0 = k1
            if k1 >= m:
                break
            why = st.interim_reject(cfg, a_int[li], k1)
            if why is None and m == n and self._certain_reject_seq(stats_concat([b.stats for b in bs]), k1):
                why = "certain (v1.4)"
            if why is not None:
                self.n_early += 1
                self.seq_stats["early_rejects"] += 1
                self.seq_stats["early_samples_saved"] += m - k1
                self.seq_log.append({"verdict": False, "at": k1, "why": why})
                (self.verdicts if m == n else self.sub_verdicts)[key] = False
                return False
        if m < n:                                                    # subset verdict: the rule on these samples
            a = dict(stats_metrics(self.g, stats_concat([b.stats for b in bs]), self.info, self.out_names))
            ok = accept(a, self.info, self.budget)
            if ok and cfg.rule == "bound" and self.info.get("real_data"):
                ok = st.final_bound_ok(cfg.alpha)[0]
            self.seq_log.append({"verdict": ok, "at": m, "why": "search subset"})
            self.sub_verdicts[key] = ok
            return ok
        self.cache[key] = self.metrics(bs)                           # back in sample order
        self._seq_full[key] = st
        ok = self._final_verdict(key)
        self.seq_log.append({"verdict": ok, "at": n, "why": "whole split"})
        self.verdicts[key] = ok
        return ok

    def _certain_reject_seq(self, stats: dict, n_done: int) -> bool:
        """v1.4 certain rejection (_certain_reject) for the first n_done samples of the sequential order."""
        o = self.order
        self.order = self.seq_order
        try:
            return self._certain_reject(stats, n_done)
        finally:
            self.order = o

    def seq_public(self) -> dict | None:
        if self.seq is None:
            return None
        from dataclasses import asdict
        return {"config": asdict(self.seq), "text": self.seq.text(), **self.seq_stats}

    def certificate(self, names) -> list[dict]:
        """report: every criterion statistic of plan `names` on the whole calibration split with its one-sided
        bounds at the configured alpha and whether the upper bound is within the limit ('certified at this n'),
        whatever rule accepted the plan."""
        st = self._seq_state(tuple(names))
        out = []
        for c in st.comps.values():
            d = c.public(self.seq.alpha)
            if c.statistical():
                d["certified"] = bool(d["upper"] <= c.limit + 1e-12)
            out.append(d)
        return out

    def __iter__(self):
        return iter((self.check, self.simulate))


def breach_text(a: dict, info: dict, budget: float) -> str:
    """Which part of the criterion metrics `a` miss (held-out warnings), e.g. 'accuracy 88.0 % vs CPU
    91.3 % (loss 3.30 pt > 1 pt)'."""
    kind, out = info.get("kind"), []
    if info.get("untraced_outputs") and not a.get("bit_exact"):
        out.append("output not bit-exact")
    if info.get("_heads") and "heads" in a:
        return "; ".join(out + [f"{n}: {H.metric_text(m)}" for n, m in a["heads"]["outputs"].items() if not m["pass"]])
    if kind in ("top1", "labelled") and "acc_pct" in a:
        f = agree_floor(info)
        if f > 0 and a.get("top1_agree_pct") is not None and a["top1_agree_pct"] < f - 1e-9:
            out.append(f"top-1 agreement {a['top1_agree_pct']:.2f} % < {f:g} %")
        loss = a["acc_ref_pct"] - a["acc_pct"]
        if loss > budget + 1e-9:
            out.append(f"accuracy {a['acc_pct']:.2f} % vs CPU {a['acc_ref_pct']:.2f} % (loss {loss:.2f} pt > "
                       f"{budget:g} pt)")
    elif kind == "auc":
        out.append(f"AUC {a['auc_pct']:.1f} % vs CPU {a['auc_ref_pct']:.1f} % (loss "
                   f"{a['auc_ref_pct'] - a['auc_pct']:.2f} pt > {budget:g} pt)")
    elif kind == "fidelity":
        out.append(f"max |error| {a['max_abs_lsb']} LSB > {FIDELITY_MAX_LSB}")
    elif "top1_agree_pct" in a:
        out.append(f"top-1 agreement {a['top1_agree_pct']:.2f} % < {100 - agree_budget(info, budget):g} %")
    else:
        out.append(f"max |error| {a['max_abs_lsb']} LSB > 1")
    return "; ".join(out)


def score_text(a: dict, info: dict, test: dict | None = None) -> str:
    """'; calib acc 97.0 % (CPU 97.3 %); test acc 96.7 % (CPU 97.0 %)' etc. for the CLI."""
    def one(m):
        if m is None:
            return None
        if "acc_pct" in m:
            return f"acc {m['acc_pct']:.1f} % (CPU {m['acc_ref_pct']:.1f} %)"
        if "auc_pct" in m:
            return f"AUC {m['auc_pct']:.1f} % (CPU {m['auc_ref_pct']:.1f} %)"
        if "heads" in m:                                     # per output
            return "outputs " + ", ".join(f"{n} {H.metric_text(v)}" for n, v in m["heads"]["outputs"].items())
        if info.get("kind") == "fidelity":
            return f"mean {m['mean_abs_lsb']:.3f} LSB, PSNR {m['psnr_db']:.1f} dB"
        if "top1_agree_pct" in m:
            return f"top-1 agreement {m['top1_agree_pct']:.1f} %"
        return None
    c, t = one(a), one(test)
    return (f"; calib {c}" if c else "") + (f"; test {t}" if t else "")


def public_info(info: dict, budget: float) -> dict:
    """The data/criterion description for reports (no arrays)."""
    out = {k: v for k, v in info.items() if not k.startswith("_")}
    out["criterion"] = criterion_text(info, budget)
    out["budget_pts"] = budget
    out["split"] = "calibration"
    return out


def samples(x, sl) -> np.ndarray | list:
    """x[sl] for a calibration set of one graph input (array) or several (list)."""
    return [a[sl] for a in x] if isinstance(x, (list, tuple)) else x[sl]


def n_samples(x) -> int:
    return len(x[0]) if isinstance(x, (list, tuple)) else len(x)


SHAPE_ONLY_OPS = ("RESHAPE", "SQUEEZE", "EXPAND_DIMS")   # ops that move no value: output bytes == input bytes, in order


def score_tensor(g: Graph, n: str, steps=None) -> str | None:
    """The tensor the accuracy check compares for graph output n: n itself for an integer
    tensor; for a float output, the quantized tensor it was made from when n is that tensor's DEQUANTIZE followed only
    by shape-only ops (SHAPE_ONLY_OPS), none of which has an engine variant in `steps` (CPU code is the reference
    there), so an error of k LSB in that tensor is an error of exactly k of its LSB in n and the top-1 of both is the
    same; None when there is no such chain (the check then accepts only bit-exact outputs, Oracle.untraced)."""
    if not g.t(n).dtype.startswith("float"):
        return n
    engine_ops = {id(s.op) for s in steps or () if any(v.impl != "cpu" for v in s.variants)}
    cur = n
    while True:
        p = next((op for op in g.ops if cur in op.outputs), None)
        if p is None or id(p) in engine_ops:
            return None
        if p.type in SHAPE_ONLY_OPS:
            cur = p.inputs[0]
            continue
        if p.type == "DEQUANTIZE":
            q = g.t(p.inputs[0])
            return p.inputs[0] if q.quant is not None and not q.dtype.startswith("float") else None
        return None


def lsb_scale(g: Graph, n: str) -> float | None:
    """Output LSB of graph output n in its own units: 1 for integer tensors; for a float output, the scale of the
    quantized tensor it was dequantized from through shape-only ops (score_tensor; float errors are then counted in
    the int8 LSBs they came from); None for a float output with no such chain (no LSB: only bit-exact is defined)."""
    if not g.t(n).dtype.startswith("float"):
        return 1.0
    q = score_tensor(g, n)
    sc = None if q is None else np.asarray(g.t(q).quant.s, np.float64).reshape(-1)
    return float(sc[0]) if sc is not None and sc.size == 1 else None


def binary_threshold(g: Graph, n: str) -> float | None:
    """Raw-value decision threshold of a one-value class score n (an integer tensor): class 1 when the value is >= it.
    The dequantised threshold is the heads rule (gfxc.heads: 0.5 after a sigmoid, 0 for a logit, else mid-range).
    None for a tensor with more than one value per sample (argmax decides)."""
    sh = [d for d in g.t(n).shape[1:]] if len(g.t(n).shape) > 1 else list(g.t(n).shape)
    if int(np.prod(sh or [1])) != 1 or g.t(n).dtype.startswith("float"):
        return None
    h = H.Head(name=n, tensor=n, index=0, kind="class", source="labelled", act=H._act(g, n))
    s, zp, _ = H._qparams(g, n)
    return float(H._threshold(g, h) / s + zp) if s else None


def class_pred(a, n: int, thr: float | None = None) -> np.ndarray:
    """Predicted class per sample of one class-score output: the argmax of a score vector; a one-value score
    (thr = binary_threshold) is a binary decision, class 1 when the value is >= thr (single-sigmoid classifiers such
    as person / no-person models scored against 0 / 1 labels)."""
    v = np.asarray(a).reshape(n, -1)
    if v.shape[1] == 1 and thr is not None:
        return (v[:, 0].astype(np.float64) >= thr).astype(np.int64)
    return v.argmax(1)


def _agreement(y, r, labels=None, scales=None, thr=None) -> dict:
    """y, r: one output array or a list (several graph outputs; top-1 only for one output). scales: LSB per output
    (lsb_scale) for float outputs; errors are reported in LSB."""
    if isinstance(y, (list, tuple)) or scales is not None:
        ys, rs = (list(y), list(r)) if isinstance(y, (list, tuple)) else ([y], [r])
        sc = scales or [1.0] * len(ys)
        n = len(ys[0])
        exact = all(np.array_equal(np.asarray(a).view(np.uint8) if np.asarray(a).dtype.kind == "f" else a,
                                   np.asarray(b).view(np.uint8) if np.asarray(b).dtype.kind == "f" else b)
                    for a, b in zip(ys, rs))
        d = np.concatenate([np.rint(np.abs(np.asarray(a, np.float64).reshape(n, -1) -
                                           np.asarray(b, np.float64).reshape(n, -1)) / s).reshape(n, -1)
                            for a, b, s in zip(ys, rs, sc)], axis=1)
        out = {"n": int(n), "bit_exact": bool(exact), "max_abs_lsb": int(d.max()), "mean_abs_lsb": float(d.mean())}
        if len(ys) == 1 and ys[0].reshape(n, -1).shape[1] > 1 and not ys[0].dtype.kind == "f":
            y2, r2 = ys[0].reshape(n, -1).astype(np.int64), rs[0].reshape(n, -1).astype(np.int64)
            out["top1_agree_pct"] = float((y2.argmax(1) == r2.argmax(1)).mean() * 100)
        return out
    y2, r2 = y.reshape(len(y), -1).astype(np.int64), r.reshape(len(r), -1).astype(np.int64)
    d = np.abs(y2 - r2)
    out = {"n": int(len(y)), "bit_exact": bool((d == 0).all()), "max_abs_lsb": int(d.max()),
           "mean_abs_lsb": float(d.mean())}
    if y2.shape[1] > 1 or thr is not None:
        py, pr = class_pred(y2, len(y2), thr), class_pred(r2, len(r2), thr)
        out["top1_agree_pct"] = float((py == pr).mean() * 100)
        if labels is not None:
            out["acc_pct"] = float((py == labels).mean() * 100)
            out["acc_ref_pct"] = float((pr == labels).mean() * 100)
    return out


def board_clocks(board: str) -> dict:
    """Clock configurations with a cost table for `board`: {name: path} from gfxc/profile/tables/<board>_<name>.yaml."""
    return {p.stem[len(board) + 1:]: p for p in sorted(C.TABLES.glob(f"{board}_*.yaml"))}


def clock_text(c: dict) -> str:
    return (f"CPU {c['cpu_hz'] / 1e6:g} MHz, engine {c['engine_hz'] / 1e6:g} MHz (cost table {c['table']}"
            f"{', board default' if c.get('default') else ''})")


def step_error_store(g: Graph, s, vname: str, bd, store: RefStore, strict: bool, sink=None, sel=None) -> dict:
    """step_error over the batches of a RefStore: integer error sums, so the metrics equal the whole-set
    step_error exactly; status = the weakest of the batches. sink(sel, y, status): called with each batch's output
    (screen_variants hands them to the Oracle's step memo). sel: only these sample indices, in pieces of at
    most one store batch (no sink)."""
    from .codegen.simexec import run_variant
    from .lower import engine_for
    from . import sim
    eng, progs = engine_for(bd, strict), {}
    tot = mx = mis = cnt = 0
    sts = []
    pieces = ([slice(a, b) for a, b in store.bounds] if sel is None else
              [np.asarray(sel)[k:k + store.batch] for k in range(0, len(sel), store.batch)])
    for sl in pieces:
        y, st = run_variant(g, s, vname, bd, [store.rows(m, sl) for m in s.ins], eng, strict, progs)
        if y is None:                              # silu_fused: no output of its own (gpu_silu carries the values)
            return {"mean_abs_lsb": 0.0, "max_abs_lsb": 0, "mismatch_rate": 0.0, "status": st}
        sts.append(st)
        if sink is not None and sel is None:
            sink(sl, y, st)
        d = np.abs(y.astype(np.int64) - store.rows(s.out, sl).astype(np.int64))
        tot += int(d.sum())
        mx = max(mx, int(d.max()) if d.size else 0)
        mis += int(np.count_nonzero(d))
        cnt += d.size
    return {"mean_abs_lsb": float(tot) / cnt, "max_abs_lsb": mx, "mismatch_rate": float(mis) / cnt,
            "status": sim.worst_status(sts)}


def _screen_parallel(g: Graph, steps, bd, store: RefStore, strict: bool, oracle=None) -> dict | None:
    """step_error_store of every engine variant, its pieces run in forked workers (2.4): {(step index,
    variant name): metrics dict, or the exception the sequential run raises first}; None when one worker is planned.
    Per-variant sums over the pieces in sample order, so the metrics equal step_error_store's; with oracle, each
    piece's output goes into its step memo (Oracle.deposit) in the parent."""
    from .codegen.simexec import run_variant
    from .lower import engine_for
    from . import sim
    w, piece = par_plan(g, store.n)
    vs = [(i, v.name) for i, s in enumerate(steps) for v in s.variants if v.impl != "cpu"]
    if w <= 1 or not vs:
        return None
    pieces = _split_pieces([(slice(a, b), None) for a, b in store.bounds], piece)
    tasks = [(i, n, sl) for i, n in vs for sl, _ in pieces]
    sink = oracle is not None and oracle.store is store
    eng, progs = engine_for(bd, strict), {}

    def work(t):
        i, n, sl = t
        s = steps[i]
        try:
            y, st = run_variant(g, s, n, bd, [store.rows(m, sl) for m in s.ins], eng, strict, progs)
        except Exception as ex:                    # noqa: BLE001  re-raised in the parent, in sequential order
            return ("err", ex)
        if y is None:
            return ("none", st)
        d = np.abs(y.astype(np.int64) - store.rows(s.out, sl).astype(np.int64))
        return ("ok", st, int(d.sum()), int(d.max()) if d.size else 0, int(np.count_nonzero(d)), d.size,
                y if sink else None)
    acc: dict = {}

    def consume(j, res):
        i, n, sl = tasks[j]
        a = acc.setdefault((i, n), {"sts": [], "tot": 0, "mx": 0, "mis": 0, "cnt": 0, "end": None})
        if a["end"] is not None:
            return                                 # the sequential run stopped at an earlier piece
        if res[0] == "err":
            a["end"] = res[1]
        elif res[0] == "none":
            a["end"] = {"mean_abs_lsb": 0.0, "max_abs_lsb": 0, "mismatch_rate": 0.0, "status": res[1]}
        else:
            _, st, tot, mx, mis, cnt, y = res
            a["sts"].append(st)
            a["tot"] += tot
            a["mx"] = max(a["mx"], mx)
            a["mis"] += mis
            a["cnt"] += cnt
            if y is not None:
                oracle.deposit(i, n, sl, y, st)
    fork_map(work, tasks, w, consume)
    out = {}
    for key, a in acc.items():
        out[key] = a["end"] if a["end"] is not None else {
            "mean_abs_lsb": float(a["tot"]) / a["cnt"], "max_abs_lsb": a["mx"],
            "mismatch_rate": float(a["mis"]) / a["cnt"], "status": sim.worst_status(a["sts"])}
    return out


def screen_variants(g: Graph, steps, bd, ref_vals, quality: str, notes: list, oracle=None, subset=None) -> list[str]:
    """Per-variant check on the simulator (gfxc.simcheck semantics: the recipe program on the step's reference inputs
    from the calibration set). err_est = mean |error| of the step output in output LSB (scale-free enough to rank
    steps for demotion; the plan-level budget is checked end to end by the Oracle). A variant whose class is exact but
    whose simulated output differs is marked inexact (never offered in exact mode).
    ESP32-P4 gpu_lerp variants are checked with the engine's exact blend rule (rules.ppa_srcover), so they
    need no measured table (the S10 demotion without the table is gone).
    Shared by compile and scripts/eval_baselines.py prepare(). oracle: the compile's Oracle on the same
    reference store; every variant's output on the reference inputs goes into its step memo (the first engine step of
    a candidate reads the same inputs). -> warnings for the user.
    subset (best-effort, seq screen=N): sample indices on which variants that are inexact by class are screened
    (their err_est only orders the search; every plan is still checked end to end by the Oracle); variants exact by
    class are screened on the whole set, since an exact-marked variant skips the accuracy check. Runs sequentially."""
    from .sim import SimError
    strict = quality == "exact"
    warns = []
    if subset is not None and (strict or not isinstance(ref_vals, RefStore) or len(subset) >= ref_vals.n):
        subset = None
    pre = (_screen_parallel(g, steps, bd, ref_vals, strict, oracle) if isinstance(ref_vals, RefStore)
           and subset is None else None)
    for s in steps:
        for v in list(s.variants):
            if v.impl == "cpu":
                continue
            try:
                if pre is not None:                # 2.4: computed in forked workers
                    e = pre[(steps.index(s), v.name)]
                    if isinstance(e, BaseException):
                        raise e
                    v.err_est = 0.0 if v.exact and e["max_abs_lsb"] == 0 else e["mean_abs_lsb"]
                    v.sim = e
                    if v.exact and e["max_abs_lsb"] != 0:
                        v.exact = False
                        notes.append(f"{s.op.name}: {v.name} ({v.recipe}) class exact but simulator differs "
                                     f"(max {e['max_abs_lsb']} LSB): marked inexact")
                        if quality == "exact":
                            s.variants.remove(v)
                    continue
                sink = None
                if oracle is not None and isinstance(ref_vals, RefStore) and oracle.store is ref_vals:
                    sink = (lambda i_, n_: lambda sl, y, st: oracle.deposit(i_, n_, sl, y, st))(steps.index(s), v.name)
                e = (step_error_store(g, s, v.name, bd, ref_vals, strict, sink, None if v.exact else subset)
                     if isinstance(ref_vals, RefStore) else step_error(g, s, v.name, bd, ref_vals, strict=strict))
            except SimError as ex:          #: a variant the simulator cannot run is not
                s.variants.remove(v)        # offered (it cannot be checked); a note, never an internal error
                notes.append(f"{s.op.name}: {v.name} ({v.recipe}) not offered: the simulator cannot run it "
                             f"({type(ex).__name__}: {ex})")
                if isinstance(ex, SimLimitError):   # F9: an engine limit the lowering missed: CPU fallback
                    warns.append(f"{s.op.name}: {v.name} dropped, engine limit on the simulator: {ex}")
                continue
            v.err_est = 0.0 if v.exact and e["max_abs_lsb"] == 0 else e["mean_abs_lsb"]
            v.sim = e
            if v.exact and e["max_abs_lsb"] != 0:
                v.exact = False
                notes.append(f"{s.op.name}: {v.name} ({v.recipe}) class exact but simulator differs "
                             f"(max {e['max_abs_lsb']} LSB): marked inexact")
                if quality == "exact":
                    s.variants.remove(v)
    return warns


CONV_STAT_OPS = ("CONV_2D", "DEPTHWISE_CONV_2D")


def conv_input_stats(g: Graph, ref_vals) -> int:
    """set attrs[IN_HIST_ATTR] (gfxc.lower) of every 8-bit NHWC conv / depthwise to the [cin, 256] counts of
    its input's offset bytes u over the calibration run ref_vals (the CPU reference, keep=True: a dict, or a RefStore
    read batch by batch), from which conv_plan derives the expected engine floor per tap (floor_bias "input"). Integer
    counts of a fixed input set, so the tables stay deterministic. -> number of ops annotated."""
    h = ConvHist(g)
    if isinstance(ref_vals, RefStore):
        for j in range(len(ref_vals.bounds)):
            h(ref_vals.batch_vals(j), *ref_vals.bounds[j])
    else:
        h(ref_vals, 0, 0)
    return h.apply()


class ConvHist:
    """conv_input_stats accumulated over reference batches (RefStore on_batch hook); counts add up, so the
    histograms equal the whole-set ones (a constant conv input is counted once, as the whole-set run counts it)."""

    def __init__(self, g: Graph):
        self.g, self.h = g, {}

    def _ops(self):
        for op in self.g.ops:
            if op.type not in CONV_STAT_OPS or not op.inputs or not op.inputs[0]:
                continue
            t = self.g.t(op.inputs[0])
            if t.dtype in ("int8", "uint8") and len(t.shape) == 4:
                yield op, t

    def _add(self, op, t, a) -> None:
        from .lower import to_u8
        c = int(t.shape[-1])
        u = to_u8(a, t.dtype).reshape(-1, c).astype(np.int64)
        cnt = np.bincount((u + 256 * np.arange(c)).reshape(-1), minlength=256 * c)
        self.h[id(op)] = (op, self.h[id(op)][1] + cnt if id(op) in self.h else cnt, c)

    def __call__(self, vals: dict, a: int = 0, b: int = 0) -> None:
        for op, t in self._ops():
            if not t.is_const and op.inputs[0] in vals:
                self._add(op, t, vals[op.inputs[0]])

    def apply(self) -> int:
        from .lower import IN_HIST_ATTR
        for op, t in self._ops():
            if t.is_const and id(op) not in self.h:
                self._add(op, t, t.data)
        n = 0
        for op, t in self._ops():                  # graph order, as conv_input_stats annotated them
            if id(op) in self.h:
                _, cnt, c = self.h[id(op)]
                op.attrs[IN_HIST_ATTR] = cnt.reshape(c, 256)
                n += 1
        return n


DENSE_GAMMA_SAMPLES = 32  # calibration samples choose_dense_gamma simulates (the first ones: deterministic)


def choose_dense_gamma(g: Graph, ref_vals: dict, bd, n: int = DENSE_GAMMA_SAMPLES) -> list[str]:
    """per conv / depthwise with a dense input (gfxc.lower.conv_input_class) and no gamma_mode attribute,
    run the engine conv with the "min" and the "nosat" gamma on the first n calibration samples (the reference
    inputs, ref_vals = CPU reference run, keep=True) and keep the one with the smaller mean |error| vs the reference
    output in attrs[GAMMA_DENSE_ATTR] (ties: "min", the finer one): "min" saturates the 8-bit accumulators on most
    zero-centred inputs (18/20 real layers > 5 % of outputs), but not on every dense input (e.g. MNIST CNN conv 2,
    an average pool of SiLU outputs), where its finer coefficients and cheaper combine win. Call after
    conv_input_stats (the floor-bias of both candidates uses the histogram). Boards without a constant-multiply
    rule (no MAC conv) are skipped. -> notes."""
    from .lower import (GAMMA_DENSE_ATTR, NotLowerable, _mul_rule, conv_input_class, engine_for, execute,
                        lower_mac_conv)
    try:
        _mul_rule(bd)
    except NotLowerable:
        return []
    eng = engine_for(bd, False)
    notes = []
    if isinstance(ref_vals, RefStore):          # only the first n samples are read
        ref_vals = ref_vals.view(slice(0, n))
    for op in g.ops:
        if op.type not in CONV_STAT_OPS or op.attrs.get("gamma_mode") or op.inputs[0] not in ref_vals \
                or op.outputs[0] not in ref_vals:
            continue
        op.attrs.pop(GAMMA_DENSE_ATTR, None)
        try:
            if conv_input_class(op, g) != "dense":
                continue
            x = ref_vals[op.inputs[0]][:n]
            r = ref_vals[op.outputs[0]][:n].astype(np.int64)
            err = {}
            for m in ("min", "nosat"):
                y = execute(lower_mac_conv(op, g, bd, m), eng, [x], False).y
                err[m] = float(np.abs(y.reshape(r.shape).astype(np.int64) - r).mean())
        except (NotLowerable, KeyError, ValueError):
            continue
        pick = "min" if err["min"] <= err["nosat"] else "nosat"
        op.attrs[GAMMA_DENSE_ATTR] = pick
        notes.append(f"{op.name}: dense input, gamma {pick} (calibration mean |e| min {err['min']:.2f} / nosat "
                     f"{err['nosat']:.2f} LSB on {len(x)} samples)")
    return notes


LUT_CAL_SAMPLES = 16      # calibration samples the palette-cache LUT model reads


def lut_model_data(cm, g: Graph, model, steps, bd, ref_vals: dict, cinfo: dict, calib, quality: str) -> None:
    """compile's LUT-model data (also scripts/eval_baselines.prepare): the calibration reference run, except
    that a compile without real data (exact mode: reference + random inputs) reads the model's real set when there is
    one, since random inputs do not give representative activations (a reference run of its first samples)."""
    if cm.lut_palette_cache() is None:
        return
    vals = ref_vals
    if not cinfo.get("real_data") and (calib is None or calib == "auto"):
        try:
            xr = calibration_set(g, model, "real", quality)[0]
            xr = [a[:LUT_CAL_SAMPLES] for a in xr] if isinstance(xr, list) else xr[:LUT_CAL_SAMPLES]
            vals = ref_run(g, xr if isinstance(xr, list) else [xr], keep=True)
        except (CompileError, MissingCalibrationError):
            pass
    lut_calibration(cm, g, steps, bd, vals, quality == "exact")


def lut_calibration(cm, g: Graph, steps, bd, ref_vals: dict, strict: bool, n: int = LUT_CAL_SAMPLES) -> None:
    """data for the board's palette-cache LUT model (cost lut_palette_cache, Apollo4): the LUT
    input of every step with a LUT variant from the CPU reference run (s.lut_ref), and, per GPU variant of the
    step that produces it whose output differs from the reference, that variant's output on the reference inputs
    (s.lut_producers; e.g. a gamma 1 conv twin moves values by one and with them the palette lines). First n
    calibration samples. No-op on boards without the model."""
    if cm.lut_palette_cache() is None:
        return
    from .codegen.simexec import run_variant
    from .lower import engine_for
    eng, progs = engine_for(bd, strict), {}
    by_out = {s.out: s for s in steps}
    sl = slice(0, n)
    if isinstance(ref_vals, RefStore):          # only the first n samples are read
        ref_vals, sl = ref_vals.view(sl), slice(None)
    get = lambda t: ref_vals[t] if g.t(t).is_const else ref_vals[t][sl]
    for s in steps:
        if not any(v.impl == "lut" for v in s.variants):
            continue
        lin = s.lut_in or s.ins[0]
        if lin not in ref_vals:
            continue
        ref = s.lut_ref = np.asarray(get(lin))
        p = by_out.get(lin)
        if p is None:
            continue
        for u in p.variants:
            if u.impl == "cpu":
                continue
            try:
                y, _ = run_variant(g, p, u.name, bd, [get(t) for t in p.ins], eng, strict, progs)
            except Exception:                 # a variant the simulator cannot run here keeps the reference data
                continue
            if y is not None and np.asarray(y).shape == ref.shape and not np.array_equal(y, ref):
                s.lut_producers[(p.index, u.name)] = np.asarray(y)


class _Replan(Exception):
    """subset search: emitted plans failed whole-split confirmation; compile again with these verdicts (raised
    rather than recursing, so the failed round's oracle, reference and plans are freed first)."""

    def __init__(self, confirmed: dict, failed: list):
        super().__init__(f"replan after failed confirmation of {failed}")
        self.confirmed, self.failed = confirmed, failed


def compile(*args, **kwargs) -> "CompileResult":
    """gfxc compile (see _compile_once for the parameters). repeats the compile while the subset search's
    emitted plans fail their whole-split confirmation (each round with the verdicts so far, at most SEARCH_ROUNDS
    rounds, then on the whole split)."""
    notes = []
    while True:
        try:
            r = _compile_once(*args, **kwargs)
        except _Replan as e:
            conf, failed = e.confirmed, e.failed
            del e
            rounds = conf["_rounds"]
            notes.append(f"subset search: plan(s) {', '.join(failed)} failed whole-split confirmation (round "
                         f"{rounds}); cut and planned again")
            kwargs = dict(kwargs, _confirmed=conf)
            if rounds >= SEARCH_ROUNDS:
                spec = kwargs.get("accept_spec")
                spec = spec if spec is not None else os.environ.get("GFXC_ACCEPT", "")
                kwargs.update(accept_spec=spec + ("," if ":" in spec else ":") + "search=0", _confirmed=None)
                notes.append(f"subset search: {rounds} confirmation rounds failed; compiled on the whole split")
            continue
        r.notes.extend(notes)
        return _n6_band_fit(args, kwargs, r)


def _bind_compile(args, kwargs) -> dict:
    """compile()'s arguments as _compile_once's keyword dict (defaults filled in), for the re-compiles below."""
    import inspect
    b = inspect.signature(_compile_once).bind(*args, **kwargs)
    b.apply_defaults()
    return dict(b.arguments)


def _variant_wall(v) -> float:
    """Step wall of a resolved variant as the timeline runs its core alone (pre + core + post; band schedules: sum_k
    max(engine_k, CPU_k)): the band-fit trigger compares a step's offered gpu_nband with the variant chosen instead."""
    from .plan.timeline import batched_segments
    if v.engine == "gpu_batched":
        return v.cpu_pre_s + v.cpu_post_s + sum(max(g_, c_) for g_, c_ in batched_segments(v))
    return v.cpu_pre_s + v.cpu_busy_s + v.gpu_busy_s + v.cpu_post_s


def _n6_band_fit(args, kwargs, r):
    """(boards with BOARDS band_maint, i.e. the STM32N6): nband_choose picks each step's band count in
    isolation (the shortest step); more bands mean more resident planes and command lists, so a plan with several
    many-band steps can overflow the engine memory, and the exact search then falls back to gpu_rows on a step whose
    gpu_nband would have been shorter at fewer bands (e2e_pd_rgb2grey_qvga 96m s9: 5 bands over AXISRAM1 capacity,
    gpu_rows 5.437 ms on the board vs 3 bands 5.284 ms). When a planned objective's plan runs a step on another GPU
    variant although that step's offered gpu_nband is the shorter step, compile again with those steps capped at their
    fewest bands that beat two (nband_lo; round 2: every n-band step capped so) and keep a re-compile only if it is no
    worse on every planned objective and better on one (the latency objective's plan first). Every other board, a
    forced or disabled band count, and compiles without such a step: r unchanged."""
    from .codegen.lower import base_variant, nband_setting, split_unit
    from .plan.objectives import primary, worse_than
    call = _bind_compile(args, kwargs)
    if not C.BOARDS.get(r.board, {}).get("band_maint") or nband_setting(call.get("nband")) != -1 \
            or call.get("nband_cap") is not None:
        return r
    P = r.problem
    objs = r.report.planned_objectives or r.report.objectives

    def lost(res):
        out = set()
        for o in (res.report.planned_objectives or res.report.objectives).values():
            p = o.chosen[0]
            for i, j in enumerate(p.choices):
                s, v = res.steps[i], res.problem.steps[i].variants[j]
                nb = [x for x in res.problem.steps[i].variants if base_variant(x.name) == "gpu_nband"]
                if (not s.nband or s.nband_lo is None or s.nband <= s.nband_lo or not nb or split_unit(v.name)[1]
                        or base_variant(v.name) == "gpu_nband" or not v.name.startswith("gpu")):
                    continue
                if min(_variant_wall(x.at(x.placements[0]) if x.placements else x) for x in nb) < \
                        _variant_wall(v.at(v.placements[0]) if v.placements else v):
                    out.add(i)
        return out

    lo = lost(r)
    if not lo:
        return r
    out_dir = call.get("out_dir")
    caps = [{i: r.steps[i].nband_lo for i in sorted(lo)}]
    every = {i: s.nband_lo for i, s in enumerate(r.steps) if s.nband and s.nband_lo and s.nband > s.nband_lo}
    if every != caps[0]:
        caps.append(every)
    best, tried = None, []
    for cap in caps:
        rc = compile(**{**call, "nband_cap": cap, "out_dir": None})
        ro = rc.report.planned_objectives or rc.report.objectives
        names = [o for o in objs if o in ro]
        worse = [o for o in names if worse_than(o, ro[o].chosen[1], objs[o].chosen[1])]
        better = [o for o in names if worse_than(o, objs[o].chosen[1], ro[o].chosen[1])]
        tried.append(f"caps {cap}: worse on {worse or 'none'}, better on {better or 'none'}")
        if not worse and better:
            ko = next((o for o in ("latency", "cpu_free", "energy", "edp") if o in ro), None)   # no latency
            key = primary(ko, ro[ko].chosen[1]) if ko is not None else 0.0
            if best is None or key < best[0]:
                best = (key, rc)
            if not lost(rc):
                break
    msg = (f"gpu_nband band fit: steps {sorted(lo)} ran another GPU variant although their gpu_nband was "
           f"shorter (engine memory full with the chosen band counts); " + "; ".join(tried))
    if best is None:
        r.notes.append(msg + "; kept the uncapped compile")
        return r
    rc = best[1]
    rc.notes.append(msg + "; kept the capped compile")
    if out_dir:
        rc.out_dir = out_dir
        rc.files = emit_c(rc)
    return rc



# planner-result cache (GFXC_PLAN_CACHE: unset/0 = off (default), "mem" = this process, a directory = on
# disk). With the archive every compile plans the full objective set, so a request for one objective repeats the
# planner calls of the full-set compile of the same unit; with the cache it reuses them. Key: the compiler's own
# source (gfxc/**/*.py), every GFXC_* environment variable, the Problem, the call's settings and the archive plans
# it is given, and the accuracy check's inputs (graph, calibration data and criterion). Off by default: the key
# cannot see code changed at run time (tests that monkeypatch costs or the planner would read a stale result).
_PLAN_MEM: dict = {}
_SRC_HASH: list = []


def _src_hash() -> str:
    if not _SRC_HASH:
        import hashlib
        h = hashlib.sha256()
        root = Path(__file__).resolve().parent
        for f in sorted(root.rglob("*.py")):
            h.update(str(f.relative_to(root)).encode()); h.update(f.read_bytes())
        _SRC_HASH.append(h.hexdigest())
    return _SRC_HASH[0]


def plan_cache_mode() -> str | None:
    v = os.environ.get("GFXC_PLAN_CACHE", "").strip()
    return None if v.lower() in ("", "0", "off", "no", "false") else v


def plan_cache_key(parts: tuple) -> str | None:
    import hashlib
    import pickle
    try:
        blob = pickle.dumps((_src_hash(), sorted((k, v) for k, v in os.environ.items() if k.startswith("GFXC_"))) + parts,
                            protocol=4)
    except Exception:                    # noqa: BLE001 (an unpicklable part: no caching for this call)
        return None
    return hashlib.sha256(blob).hexdigest()


def plan_cache_get(key: str | None):
    import copy
    import pickle
    mode = plan_cache_mode()
    if mode is None or key is None:
        return None
    if key in _PLAN_MEM:
        return copy.deepcopy(_PLAN_MEM[key])
    if mode != "mem":
        f = Path(mode) / f"{key}.pkl"
        if f.exists():
            try:
                v = pickle.loads(f.read_bytes())
            except Exception:            # noqa: BLE001 (a damaged entry is a miss)
                return None
            _PLAN_MEM[key] = v
            return copy.deepcopy(v)
    return None


def plan_cache_put(key: str | None, rep) -> None:
    import copy
    import pickle
    mode = plan_cache_mode()
    if mode is None or key is None:
        return
    _PLAN_MEM[key] = copy.deepcopy(rep)
    if mode != "mem":
        d = Path(mode)
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / f".{key}.{os.getpid()}.tmp"
        try:
            tmp.write_bytes(pickle.dumps(rep, protocol=4))
            tmp.replace(d / f"{key}.pkl")          # atomic: concurrent compiles never read a partial entry
        except Exception:                # noqa: BLE001 (an unpicklable report: memory cache only)
            tmp.unlink(missing_ok=True)


def _compile_once(model, board: str = "apollo4p", objectives=OBJECTIVES, quality: str = "exact",
            frame_period: float | None = None, out_dir: str | None = None, batch: int = 1, k: int = 3,
            calib=None, acc_budget_pts: float = ACC_BUDGET_PTS, flavor: str | None = None, table: str | None = None,
            baseline: str = "cmsis-nn", n_random: int = 28, force: dict | None = None, topk: bool = False,
            work_limit: int | None = WORK_LIMIT, time_limit_s: float | None = None,
            exact_silu: bool = True, allow_random_calib: bool = False, prefix: str | None = None,
            allow_weak_calib: bool = False,
            const_place: str | None = None, engine_wait: str | None = None,
            min_agree_pct: float | None = None, min_gain_pct: float | str | None = None,
            clock: str | None = None, row_bands: bool | None = None, nband: bool | int | None = None,
            plain_cpu: str | None = None, acc_split: str | None = None,
            mem_decisions: str | None = None, output_kinds=None, out_tol=None, out_criteria: str | None = None,
            heldout: bool | None = None, accept_spec: str | None = None, _confirmed: dict | None = None,
            io_mem: str | None = None, nband_cap: dict | None = None) -> CompileResult:
    """force: extra plans to emit, {name: [variant name per step]} (GPU powered exactly during GPU steps, gated
    between frames); evaluated with the planner's accounting like the chosen plans.
    work_limit / time_limit_s: run limit of the best-effort accuracy loop (gfxc.plan.planner.plan); each objective
    reports whether its plan is proven optimal or the best found under the limit (summary()["planner"], CLI).
    exact_silu (default on; CLI --no-exact-silu turns it off): exact mode may use the SiLU LUT pattern
    where its compile-time proof (all 256 inputs bit-identical to LOGISTIC -> MUL in the reference flavour in use)
    holds; best-effort mode always offers it.
    allow_weak_calib (CLI --allow-weak-calib): a best-effort user calibration set that fails the sanity guards
    (check_calibration: too few distinct samples, constant, near-constant) is used anyway, reported as a WEAK CHECK in
    the criterion and the warnings, instead of raising CalibrationError (code-generation tests on edge inputs).
    allow_random_calib: a best-effort compile whose real calibration set is not on this machine falls back to random
    inputs (reported as not checked on real data) instead of raising MissingCalibrationError.
    prefix: C symbol prefix of the generated code (default from the model name, gfxc.codegen.emit.default_prefix), so
    several compiled models link into one firmware; 'gfxc' keeps the unprefixed names.
    const_place (CLI --const-place): "auto" places constants that stream through the cache in
    internal RAM / PSRAM where the board table has runtime_fit.const_place; "off" keeps them all in flash (the
    flash-only reference). Default: env GFXC_CONST_PLACE, else "auto". Every plan and both CPU-only baselines
    (cpu_only, plain-C) use the same placement.
    io_mem (CLI --io-mem; env GFXC_IO_MEM): memory of the caller's buffers that run(in, out) copies the input from
    and the output to, costed every frame (Problem io_*); default / "sram" = the board's fastest on-chip data RAM;
    e.g. "flash" for a rig whose inputs are constant arrays in flash (needs a memcpy row from that memory).
    engine_wait (CLI --engine-wait): "poll" | "irq" overrides the board descriptor's engine.wait (how the CPU
    waits for engine work; poll = the wait is CPU-busy time); None = the descriptor.
    A board without an energy model for the clock (cost.has_energy_model: a placeholder base profile and no measured
    profile of the cost table's clock; ESP32-P4 has measured 360m / 90m profiles since) does not plan the
    energy / edp objectives:
    they are dropped with a warning (CompileResult.objectives_skipped) and plans.json reports energy / edp as null.
    min_agree_pct (CLI --min-agreement): top-1 agreement floor with the CPU path (%) on labelled calibration
    data, on top of acc_budget_pts; None = MIN_AGREE_PCT (env GFXC_MIN_AGREE, default 95), 0 = off. Best-effort user
    calibration data is checked first (check_calibration).
    min_gain_pct (CLI --min-gain): a plan whose predicted gain over CPU-only rests on estimated costs (CPU
    kernel shapes or engine pack / combine / conversion stages without a measured row) must gain more than the cost
    model's error there; None / "auto" = env GFXC_MIN_GAIN, else the per-kind rule (F4, default GFXC_MARGIN=kind:
    each estimated part at its own kind's leave-one-out error; GFXC_MARGIN=table: one table-wide fraction,
    cost.table_margin); a number P requires a gain above P % over CPU-only; 0 = off. Fully measured plans keep the
rule.
    clock (S7, CLI --clock): the board clock configuration the costs assume, i.e. the cost table
    gfxc/profile/tables/<board>_<clock>.yaml (board_clocks; ra8p1: 96m (default), c1000_i250 = 1 GHz CPU / 250 MHz;
    esp32p4: 90m (default since CPU = PPA 90 MHz), 360m = CPU 360 / PPA 180 MHz; stm32n6: 96m (default), 600m).
    None = the board default (env GFXC_CLOCK=board=clock changes it, cost.parse_clock_env). The result
    (CompileResult.clock, plans.json "clock", the CLI) states it.
    row_bands (CLI --no-row-bands): offer gpu_rows at batch 1 (a GPU conv as two output-row bands, the CPU
    packing / combining one band while the engine runs the other); None = env GFXC_ROW_BANDS, default on.
    nband (CLI --nband / --no-nband / --nband N): offer gpu_nband at batch 1 (a GPU conv as n = 3..8
    output-row bands, n per step by the cost model, the CPU combining band k-1 and packing band k+1 while the engine
    runs band k); None = env GFXC_NBANDS, default on; an int forces that many bands (tests, board checks).
    plain_cpu (CLI --plain-cpu): "auto" also offers the generated plain-C loop (cpu_plainc) as a CPU variant
    of int8 conv / depthwise steps where the cost table has a measured row of that loop at exactly the step's shape
    (cost.offer_plainc; the planner takes it only where it is cheaper; never part of the CPU-only baselines);
    "off" = CMSIS-NN only. Default: env GFXC_PLAIN_CPU, else "auto".
    acc_split (CLI --acc-split): "auto" keeps the GPU conv accumulators in an arena of their own that the
    board build pins in its own 512 KB SRAM block (RA8P1: planes and accumulators in one block run the lists up to
    x1.10 slower) and costs the conv lists that way (cost table conv_blit.grid); when that block layout does
    not fit (acc_pin), the model is compiled again with "off". "off" = one shared engine arena, conv lists costed
    with planes and accumulators in one block (conv_blit.grid_same_block). Boards without the block geometry or the
    same-block grid ignore it. Default: env GFXC_ACC_SPLIT, else "auto".
    mem_decisions (CLI --mem-decisions): "time" plans the memory decisions (CPU arena in PSRAM, constant
    placement) on the latency and cpu_free plans (both are planned whatever was requested) and then the energy / edp
    plans under those decisions, within the RAM the latency / cpu_free plans leave (cap_problem, mem_limits); an
    energy / edp plan that does not fit is dropped with a note (its objective falls back to the CPU-only plan), so
    the latency / cpu_free plans are the same whether or not energy / edp are requested. When neither latency nor
    cpu_free is requested (e.g. energy only) the decisions follow the requested plans, as with "all". "all" = one run
    over every requested objective (before). Default: env GFXC_MEM_DECISIONS, else "time".
    output_kinds / out_tol (CLI --output-kind / --out-tol): best-effort checks on unlabelled data
    (random inputs, or a real / user set without labels) judge every graph output by its kind (gfxc.heads: class,
    seg, heatmap, detection, dense, regression, lsb), inferred from shapes, the op that makes the value and output
    names; output_kinds {output name | '#i' | '*': 'KIND[:opt=v,...]'} overrides the inference and out_tol
    {KEY: v} / {output name | '#i' | kind: {KEY: v}} the default tolerances (gfxc.heads.DEFAULTS). A plan passes when
    every output passes; plans.json reports the verdict per output (accuracy.heads, accuracy_check.outputs). A single
    output of the kind the earlier rule assumed (class vector -> top-1 agreement; anything else it called 1 LSB)
    keeps that rule unchanged. Exact mode and labelled data ignore both.
    out_criteria (CLI --out-criteria; default env GFXC_OUT_CRITERIA, else 'relaxed'): 'relaxed' adds the
    spread rule for regression outputs (squared error <= the agreement allowance x the output's calibration variance),
    a decision rule for one-value gates and the kinds the graph declares (gfxc.heads module notes); 'strict' keeps the
    v1.4.3 per-output rules. Unlabelled best-effort checks only.
    heldout (CLI --no-heldout): score every emitted best-effort plan on the real set's held-out test split
    (reporting only: it never selects a plan; accuracy_test / held-out warnings). Default: env GFXC_HELDOUT (off / 0
    skips it), else on.
    accept_spec (CLI --accept; default env GFXC_ACCEPT, else 'v14' = the v1.4 check): best-effort acceptance
    mode: 'v14', 'fast' or 'safe' (gfxc.seqtest.MODES); advanced: 'seq[:key=value,...]'
    judges best-effort candidates with the sequential acceptance test of gfxc.seqtest (keys rule point|bound, alpha,
    interim lcb|point|none, alpha_reject, first, subset, rho, seed); plans.json accuracy_check.acceptance reports the
    configuration and its counts."""
    _call = dict(locals())                     # the acc_split fallback compiles again with these arguments
    const_place = const_place or os.environ.get("GFXC_CONST_PLACE") or "auto"
    if const_place not in CONST_PLACE_MODES:
        raise ValueError(f"const_place must be one of {CONST_PLACE_MODES}")
    plain_cpu = plain_cpu or os.environ.get("GFXC_PLAIN_CPU") or "auto"
    if plain_cpu not in C.PLAINC_MODES:
        raise ValueError(f"plain_cpu must be one of {C.PLAINC_MODES}")
    acc_split = acc_split or os.environ.get("GFXC_ACC_SPLIT") or "auto"
    if acc_split not in ACC_SPLIT_MODES:
        raise ValueError(f"acc_split must be one of {ACC_SPLIT_MODES}")
    try:
        quality = canon_quality(quality, "compile(quality=...)")
    except ValueError as e:
        raise CompileError(str(e)) from None
    objectives = [objectives] if isinstance(objectives, str) else list(objectives)
    bad = [o for o in objectives if o not in KNOWN_OBJECTIVES]
    if bad or not objectives:
        raise CompileError(f"unknown objective {', '.join(map(repr, bad)) or '(none given)'}; choose from "
                           f"{', '.join(KNOWN_OBJECTIVES)}")
    if batch < 1:
        raise CompileError(f"batch must be >= 1, not {batch}")
    out_criteria = out_criteria or os.environ.get("GFXC_OUT_CRITERIA") or "relaxed"
    if out_criteria not in H.OUT_CRITERIA:
        raise CompileError(f"output criteria must be one of {', '.join(H.OUT_CRITERIA)}, not {out_criteria!r}")
    try:                                       # malformed --output-kind / --out-tol fail before any work
        H.parse_kind_specs(output_kinds)
        H.parse_tols(out_tol)
    except H.HeadSpecError as e:
        raise CompileError(str(e)) from None
    if k is None or k < 1:
        raise CompileError(f"k (best plans kept per objective) must be >= 1, not {k}")
    if not (acc_budget_pts >= 0 and math.isfinite(acc_budget_pts)):
        raise CompileError(f"accuracy budget must be >= 0 points, not {acc_budget_pts:g}")
    if min_agree_pct is not None and not (0 <= min_agree_pct <= 100):
        raise CompileError(f"minimum agreement must be in [0, 100] %, not {min_agree_pct:g}")
    if frame_period is not None and not (frame_period > 0 and math.isfinite(frame_period)):
        raise CompileError(f"frame period must be > 0 seconds, not {frame_period:g}")
    # baseline = the input program's kernels; it picks the exactness reference (flavor) and the CPU-only
    # baseline the reported gains are quoted against (both baselines are always reported, cpu_baselines)
    if baseline not in BASELINE_FLAVOR:
        raise CompileError(f"baseline must be one of {sorted(BASELINE_FLAVOR)}")
    if flavor is None:
        flavor = BASELINE_FLAVOR[baseline]
    elif baseline == "plain-c" and flavor != "plainc":
        raise CompileError("baseline plain-c uses the plain-C reference (flavor plainc)")
    g = load_model(model, flavor)
    check_graph(g)
    if output_kinds or out_tol:                # unknown output names / keys fail in every mode
        try:
            H.build(g, [score_tensor(g, n) or n for n in g.outputs], False, output_kinds, out_tol, quiet_legacy=False)
        except H.HeadSpecError as e:
            raise CompileError(str(e)) from None
    try:
        prefix = E.check_prefix(prefix if prefix is not None else E.default_prefix(g.name))
    except ValueError as e:
        raise CompileError(str(e)) from None
    bd = load_board(board)
    if clock is not None:
        if table is not None:
            raise CompileError("give either a cost table or a clock, not both")
        cl = board_clocks(bd.name)
        if clock not in cl:
            raise CompileError(f"no cost table for clock {clock!r} on {bd.name} (available: {', '.join(cl) or 'none'})")
        table = str(cl[clock])
    if engine_wait not in (None, "poll", "irq"):
        raise CompileError(f"engine_wait must be poll or irq, not {engine_wait!r}")
    w = ram_image_misfit(bd.name, bd, g, batch) or nv_image_misfit(bd.name, g)   # before planning
    if w:
        raise ImageFitError(w)
    skipped, warns = {}, []
    if not C.has_energy_model(bd.name, table):   #: no energy model -> no energy / edp objectives
        skipped = {o: C.no_energy_text(bd.name) for o in objectives if o in C.ENERGY_OBJECTIVES}
        objectives = [o for o in objectives if o not in skipped]
        if skipped:
            warns.append(f"{C.no_energy_text(bd.name)}: skipped {', '.join(skipped)}")
    if "edp" in objectives and frame_period is not None:
        warns.append(EDP_PERIOD_WARNING)
    # (GFXC_ARCHIVE=1): every compile plans a fixed objective set in a fixed order and emits the requested
    # ones, so a requested objective's plan never depends on which others were requested. the set is the
    # default one (energy where the board has an energy model, cpu_free); a request with an opt-in objective (latency,
    # edp) plans the set before (latency, energy, cpu_free, edp; edp only without a frame period unless
    # requested), so opt-in requests plan exactly as before
    from .plan.planner import archive_enabled, archive_objectives, archive_select, plan_names, plan_from_names
    arch_on = archive_enabled()
    req_objs = list(objectives)
    if arch_on:
        objectives = [o for o in archive_objectives(req_objs)
                      if (o not in C.ENERGY_OBJECTIVES or C.has_energy_model(bd.name, table))
                      and (o != "edp" or frame_period is None or o in req_objs)]
    plan_objs = objectives or ["cpu_free"]     # the CPU-only plan comes from one planner objective
    x, x_test, cinfo = calibration_set(g, model, calib, quality, n_random, allow_random=allow_random_calib)
    if min_agree_pct is not None and "min_agree_pct" in cinfo:
        cinfo["min_agree_pct"] = float(min_agree_pct)
    strict = quality == "exact"
    hist = ConvHist(g) if not strict else None  # input histograms, accumulated as the reference batches run
    ref0 = RefStore(g, x, on_batch=hist)       # batched, bounded memory (spills to disk beyond the budget)
    gnotes = []
    if not strict:                             # engine conv floor-bias and dense-input gamma from the
        hist.apply()                           # calibration data
        gnotes = choose_dense_gamma(g, ref0, bd)
    steps = lower(g, bd, quality, batch, exact_silu=exact_silu, row_bands=row_bands, nband=nband)
    for i_, c_ in (nband_cap or {}).items():      # (_n6_band_fit): per-step band-count caps
        steps[int(i_)].nband_cap = int(c_)
    notes = gnotes + [f"{s.op.name}: {n}" for s in steps for n in s.notes]
    if batch < 2 or batch % 2:
        notes.append("gpu_batched variants need an even batch >= 2 (two half-batch lists); none offered")
    from . import seqtest as Q
    try:
        seq = Q.parse(accept_spec)
    except ValueError as e:
        raise CompileError(str(e)) from None
    oracle = Oracle(g, steps, bd, x, cinfo, strict, acc_budget_pts, x_test, ref_store=ref0, output_kinds=output_kinds,
                    out_tol=out_tol, seq=seq, out_criteria=out_criteria)
    if _confirmed:                                         # subset search: whole-split verdicts of earlier rounds
        oracle.confirmed.update(_confirmed)
    if (output_kinds or out_tol) and not oracle.heads:
        notes.append("--output-kind / --out-tol not used: " + ("exact mode (bit-exact plans only)" if strict else
                     f"the calibration data is labelled ({cinfo.get('kind')}): the labels decide"))
    check_graph(g, oracle.store.view(slice(0, 1)))
    check_calibration(oracle, cinfo, quality, allow_weak_calib)
    ref_vals = oracle.store
    # per-variant simulator check, demotions (screen_variants)
    warns += screen_variants(g, steps, bd, ref_vals, quality, notes, oracle=oracle,
                             subset=(np.sort(oracle.seq_order[:oracle.seq.screen]) if oracle.seq is not None
                                     and oracle.seq.screen else None))
    cm = C.CostModel.load(bd.name, bd, table)
    cm.acc_split = acc_split == "auto" and C.acc_split_supported(cm)
    if C.acc_split_supported(cm):
        notes.append("conv accumulators: own arena pinned in its own SRAM block, conv lists costed with planes and "
                     "accumulators in different blocks" if cm.acc_split else
                     "conv accumulators: shared engine arena (acc_split off), conv lists costed with planes and "
                     "accumulators in one SRAM block")
    lut_model_data(cm, g, model, steps, bd, ref_vals, cinfo, calib, quality)
    if engine_wait:
        cm.engine_wait_override = engine_wait
    cm.io_mem = io_mem                         # run_io (None: env GFXC_IO_MEM, else the fastest on-chip RAM)
    if min_gain_pct is not None and str(min_gain_pct) != "auto":
        if not float(min_gain_pct) >= 0:
            raise CompileError(f"minimum gain must be >= 0 %, not {min_gain_pct}")
        cm.min_gain_override = float(min_gain_pct)
    pc_steps = C.offer_plainc(cm, steps, g, plain_cpu)
    if pc_steps:
        notes.append(f"{C.PLAINC_VARIANT}: generated plain-C loop offered on step(s) {pc_steps} (measured "
                     f"{C.PLAINC_IMPL} rows at their shapes)")
    for s in steps:
        C.variant_costs(cm, s, g, batch)
    problem = C.build_problem(cm, steps, g, batch, frame_period)
    notes += cm.notes
    src = "--min-gain" if getattr(cm, "min_gain_override", None) is not None else (
        "GFXC_MIN_GAIN" if os.environ.get("GFXC_MIN_GAIN", "auto") != "auto" else C.table_margin(cm)[1])
    if problem.min_gain <= 0:
        notes.append("cost-model margin off")
    elif problem.margin == "kind":
        notes.append("cost-model margin (F4, GFXC_MARGIN=kind): a plan whose gain over CPU-only rests on "
                     "estimated costs (CPU kernels without their shape's row; engine pack / combine / conversion "
                     "stages without their geometry's row) must gain more than the error of those parts, each at its "
                     "own kind's leave-one-out error")
    else:
        notes.append(f"cost-model margin: a plan whose gain over CPU-only rests on extrapolated cost rows "
                     f"{'(CPU kernels) ' if problem.margin == 'table' else ''}must gain more than "
                     f"{problem.min_gain * 100:.1f} % ({src})")

    simulate = oracle.simulate
    # budget on the calibration data: real labelled set -> accuracy (AUC) within acc_budget_pts of the
    # CPU path; real unlabelled -> top-1 agreement or max |e| <= FIDELITY_MAX_LSB; random -> agreement / max 1 LSB
    accuracy_check = oracle.check
    # archive: verified plans of every planner call of this compile (Problem-independent names) and the
    # energy / edp run's memory-decision check
    actx = {"plans": [], "ids": set(), "fits": None}

    def _run(problem, objs=None):
        if not arch_on:
            return run_planner(problem, objs or plan_objs, k=k, quality="exact" if quality == "exact" else "best_effort",
                               err_budget=None, accuracy_check=accuracy_check if quality == "bounded" else None,
                               with_pareto=False, work_limit=work_limit, time_limit_s=time_limit_s)
        ckey = None
        if plan_cache_mode() is not None:
            if "check_fp" not in actx:     # the accuracy check's inputs, once per compile
                actx["check_fp"] = plan_cache_key((g, x, sorted((k_, repr(v_)) for k_, v_ in cinfo.items()),
                                                   acc_budget_pts, out_criteria, accept_spec, repr(_confirmed),
                                                   quality))
            ckey = None if actx["check_fp"] is None else plan_cache_key(
                (actx["check_fp"], problem, list(objs or plan_objs), k, quality, work_limit, time_limit_s,
                 list(actx["plans"]), actx.get("fits_key")))
        rep_ = plan_cache_get(ckey)
        if rep_ is None:
            rep_ = run_planner(problem, objs or plan_objs, k=k, quality="exact" if quality == "exact" else "best_effort",
                               err_budget=None, accuracy_check=accuracy_check if quality == "bounded" else None,
                               with_pareto=False, work_limit=work_limit, time_limit_s=time_limit_s,
                               known_plans=list(actx["plans"]), fits=actx["fits"])
            plan_cache_put(ckey, rep_)
        for p_ in getattr(rep_, "archive", []):
            t_ = plan_names(problem, p_)
            if t_ not in actx["ids"]:
                actx["ids"].add(t_)
                actx["plans"].append(t_)
        return rep_

    def _plan(problem, objs=None):
        try:
            return _run(problem, objs)
        except InfeasibleError as e:          # (M30): model too large / period too short is a user error
            raise CompileError(f"{g.name} on {bd.name}: {e}") from None
        except SolverError as e:              # F5: the solver failed; the problem may well be feasible
            raise CompileError(f"{g.name} on {bd.name}: {e} (raise time_limit_s or report it)") from None

    def _pre_plan(problem, objs=None):
        """Plans for the memory decisions (CPU arena memory, constant placement) made before the final costs exist
        (F2). The frame period is checked on the final, placed costs only: when the CPU-only plan misses the
        period on these pre-placement costs (constant placement lowers CPU costs), the decisions are planned on the
        same problem without the period. -> (problem the report was planned on, report)."""
        if frame_period is None:
            return problem, _plan(problem, objs)
        try:
            return problem, _run(problem, objs)
        except InfeasibleError:
            free = with_caps(C.build_problem(cm, steps, g, batch, None), pcap)
            return free, _plan(free, objs)

    def spec(problem, name, p, m, objs) -> E.PlanSpec:
        d = plan_to_dict(problem, p, m)
        q = E.PlanSpec(name, [r["variant"] for r in d["steps"]], d["steps"], p.between_on, d["metrics"],
                          list(objs), d["copies"], d["memories_powered"], d["memories_retained"],
                          planner_peaks(problem, p), d.get("gate_levels"), d.get("idle_state", 0),
                          wake_lead(problem, d.get("idle_state", 0)), d.get("mem_gate"))
        q.acc_split = cm.acc_split                     # conv accumulators in their own arena
        if q.mem_gate:                                 # where a gated plan's list heap lives (planner_agreement)
            q.gate_heap = sorted({gt.heap_memory for gt in problem.board.mem_gate.values() if gt.heap_memory})
        return q

    def add(plans, q):
        # same code only with the same low-power settings too (objective-aware levels)
        key = lambda q: (tuple(q.choices), tuple(r["memory"] for r in q.rows), tuple(r["gpu"] for r in q.rows),
                         q.between_on, tuple((r.get("gate_level"), r.get("wait_level")) for r in q.rows),
                         (q.gate_levels or {}).get("start"), (q.gate_levels or {}).get("between"), q.idle_state,
                         repr(q.mem_gate), q.wait)
        for o in plans:
            if key(o) == key(q):
                o.objectives += q.objectives
                return o
        plans.append(q)
        return q

    # the memory decisions (CPU arena in PSRAM, constant placement) are planned on the latency and
    # cpu_free plans only (mem_decisions "time", default); the energy / edp objectives are planned afterwards under
    # those decisions, within the RAM they leave, so requesting them never changes the latency / cpu_free plans.
    # mem_decisions "all" (GFXC_MEM_DECISIONS=all, CLI --mem-decisions all) restores one run over every objective.
    # Neither latency nor cpu_free requested (e.g. energy only): the decisions come from the requested plans, as "all".
    mdm = mem_decision_mode(mem_decisions)
    e_objs = [o for o in objectives if o in C.ENERGY_OBJECTIVES]
    split = mdm == "time" and any(o in TIME_OBJECTIVES for o in plan_objs)
    # the decisions come from cpu_free by default; from latency and cpu_free when an opt-in objective is
    # requested (as before)
    dec_objs = decision_objectives(req_objs, plan_objs) if split else plan_objs
    pcap = {}                                  # planning capacities below the physical ones (internal_cpu_cap)
    phys0 = dict(problem.board.mem_capacity)
    pre_problem, rep = _pre_plan(problem, dec_objs)
    # esp32p4: the CPU arena is internal RAM unless both arenas cannot fit there; then it goes to real PSRAM
    # (GFX_PSRAM_MEM), its CPU steps cost with the PSRAM rows, and the steps are re-costed and re-planned
    cpu_arena_psram = False
    if C.BOARDS[bd.name].get("cpu_mem_rows") and not arenas_fit_internal(cm, pre_problem, rep):
        cpu_arena_psram = cm.cpu_arena_psram = True
        for s in steps:
            C.variant_costs(cm, s, g, batch)
        problem = C.build_problem(cm, steps, g, batch, frame_period)
        pre_problem, rep = _pre_plan(problem, dec_objs)
        notes.append("CPU arena in PSRAM: the arenas of the planned plans do not fit internal RAM with the CPU scratch "
                     "(its CPU steps cost with the PSRAM kernel rows, sparse: estimate)")
    elif C.BOARDS[bd.name].get("cpu_mem_rows"):
        # the CPU arena stays in internal RAM: its psram-labelled bytes share internal RAM with the engine arena,
        # so they are planned within the room the CPU-only plan's engine arena leaves (internal_cpu_cap); the
        # decision plans are planned again when one of them exceeds it
        pcap = internal_cpu_cap(bd.name, pre_problem, rep)
        if pcap:
            over_ = [p_ for _, p_ in _rep_peaks(pre_problem, rep)
                     if any(p_.get(m_, 0) + pre_problem.board.mem_reserved.get(m_, 0) > v_ for m_, v_ in pcap.items())]
            same_ = pre_problem is problem             # not deferred (F2): keep them one object
            problem = with_caps(problem, pcap)
            if over_:
                pre_problem, rep = _pre_plan(problem, dec_objs)
                notes.append("CPU arena in internal RAM: its psram-labelled buffers planned within " +
                             ", ".join(f"{m_} {v_} B" for m_, v_ in pcap.items()) + " (the internal RAM the CPU-only "
                             f"plan's engine arena leaves); {len(over_)} decision plan(s) exceeded it, planned again")
            else:
                pre_problem = problem if same_ else with_caps(pre_problem, pcap)
    # constant placement: when the model's constants stream through the cache, put them in internal RAM
    # (after the arenas) or PSRAM, re-cost and re-plan once with that placement (it lowers CPU costs only)
    const_mode = const_place
    placed, const_place, note = apply_const_place(cm, g, steps, batch, frame_period, pre_problem, rep, const_place)
    dec_rep, dec_problem = rep, pre_problem
    deferred = pre_problem is not problem
    if const_place:
        problem = with_caps(placed, pcap)
        rep = _plan(problem, dec_objs)
        g_ = const_place_guard(cm, g, steps, batch, frame_period, problem, rep, const_place, dec_objs,
                               lambda P_, o_: _plan(with_caps(P_, pcap), o_))
        if g_ is not None:                    # the final plans' arenas leave less internal RAM than the
            dec_problem, dec_rep = problem, rep   # placement took; placed again for them and re-planned once
            problem, rep, const_place, note2 = g_
            problem = with_caps(problem, pcap)
            note = note + "; " + note2
        notes.append(note)
    elif deferred:                            # F2: decisions planned without the period; plan with it now
        rep = _plan(problem, dec_objs)
    if deferred:
        notes.append(f"frame period {frame_period * 1e3:.4g} ms: below the CPU-only latency before constant placement; "
                     f"the memory decisions were planned without it and the period checked on the placed costs "
                     f"(F2)")
    for s in steps:
        s.const_mem = const_place.get(s.op.name, "flash")
    phys_cap = {**dict(problem.board.mem_capacity), **{m_: v_ for m_, v_ in phys0.items() if m_ in pcap}}

    def fit_loop(problem, rep, objs, emit, with_cpu_only):
        """Arena fit: the planner bounds the live bytes per memory; the live-range allocator can need more
        (fragmentation), and check_arenas then rejects the plan. Re-plan `objs` with that memory's planner capacity
        set below the largest planner peak (+ reserved) by the overflow, up to ARENA_REPLANS times, so the planner
        moves tensors to another memory instead. Runs after the PSRAM-arena and constant-placement re-plans
        on their Problem; the latency / cpu_free plans and the energy / edp plans fit separately.
        a lowered capacity never goes below what the memory must hold whatever the plan (pinned_bytes: the
        graph inputs arriving there + reserved); then the inputs move to the next CPU memory that holds them
        (next_input_memory). When the CPU-only plan fits by itself (the overflow is another plan's, e.g. an engine
        list heap above the default, issue A) and a re-plan is infeasible (the lowered capacity also excludes
        every CPU-only placement) or the last re-plan still overflows, the plans of that round that do not fit are
        dropped and their objectives take its CPU-only plan. Otherwise the compile stops with ArenaFitError; plans
        whose arenas do not fit are never kept. (acc_split): plans whose arenas fit but whose image does not
        fit below the accumulator pin (pin_overflow) are re-planned within the pin room on pin_problem (D/AVE list
        heap counted), the room lowered by the overflow in later rounds; when that fails (still over after
        ARENA_REPLANS rounds, no plan fits, a capacity overflows) the plans before it are kept and acc_pin /
        _nband_pin_choice (two more compiles) decide as before. -> (report, [(name, plan, metrics,
        objectives)], problem)."""
        over_txt, last = "", None
        sub = None                                     # GFXC_FIT_REPLAN=over: objectives to re-plan (None = all)
        pprob = pin_prev = None     # planning problem within the accumulator pin room, the round before it

        def fallback(rep, items, of, problem, why):
            """Drop the plans that overflow; objectives whose chosen plan is dropped take the CPU-only plan."""
            cpu = rep.objectives[objs[0]].cpu_only
            kept, dropped = [], []
            for it, q in zip(items, of):
                if q.arena_over and it[0] != "cpu_only":
                    dropped.append(it[0])
                    if it[0] in emit:
                        r_ = rep.objectives[it[0]]
                        r_.chosen, r_.chosen_is_cpu_only = cpu, True
                        r_.notes.append("chosen plan's generated arenas do not fit on-chip memory; CPU-only")
                        kept.append((it[0], *cpu, it[3]))
                    continue
                kept.append(it)
            specs = []
            for name, p, m, o in kept:
                add(specs, spec(problem, name, p, m, o))
            if arena_overflow(specs, steps, g, batch, problem, bd.name, phys_cap, cpu_arena_psram):
                raise ArenaFitError(f"{g.name} on {bd.name}: the generated arenas do not fit ({over_txt}) even "
                                    f"with only the plans that fit by themselves")
            notes.append(f"arena fit: {why}; dropped {', '.join(dropped)} (their arenas + engine heap do not fit "
                         f"on-chip memory: {over_txt}); their objectives use the CPU-only plan")
            warns.append(f"plans {', '.join(dropped)} dropped: generated arenas do not fit on-chip memory "
                         f"({over_txt}); their objectives use the CPU-only plan")
            return rep, kept, problem

        for attempt in range(ARENA_REPLANS + 1):
            if attempt:
                try:
                    if pprob is not None:          # within the accumulator pin room (pin_problem)
                        rep = _plan(pprob, objs)
                    elif sub is None:
                        rep = _plan(problem, objs)
                    else:                          # flag: only the objectives whose plans overflowed
                        r_new = _plan(problem, sub)
                        for o in objs:
                            if o not in sub:
                                rep.objectives[o].notes.append(
                                    "arena fit (GFXC_FIT_REPLAN=over): its plans fit; kept from the round "
                                    "before, not re-planned within the lowered capacity")
                        r_new.objectives = {o: (r_new.objectives[o] if o in sub else rep.objectives[o])
                                            for o in objs}
                        r_new.pool = list(r_new.pool) + [(so, p_) for so, p_ in (rep.pool or []) if so not in sub]
                        rep = r_new
                except CompileError as e:
                    if pprob is not None:          # keep the plans before; acc_pin / decide
                        notes.append(f"arena fit: no plan fits the accumulator pin room ({str(e)[:160]}); kept the "
                                     f"plans before it")
                        return pin_prev
                    if last is not None:
                        return fallback(*last, f"re-planning within the lowered capacity is infeasible "
                                               f"({str(e)[:160]})")
                    raise ArenaFitError(f"{g.name} on {bd.name}: the generated arenas do not fit ({over_txt}) and "
                                        f"re-planning within the lowered capacity is infeasible: {str(e)[:300]}") \
                        from None
            items = []
            if with_cpu_only:
                items.append(("cpu_only", *rep.objectives[cpu_only_source(objs)].cpu_only, []))
            for obj in emit:
                items.append((obj, *rep.objectives[obj].chosen, [obj]))
            if topk:                                   # the planner's other accepted top-k plans, <objective>_<rank>
                for obj in emit:
                    for rank, (p, m) in enumerate(rep.objectives[obj].top_k[1:], 2):
                        items.append((f"{obj}_{rank}", p, m, [f"{obj}#{rank}"]))
            specs, of = [], []
            for name, p, m, o in items:
                of.append(add(specs, spec(problem, name, p, m, o)))
            over = arena_overflow(specs, steps, g, batch, problem, bd.name, phys_cap, cpu_arena_psram)
            if over and pprob is not None:         # the pin re-plan overflows a capacity: the round before
                notes.append("arena fit: the plans within the accumulator pin room exceed a capacity; kept the plans "
                             "before them")
                return pin_prev
            bphys = replace(problem.board, mem_capacity=phys_cap)    # the pin regions lie in the physical memory
            pv = pin_overflow(bd.name, bphys, specs) if not over and cm.acc_split else {}
            if pv:
                # the arenas fit, the image below the accumulator pin does not (acc_pin would fail and
                # compile twice more): plan again within that room, counting every D/AVE list's heap
                # (pin_problem); after ARENA_REPLANS rounds the first plans are kept and acc_pin / decide
                gm_, v_ = next(iter(pv.items()))
                if attempt == ARENA_REPLANS:
                    notes.append(f"arena fit: the image below the accumulator pin still exceeds its room by {v_} B "
                                 f"after {ARENA_REPLANS} re-plans; kept the first plans")
                    if pin_prev is None:               # no pin re-plan yet (the rounds fitted the capacities)
                        break
                    return pin_prev
                if pprob is None:
                    pin_prev = (rep, items, problem)
                    pprob = pin_problem(problem, steps, g, batch, bd.name, specs, phys_cap)
                else:                              # as the arena fit: the largest planner peak there must drop by v
                    cp_ = dict(pprob.board.mem_capacity)
                    pk_ = max(_peak_or_0(pprob, it[1], gm_) for it in items)
                    cp_[gm_] = min(cp_[gm_], pk_ + int(pprob.board.mem_reserved.get(gm_, 0))) - v_ - E.A.ALIGN
                    pprob = replace(pprob, board=replace(pprob.board, mem_capacity=cp_))
                kw_ = dict(pprob.caps_without_heap).get(gm_)
                notes.append(f"arena fit: the image below the accumulator pin exceeded its room by {v_} B; "
                             f"re-planned within {pprob.board.mem_capacity[gm_]} B of {gm_} with every D/AVE list's "
                             f"heap counted" + (f", and within the earlier planner capacity there ({kw_} B without "
                                                f"the list heap)" if kw_ is not None else "") + "")
                continue
            if not over:
                break
            over_txt = ", ".join(f"{m_} arenas + reserved exceed its {phys_cap.get(m_)} B by {v} B"
                                 for m_, v in over.items())
            cpu_q = of[0] if with_cpu_only else None
            cpu_fits = cpu_q is not None and not cpu_q.arena_over        # the CPU-only plan fits by itself
            sub = None
            if FIT_REPLAN == "over" and (cpu_q is None or not cpu_q.arena_over):
                # objectives with an overflowing chosen or top-k plan (<obj> / <obj>_<rank>); the others keep theirs
                bad = {it[0] if it[0] in objs else it[0].rsplit("_", 1)[0] for it, q in zip(items, of) if q.arena_over}
                sub = [o for o in objs if o in bad]
                if not sub or len(sub) == len(objs):
                    sub = None
            last = (rep, items, of, problem) if cpu_fits else None
            if attempt == ARENA_REPLANS:
                if cpu_fits:
                    return fallback(*last, f"still exceeded after {ARENA_REPLANS} re-plans")
                raise ArenaFitError(f"{g.name} on {bd.name}: the generated arenas do not fit ({over_txt}) after "
                                    f"{ARENA_REPLANS} re-plans with lowered planner capacities")
            cap = dict(problem.board.mem_capacity)
            moved = []
            for m_, v in over.items():                 # the planner's peak + reserved must drop by the overflow
                pk = max(int(p.planner_mem["peak"].get(m_, (0, 0))[0]) for p in specs)
                cap[m_] = min(cap[m_], pk + problem.board.mem_reserved.get(m_, 0)) - v - E.A.ALIGN
            for m_ in [m for m in cm.cfg["cpu_mems"] if m in over] + [m for m in over if m not in cm.cfg["cpu_mems"]]:
                floor = pinned_bytes(problem, m_)
                if cap[m_] < floor:                    # below what the memory holds whatever the plan
                    rsv = int(problem.board.mem_reserved.get(m_, 0))
                    nxt = (next_input_memory(problem, cm.cfg["cpu_mems"], m_, cap)
                           if problem.input_memory == m_ and cap[m_] >= rsv else None)
                    if nxt is None:
                        raise ArenaFitError(
                            f"{g.name} on {bd.name}: the generated arenas do not fit ({over_txt}); {m_} would need a "
                            f"planner capacity of {cap[m_]} B, below the {floor} B it holds whatever the plan "
                            f"(reserved {rsv} B" + (f" + graph inputs {floor - rsv} B)" if floor > rsv else ")")
                            + (", and no other CPU memory holds the inputs"
                               if floor > rsv and cap[m_] >= rsv else ""))
                    moved.append(f"graph inputs {problem.input_memory} -> {nxt}")
                    problem = replace(problem, input_memory=nxt)
            notes.append(f"arena fit: allocator arenas exceeded {', '.join(f'{m_} by {v} B' for m_, v in over.items())};"
                         f" re-planned with planner capacity {', '.join(f'{m_} {cap[m_]} B' for m_ in over)}"
                         + (f"; {', '.join(moved)}: the lowered capacity no longer holds them"
                            if moved else ""))
            problem = replace(problem, board=replace(problem.board, mem_capacity=cap))
        return rep, items, problem

    sleep_plans = {}                         # plan name -> Problem of the N6 sleep run (wait mode wfi)
    if not split:
        rep, items, problem = fit_loop(problem, rep, plan_objs, objectives, True)
    else:
        t_emit = [o for o in objectives if o in TIME_OBJECTIVES]
        rep, items, problem_t = fit_loop(problem, rep, dec_objs, t_emit, True)
        if e_objs:
            lim = mem_limits(cm, [(dec_problem, dec_rep), (problem_t, rep)], cpu_arena_psram,
                             const_place_mode=const_mode)
            if "latency" not in dec_objs:
                # (default regime): the energy / edp plans may use the RAM the memory decisions really
                # leave, not only the cpu_free plans' peaks (with latency among the decision plans, its larger
                # peaks gave the energy plans that room before)
                lim = decided_limits(cm, g, problem_t, lim, cpu_arena_psram)
            problem_e = cap_problem(replace(problem, input_memory=problem_t.input_memory,   # one input buffer
                                            board=replace(problem.board, mem_capacity=phys_cap)), lim)
            if lim:
                notes.append("memory decisions from the latency / cpu_free plans: energy / edp plans "
                             "planned within " + limits_text(lim))
            if arch_on and lim:     # archive plans of other calls must fit the memory decisions
                actx["fits"] = lambda o, p_, P_=problem_e, L_=lim: within_limits(P_, p_, L_)
                actx["fits_key"] = repr(sorted((k_, repr(v_)) for k_, v_ in lim.items()))
            try:
                rep_e = _plan(problem_e, e_objs)
            except CompileError as e:
                rep_e = None
                notes.append(f"energy / edp objectives: no plan fits the memory decisions of the latency / cpu_free "
                             f"plans ({str(e)[:200]}); not emitted")
                warns.append(f"energy / edp plans dropped: none fits the latency / cpu_free memory decisions")
            if rep_e is not None:
                try:
                    rep_f, items_e, problem_f = fit_loop(problem_e, rep_e, e_objs, e_objs, False)
                    if problem_f.input_memory != problem_t.input_memory:      # all plans share one input memory
                        raise ArenaFitError(f"the energy / edp plans fit only with the graph inputs in "
                                            f"{problem_f.input_memory}, the latency / cpu_free plans keep them in "
                                            f"{problem_t.input_memory}")
                    rep_e = rep_f
                except ArenaFitError as e:   # fall back to the CPU-only plan the latency fit emitted (fits)
                    cpu = rep.objectives[cpu_only_source(dec_objs)].cpu_only
                    items_e = []
                    for o in e_objs:
                        r_ = rep_e.objectives[o]
                        r_.chosen, r_.chosen_is_cpu_only = cpu, True
                        r_.notes.append("generated arenas of the energy / edp plans do not fit on-chip memory; "
                                        "CPU-only")
                        items_e.append((o, *cpu, [o]))
                    notes.append(f"energy / edp objectives: {str(e)[:300]}; their CPU-only plan is used")
                    warns.append("energy / edp objectives use the CPU-only plan: the arenas of their plans do not "
                                 "fit on-chip memory")
            if rep_e is not None:
                kept = []
                for name, p, m, o in items_e:
                    if lim and not within_limits(problem_e, p, lim):
                        notes.append(f"{name}: plan exceeds the memory decisions of the latency / cpu_free plans "
                                     f"({limits_text(lim)}); dropped")
                        if name in e_objs:          # the objective falls back to its CPU-only plan (always fits)
                            r_ = rep_e.objectives[name]
                            r_.chosen, r_.chosen_is_cpu_only = r_.cpu_only, True
                            r_.notes.append("chosen plan exceeded the latency / cpu_free memory decisions; CPU-only")
                            kept.append((name, *r_.cpu_only, o))
                        continue
                    kept.append((name, p, m, o))
                actx["fits"], actx["fits_key"] = None, None
                # every objective also considers the other objectives' accepted plans of both runs
                # (energy / edp: those within the memory decisions)
                if arch_on:         # the energy / edp picks were made in their run (archive incl. the time
                    # run's plans, within the memory decisions); the time objectives pick again from the whole archive
                    arch_t = [q for q in (plan_from_names(problem_t, t_) for t_ in actx["plans"]) if q is not None]
                    t_objs = [o for o in rep.objectives if o not in e_objs]
                    g_of = lambda o: [o]                                       # noqa: E731 (cpu_guard "objective")
                    before = list(items)
                    snap = {o: (r_.chosen, r_.chosen_is_cpu_only, r_.top_k, r_.search, list(r_.notes))
                            for o in t_objs for r_ in [rep.objectives[o]]}
                    changed = archive_select(rep.objectives, arch_t, lambda o: problem_t,
                                             lambda o, g_: rep.objectives[g_].cpu_only[1], g_of, k=k,
                                             objectives=t_objs)
                    for o in changed:
                        items = swap_items(items, o, rep.objectives[o], topk)
                    if changed:
                        specs_ = []
                        for name_, p_, m_, o_ in items + kept:
                            add(specs_, spec(problem_t, name_, p_, m_, o_))
                        over_ = arena_overflow(specs_, steps, g, batch, problem_t, bd.name, phys_cap, cpu_arena_psram)
                        pin_ = {}
                        if not over_ and cm.acc_split:   # nor may the pick undo the fit loop's pin room
                            bphys_ = replace(problem_t.board, mem_capacity=phys_cap)
                            pin_ = pin_overflow(bd.name, bphys_, specs_)
                            if pin_:
                                specs_b = []
                                for name_, p_, m_, o_ in before + kept:
                                    add(specs_b, spec(problem_t, name_, p_, m_, o_))
                                arena_overflow(specs_b, steps, g, batch, problem_t, bd.name, phys_cap,
                                               cpu_arena_psram)
                                if pin_overflow(bd.name, bphys_, specs_b):   # over before too: acc_pin decides
                                    pin_ = {}
                        if over_ or pin_:     # the report keeps the plans that are emitted (drops included)
                            items = before
                            for o, (c_, ci_, tk_, se_, no_) in snap.items():
                                r_ = rep.objectives[o]
                                r_.chosen, r_.chosen_is_cpu_only, r_.top_k, r_.search, r_.notes = c_, ci_, tk_, se_, no_
                            why_ = (f"the generated arenas would not fit ({over_})" if over_ else
                                    f"the image below the accumulator pin would not fit ({pin_})")
                            notes.append(f"archive pick for {', '.join(changed)} reverted: {why_}")
                        else:
                            for o, (a_, b_) in changed.items():
                                notes.append(f"{o}: verified-plan archive pick {a_:.6g} -> {b_:.6g}")
                xo = {} if arch_on else cross_objective_check(problem_e, rep, rep_e, e_objs, lim, problem_t)
                for o, src in xo.items():
                    if o in e_objs:
                        kept = swap_items(kept, o, rep_e.objectives[o], topk)
                        notes.append(f"{o}: the {src} plan is better on {o} within the memory decisions than the "
                                     f"{o} search's plan; chosen (cross-objective check)")
                    else:
                        items = swap_items(items, o, rep.objectives[o], topk)
                        notes.append(f"{o}: the {src} plan (energy / edp run) is better on {o} than the {o} "
                                     f"search's plan; chosen (cross-objective check; the memory decisions "
                                     f"stay those of the latency / cpu_free plans they were made with)")
                items += kept
                rep.objectives.update(rep_e.objectives)
                cm_s = C.sleep_model(cm)
                if cm_s is not None:
                    items = _n6_sleep_run(cm_s, steps, g, batch, frame_period, problem_e, problem_t, rep, rep_e,
                                          e_objs, lim, items, topk, arch_on, actx, _plan, fit_loop, notes, warns,
                                          sleep_plans)
        problem = problem_t
    if problem.board.mem_capacity != phys_cap:          # report and check against the physical capacities
        problem = replace(problem, board=replace(problem.board, mem_capacity=phys_cap))
    planned_items = []                       # the plans of the objectives planned but not requested
    if arch_on and req_objs != objectives:   # emit the requested objectives only
        rep.planned_objectives = dict(rep.objectives)   # the choice and the pin compare over the planned set
        planned_items = [it for it in items if it[0] != "cpu_only" and it[0].rsplit("_", 1)[0] not in req_objs
                         and it[0] not in req_objs]
        items = [it for it in items if it[0] == "cpu_only" or it[0] in req_objs
                 or (it[0].rsplit("_", 1)[0] in req_objs and it[0].rsplit("_", 1)[-1].isdigit())]
        items = [(n_, p_, m_, [x for x in o_ if x.split("#")[0] in req_objs]) for n_, p_, m_, o_ in items]
        rep.objectives = {o: r_ for o, r_ in rep.objectives.items() if o in req_objs}
        objectives = [o for o in objectives if o in req_objs]
    items = image_fit(items, problem, rep, objectives, lambda name, p, m, o: spec(problem, name, p, m, o), add,
                      steps, g, batch, bd.name, cpu_arena_psram, notes, warns, heap=ppa_heap_model(bd.name, table))
    plans: list[E.PlanSpec] = []
    for name, p, m, o in items:
        if name in sleep_plans:              # costed on the sleep run's Problem, built with GFX_N6_SLEEP=1
            q = spec(sleep_plans[name], name, p, m, o)
            q.wait = "wfi"
            add(plans, q)
        else:
            add(plans, spec(problem, name, p, m, o))
    for name, names in (force or {}).items():
        # entries "variant" or "variant@memory"; GPU powered exactly during GPU steps, gated between frames. A
        # secondary unit's variant is "<b>@<unit>" or "<b>@<unit>@memory" (the name itself is tried first)
        vm = [(n, None) if "@" not in n or any(v.name == n for v in problem.steps[i].variants) else
              tuple(n.rsplit("@", 1)) for i, n in enumerate(names)]
        idx = tuple(next(j for j, v in enumerate(problem.steps[i].variants) if v.name == n) for i, (n, _) in enumerate(vm))
        mem = tuple(m if m is not None else problem.steps[i].variants[idx[i]].placements[0]
                    for i, (_, m) in enumerate(vm))
        p = Plan(idx, tuple(problem.steps[i].variants[j].uses_gpu for i, j in enumerate(idx)), False, mem)
        m = evaluate(problem, p)
        if not m.feasible:
            raise CompileError(f"forced plan {name} infeasible: {m.reason}")
        plans.append(spec(problem, name, p, m, []))
    # pin the accumulator arena at an SRAM block boundary above everything else the image holds there; when it
    # does not fit, compile again with one shared arena (and the same-block conv costs)
    # subset search (seq search=N): candidates were judged on N samples; every emitted plan with inexact
    # variants is now confirmed on the whole split. A failed confirmation is a cut on its inexact-variant set and the
    # compile runs again with the verdicts so far (at most SEARCH_ROUNDS times, then on the whole split throughout).
    if oracle.seq is not None and oracle.seq.search and not strict:
        conf = dict(oracle.confirmed)
        failed = []
        for p in plans:
            sig = oracle.inexact_sig(p.choices)
            if sig and sig not in conf:
                conf[sig] = oracle.confirm(p.choices)
                if not conf[sig]:
                    failed.append(p.name)
        if failed:
            conf["_rounds"] = (_confirmed or {}).get("_rounds", 0) + 1
            raise _Replan(conf, failed)
        oracle.seq_stats["confirm_rounds"] = (_confirmed or {}).get("_rounds", 0)
    acc_addr = None
    if cm.acc_split:
        # the pin holds the plans of every planned objective, emitted or not, so whether it fits (and the
        # compiles that follow) does not depend on which objectives were requested
        pin_plans = list(plans)
        for name, p, m, o in planned_items:
            pin_plans.append(spec(problem, name, p, m, o))
        for p in pin_plans:
            E.emit_plan(steps, g, p, batch, problem.input_memory, C.BOARDS[bd.name]["gpu_mem"], "")
        acc_addr, why = acc_pin(bd.name, problem.board, pin_plans)
        if why:
            # the fallback compiles emit nothing; the chosen result is emitted once here, so a later compile can never
            # leave its files in out_dir under another result (_nband_pin_choice compiles twice)
            r2 = compile(**{**_call, "acc_split": "off", "out_dir": None})
            r2.notes.append(f"conv accumulators: {why}; compiled with one shared engine arena, conv lists costed with "
                            "planes and accumulators in one SRAM block")
            r2 = _nband_pin_choice(_call, pin_plans, r2, why)
            if out_dir:
                r2.out_dir = out_dir
                r2.files = emit_c(r2)
            return r2
    res = CompileResult(g, bd.name, quality, batch, steps, problem, rep, plans, x, out_dir, notes=notes)
    res.sleep_problem = next(iter(sleep_plans.values()), None)   # the energy / edp plans' Problem (N6 sleep)
    warns = warns + list_wait_warnings(problem, plans, bd.value("limits.list_wait_s"))
    res.acc_addr = acc_addr
    res.extra_warnings, res.objectives_skipped = warns, skipped
    res.energy_model = C.has_energy_model(bd.name, table)
    res.baseline = baseline
    res.prefix = prefix
    res.const_place = dict(const_place)
    res.plain_cpu = plain_cpu
    res.table = table                     # the cost table the steps were costed with (None: board default)
    res.clock = {"table": cm.table_name, "clock": Path(cm.table_name).stem[len(bd.name) + 1:],
                 "cpu_hz": cm.f_cpu, "default": cm.table_name == C.BOARDS[bd.name]["table"],
                 # the engine's own clock (ESP32-P4: SYS_CLK) when the table states it; else its gpu_hz
                 "engine_hz": float((cm.table.get("clocks") or {}).get("engine_hz") or cm.f_gpu)}
    res.cpu_arena_psram = cpu_arena_psram
    res.acc_split = cm.acc_split
    res.mem_decisions = mdm
    res.cpu_baselines = cpu_baselines(res, objectives, frame_period, quality)
    if any(op.attrs.get("rounding") == "half_up" for op in g.ops):
        notes.append("plain-c reference: windowed AVERAGE_POOL_2D rounds half up (boards' plain-C cpu_pool2); its CPU "
                     "variant is a generated C loop, not CMSIS-NN arm_avgpool_s8 (round half away from zero); costed "
                     "with the CMSIS-NN pool row [estimate; the plain-C pool rows are 0.26-0.47x of it on apollo4p]")
    res.calib_info = public_info(cinfo, acc_budget_pts)
    if oracle.seq is not None:                                 # the sequential acceptance and its counts
        res.calib_info["acceptance"] = oracle.seq_public()
        res.calib_info["criterion"] += "; " + oracle.seq.text()
    res.output_kinds, res.out_tol = output_kinds, out_tol   # gfxc.baselines.accuracy_oracle rebuilds the check
    res.out_criteria = out_criteria
    res.calib_full, res.calib_test, res.oracle = cinfo, x_test, oracle
    do_heldout = heldout if heldout is not None else os.environ.get("GFXC_HELDOUT", "on").lower() not in ("off", "0",
                                                                                                         "no")
    if quality == "bounded" and x_test is not None and not do_heldout:
        notes.append("held-out test split not scored (heldout off / GFXC_HELDOUT=off): accuracy_test is empty")
    for p in plans:
        res.accuracy[p.name] = dict(simulate(p.choices), split="calibration")
        if (oracle.seq is not None and oracle.seq.check == "seq" and quality == "bounded"
                and cinfo.get("kind") != "auc"):
            cert = oracle.certificate(p.choices)                 # per-plan statistical certificate
            res.accuracy[p.name]["certificate"] = cert
            res.calib_info["acceptance"].setdefault("certified", {})[p.name] = all(
                d.get("certified", True) for d in cert)
        if quality == "bounded" and x_test is not None and do_heldout:   # held-out split: not what the check saw
            res.accuracy_test[p.name] = oracle.test(p.choices)
            #: report, never select on, a held-out breach of the criterion (no leakage)
            ok = res.accuracy_test_ok[p.name] = accept(res.accuracy_test[p.name], cinfo, acc_budget_pts)
            if not ok:
                warns.append(f"plan {p.name}: on the held-out test split ({res.accuracy_test[p.name]['n']} samples, "
                              f"not used to choose plans) it does not meet the criterion: "
                              f"{breach_text(res.accuracy_test[p.name], cinfo, acc_budget_pts)}; it passed on the "
                              f"calibration split, so its accuracy cost on new data may exceed the budget")
    if quality == "bounded":
        warns += sim_status_warnings(res)
        warns += H.vacuous_warnings(res.accuracy.get("cpu_only", {}).get("heads"))
    if out_dir:
        res.files = emit_c(res)
    return res


LIST_WAIT_FACTOR = 10        # a list predicted above 1/10 of the runtime's wait bound gets a warning


def list_wait_warnings(problem, plans, bound_s) -> list[str]:
    """the board runtime gives up on an engine list after a fixed bound (limits.list_wait_s,
    NEMA GFX_NEMA_WAIT_MS) and returns GFX_EHW. Warn when a plan step's predicted engine time (both lists of a
    two-list variant together) comes within LIST_WAIT_FACTOR of it, so a slow but correct list is never cut off."""
    if not bound_s:
        return []
    out = []
    for p in plans:
        for i, ch in enumerate(p.choices):
            v = next((v for v in problem.steps[i].variants if v.name == ch), None)
            if v is not None and v.gpu_busy_s * LIST_WAIT_FACTOR > bound_s:
                out.append(f"plan {p.name} step {i} ({ch}): engine list predicted {v.gpu_busy_s * 1e3:.1f} ms, above "
                           f"1/{LIST_WAIT_FACTOR} of the runtime's list wait bound {bound_s:g} s (limits.list_wait_s): "
                           f"build the runtime with a larger bound (NEMA: -DGFX_NEMA_WAIT_MS)")
    return out


def sim_status_warnings(res: CompileResult) -> list[str]:
    """best-effort plans whose accuracy verdict rests on an engine rule that was not
    reproduced on the board (simulator evidence documented / inferred / unmeasured, v.sim['status'] from
    screen_variants, or the plan's simulated sim_status). Exact mode offers only measured rules (legality)."""
    out = []
    for p in res.plans:
        weak = []
        for s, c in zip(res.steps, p.choices):
            v = next((v for v in s.variants if v.name == c), None)
            st = (getattr(v, "sim", None) or {}).get("status", "measured") if v is not None and v.impl != "cpu" \
                else "measured"
            if st != "measured":
                weak.append(f"{s.op.name} {c} ({st})")
        pst = (res.accuracy.get(p.name) or {}).get("sim_status", "measured")
        if not weak and pst != "measured":
            weak.append(f"plan simulation ({pst})")
        if weak:
            out.append(f"plan {p.name}: its accuracy is simulated with engine rules not reproduced on the board: "
                       f"{', '.join(weak)}; the board may round differently")
    return out


CONST_PLACE_MODES = ("auto", "off")
ACC_SPLIT_MODES = ("auto", "off")


def _nband_pin_choice(call: dict, plans, r_off, why: str):
    """The accumulator pin failed for plans that use gpu_nband, and r_off is the compile again
    with one shared engine arena (acc_split off, every conv list costed with planes and accumulators in one SRAM
    block). gpu_nband's n display lists per step need about n x 21 KB of D/AVE heap each (alloc.dave_heap), which can
    push an image past the pin when the same plans without gpu_nband fit (armzoo_vww4_micronet / mcunet_vww1 ra8p1
    96m). The shared-arena compile changes every conv's cost, so its plans can be worse than the compile without
    gpu_nband (vww4 cpu_free +0.27 % CPU-busy). This compiles once more without gpu_nband (acc_split as requested)
    and keeps r_off only when that one fell back to a shared arena too (r_off then searches a superset at the same
    costs) or r_off's chosen plan is no worse on every objective; otherwise the compile without gpu_nband, so gpu_nband
    never makes a plan worse than with it off. Applies when gpu_nband is on by default / "on" (a forced band count
    is kept as asked). the arena fit re-plans within the pin room first (pin_problem), so this runs only
    when that re-plan fails."""
    from .codegen.lower import nband_setting
    from .plan.objectives import worse_than
    if nband_setting(call.get("nband")) != -1 or not any(c.startswith("gpu_nband") for p in plans for c in p.choices):
        return r_off
    r_nb = compile(**{**call, "nband": False, "out_dir": None})
    if not r_nb.acc_split:
        return r_off
    # (archive on): over every planned objective (planned_objectives), not only the requested ones, so the
    # requested set does not change which compile wins
    ro, rn = (r_off.report.planned_objectives or r_off.report.objectives,
              r_nb.report.planned_objectives or r_nb.report.objectives)
    objs = [o for o in rn if o in ro]
    worse = [o for o in objs if worse_than(o, ro[o].chosen[1], rn[o].chosen[1])]
    if not worse:
        r_off.notes.append("gpu_nband: the shared-arena compile is no worse on any objective than the compile without "
                           "gpu_nband (which pins the accumulators); kept")
        return r_off
    r_nb.notes.append(f"gpu_nband: not offered; with it the accumulator pin failed ({why}) and the shared-arena compile "
                      f"was worse on {', '.join(worse)} than this compile without gpu_nband")
    return r_nb


def acc_pin(board: str, b, plans) -> tuple[int | None, str]:
    """where the board build pins the conv accumulator arena (gfxc_model.h GFXC_ACC_ADDR), given the plans'
    arenas (emit_plan with acc_split). Candidates are the engine memory's SRAM slave regions (descriptor
    memory.<gpu mem>.slave_regions: [start, bytes, port]) that lie within its capacity, highest start first: the first
    one that holds the largest plan's accumulator arena and leaves room below its start for every plan's other
    engine-memory bytes (GPU arena + reserved, with its own list heap: gpu_mem_need) wins. The image is contiguous from
    the memory's base, so it never reaches a region above the pin; the planes in it therefore sit behind other slave
    ports unless the image also holds a region of the pinned port below the pin (excluded here). -> (address, "") or
    (None, why) when it does not fit; (None, "") when no plan has accumulators (nothing to pin)."""
    acc = max([p.arena.get("GFX_ACC_MEM", 0) for p in plans] + [0])
    if not acc:
        return None, ""
    base, cands = pin_regions(board, b, acc)
    low = max(gpu_mem_need(board, b, p, with_acc=False)[0] for p in plans)
    tried = []
    for s, n, port in cands:
        if base + low <= s:
            return s, ""
        tried.append(f"0x{s:08X} (port {port}, {n} B) leaves {s - base} B below for {low} B")
    return None, (f"arena {acc} B: " + ("; ".join(tried) if tried else "no slave region holds it"))


def pin_regions(board: str, b, acc: int) -> tuple[int, list]:
    """(engine memory base address, [(start, bytes, port), ...]): the slave regions acc_pin may pin an accumulator
    arena of acc bytes in, highest start first (within the memory's capacity, holding the arena, no region of the same
    port below it)."""
    bd = load_board(board)
    gm = C.BOARDS[board]["gpu_mem"]
    base = int(bd.value(f"memory.{gm}.base_address"))
    end = base + int(b.mem_capacity[gm])
    regs = [(int(s), int(n), int(port)) for s, n, port in bd.value(f"memory.{gm}.slave_regions")]
    out = []
    for s, n, port in sorted(regs, reverse=True):
        if s + min(n, acc) > end or acc > n:
            continue
        if any(q == port and s2 < s for s2, _, q in regs):
            continue                             # the image below the pin would hold another region of this port
        out.append((s, n, port))
    return base, out


def _peak_or_0(problem, plan, m: str) -> int:
    """Planner peak bytes of plan in memory m on problem (0 when the plan is not feasible there)."""
    try:
        return int(planner_peaks(problem, plan)["peak"].get(m, (0, 0))[0])
    except ValueError:
        return 0


def pin_problem(problem, steps, g, batch: int, board: str, plans, phys_cap: dict):
    """the planning Problem within the accumulator pin room, for the fit loop's re-plan when the plans' image
    below the pin does not fit (pin_overflow). The engine memory's capacity is the room below the highest region that
    holds the plans' largest accumulator arena plus that region (the arena, a step's work bytes, sits there).
    D/AVE: the planner otherwise counts no bytes for display lists (no measured record bytes) and holds the default
    BSP heap in the reserved bytes, while the image links max(default, the lists' heap) (plan_engine_heap,
    alloc.dave_heap): here every engine variant's lists count as static bytes (alloc.dave_list_heap per list x
    NEMA_HEAP_MARGIN, >= 21 KB each, n of them for gpu_nband) and the reserved bytes hold only the heap's fixed part
    (DAVE_BASE x margin + slack) instead of the default heap, so the list heap it charges never exceeds the heap the
    image links (a plan that pins stays feasible up to the planner-vs-allocator arena difference, so the search keeps
    the plans without gpu_nband) and it sees what each list and band costs. An engine-memory planner capacity
    below the physical one (memory-decision limits, earlier fit rounds) bounds the plans' bytes as `problem`
    counts them (no list heap, the default heap in the reserved bytes): it stays a capacity row of its own over the
    bytes without the list heap (Problem.caps_without_heap, Variant.heap_bytes), lowered by the reserved bytes taken
    out (default heap - fixed part), so it is exactly `problem`'s row. (Before: the room itself was lowered to that
    capacity minus the reserved bytes taken out, which charged the list heap against a limit that never counted it:
    RA8P1 mcunet_vww1 bounded energy re-plan within 595,924 B instead of the 1.7 MB room, +3.3 % energy.)
    Only this re-plan uses it; the plans are reported and checked on `problem`. phys_cap: physical capacities."""
    from .codegen import alloc as A
    gm = C.BOARDS[board]["gpu_mem"]
    b = problem.board
    acc = max([p.arena.get("GFX_ACC_MEM", 0) for p in plans] + [0])
    base, cands = pin_regions(board, replace(b, mem_capacity=phys_cap), acc)
    s0, n0, _ = cands[0]
    cap = dict(b.mem_capacity)
    bd = load_board(board)
    dave = bd.engine == "dave2d"
    dflt = int(bd.value(f"memory.{gm}.engine_heap_bytes", 0) or 0) if dave else 0
    fixed = math.ceil(A.DAVE_BASE * A.NEMA_HEAP_MARGIN + A.NEMA_HEAP_SLACK) if dave else 0
    lowered = int(cap[gm]) < int(phys_cap[gm])
    if not dave:
        cap[gm] = min(s0 - base + n0, int(cap[gm]))
        return replace(problem, board=replace(b, mem_capacity=cap))
    # the room counts every list's heap; a lowered capacity (memory decisions, arena-fit rounds) counts none, so it
    # stays a row of its own over the bytes without the heap (Problem.caps_without_heap), with the reserved bytes
    # taken out below (default heap - fixed part) taken out of it too: exactly the row `problem` had
    keep = ((gm, int(cap[gm]) - (dflt - fixed)),) if lowered else ()
    cap[gm] = min(s0 - base + n0, int(phys_cap[gm]))
    res = dict(b.mem_reserved)
    res[gm] = int(res.get(gm, 0)) - dflt + fixed
    psteps = []
    for si, ps in zip(steps, problem.steps):
        vs = []
        for v in ps.variants:
            lops = E.choice_list_ops(si, v.name, g, batch, gm) if v.uses_gpu and "@" not in v.name else []
            h = sum(math.ceil(A.dave_list_heap(n) * A.NEMA_HEAP_MARGIN) for n in lops)
            if h:
                v = replace(v, static_bytes=v.static_bytes + (h if v.memory == gm else 0), list_bytes=v.list_bytes + h,
                            heap_bytes=v.heap_bytes + (h if v.memory == gm else 0),
                            mem_costs=tuple((m, replace(c, static_bytes=c.static_bytes + h,
                                                        heap_bytes=(c.heap_bytes or 0) + h) if m == gm and
                                             c.static_bytes is not None else c) for m, c in v.mem_costs))
            vs.append(v)
        psteps.append(replace(ps, variants=tuple(vs)))
    return replace(problem, steps=tuple(psteps), board=replace(b, mem_capacity=cap, mem_reserved=res),
                   caps_without_heap=keep)


def pin_overflow(board: str, b, plans) -> dict[str, int]:
    """bytes by which a plan's engine-memory image below the accumulator pin (gpu_mem_need without the
    accumulators: GPU arena + reserved + its list heap) exceeds the room below the highest region acc_pin can pin the
    plans' largest accumulator arena in, max over the plans: {engine memory: bytes} or {} (all fit, no accumulators,
    or no region holds the arena, which no capacity can fix). Needs p.arena (arena_overflow / emit_plan). The fit
    loop re-plans with this as the engine memory's overflow, so the plans fit the pin as they fit the capacity."""
    acc = max([p.arena.get("GFX_ACC_MEM", 0) for p in plans] + [0])
    if not acc:
        return {}
    base, cands = pin_regions(board, b, acc)
    if not cands:
        return {}
    room = cands[0][0] - base
    v = max(gpu_mem_need(board, b, p, with_acc=False)[0] for p in plans) - room
    return {C.BOARDS[board]["gpu_mem"]: int(v)} if v > 0 else {}
CONST_IRAM_MARGIN = 32 * 1024     # internal RAM kept free for stacks / heap besides arenas and scratch



def wake_lead(problem, idle_state) -> float:
    """Seconds the frame timer must fire early for a plan sleeping in idle_state between frames: the wake of
    a Software Standby state (gpu_off) plus its margin; 0 for the other states (CPU Deep Sleep wakes in microseconds)."""
    for s in getattr(problem.board, "idle_states", ()) or ():
        if s.state == int(idle_state or 0) and s.gpu_off:
            return float(s.t_s + getattr(s, "t_margin_s", 0.0))
        if s.state == int(idle_state or 0) and getattr(s, "lead_s", 0.0):    # N6 low-clock idle: PLL1 relock
            return float(s.lead_s)
    return 0.0

def apply_const_place(cm, g, steps, batch, frame_period, problem, rep, mode: str = "auto"):
    """when mode is auto and the board table has runtime_fit.const_place, place the constants
    (gfxc.codegen.cost.place_constants) within the internal RAM left after the arenas of `rep`'s plans, re-cost the
    steps with that placement and rebuild the Problem. -> (problem, placement {op: iram|psram}, note); placement {}
    leaves everything as it was (all constants in flash). The caller re-plans on the new Problem."""
    cp = (cm.table.get("runtime_fit") or {}).get("const_place")
    if mode != "auto" or not cp:
        return problem, {}, ""
    rate = cp.get("model") == "rate"                 # RA8P1: per-memory read rates, DTCM / SRAM budgets
    budget = const_budgets(cm, problem, rep) if rate else const_iram_budget(cm, problem, rep)
    place = C.place_constants(cm, g, budget)
    if not place:
        return problem, {}, ""
    cm.const_place = place
    for s in steps:
        C.variant_costs(cm, s, g, batch)
    problem = C.build_problem(cm, steps, g, batch, frame_period)
    items = C.const_items(g)
    if rate:
        nb = {m: sum(items[n] for n, mm in place.items() if mm == m) for m in budget}
        note = (f"constants: " + ", ".join(f"{nb[m]} B in {m}" for m in budget) +
                f" (copied at init), {sum(items.values()) - sum(nb.values())} B in {cp['rows_w_mem']}; budgets after "
                f"the arenas " + ", ".join(f"{m} {budget[m]} B" for m in budget) + "")
        return problem, place, note
    nb = {m: sum(items[n] for n, mm in place.items() if mm == m) for m in ("iram", "psram")}
    note = (f"constants: {nb['iram']} B in internal RAM, {nb['psram']} B in PSRAM (copied at init), "
            f"{sum(items.values()) - nb['iram'] - nb['psram']} B in flash; internal-RAM budget after the arenas "
            f"{budget} B")
    return problem, place, note


def const_place_guard(cm, g, steps, batch, frame_period, problem, rep, place, objs, plan_fn):
    """over-commit guard of the constant placement (non-rate boards: ESP32-P4 heap model).
    apply_const_place sizes the internal-RAM budget from the PRE-placement plans' arenas; the plans re-planned on the
    placed costs can use larger arenas (CIFAR-10 CNN at e9ecf55: pre-plan cpu_free = s0 gpu_lerp, l2mem peak 78.6 KB, budget
    149.8 KB; final cpu_free = s0 + s1 gpu_lerp, 131.3 KB), so the internal-RAM constants plus the final arenas exceed
    the heap and gfxc_const_init spills tables to PSRAM at init while the predictions assume internal RAM. When the
    budget of the final plans (const_iram_budget over their candidates) is below the internal-RAM bytes placed, place
    again within that budget, re-cost and re-plan once. -> (problem, rep, place, note) or None (placement fits)."""
    cp = (cm.table.get("runtime_fit") or {}).get("const_place")
    if not cp or cp.get("model") == "rate":
        return None
    items = C.const_items(g)
    iram = sum(items[n] for n, m in place.items() if m == "iram")
    b1 = const_iram_budget(cm, problem, rep)
    if iram <= b1:
        return None
    place1 = C.place_constants(cm, g, b1)
    cm.const_place = place1
    for s in steps:
        C.variant_costs(cm, s, g, batch)
    problem1 = C.build_problem(cm, steps, g, batch, frame_period)
    rep1 = plan_fn(problem1, objs)
    nb = {m: sum(items[n] for n, mm in place1.items() if mm == m) for m in ("iram", "psram")}
    note = (f"over-commit guard: the final plans' arenas leave {b1} B of internal RAM, below the {iram} B "
            f"placed; re-placed {nb['iram']} B in internal RAM, {nb['psram']} B in PSRAM and re-planned")
    return problem1, rep1, place1, note


TIME_OBJECTIVES = ("latency", "cpu_free")


def decision_objectives(requested, planned=()) -> list:
    """the objectives whose plans make the memory decisions (mem_decisions "time"): the time objectives that
    are planned or that the planned set for this request holds (planner.archive_objectives): cpu_free by default,
    latency and cpu_free when an opt-in objective (latency, edp) is requested, as before."""
    from .plan.planner import archive_objectives
    full = archive_objectives(list(requested))
    return [o for o in TIME_OBJECTIVES if o in planned or o in full]


def cpu_only_source(objs) -> str:
    """the objective whose CPU-only plan is emitted as the cpu_only image (the baseline of every table): the
    latency one when latency is planned (opt-in; as before, when latency was always planned first), else the
    cpu_free one (on a CPU-only plan CPU-busy time is the frame latency, so it is the same CPU-only plan up to the
    low-power choice between frames), else the first planned objective's."""
    objs = list(objs)
    return next((o for o in ("latency", "cpu_free") if o in objs), objs[0])
MEM_DECISION_MODES = ("time", "all")


def mem_decision_mode(mode: str | None = None) -> str:
    """Which plans the memory decisions (CPU arena in PSRAM, constant placement) are made from:
    "time" (default) = the latency and cpu_free plans; the energy / edp plans are planned afterwards under those
    decisions and the RAM they leave, so requesting them never changes the latency / cpu_free plans; "all" = one
    planner run over every requested objective (the behaviour before). mode None: env GFXC_MEM_DECISIONS."""
    m = mode or os.environ.get("GFXC_MEM_DECISIONS") or "time"
    if m not in MEM_DECISION_MODES:
        raise ValueError(f"mem_decisions must be one of {MEM_DECISION_MODES}, not {m!r}")
    return m


def mem_limits(cm, prs, cpu_arena_psram: bool = False, const_place_mode: str = "auto") -> dict:
    """What the memory decisions assumed: over the candidate plans of the (problem, report) pairs `prs`
    (the decision run and the final latency / cpu_free run), the largest planner peak (+ reserved) of every memory a
    decision depends on -> {"caps": {memory: bytes}, "sum": (memories, bytes) | None}; {} on boards without memory
    decisions. esp32p4 (cpu_mem_rows): both arenas live in internal RAM (only the GPU arena when the CPU arena moved
    to PSRAM) and the decisions bound their sum (arenas_fit_internal, const_iram_budget), so the sum is a limit too;
    boards with constant placement (runtime_fit.const_place, mode auto): the placement memories (RA8P1 rate model:
    its cycles_per_byte memories; else the engine memory)."""
    cfg = C.BOARDS.get(cm.board, {})
    gm = cfg.get("gpu_mem")
    cp = (cm.table.get("runtime_fit") or {}).get("const_place")
    if cfg.get("cpu_mem_rows"):
        mems, total = ([gm] if cpu_arena_psram else list(dict.fromkeys(cfg["cpu_mems"] + [gm]))), True
    elif const_place_mode == "auto" and cp:
        mems, total = (list(cp.get("cycles_per_byte", {})) if cp.get("model") == "rate" else [gm]), False
    else:
        return {}
    peaks = [pk for problem, rep in prs for _, pk in _rep_peaks(problem, rep)]
    b = prs[-1][0].board
    mems = [m for m in mems if m in b.mem_capacity]
    if not peaks or not mems:
        return {}
    caps = {m: int(max(pk.get(m, 0) for pk in peaks) + b.mem_reserved.get(m, 0)) for m in mems}
    return {"caps": caps, "sum": (tuple(mems), int(max(sum(pk.get(m, 0) for m in mems) for pk in peaks)))
            if total else None}


def decided_limits(cm, g, problem, lim: dict, cpu_arena_psram: bool = False) -> dict:
    """the memory limits of the energy / edp plans in the default objective regime (the decisions come
    from the cpu_free plans only) = what the memory decisions actually reserve, inverted from the budget rules that
    made them, never below the decision plans' peaks (mem_limits):
      rate boards (RA8P1, const_budgets): each placement memory m keeps its placed constants, its keep bytes and its
        reserve, and the arenas are sized at 1.1 x the planner peak -> peak + reserved <= reserved +
        (capacity - reserved - keep - placed(m)) / 1.1, so the constants placed at init still fit next to the arenas;
      esp32p4 (cpu_mem_rows, const_iram_budget / arenas_fit_internal): the internal-arena peak sum S keeps the
        internal-RAM constants placed (heap model: the boot heap with the engine's static arrays and reserve, as for
        a plan using the engine; else capacity - reserved - CPU scratch - CONST_IRAM_MARGIN) and, with the CPU arena
        internal, 1.1 S + reserved <= capacity; each memory's cap is at most S + its reserve.
    The arena fit of the energy / edp images (fit_loop) and the image fit checks run on the result as before."""
    if not lim:
        return lim
    cp = (cm.table.get("runtime_fit") or {}).get("const_place") or {}
    place = getattr(cm, "const_place", None) or {}
    items = C.const_items(g) if place else {}
    b = problem.board
    caps = dict(lim["caps"])
    if cp.get("model") == "rate":
        for m in caps:
            if m not in b.mem_capacity:
                continue
            placed = sum(items.get(n, 0) for n, mm in place.items() if mm == m)
            keep = int((cp.get("keep_bytes") or {}).get(m, 0))
            rsv = int(b.mem_reserved.get(m, 0))
            room = int((int(b.mem_capacity[m]) - rsv - keep - placed) / 1.1)
            caps[m] = max(caps[m], rsv + room)
        return {"caps": caps, "sum": lim.get("sum")}
    if lim.get("sum") and C.BOARDS.get(cm.board, {}).get("cpu_mem_rows"):
        mems, tot = lim["sum"]
        gm = cm.cfg["gpu_mem"]
        cap, rsv = int(b.mem_capacity.get(gm, 0)), int(b.mem_reserved.get(gm, 0))
        placed = sum(items.get(n, 0) for n, mm in place.items() if mm == "iram")
        scr = cm.cfg.get("cpu_scratch_bytes") or 0
        hp = cp.get("heap")
        if hp:
            free = (hp["total_bytes"] - hp["base_static_bytes"] - hp["ppa_static_bytes"] - scr - hp["ppa_reserve_bytes"]
                    - hp["keep_bytes"] - hp["side_bytes"])
        else:
            free = cap - rsv - scr - CONST_IRAM_MARGIN
        s_max = int((free - placed) / 1.1)
        if not cpu_arena_psram:
            s_max = min(s_max, int((cap - rsv) / 1.1))
        s_new = max(int(tot), s_max)
        for m in caps:
            if m in mems:
                caps[m] = max(caps[m], min(int(b.mem_capacity.get(m, caps[m])), s_new + int(b.mem_reserved.get(m, 0))))
        return {"caps": caps, "sum": (mems, s_new)}
    return lim


def cap_problem(problem, lim: dict):
    """The Problem with each limited memory's planner capacity at most the limit (mem_limits)."""
    if not lim:
        return problem
    cap = dict(problem.board.mem_capacity)
    for m, v in lim["caps"].items():
        cap[m] = min(cap.get(m, v), v)
    return replace(problem, board=replace(problem.board, mem_capacity=cap))


def within_limits(problem, p, lim: dict) -> bool:
    """True if plan p's planner peaks stay within what the memory decisions assumed (mem_limits)."""
    if not lim:
        return True
    try:
        pk = {m: v[0] for m, v in planner_peaks(problem, p)["peak"].items()}
    except ValueError:
        return False
    b = problem.board
    if any(pk.get(m, 0) + b.mem_reserved.get(m, 0) > v for m, v in lim["caps"].items()):
        return False
    if lim.get("sum"):
        mems, tot = lim["sum"]
        if sum(pk.get(m, 0) for m in mems) > tot:
            return False
    return True


def _n6_sleep_run(cm_s, steps, g, batch, frame_period, problem_e, problem_t, rep, rep_e, e_objs, lim, items, topk,
                  arch_on, actx, plan_fn, fit_loop, notes, warns, sleep_plans) -> list:
    """option D (STM32N6): the energy / edp objectives plan for the sleep runtime their images run (GFX_N6_SLEEP=1:
    engine waits and frame gaps in Sleep). The steps are costed again with the sleep runtime's cost model
    (cost.sleep_model: same times, the sleep powers) into a Problem with the energy run's memory decisions and
    capacities (problem_e), planned for e_objs (the archive / known plans of the compile included), fitted
    (fit_loop), kept within the memory decisions, and checked against every accepted plan of the time and polled
    energy runs re-costed on it (cross-objective, without the archive as cross_objective_check). The polled energy run
    (rep_e) stays as it was: it decided, as before, what the latency / cpu_free objectives took from the energy
    run (cross-objective check, archive), so their plans are unchanged. Its energy / edp entries in items are replaced
    by the sleep run's; their names -> the sleep Problem in sleep_plans (spec / wait mode). On any failure the polled
    energy plans stay (note). -> items."""
    from types import SimpleNamespace
    steps_s = C.clone_steps(steps)
    for s_ in steps_s:
        C.variant_costs(cm_s, s_, g, batch)
    bad = C.same_costing(steps, steps_s)
    if bad:
        notes.append(f"sleep runtime: costing it changed the lowering of {bad}; energy / edp keep the polled "
                     f"runtime")
        return items
    base = C.build_problem(cm_s, steps_s, g, batch, frame_period)
    notes += [n for n in cm_s.notes if n.startswith("sleep runtime") and n not in notes]
    P = replace(problem_e, steps=base.steps, board=replace(base.board, mem_capacity=problem_e.board.mem_capacity),
                io_in_s=base.io_in_s, io_in_e=base.io_in_e, io_out_s=base.io_out_s, io_out_e=base.io_out_e)
    if arch_on and lim:
        actx["fits"] = lambda o, p_, P_=P, L_=lim: within_limits(P_, p_, L_)
        actx["fits_key"] = repr(sorted((k_, repr(v_)) for k_, v_ in lim.items()))
    try:
        rep_s = plan_fn(P, e_objs)
    except CompileError as e:
        notes.append(f"sleep runtime: no energy / edp plan ({str(e)[:200]}); the polled runtime's are kept")
        return items
    finally:
        actx["fits"], actx["fits_key"] = None, None
    try:
        rep_s, items_s, P_f = fit_loop(P, rep_s, e_objs, e_objs, False)
        if P_f.input_memory != problem_t.input_memory:
            raise ArenaFitError(f"the sleep-runtime plans fit only with the graph inputs in {P_f.input_memory}")
    except ArenaFitError as e:
        notes.append(f"sleep runtime: {str(e)[:300]}; energy / edp keep the polled runtime's plans")
        return items
    kept = []
    for name, p, m, o in items_s:
        if lim and not within_limits(P, p, lim):
            if name in e_objs:
                r_ = rep_s.objectives[name]
                r_.chosen, r_.chosen_is_cpu_only = r_.cpu_only, True
                r_.notes.append("sleep runtime: chosen plan exceeded the latency / cpu_free memory decisions; CPU-only")
                kept.append((name, *r_.cpu_only, o))
            continue
        kept.append((name, p, m, o))
    if not arch_on:
        other = SimpleNamespace(pool=list(getattr(rep, "pool", None) or []) + list(getattr(rep_e, "pool", None) or []),
                                problem=None, objectives={})
        for o, src in cross_objective_check(P, other, rep_s, e_objs, lim).items():
            kept = swap_items(kept, o, rep_s.objectives[o], topk)
            notes.append(f"{o} (sleep runtime): the {src} plan is better on {o} re-costed for the sleep runtime; "
                         f"chosen (cross-objective check)")
    ranks = re.compile("(" + "|".join(re.escape(o) for o in e_objs) + r")_\d+")
    for o in e_objs:
        if o in rep_s.objectives and o in rep_e.objectives:
            a_, b_ = rep_e.objectives[o].chosen, rep_s.objectives[o].chosen
            if a_ and b_:
                nm = lambda q_: [P.steps[i].variants[j].name for i, j in enumerate(q_.choices)]   # noqa: E731
                notes.append(f"{o}: sleep runtime (GFX_N6_SLEEP=1) plan {nm(b_[0])} {b_[1].energy_J * 1e6:.2f} "
                             f"uJ{' (CPU-only)' if rep_s.objectives[o].chosen_is_cpu_only else ''}; the polled "
                             f"runtime's pick was {nm(a_[0])} {a_[1].energy_J * 1e6:.2f} uJ (polled costs)")
    polled_items = {it[0]: it for it in items if it[0] in e_objs or ranks.fullmatch(it[0])}   # guard below
    polled_objs = {o: rep.objectives[o] for o in e_objs if o in rep.objectives}
    items = [it for it in items if it[0] not in e_objs and not ranks.fullmatch(it[0])] + kept
    rep.objectives.update(rep_s.objectives)
    for name, p, *_ in kept:
        # a plan without engine steps and frames back to back never sleeps (no waits, no gap): the polled image (its
        # CPU-only twin) is the same program, so it keeps the polled wait mode and merges with it
        if frame_period is None and not any(P.steps[i].variants[j].uses_gpu for i, j in enumerate(p.choices)):
            continue
        sleep_plans[name] = P
    # (image == prediction): with a frame period the energy objectives' CPU-only reference (their guard,
    # cost-model margin and reported saving) is the CPU-only plan on the sleep runtime with its own idle state (e.g.
    # low-clock idle 1). The emitted cpu_only image is that plan (wait wfi, GFX_N6_SLEEP=1, its idle_state), so a
    # board run of cpu_only measures what its prediction and the energy gains assume. Its CPU-busy time and latency
    # are those of the polled CPU-only plan (no engine waits); the polled CPU-only reference stays reported as the
    # time objectives' cpu_only / cpu_baselines (Cp). Frames back to back: a CPU-only plan never sleeps, unchanged.
    # Only when it is the same program as the polled cpu_only plan (same variants and memories): a different CPU-only
    # program would change the time objectives' baseline image; that case keeps the polled image and says so.
    src = next((o for o in e_objs if o in rep_s.objectives), None)
    cur = next((it for it in items if it[0] == "cpu_only"), None)
    if frame_period is not None and src is not None and cur is not None:
        cp_, cm_ = rep_s.objectives[src].cpu_only
        same = cp_.normalized(P).choices == cur[1].normalized(P).choices and \
            cp_.normalized(P).mem == cur[1].normalized(P).mem
        if same:
            items = [("cpu_only", cp_, cm_, it[3]) if it[0] == "cpu_only" else it for it in items]
            sleep_plans["cpu_only"] = P
            notes.append(f"cpu_only: the {src} objective's CPU-only reference on the sleep runtime ("
                         f"GFX_N6_SLEEP=1, idle state {int(getattr(cm_, 'idle_state', 0) or 0)}), "
                         f"{cm_.energy_J * 1e6:.2f} uJ per frame; the polled CPU-only plan (same program) is the "
                         f"time objectives' reference")
        else:
            # the sleep run's CPU-only reference is another program (e.g. other memory placements, HAR 600 MHz
            # 5 s: axisram1 vs dtcm, 0.3 uJ apart). Keeping the polled image (polled runtime, idle state 0) made every
            # energy plan gain the idle state alone over the shipped cpu_only (600 MHz 5 s: 17 %). The polled cpu_only
            # program is re-costed on the sleep Problem with the energy objective's low-power choice (its idle state,
            # the options the plans get) and shipped as the sleep image: same program, image == prediction.
            from .plan.objectives import worse_than
            q_ = cur[1].with_levels(src)
            qm_ = evaluate(P, q_)
            if math.isfinite(qm_.energy_J) and math.isfinite(qm_.latency_s):
                items = [("cpu_only", q_, qm_, it[3]) if it[0] == "cpu_only" else it for it in items]
                sleep_plans["cpu_only"] = P
                for o in e_objs:                 # the reference is the better CPU-only program of the two
                    r_ = rep_s.objectives.get(o)
                    if r_ is not None and worse_than(o, r_.cpu_only[1], qm_):
                        r_.cpu_only = (q_, qm_)      # a pick above it is replaced by (_sleep_guard)
                notes.append(f"cpu_only: the {src} objective's CPU-only reference on the sleep runtime is another "
                             f"program ({cm_.energy_J * 1e6:.2f} uJ) than the polled cpu_only plan; cpu_only is the "
                             f"polled program on the sleep runtime (GFX_N6_SLEEP=1, idle state "
                             f"{int(getattr(qm_, 'idle_state', 0) or 0)}), {qm_.energy_J * 1e6:.2f} uJ per frame; the "
                             f"{src} reference is the better of the two")
            else:
                notes.append(f"cpu_only: the {src} objective's CPU-only reference on the sleep runtime is another "
                             f"program than the polled cpu_only plan, which is infeasible on the sleep runtime; "
                             f"cpu_only stays the polled plan, {src} gains are quoted against a CPU-only plan without "
                             f"its own image")
    return _sleep_guard(items, polled_items, polled_objs, rep, rep_s, sleep_plans, ranks, notes)


def _sleep_guard(items, polled_items, polled_objs, rep, rep_s, sleep_plans, ranks, notes) -> list:
    """(spirit): never ship an energy / edp plan predicted worse, on its objective's metric, than the
    plan the polled runtime picked or than the cpu_only image the compile ships. The sleep run's plan is costed with
    the sleep powers and guarded against the sleep run's own CPU-only reference, which can predict more than the
    shipped cpu_only (frames back to back the shipped cpu_only is the polled one: 600 MHz e2e_pd_rgb2grey_qvga exact,
    sleep pick gpu_copy 6898.69 uJ against the polled cpu_only 6867.15 uJ). Such a pick is replaced by the polled
    pick (polled wait mode), or by the shipped cpu_only plan when the polled pick also predicts more than it."""
    cpu_it = next((it for it in items if it[0] == "cpu_only"), None)
    metric = lambda o: "edp_Js" if o == "edp" else "energy_J"   # noqa: E731
    out = []
    for it in items:
        name = it[0]
        o = name.rsplit("_", 1)[0] if ranks.fullmatch(name) else name
        pit = polled_items.get(name) or polled_items.get(o)     # a top-k rank the polled run did not have: its pick
        if name == "cpu_only" or pit is None or not (name == o or ranks.fullmatch(name)):
            out.append(it)
            continue
        val = lambda m, o=o: getattr(m, metric(o), None)        # noqa: E731
        vs, vp = val(it[2]), val(pit[2])
        vc = val(cpu_it[2]) if cpu_it is not None else None
        worse = lambda a, b: a is not None and b is not None and a > b * (1 + 1e-12)   # noqa: E731
        if not (worse(vs, vp) or worse(vs, vc)):
            out.append(it)
            continue
        if not worse(vp, vc):
            out.append((name, pit[1], pit[2], it[3]))
            sleep_plans.pop(name, None)
            if name == o and o in polled_objs:
                rep.objectives[o] = polled_objs[o]
            what = f"the polled runtime's pick ({vp * 1e6:.2f} {'uJ' if o != 'edp' else 'uJms'})"
        else:
            out.append((name, cpu_it[1], cpu_it[2], it[3]))
            if "cpu_only" in sleep_plans:
                sleep_plans[name] = sleep_plans["cpu_only"]
            else:
                sleep_plans.pop(name, None)
            if name == o and o in rep_s.objectives:
                r_ = rep_s.objectives[o]
                r_.chosen, r_.chosen_is_cpu_only = (cpu_it[1], cpu_it[2]), True
                rep.objectives[o] = r_
            what = "the shipped cpu_only plan"
        notes.append(f"{name}: the sleep-runtime pick predicts {vs * 1e6:.2f} {'uJ' if o != 'edp' else 'uJms'}, "
                     f"more than the polled pick or the shipped cpu_only; {what} is emitted instead")
    return out


def cross_objective_check(problem_e, rep_t, rep_e, e_objs, lim: dict, problem_t=None) -> dict:
    """Cross-objective check across the two runs of the energy / edp split (every objective):
    the pool is every accepted plan of both runs (PlanReport.pool: chosen, top-k and guard-rejected plans with an
    accepting accuracy verdict; each run's checks are the same function of the plan's inexact set, so a verdict holds
    in both). Each energy / edp objective keeps the best pool plan that fits the memory decisions (within_limits),
    re-costed on the capped Problem problem_e; with problem_t (the latency / cpu_free plans' Problem) each latency /
    cpu_free objective of rep_t also keeps the best pool plan, re-costed on problem_t (the energy / edp plans that
    fit the memory decisions fit there too; the memory decisions themselves stay those of the time plans the
    decisions were made with). The split runs the energy / edp search apart from the time plans and each objective's
    search can end below another objective's plan (e.g. stm_mbv2_a035_128_person ra8p1 best-effort, the energy plan
    205.09 ms vs the latency plan 209.95 ms). Rules, notes and search fields: planner.cross_objective.
    -> {objective: source objective} of the replaced plans."""
    from .plan.planner import cross_objective

    def pool_of(rp):
        if getattr(rp, "pool", None) is not None and hasattr(rp, "problem"):
            return list(rp.pool)
        return [(o, r.chosen[0]) for o, r in rp.objectives.items()          # reports without a pool (tests)
                if r.chosen is not None and not r.chosen_is_cpu_only]
    pool, seen = [], set()
    for so, p in pool_of(rep_t) + pool_of(rep_e):
        key = (p.normalized(problem_e).ident(), getattr(p, "levels", None)) if problem_e is not None else p
        if key not in seen:
            seen.add(key)
            pool.append((so, p))
    swapped = cross_objective(rep_e.objectives, pool, lambda o: problem_e,
                              objectives=[o for o in e_objs if o in rep_e.objectives],
                              fits=(lambda o, p: within_limits(problem_e, p, lim)) if lim else None,
                              tag="")
    if problem_t is not None:
        swapped.update(cross_objective(rep_t.objectives, pool, lambda o: problem_t,
                                       objectives=[o for o in rep_t.objectives if o not in e_objs],
                                       tag=""))
    return swapped


def swap_items(items: list, o: str, r, topk: bool) -> list:
    """compile's plan list after objective o's chosen plan changed (cross-objective check): o's entry and (topk) its
    <o>_<rank> entries are rebuilt from the objective's result r (chosen, top-k) at the position of o's entry; every
    plan in them was in the list before (the chosen plan of another objective, the search's own plans), so the arena
    fit of the list still holds."""
    ranks = re.compile(rf"{re.escape(o)}_\d+")
    new = [(o, *r.chosen, [o])] + ([(f"{o}_{k}", p, m, [f"{o}#{k}"]) for k, (p, m) in enumerate(r.top_k[1:], 2)]
                                   if topk else [])
    pos = next((i for i, it in enumerate(items) if it[0] == o), len(items))
    out = [it for i, it in enumerate(items) if i < pos and not (topk and ranks.fullmatch(it[0]))]
    rest = [it for i, it in enumerate(items) if i >= pos and it[0] != o and not (topk and ranks.fullmatch(it[0]))]
    return out + new + rest


def limits_text(lim: dict) -> str:
    t = ", ".join(f"{m} {v} B" for m, v in lim["caps"].items())
    if lim.get("sum"):
        t += f"; {' + '.join(lim['sum'][0])} peaks <= {lim['sum'][1]} B"
    return t


def const_budgets(cm, problem, rep) -> dict:
    """RA8P1: bytes each placement memory (runtime_fit.const_place.cycles_per_byte keys that are planner
    memories, e.g. dtcm, sram) can give constants after the arenas: capacity - reserved (CMSIS-NN scratch included) -
    the largest planner peak there over the candidate plans (+ 10 %) - keep_bytes. gfx_const_alloc places at init with
    fallback to MRAM, so a re-plan that grows an arena costs speed, never correctness."""
    cp = cm.table["runtime_fit"]["const_place"]
    b = problem.board
    peaks = _rep_peaks(problem, rep)
    out = {}
    for m in cp["cycles_per_byte"]:
        cap = b.mem_capacity.get(m)
        if not cap:
            continue
        peak = max((pk.get(m, 0) for _, pk in peaks), default=0)
        keep = int((cp.get("keep_bytes") or {}).get(m, 0))
        out[m] = max(0, int(cap - b.mem_reserved.get(m, 0) - 1.1 * peak - keep))
    return out


def _rep_peaks(problem, rep):
    """[(plan, {memory: peak bytes})] over the planner's candidate plans (cpu_only, chosen, top-k)."""
    out = []
    for o in rep.objectives.values():
        for p, m in [o.cpu_only, o.chosen] + list(o.top_k or []):
            try:
                out.append((p, {k: v[0] for k, v in planner_peaks(problem, p)["peak"].items()}))
            except ValueError:
                continue
    return out


def arenas_fit_internal(cm, problem, rep) -> bool:
    """esp32p4: both arenas (largest planner peak + 10 %) + the CPU scratch + reserved fit internal RAM."""
    b = problem.board
    gm = cm.cfg["gpu_mem"]
    cap, res = b.mem_capacity.get(gm, 0), b.mem_reserved.get(gm, 0)
    peak = max((sum(pk.values()) for _, pk in _rep_peaks(problem, rep)), default=0)
    return 1.1 * peak + res <= cap               # res: the problem's reserve, ESP-NN scratch included (cost.py)


def internal_cpu_cap(board: str, problem, rep) -> dict:
    """esp32p4 with the CPU arena in internal RAM (cpu_arena_psram False): the planner's "psram" CPU memory is
    that arena (GFX_CPU_MEM, gfxc_arena_cpu), static internal RAM next to the engine arena, not PSRAM. Every image
    links the CPU-only plan's engine-memory arena (the largest plan's arenas), so a plan's psram-labelled bytes
    can only take the internal RAM left after it: the engine memory's capacity - reserved - the CPU-only plans'
    planner peak there. -> {psram label: planning capacity (that room + its own reserved bytes)} when below the
    memory's capacity, else {}. Without it the planner treated those bytes as 32 MB of PSRAM: v1.6.0 pre-gate,
    mcunet_vww1 esp32p4, an all-CPU plan labelled psram (161,472 B) next to the CPU-only plan's 161,536 B engine arena
    gave an image of 323,008 B + 255,952 B reserved > 575,440 B. The image of all plans is checked by image_fit."""
    cfg = C.BOARDS.get(board, {})
    if not cfg.get("cpu_mem_rows"):
        return {}
    gm = cfg["gpu_mem"]
    cmem = next((m for m in cfg["cpu_mems"] if m != gm), None)
    b = problem.board
    if cmem is None or gm not in b.mem_capacity or cmem not in b.mem_capacity:
        return {}
    l2 = 0
    for o in rep.objectives.values():
        try:
            l2 = max(l2, int(planner_peaks(problem, o.cpu_only[0])["peak"].get(gm, (0, 0))[0]))
        except ValueError:
            continue
    room = max(0, int(b.mem_capacity[gm]) - int(b.mem_reserved.get(gm, 0)) - l2)
    cap = room + int(b.mem_reserved.get(cmem, 0))
    return {cmem: cap} if cap < int(b.mem_capacity[cmem]) else {}


def with_caps(problem, caps: dict):
    """The Problem with each memory's planner capacity at most caps[memory] (internal_cpu_cap)."""
    if not caps:
        return problem
    cap = dict(problem.board.mem_capacity)
    for m, v in caps.items():
        cap[m] = min(cap.get(m, v), v)
    return replace(problem, board=replace(problem.board, mem_capacity=cap))


def internal_image_over(board: str, b, plans, cpu_arena_psram: bool) -> tuple[int, int, int]:
    """esp32p4 (cpu_mem_rows): both arenas and the CPU scratch are static internal RAM (the CPU arena unless moved to
    PSRAM); the image links each arena at its largest plan's size (image_arenas). -> (bytes over the engine memory's
    capacity, the image's internal arena bytes, reserved); (0, 0, 0) on other boards. Needs p.arena."""
    if not C.BOARDS.get(board, {}).get("cpu_mem_rows"):
        return 0, 0, 0
    gm = C.BOARDS[board]["gpu_mem"]
    cap, rsv = int(b.mem_capacity.get(gm, 0)), int(b.mem_reserved.get(gm, 0))
    img = image_arenas(plans)
    ks = ["GFX_GPU_MEM"] if cpu_arena_psram else ["GFX_CPU_MEM", "GFX_GPU_MEM"]   # CPU arena moved to PSRAM
    a = sum(img[k] for k in ks)
    return max(0, a + rsv - cap), a, rsv


def const_iram_budget(cm, problem, rep) -> int:
    """Internal RAM the constants may take after the arenas and the runtime come first.
    With runtime_fit.const_place.heap (esp32p4,..): placed constants are heap-allocated at init
    (gfxc_const_init, after gfx_reserve), so the budget is the boot heap: measured total (static internal RAM + free
    heap) - the image's static internal RAM (base, the PPA runtime's static arrays when a plan uses the engine, both
    arenas at the largest planner peak + 10 %, the CPU scratch) - the engine's heap reserve (descriptor pool) - a kept
    margin - the side heap regions (free heap not in the largest block: not usable for large tables).
    Without it: l2mem capacity - reserved - the largest planner peak (+ 10 %) - the CPU scratch - a fixed margin."""
    b = problem.board
    gm = cm.cfg["gpu_mem"]
    cap, res = b.mem_capacity.get(gm), b.mem_reserved.get(gm, 0)
    if not cap:
        return 0
    cands = []
    for o in rep.objectives.values():
        cands += [o.cpu_only, o.chosen] + list(o.top_k or [])
    peak, gpu_any = 0, False
    for p, m in cands:
        gpu_any = gpu_any or any(p.gpu_on) or bool(p.between_on) or any(
            problem.steps[i].variants[j].uses_gpu for i, j in enumerate(p.choices))
        try:
            pk = planner_peaks(problem, p)["peak"]
        except ValueError:
            continue
        # both arenas live in internal RAM, unless the compile moved the CPU arena to PSRAM
        peak = max(peak, sum(v[0] for k, v in pk.items() if k == gm or not getattr(cm, "cpu_arena_psram", False)))
    scr = cm.cfg.get("cpu_scratch_bytes") or 0
    hp = ((cm.table.get("runtime_fit") or {}).get("const_place") or {}).get("heap")
    if hp:
        free = (hp["total_bytes"] - hp["base_static_bytes"] - (hp["ppa_static_bytes"] if gpu_any else 0)
                - 1.1 * peak - scr)
        return max(0, int(free - (hp["ppa_reserve_bytes"] if gpu_any else 0) - hp["keep_bytes"] - hp["side_bytes"]))
    return max(0, int(cap - res - 1.1 * peak - scr - CONST_IRAM_MARGIN))


ARENA_REPLANS = 3
# (flag, default "all" = v1.4): which objectives an arena-fit round re-plans within the lowered capacity.
# "all": every objective of the loop; "over": only those whose chosen / top-k plans overflowed (the others keep the
# plans of the round before, which fit). Fewer searches; the kept plans were found within a larger capacity (never
# worse there), the re-planned ones search without the other objectives' oracle verdicts first, so plans can differ.
# Env GFXC_FIT_REPLAN.
FIT_REPLAN = os.environ.get("GFXC_FIT_REPLAN", "all")
if FIT_REPLAN not in ("all", "over"):
    raise ValueError(f"GFXC_FIT_REPLAN={FIT_REPLAN!r}: expected 'all' or 'over'")


def plan_engine_heap(board: str, p) -> int:
    """Engine list heap (NemaGFX graphics heap, VMEM bytes) the image of plan p links (S1): alloc.nema_vmem of
    the plan's recorded lists (cost model bytes per list, p.mem.lists after emit_plan), never below the board's
    default heap (descriptor memory.<engine memory>.engine_heap_bytes, part of its reserved bytes); 0 on boards
    without that leaf. D/AVE (RA8P1): the BSP heap holding the display lists (alloc.dave_heap, M28)."""
    bd = load_board(board)
    gm = C.BOARDS[board]["gpu_mem"]
    dflt = bd.value(f"memory.{gm}.engine_heap_bytes")
    mem = getattr(p, "mem", None)
    if dflt is None:
        return 0
    if bd.engine == "nema_pico":
        if getattr(p, "mem_gate", None):        # gated plan: the heap lives in TCM, sized to the lists only
            return E.A.nema_vmem(list(getattr(mem, "lists", None) or []), 0)
        return E.A.nema_vmem(list(getattr(mem, "lists", None) or []), int(dflt))
    if bd.engine == "dave2d":                 # D/AVE display lists in the BSP heap (M28)
        return E.A.dave_heap(list(getattr(mem, "list_ops", None) or []), int(dflt))
    return 0


def tcm_heap(board: str, p) -> int:
    """engine list heap bytes a gated plan's image holds in the CPU memory (TCM, VMEM_TCM), else 0."""
    return plan_engine_heap(board, p) if getattr(p, "mem_gate", None) else 0


def unit_pool_bytes(p) -> int:
    """Bytes plan p's image holds in the CPU memory (GFX_CPU_MEM) for its secondary engine units' op pools: the board
    build sizes each pool to the plan's recorded ops (gfxc_model.h GFXC_<TAG>_POOL_OPS_<plan>, emit.UNIT_RUNTIME
    pool_op_bytes, 32-byte aligned); 0 without units. STM32N6 DMA2D: the shipped 256-op pool (14,336 B in DTCM) was
    not counted and the gaze 600 MHz energy image overflowed DTCM by 2,944 B. Needs p.unit_list_ops (emit)."""
    ops, eng = getattr(p, "unit_list_ops", None) or {}, getattr(p, "unit_engines", None) or {}
    return sum(E.pool_bytes(sum(lst), E.UNIT_RUNTIME[eng[u]]["pool_op_bytes"]) for u, lst in ops.items())


def cpu_mem_extra(board: str, p) -> int:
    """Bytes plan p's image holds in the CPU memory besides the image's CPU arena and the reserved bytes (CMSIS-NN
    scratch included): a gated plan's engine list heap + its secondary units' op pools (unit_pool_bytes)."""
    return tcm_heap(board, p) + unit_pool_bytes(p)


PPA_MAX_OPS = 511          # runtime/ppa/gfx_ppa.c GFX_PPA_MAX_OPS 512 descriptors, the last kept for gfx_ppa_raw (M28)


def image_arenas(plans) -> dict[str, int]:
    """Arena bytes an image of these plans links (gfxc_model.h GFXC_ARENA_*: the largest plan's, emit_model_h): every
    plan's image holds the largest arenas, whatever the plan it runs."""
    return {k: max([int((getattr(p, "arena", None) or {}).get(k, 0)) for p in plans] + [0])
            for k in ("GFX_GPU_MEM", "GFX_CPU_MEM", "GFX_ACC_MEM")}


def gpu_mem_need(board: str, b, p, with_acc: bool = True, image: dict | None = None) -> tuple[int, int, int]:
    """(bytes the image holds in the engine memory for plan p, bytes available to it, engine heap): GPU arena +
    reserved bytes, with the board's default engine heap replaced by the plan's (plan_engine_heap); available = the
    memory's capacity, or only the powered groups of a grouped memory (Apollo4 SSRAM: the plan powers 1 + its
    planner mem_extra_groups groups of 1 MB, gfxc_mem_config; the image's bytes must lie in them). image
    (image_arenas of the plans linked together): the arenas are the image's (largest plan's), the heap p's."""
    gm = C.BOARDS[board]["gpu_mem"]
    heap = plan_engine_heap(board, p)
    dflt = int(load_board(board).value(f"memory.{gm}.engine_heap_bytes", 0)) if (heap or getattr(p, "mem_gate", None)) \
        else 0
    ar = lambda k: max(int(p.arena.get(k, 0)), int((image or {}).get(k, 0)))
    need = ar("GFX_GPU_MEM") + b.mem_reserved.get(gm, 0) - dflt + (0 if getattr(p, "mem_gate", None) else heap)
    if with_acc:                                 # the conv accumulator arena (own block) is engine memory too
        need += ar("GFX_ACC_MEM")
    avail = b.mem_capacity.get(gm, 1 << 62)
    gb = (b.mem_group_bytes or {}).get(gm)
    if gb and gm in (p.powered or [gm]):
        groups = 1 + int(((p.metrics or {}).get("mem_extra_groups") or {}).get(gm, 0))
        avail = min(avail, groups * gb)
    return int(need), int(avail), heap


class ArenaFitError(CompileError):
    """The generated arenas do not fit on-chip memory and the arena-fit re-plans cannot fix it."""


class ImageFitError(ArenaFitError):
    """The board image cannot hold the model's constants: a RAM-only image (STM32N6 development boot) exceeds
    the board program's load regions (RAM_IMAGE; no plan helps, every plan links every table), or a plan of a board
    with non-volatile code memory exceeds its load region (NV_IMAGE). The compile stops instead of a link
    failure."""


# RAM-only images: boards whose whole image, constants included, is loaded into SRAM by the debugger, so the
# constants must fit the board program's load regions (other boards keep them in flash / MRAM / PSRAM, where only the
# eval membership rule bounds them). STM32N6 development boot (plan A3; boards/stm32n6/ /
# gfxc_n6.ld): ROM = the AXISRAM2 application window 0x34180400-0x341EFF00 (code, runtime, NemaGFX, CMSIS-NN, tables,
# the board harness input); FLX = the FLEXRAM part of AXISRAM1 0x34000000-0x34064000 (descriptor memory flexram):
# CPU weight tables that do not fit the window (section .flexconst) and the caller's run(in, out) buffers.
# code_bytes: the part of the window set aside for everything but the generated tables (code, runtime / library
# rodata, vectors): the largest .text measured is 41,288 B (KWS mixed GPU2D + DMA2D plan, staging; cpu_only
# eval-zoo images 23,792 B), so 96 KB leaves a 2.3x margin (exceeding it is a link error, not a wrong result).
RAM_IMAGE = {"stm32n6": dict(rom_bytes=0x341EFF00 - 0x34180400, code_bytes=96 * 1024, flex_mem="flexram")}


def ram_image_cfg(board: str, b, g, batch: int) -> dict | None:
    """The RAM_IMAGE entry of the board with the load region sizes and this model's caller-buffer bytes, else None."""
    ri = RAM_IMAGE.get(board)
    if ri is None:
        return None
    nin, nout = io_bytes(g, batch)
    al = lambda z: -(-z // IO_ALIGN) * IO_ALIGN  # noqa: E731
    return dict(ri, flex_bytes=int(b.value(f"memory.{ri['flex_mem']}.capacity_bytes", 0) or 0),
                in_bytes=int(nin), out_bytes=int(nout), io_bytes=al(nin) + al(nout))


def ram_image_misfit(board: str, b, g, batch: int) -> str | None:
    """Early image-fit check of a RAM-only board, before any planning: the model's constant tensors (a lower
    bound of the generated tables) must fit the ROM window minus the code allowance plus the second region minus the
    caller's buffers. None = fits (or not a RAM-only board); the exact placement is checked again at emission."""
    ri = ram_image_cfg(board, b, g, batch)
    if ri is None:
        return None
    sizes = [int(t.data.nbytes) for t in g.tensors.values() if t.is_const]
    const, big = sum(sizes), max(sizes, default=0)
    rom, flex = ri["rom_bytes"] - ri["code_bytes"], max(0, ri["flex_bytes"] - ri["io_bytes"])
    if const <= rom + flex and big <= max(rom, flex):
        return None
    why = (f"the model's constants ({const} B) exceed" if const > rom + flex else
           f"its largest constant tensor ({big} B, one table that cannot be split) exceeds each of")
    return (f"{g.name} on {board}: {why} the RAM-only image's load regions: window {ri['rom_bytes']} B - "
            f"{ri['code_bytes']} B code allowance = {rom} B, {ri['flex_mem']} {ri['flex_bytes']} B - the caller's "
            f"run(in, out) buffers {ri['io_bytes']} B = {flex} B")


# Boards whose image keeps code + constants in non-volatile memory (design note option O0): the load
# region (rom_bytes, from the linker script / flash layout) and code_bytes = the smallest part of it that anything but
# the generated tables took in any gfxc board image linked so far (tools/nv_mapcal.py over 656 local link maps,
#: 21,742 / 23,818 / 242,982 B, rounded down). Each plan's
# linked tables (emit.plan_table_bytes, a lower bound) + code_bytes above rom_bytes cannot link, so the check never
# refuses an image that links (checked on 433 linked images; tightest Apollo4 YOLOv5n, 35,172 B left).
# seen_bytes: the largest such part seen (199,871 / 100,909 / 696,785 B, rounded up): a plan between the two gets a
# "may not link" warning. default_bytes (ESP32-P4): the IDF single-app-large factory partition (1500K,
# boards/esp32p4/), above which an image needs a bigger partition (used 4 MB).
# Unlike RAM_IMAGE (STM32N6: every plan's tables counted together, a 96 KB code allowance), the measure is per plan
# because these boards' images link one plan TU and drop the other plans' tables.
NV_IMAGE = {
    "apollo4p": dict(rom_bytes=1998848, code_bytes=20 * 1024, seen_bytes=200 * 1024),   # MCU_MRAM linker_script.ld:10
    "ra8p1": dict(rom_bytes=0x100000, code_bytes=22 * 1024, seen_bytes=100 * 1024),     # FLASH memory_regions.ld:4-5
    "esp32p4": dict(rom_bytes=(16 << 20) - 0x10000, code_bytes=232 * 1024, seen_bytes=700 * 1024,
                    default_bytes=1500 * 1024),          # 16 MB W25Q128 flash, factory app from 0x10000
}
WEIGHT_OPS = ("CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED", "TRANSPOSE_CONV")


def _nv_text(board: str, nv: dict) -> str:
    return (f"{board}'s non-volatile load region of {nv['rom_bytes']} B, of which at least {nv['code_bytes']} B go to "
            f"code (the smallest non-table part of any image linked so far)")


def nv_image_misfit(board: str, g) -> str | None:
    """early check (NV_IMAGE boards), before any planning: the model's nonzero int8 filter elements of its
    weight-carrying ops (every plan holds each of them in some table: 1 B in a CPU weight array, more in engine tap or
    LUT tables, so a lower bound of any one plan's tables) exceed the region minus the code allowance. None = may fit
    (the per-plan check at emission decides) or not an NV_IMAGE board."""
    nv = NV_IMAGE.get(board)
    if nv is None:
        return None
    w = 0
    for op in g.ops:
        t = g.tensors.get(op.inputs[1]) if op.type in WEIGHT_OPS and len(op.inputs) > 1 else None
        if t is not None and t.is_const and t.data is not None and np.asarray(t.data).dtype.itemsize == 1:
            w += int(np.count_nonzero(t.data))
    room = nv["rom_bytes"] - nv["code_bytes"]
    if w <= room:
        return None
    return (f"{g.name} on {board}: does not fit {_nv_text(board, nv)}: its nonzero filter weights alone ({w} B) "
            f"exceed the {room} B left for tables by {w - room} B, so no plan can link (options for weights "
            f"over the limit: design note)")


def nv_image_check(board: str, files: dict, plans) -> tuple[list[str], list[str], dict]:
    """emission check (NV_IMAGE boards): per emitted plan, the tables its image links (emit.plan_table_bytes)
    + the code allowance vs the region. -> (errors, warnings, {plan: {tables, margin}}): one error naming every plan
    that cannot link; a warning per plan within the code range seen in linked images (the link may fail) and, on a
    board with default_bytes, per plan above it."""
    nv = NV_IMAGE.get(board)
    if nv is None:
        return [], [], {}
    errs, warns, rows, cache = [], [], {}, {}
    room = nv["rom_bytes"] - nv["code_bytes"]
    for p in plans:
        f = f"plan_{E.cname(p.name)}.c"
        if f not in files:
            continue
        t = E.plan_table_bytes(files, f, cache)
        rows[p.name] = {"tables": t, "margin": room - t}
        if t > room:
            errs.append(f"plan {p.name} links {t} B of tables, over the {room} B left for them by {t - room} B")
        elif t + nv["seen_bytes"] > nv["rom_bytes"]:
            warns.append(f"non-volatile fit: plan {p.name} tables {t} B leave {nv['rom_bytes'] - t} B of {board}'s "
                         f"{nv['rom_bytes']} B region for code, inside the {nv['code_bytes']}-{nv['seen_bytes']} B "
                         f"range of code seen in linked images: the link may fail")
        if nv.get("default_bytes") and t + nv["code_bytes"] > nv["default_bytes"]:
            warns.append(f"non-volatile fit: plan {p.name} needs at least {t + nv['code_bytes']} B, above the {board} "
                         f"default {nv['default_bytes']} B app partition: link it with a bigger one")
    if errs:
        errs = [f"does not fit {_nv_text(board, nv)}: " + "; ".join(errs) + " (options for weights over the "
                "limit: design note)"]
    return errs, warns, rows


def pinned_bytes(problem, m: str) -> int:
    """Bytes memory m holds whatever the plan: its reserved bytes + the graph inputs when they arrive there
    (input_memory; from step 0 to their last reader, so at step 0 every plan holds them), each rounded up as the
    planner's capacity rows round (board mem_align). A planner capacity below this makes every plan infeasible."""
    a = max(1, int(problem.board.mem_align))
    ins = sum(-(-int(b) // a) * a for b, _ in problem.input_list()) if problem.input_memory == m else 0
    return int(problem.board.mem_reserved.get(m, 0)) + ins


def next_input_memory(problem, cpu_mems, m: str, capacity: dict) -> str | None:
    """The CPU memory after m (board cpu_mems order, fastest first; the descriptor's memories the CPU reads) that can
    hold the graph inputs next to its reserved bytes within `capacity`, or None (the arena fit moves the inputs
    out of a memory whose lowered capacity no longer holds them)."""
    if m not in cpu_mems:
        return None
    for m2 in cpu_mems[cpu_mems.index(m) + 1:]:
        if m2 not in capacity or pinned_bytes(replace(problem, input_memory=m2), m2) <= capacity[m2]:
            return m2
    return None


def arena_overflow(plans, steps, g, batch, problem, board: str, capacity: dict,
                   cpu_arena_psram: bool = False) -> dict[str, int]:
    """Bytes by which the emitted plans' arenas (live-range allocator, gfxc.codegen.alloc) + the board's reserved bytes
    exceed each memory's (physical) capacity, max over the plans; {} when every plan fits. Sets p.arena as emit_c.
    The engine memory also holds the plan's engine list heap and must fit the groups the plan powers (gpu_mem_need). cpu_arena_psram (esp32p4): the CPU arena lives in PSRAM, so only the GPU arena is checked (as
    check_arenas). also sets p.arena_over (p's own overflow) and p.image_over (the overflow of the linked
    image: largest arenas with each plan's heap, as check_arenas checks); the re-plans are driven by the plans' own
    overflow (driving them by the image's lowered the capacity for every plan by a cross-plan sum and cost
    armzoo_ad_micronet_l ra8p1 its GPU plans), check_arenas guards the image."""
    b = problem.board
    if board not in C.BOARDS:
        return {}
    gm = C.BOARDS[board]["gpu_mem"]
    mem = {"GFX_CPU_MEM": next(m for m in C.BOARDS[board]["cpu_mems"] if m != gm), "GFX_GPU_MEM": gm}
    if cpu_arena_psram:
        mem.pop("GFX_CPU_MEM")
    over: dict[str, int] = {}
    image_over: dict[str, int] = {}
    for p in plans:
        E.emit_plan(steps, g, p, batch, problem.input_memory, gm, "")
    img = image_arenas(plans)
    bc = replace(b, mem_capacity=capacity)
    for p in plans:
        p.arena_over = {}                      # p's own overflow (its arenas alone; the image's in `over`)
        for k_, m in mem.items():
            if m in capacity:
                th = cpu_mem_extra(board, p) if k_ == "GFX_CPU_MEM" else 0   # heap in TCM, unit op pools
                v = p.arena.get(k_, 0) + b.mem_reserved.get(m, 0) + th - capacity[m]
                vi = img[k_] + b.mem_reserved.get(m, 0) + th - capacity[m]
                if k_ == "GFX_GPU_MEM":
                    need, avail, _ = gpu_mem_need(board, bc, p)
                    v = need - avail
                    need, avail, _ = gpu_mem_need(board, bc, p, image=img)
                    vi = need - avail
                if v > 0:
                    p.arena_over[m] = int(v)
                    over[m] = max(over.get(m, 0), int(v))
                if vi > 0:
                    image_over[m] = max(image_over.get(m, 0), int(vi))
    for p in plans:
        p.image_over = image_over
    return over


PPA_POOL_ROUND = 32       # descriptor pool requests round the image's recorded ops up to a multiple of this
PPA_DESC_BYTES = 128      # runtime/ppa/gfx_ppa.c op_desc_t (one cache line), pool aligned to a line


def ppa_pool_ops(plans) -> int:
    """ops the descriptor pool of an image of these plans must hold (gfxc_model.h GFXC_PPA_POOL_OPS, requested
    by every plan's init through gfx_ppa_pool_ops): the most PPA ops any plan records over its lists (the bound
    check_arenas holds to PPA_MAX_OPS), rounded up to PPA_POOL_ROUND, at most PPA_MAX_OPS; 0 when no plan records
    any. The runtime's default pool (GFX_PPA_MAX_OPS 512 x 128 B) needs one 64 KB internal-RAM block, which a large
    static engine arena does not leave (e2e_gaze relaxed latency plan, 306,304 B arena: boot largest block 38,912 B,
    every engine plan's init failed with GFX_ENOMEM on the board)."""
    n = max([sum(getattr(getattr(p, "mem", None), "list_ops", None) or []) for p in plans] + [0])
    return 0 if n <= 0 else min(PPA_MAX_OPS, -(-n // PPA_POOL_ROUND) * PPA_POOL_ROUND)


def ppa_pool_short(heap: dict | None, plans, cpu_arena_psram: bool, scratch: int) -> tuple[int, int, int]:
    """(shortfall, main block, pool bytes) of the PPA descriptor pool in the internal heap an image of these
    plans leaves (the cost table's runtime_fit.const_place.heap boot model, measured static + free internal
    RAM, the PPA runtime's static arrays, the side regions outside the largest block). The image's static internal RAM
    is its arenas (largest plan's each; the CPU arena unless it moved to PSRAM) and the ESP-NN scratch; the pool is
    one block of (GFXC_PPA_POOL_OPS + 1) descriptors + a line of alignment. shortfall > 0: no plan's init can take
    the pool. (0, 0, 0) without the heap model or engine ops."""
    n = ppa_pool_ops(plans)
    if not heap or not n:
        return 0, 0, 0
    img = image_arenas(plans)
    ks = ["GFX_GPU_MEM", "GFX_ACC_MEM"] + ([] if cpu_arena_psram else ["GFX_CPU_MEM"])
    main = int(heap["total_bytes"] - heap["base_static_bytes"] - heap["ppa_static_bytes"] - sum(img[k] for k in ks)
               - scratch - heap["side_bytes"])
    need = (n + 2) * PPA_DESC_BYTES
    return max(0, need - main), main, need


def ppa_heap_model(board: str, table=None) -> tuple[dict | None, int]:
    """(cost table runtime_fit.const_place.heap, ESP-NN static scratch bytes) of a PPA board, else (None, 0)."""
    if board not in C.BOARDS or load_board(board).engine != "ppa":
        return None, 0
    cm = C.CostModel.load(board, load_board(board), table)
    hp = ((cm.table.get("runtime_fit") or {}).get("const_place") or {}).get("heap")
    return hp, int(cm.cfg.get("cpu_scratch_bytes") or 0)


def image_misfits(board: str, b, plans) -> list:
    """Plans whose engine memory does not hold the image they link: the largest arenas of all plans
    (image_arenas, gfxc_model.h) with the plan's own engine heap, within the groups the plan powers (gpu_mem_need),
    the check_arenas condition. Needs p.arena (arena_overflow / emit_plan)."""
    img = image_arenas(plans)
    out = []
    cm = next(m for m in C.BOARDS[board]["cpu_mems"] if m != C.BOARDS[board]["gpu_mem"]) if board in C.BOARDS else None
    for p in plans:
        need, avail, _ = gpu_mem_need(board, b, p, image=img)
        th = cpu_mem_extra(board, p)     # gated plan's heap, unit op pools: next to the image's CPU arena
        if need > avail or (th and cm in b.mem_capacity and
                            img["GFX_CPU_MEM"] + b.mem_reserved.get(cm, 0) + th > b.mem_capacity[cm]):
            out.append(p)
    return out


IO_ALIGN = 32           # the caller's run(in, out) buffers: cache-line aligned (board harnesses, host main)


def io_bytes(g, batch: int) -> tuple[int, int]:
    """(input, output) bytes of the caller's run(in, out) buffers: GFXC_IN_BYTES / GFXC_OUT_BYTES x GFXC_BATCH."""
    return (sum(z for *_, z in E.io_layout(g, g.inputs)) * batch,
            sum(z for *_, z in E.io_layout(g, g.outputs)) * batch)


def io_misfit(board: str, b, plans, g, batch: int, cpu_arena_psram: bool = False) -> str | None:
    """the caller-held buffers of the plan API do not fit the on-chip memory the image leaves -> why, else None.
    run(in, out) copies the graph inputs from the caller's `in` (GFXC_IN_BYTES x GFXC_BATCH) into the arenas and the
    outputs from the arenas to the caller's `out` (GFXC_OUT_BYTES x GFXC_BATCH), so every firmware holds both buffers
    next to the image's arenas. The arena checks (check_arenas, image_fit) bound arenas + reserved only; qai_quicksrnetsmall
    (786,432 B output) passed them on apollo4p (SSRAM 1,710,080 of 2,097,152 B, TCM 108,544 of 393,216 B) and ra8p1 and
    then could not link with any output buffer (the free 387 KB SSRAM / 285 KB TCM hold neither 786 KB).
    Each buffer must lie whole in one memory the CPU writes (the board's cpu_mems and engine memory; capacity minus
    reserved minus the image's arenas there: the largest arenas of all plans, gpu_mem_need with the worst plan's
    engine heap in the engine memory); every assignment of the two buffers to memories is tried. Placed constants
    are not counted: they are allocated at init with a fallback to flash / MRAM / PSRAM (gfx_const_alloc,
    gfxc_const_init), so they never stop an image linking. Memories without a capacity in the descriptor hold
    anything. Needs p.arena (arena_overflow / emit_plan)."""
    if board not in C.BOARDS or not plans:
        return None
    cfg = C.BOARDS[board]
    gm = cfg["gpu_mem"]
    a = max(IO_ALIGN, int(getattr(b, "mem_align", 1) or 1))
    nin, nout = io_bytes(g, batch)
    bufs = [(n, -(-z // a) * a) for n, z in (("input", nin), ("output", nout)) if z > 0]
    if not bufs:
        return None
    img = image_arenas(plans)
    mems = list(dict.fromkeys(list(cfg["cpu_mems"]) + [gm]))
    if board in RAM_IMAGE:                       # the RAM-only image's second region holds the caller's buffers
        mems.append(RAM_IMAGE[board]["flex_mem"])
    used = {m: int(b.mem_reserved.get(m, 0) or 0) for m in mems}
    used[gm] = max(gpu_mem_need(board, b, p, image=img)[0] for p in plans)   # arenas + reserved + heap (worst plan)
    if cfg.get("cpu_mem_rows"):                  # esp32p4: the CPU arena is internal RAM unless moved to PSRAM
        cmem = next((m for m in cfg["cpu_mems"] if m != gm), gm) if cpu_arena_psram else gm
    else:
        cmem = next(m for m in cfg["cpu_mems"] if m != gm)
    used[cmem] = used.get(cmem, 0) + img["GFX_CPU_MEM"] + max(unit_pool_bytes(p) for p in plans)
    free = {m: (int(b.mem_capacity[m]) - used[m] if m in b.mem_capacity else None) for m in mems}
    if board in RAM_IMAGE:                       # not a planner memory: its capacity from the descriptor
        fm = RAM_IMAGE[board]["flex_mem"]
        free[fm] = int(load_board(board).value(f"memory.{fm}.capacity_bytes", 0) or 0) - used[fm]
    for assign in itertools.product(mems, repeat=len(bufs)):
        left = dict(free)
        ok = True
        for (_, z), m in zip(bufs, assign):
            if left[m] is None:
                continue
            left[m] -= z
            ok = ok and left[m] >= 0
        if ok:
            return None
    big = max((m for m in mems if free[m] is not None), key=lambda m: free[m])
    img_txt = ", ".join(f"{k[4:-4].lower()} {v} B" for k, v in img.items() if v)
    return (f"the caller's run(in, out) buffers ("
            + " + ".join(f"{n} {z} B" for n, z in bufs) + f", GFXC_BATCH {batch}) plus the image's arenas ({img_txt})"
            f" do not fit the board's memory: no memory holds each buffer whole next to the arenas; the largest "
            f"region left is {big} {max(free[big], 0)} B (free: "
            + ", ".join(f"{m} {free[m]} B" for m in mems if free[m] is not None) + ")")


def image_fit(items, problem, rep, objectives, mkspec, add, steps, g, batch, board: str, cpu_arena_psram: bool,
              notes: list, warns: list, heap: tuple | None = None) -> list:
    """Image fit of compile's final plan list: the arena fit loops check each plan's own
    arenas, the latency / cpu_free and the energy / edp plans in separate loops, but every plan's image
    links the largest arenas of all plans with its own engine heap (check_arenas). A plan whose large engine list heap
    fits next to its own GPU arena but not next to another plan's larger one passed both loops and then failed
    check_arenas (mcunet_vww1 apollo4p best-effort at 07f0c6d: energy plans' NEMA heap 667,648 B + the latency
    plans' 578,304 B SSRAM arena > 1 MB powered). Such plans are dropped, as the fit loops drop the plans that do not
    fit: an objective whose chosen plan is dropped takes the CPU-only plan, its top-k plans go. Dropping
    only lowers the image arenas, so the plans kept still fit; repeated until no engine plan misfits. Checked on
    separate PlanSpecs (the emitted ones are built afterwards as before), so a list whose image fits is returned
    unchanged. then the caller's run(in, out) buffers must fit next to the image's arenas (io_misfit): plans
    are dropped largest arenas first until they do; when even the CPU-only plan's arenas leave no room the compile
    stops with ArenaFitError (no plan of this model can be deployed on the board). heap = ppa_heap_model
    (PPA boards): engine plans are dropped, largest internal arenas first, until the image leaves an internal-RAM
    block for the descriptor pool its plans record (ppa_pool_short). esp32p4 (internal_image_over): both arenas are
    static internal RAM (the CPU arena unless moved to PSRAM), each linked at its largest plan's size; when their sum
    exceeds internal RAM although every plan fits by itself, the plan with the largest internal arenas is dropped, a
    top-k alternative before an objective's chosen plan, until it fits (v1.6.0 pre-gate check_arenas failed
    mcunet_vww1 exact / bounded on an all-CPU latency_2 in the CPU arena next to the CPU-only plan's engine arena)."""
    if board not in C.BOARDS:
        return items
    cpu = next((it for it in items if it[0] == "cpu_only"), None)
    if cpu is None:                                    # nothing to fall back to: check_arenas reports it
        return items
    dropped, why, dropped_io, why_io = [], [], [], []
    dropped_pool, why_pool = [], []
    dropped_int, why_int = [], []
    while True:
        specs, of = [], []
        for it in items:
            of.append(add(specs, mkspec(*it)))
        arena_overflow(specs, steps, g, batch, problem, board, problem.board.mem_capacity, cpu_arena_psram)
        ci = next(i for i, it in enumerate(items) if it[0] == "cpu_only")
        bad = [q for q in image_misfits(board, problem.board, specs) if q is not of[ci]]
        arena_int = lambda q: sum(int(q.arena.get(k, 0)) for k in ("GFX_GPU_MEM", "GFX_ACC_MEM")) + (
            0 if cpu_arena_psram else int(q.arena.get("GFX_CPU_MEM", 0)))
        over_i = internal_image_over(board, problem.board, specs, cpu_arena_psram) if not bad else (0, 0, 0)
        int_bad = False
        if not bad and over_i[0] > 0:
            # esp32p4: the image's internal arenas (each at its largest plan's size) exceed internal RAM although
            # every plan fits by itself (check_arenas would fail the compile): drop the plan with the
            # largest internal arenas, a top-k alternative before any objective's chosen plan, until they fit
            alts = [q for q in specs if q is not of[ci] and all("#" in o for o in q.objectives)]
            rest = [q for q in specs if q is not of[ci]]
            if alts or rest:
                q0 = max(alts or rest, key=arena_int)
                bad = [q0]
                why_int.append(f"{q0.name}: image arenas {over_i[1]} B + reserved {over_i[2]} B exceed "
                               f"{C.BOARDS[board]['gpu_mem']} {problem.board.mem_capacity.get(C.BOARDS[board]['gpu_mem'])}"
                               f" B by {over_i[0]} B")
                note = ("chosen plan's arenas do not fit internal RAM next to the other plans' in one image; CPU-only "
                        "(v1.6.0 pre-gate)")
                drop = dropped_int
                int_bad = True
        short = ppa_pool_short(heap[0], specs, cpu_arena_psram, heap[1]) if heap and not bad else (0, 0, 0)
        pool_bad = False
        if not bad and short[0] > 0:
            # the image leaves no internal-RAM block for the PPA descriptor pool: drop the engine plan
            # with the largest internal arenas (its objective takes the CPU-only plan) until the pool fits
            eng = [q for q in specs if q is not of[ci] and sum(getattr(getattr(q, "mem", None), "list_ops", None) or [])]
            if eng:
                bad = [max(eng, key=arena_int)]
                why_pool.append(f"{bad[0].name}: PPA descriptor pool {short[2]} B > the {short[1]} B internal-RAM "
                                f"block the image's arenas leave")
                note = "chosen plan's arenas leave no internal-RAM block for the PPA descriptor pool; CPU-only"
                drop = dropped_pool
                pool_bad = True
        if pool_bad or int_bad:
            pass
        elif bad:
            img = image_arenas(specs)
            gm = C.BOARDS[board]["gpu_mem"]
            why += [f"{q.name}: engine heap {gpu_mem_need(board, problem.board, q, image=img)[2]} B next to the "
                    f"image's {gm} arena {img['GFX_GPU_MEM']} B needs "
                    f"{gpu_mem_need(board, problem.board, q, image=img)[0]} B > "
                    f"{gpu_mem_need(board, problem.board, q, image=img)[1]} B" for q in bad]
            note = "chosen plan's engine heap does not fit next to the image's arenas; CPU-only"
            drop = dropped
        else:
            # the caller's run(in, out) buffers must fit next to the image's arenas (io_misfit). The CPU-only
            # plan's arenas are every image's floor: if they leave no room the model cannot be deployed (no plan can
            # help); otherwise the plan with the largest arenas is dropped until the image leaves room
            w = io_misfit(board, problem.board, specs, g, batch, cpu_arena_psram)
            if w is None:
                break
            w0 = io_misfit(board, problem.board, [of[ci]], g, batch, cpu_arena_psram)
            if w0 is not None:
                raise ArenaFitError(f"{g.name} on {board}: {w0}, even with the CPU-only plan's arenas alone "
                                    f"")
            arena_sum = lambda q: sum(int(q.arena.get(k, 0)) for k in ("GFX_GPU_MEM", "GFX_CPU_MEM", "GFX_ACC_MEM"))
            bad = [max((q for q in specs if q is not of[ci]), key=arena_sum)]
            why_io.append(f"{bad[0].name}: {w}")
            note = "chosen plan's arenas leave no room for the caller's input / output buffers; CPU-only"
            drop = dropped_io
        out = []
        for it, q in zip(items, of):
            if any(q is x for x in bad):
                drop.append(it[0])
                if it[0] in objectives and it[0] in rep.objectives:
                    r_ = rep.objectives[it[0]]
                    r_.chosen, r_.chosen_is_cpu_only = (cpu[1], cpu[2]), True
                    r_.notes.append(note)
                    out.append((it[0], cpu[1], cpu[2], it[3]))
                continue
            out.append(it)
        items = out
    if dropped:
        notes.append(f"image fit: dropped {', '.join(dropped)} (the image links the largest plan's arenas with each "
                      f"plan's own engine heap: {'; '.join(why)}); their objectives use the CPU-only plan")
        warns.append(f"plans {', '.join(dropped)} dropped: their engine heap does not fit next to the image's arenas "
                     f"({'; '.join(why)}); their objectives use the CPU-only plan")
    if dropped_int:
        notes.append(f"internal-RAM image fit: dropped {', '.join(dropped_int)} ({'; '.join(why_int)}); their "
                     f"objectives use the CPU-only plan (v1.6.0 pre-gate)")
        warns.append(f"plans {', '.join(dropped_int)} dropped: their arenas do not fit internal RAM next to the other "
                     f"plans' arenas in one image; their objectives use the CPU-only plan")
    if dropped_pool:
        notes.append(f"PPA pool fit: dropped {', '.join(dropped_pool)} ({'; '.join(why_pool)}); their objectives use "
                     f"the CPU-only plan")
        warns.append(f"plans {', '.join(dropped_pool)} dropped: their arenas leave no internal-RAM block for the PPA "
                     f"descriptor pool; their objectives use the CPU-only plan")
    if dropped_io:
        notes.append(f"I/O fit: dropped {', '.join(dropped_io)} ({'; '.join(why_io)}); their objectives use the "
                     f"CPU-only plan")
        warns.append(f"plans {', '.join(dropped_io)} dropped: their arenas leave no on-chip memory for the caller's "
                     f"input / output buffers; their objectives use the CPU-only plan")
    return items


def check_arenas(res: CompileResult) -> None:
    """Every emitted plan's arenas fit their memories: arena bytes (live-range allocator, alignment and any
    fragmentation included) + the board's reserved bytes <= the memory's capacity. The planner's capacity rows bound
    the arenas up to allocator fragmentation; this check closes that gap, so a compiled image always links.
    in the engine memory the plan's engine list heap (NemaGFX VMEM, plan_engine_heap) replaces the board's
    default heap, and a grouped memory must hold the image within the groups the plan powers (gpu_mem_need). Sets
    p.engine_heap (gfxc_model.h GFXC_ENGINE_HEAP_<plan>, the board Makefile's VMEM) and p.cl_op_bytes."""
    b = res.problem.board
    gm = C.BOARDS[res.board]["gpu_mem"]
    mem = {"GFX_CPU_MEM": next(m for m in C.BOARDS[res.board]["cpu_mems"] if m != gm), "GFX_GPU_MEM": gm}
    bad = []
    ob = None
    img = image_arenas(res.plans)          # each plan's image links the largest plan's arenas
    dflt = int(load_board(res.board).value(f"memory.{gm}.engine_heap_bytes", 0) or 0)
    for p in res.plans:
        for k, m in mem.items():
            if k == "GFX_GPU_MEM":
                need, avail, heap = gpu_mem_need(res.board, b, p, image=img)
                p.engine_heap = heap
                if need > avail:
                    acc = max(p.arena.get("GFX_ACC_MEM", 0), img["GFX_ACC_MEM"])
                    bad.append(f"{p.name}: {k} arena {max(p.arena.get(k, 0), img[k])} B (image: largest plan)"
                               + (f" + accumulator arena {acc} B" if acc else "")
                               + f" + reserved {b.mem_reserved.get(m, 0)} B"
                               + (f" (its default engine heap {dflt} B replaced by the plan's {heap} B)"
                                  if heap else "") + f" = {need} B > {m} "
                               + ("capacity" if avail == b.mem_capacity.get(m) else "powered groups") + f" {avail} B")
            elif m in b.mem_capacity and img[k] + b.mem_reserved.get(m, 0) + cpu_mem_extra(res.board, p) > \
                    b.mem_capacity[m]:
                th, up = tcm_heap(res.board, p), unit_pool_bytes(p)
                bad.append(f"{p.name}: {k} arena {img[k]} B (image: largest plan) + reserved "
                           f"{b.mem_reserved.get(m, 0)} B" + (f" + engine list heap {th} B (gated "
                           "plan, VMEM_TCM)" if th else "") + (f" + engine unit op pools {up} B" if up else "")
                           + f" > {m} capacity {b.mem_capacity[m]} B")
        if p.engine_heap and ob is None and load_board(res.board).engine == "nema_pico":   # host heap model
            cm = C.CostModel.load(res.board, load_board(res.board), getattr(res, "table", None))
            o = C.record_bytes_per_op(cm, gm)
            ob = [o[k] for k in ("fill", "mac_full", "mac_lean", "lut", "other")]
    for p in res.plans:
        p.cl_op_bytes = ob if load_board(res.board).engine == "nema_pico" else None
        ops = sum(getattr(getattr(p, "mem", None), "list_ops", None) or [])
        if load_board(res.board).engine == "ppa" and ops > PPA_MAX_OPS:
            bad.append(f"{p.name}: {ops} PPA ops recorded > the runtime's {PPA_MAX_OPS}-op descriptor pool")
    # both arenas and the CPU scratch are static internal RAM (esp32p4); placed constants are heap-allocated at init;
    # the problem's reserve already holds the ESP-NN scratch (cost.py); image_fit drops the plans that break this
    over_i, a_i, rsv_i = internal_image_over(res.board, b, res.plans, getattr(res, "cpu_arena_psram", False))
    if over_i > 0:
        bad.append(f"image: arenas {a_i} B + CPU scratch 0 B + reserved {rsv_i} B > {gm} capacity "
                   f"{b.mem_capacity.get(gm, 0)} B")
    hp, scr_p = ppa_heap_model(res.board, getattr(res, "table", None))
    short, main, pool = ppa_pool_short(hp, res.plans, getattr(res, "cpu_arena_psram", False), scr_p)
    if short > 0:                                # the image's init must take the PPA descriptor pool
        bad.append(f"image: PPA descriptor pool {pool} B ({ppa_pool_ops(res.plans)} ops) > the {main} B internal-RAM "
                   f"block the arenas leave (cost table heap model)")
    addr = getattr(res, "acc_addr", None)
    if any(p.arena.get("GFX_ACC_MEM") for p in res.plans):     # the pinned layout still holds (acc_pin)
        a2, why = acc_pin(res.board, b, res.plans)
        if why or a2 != addr:
            bad.append(f"accumulator arena pin {why or f'moved 0x{addr or 0:08X} -> 0x{a2:08X}'}")
    if not bad:                                  # and the caller's run(in, out) buffers next to them
        w = io_misfit(res.board, b, res.plans, res.graph, res.batch, getattr(res, "cpu_arena_psram", False))
        if w:
            bad.append(w)
    if bad:
        raise CompileError("plan arenas exceed on-chip memory: " + "; ".join(bad))


def emit_c(res: CompileResult) -> list[str]:
    g, steps, bd = res.graph, res.steps, load_board(res.board)
    meta = f"model {g.name}, board {res.board} ({bd.engine}), quality {res.quality}, batch {res.batch}"
    files = {}
    gpu_any = any(r["engine"] != "cpu" or r["gpu"] == "on" for p in res.plans for r in p.rows)
    g1 = {s.index for p in res.plans for s, ch in zip(steps, p.choices) if ch.endswith("_g1")}   # twins used
    pc = {s.index for p in res.plans for s, ch in zip(steps, p.choices) if ch == C.PLAINC_VARIANT}
    units, uvars = {}, {}                  # L1: secondary engine units the plans use, {(step, unit): base variants}
    for p in res.plans:
        units.update(E.plan_units(steps, p.choices))
        for s, ch in zip(steps, p.choices):
            b, u = E.choice_unit(ch)
            if u is not None:
                uvars.setdefault((s.index, u), set()).add(b)
    for u in units:                        # the emitter puts a unit's buffers in the primary's engine arena
        um = ((C.BOARDS[res.board].get("units") or {}).get(u) or {}).get("gpu_mem", C.BOARDS[res.board]["gpu_mem"])
        if um != C.BOARDS[res.board]["gpu_mem"]:
            raise CompileError(f"engine unit {u}: engine memory {um} differs from the primary's "
                               f"{C.BOARDS[res.board]['gpu_mem']} (one engine arena per image)")
    ri = ram_image_cfg(res.board, bd, g, res.batch)     # RAM-only image (STM32N6), else None
    files["gfxc_tables.h"], files["gfxc_tables.c"] = E.emit_tables(steps, g, g1, reserve=gpu_any, plainc=pc,
                                                                   **({"units": uvars} if uvars else {}),
                                                                   **({"ram_image": ri} if ri else {}))
    if ri and ri["layout"]["misfit"]:
        raise ImageFitError(f"{g.name} on {res.board}: {ri['layout']['misfit']}")
    files["gfxc_steps.h"], files["gfxc_steps.c"] = E.emit_steps(steps, g, plainc=pc)
    acc = getattr(res, "acc_addr", None) is not None           # pinned conv accumulator arena
    pool = bd.engine == "ppa" and gpu_any                      # every plan's init sizes the PPA pool
    for p in res.plans:
        p.acc_model = acc
        p.ppa_pool = pool
        files[f"plan_{E.cname(p.name)}.c"] = E.emit_plan(steps, g, p, res.batch, res.problem.input_memory,
                                                         C.BOARDS[res.board]["gpu_mem"], meta)
    check_arenas(res)
    n_pool = ppa_pool_ops(res.plans) if pool else 0
    if pool and not n_pool:                    # engine plans with no recorded op (none today): a minimal pool
        n_pool = PPA_POOL_ROUND
    files["gfxc_model.h"] = E.emit_model_h(g, res.plans, res.board, ENGINE_RULE[bd.engine], res.batch, meta,
                                           acc_addr=getattr(res, "acc_addr", None), ppa_pool_ops=n_pool,
                                           **({"units": units} if units else {}))
    files["gfxc_arena.c"] = E.arena_c(getattr(res, "cpu_arena_psram", False), acc=acc)
    files["gfxc_plans.c"] = E.emit_plans_c(res.plans)
    files["host/main.c"] = E.host_main(acc, gated=any(getattr(p, "mem_gate", None) for p in res.plans),
                                       **({"units": units} if units else {}))
    errs, nv_warns, res.nv_fit = nv_image_check(res.board, files, res.plans)   # per-plan image fit
    if errs:
        raise ImageFitError(f"{g.name} on {res.board}: " + "; ".join(errs))
    res.extra_warnings = list(res.extra_warnings) + nv_warns
    files["plans.json"] = json.dumps(res.summary(), indent=1, default=float)
    return E.write_all(res.out_dir, E.apply_prefix(files, res.prefix))


# ---------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="gfxc compile",
        description="Compile a model into C code that runs it on a board's CPU and 2D graphics engine.\nWrites one C "
                    "plan per objective plus the CPU-only plan, a host test driver and plans.json\n(predicted "
                    "latency, energy, accuracy) to --out.",
        epilog="examples:\n  gfxc compile zoo/models/a1_w1_mnist_cnn.tflite --board apollo4p --out build/a1\n"
               "  gfxc compile my_model.tflite --board ra8p1 --quality bounded --objective energy "
               "--calib my_data.npz --out build/m",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p = ap
    p.add_argument("model", help="int8 .tflite file or zoo graph name")
    p.add_argument("--out", required=True, help="output directory for the generated C and plans.json")
    p.add_argument("--board", default="apollo4p",
                   help="board name (see 'gfxc boards') or path to a board descriptor .yaml (default %(default)s)")
    p.add_argument("--objective", "--objectives", default=",".join(OBJECTIVES),
                   help=f"comma list of {', '.join(KNOWN_OBJECTIVES)}: one plan each (default "
                        f"{', '.join(OBJECTIVES)}; latency and edp = energy x latency are opt-in, e.g. "
                        f"--objective latency,energy)")
    p.add_argument("--quality", default="exact", type=argparse_type("--quality"), choices=list(QUALITIES),
                   help="exact (default): output bit-identical to the CPU-only program; bounded (called best-effort "
                        "up to v1.4.1; that spelling still works but is deprecated): also allow "
                        "approximate engine steps if the whole plan stays within --acc-budget on calibration data")
    p.add_argument("--acc-budget", type=float, default=ACC_BUDGET_PTS,
                   help="bounded: accuracy loss allowed vs the CPU-only program on the real calibration data, in "
                        "points (default %(default)g; AUC for anomaly detection, top-1 disagreement for unlabelled "
                        f"data). Checks on random inputs require >= {100 - RANDOM_MAX_DISAGREE_PCT:g} %% top-1 "
                        f"agreement whatever the budget; non-classifier outputs must stay within {FIDELITY_MAX_LSB} "
                        "LSB")
    p.add_argument("--no-heldout", dest="heldout", action="store_false", default=None,
                   help="do not score the emitted plans on the real set's held-out test split (reporting only; "
                        "default: env GFXC_HELDOUT, else on)")
    p.add_argument("--output-kind", action="append", default=None, metavar="NAME=KIND[:opt=v,..]",
                   help="bounded on unlabelled data: what graph output NAME (or #i, or * for all) means, instead of "
                        "the inferred kind: class, seg, heatmap, detection (options family=yolo|yolox|yolo_dec|yolo8|"
                        "ssd|anchor, anchors=N, group=N, role=boxes|scores), dense, regression, lsb, gate; repeatable "
                        "(plans.json accuracy_check.outputs shows the kinds used)")
    p.add_argument("--out-tol", action="append", default=None, metavar="KEY=V[@TARGET]",
                   help="bounded on unlabelled data: a per-output tolerance for every output, or only for TARGET "
                        "(an output name, #i or a kind): agree (%%; class / seg / heatmap), cells (heatmap), iou, score, "
                        "band (LSB), flips (detection), psnr (dB; dense), frac (of the output range; regression), var (share of "
                        "the output variance; regression, relaxed criteria), lsb (lsb kind; gate: a stated tolerance); "
                        "repeatable")
    p.add_argument("--out-criteria", choices=H.OUT_CRITERIA, default=None,
                   help="bounded on unlabelled data: 'relaxed' (default; env GFXC_OUT_CRITERIA) judges regression "
                        "outputs also by their spread (squared error <= budget %% of the output's calibration "
                        "variance) and one-value gates by their decisions at every threshold; 'strict' keeps the "
                        "v1.4.3 per-output rules (regression: max error <= 1 %% of the range)")
    p.add_argument("--min-agreement", type=float, default=None,
                   help="bounded, labelled calibration data: also require top-1 agreement with the CPU-only "
                        f"program >= this %% (default {MIN_AGREE_PCT:g}; 0 = off): the signed accuracy budget alone "
                        "lets a plan trade wins for losses")
    p.add_argument("--min-gain", default=None,
                   help="a plan whose predicted gain over CPU-only rests on estimated costs (CPU kernel shapes or "
                        "engine pack / combine / conversion stages the profile did not measure) must gain more than "
                        "the cost model's error there; default auto = each estimated part's own leave-one-out error "
                        "(env GFXC_MARGIN=table: one table-wide fraction instead); a number P requires a gain above P %% "
                        "over CPU-only instead (env GFXC_MIN_GAIN); 0 = off")
    p.add_argument("--calib", default=None,
                   help="bounded calibration data: auto (default: the model's real set from zoo/calib or "
                        "$GFXC_CALIB_DIR; random inputs for models that have none), real, random, or an .npz with "
                        "'input' (and optional 'label') arrays")
    p.add_argument("--allow-weak-calib", action="store_true",
                   help="bounded: use a calibration set that fails the sanity checks (fewer than "
                        f"{CALIB_MIN_SAMPLES} distinct samples, constant or near-constant) anyway; the accuracy check is "
                        "then reported as WEAK")
    p.add_argument("--allow-random-calib", action="store_true",
                   help="bounded: if the model's real calibration set is not on this machine, check accuracy on "
                        "random inputs instead of stopping (a weak check; reported as not checked on real data)")
    p.add_argument("--baseline", default="cmsis-nn", choices=["cmsis-nn", "plain-c"],
                   help="CPU kernels of the program being accelerated: sets the arithmetic exact mode must match and "
                        "the CPU-only baseline the gains are quoted against (both baselines are always printed; "
                        "default %(default)s)")
    p.add_argument("--clock", default=None,
                   help="board clock configuration the costs assume (a cost table gfxc/profile/tables/<board>_<clock>"
                        ".yaml): ra8p1 96m (default) or c1000_i250 (1 GHz CPU, 250 MHz engine); esp32p4 90m (default, CPU = "
                        "PPA 90 MHz) or 360m (CPU 360 / PPA 180 MHz); apollo4p 96m; stm32n6 96m (default) or 600m. "
                        "Default: env GFXC_CLOCK (board=clock,...), else the board default. The output states the clock")
    p.add_argument("--frame-period", type=float, default=None,
                   help="seconds between frames for energy (default: frames back to back)")
    p.add_argument("--batch", type=int, default=1, help="inputs per frame (default %(default)s)")
    p.add_argument("--k", type=int, default=3, help="best plans the search keeps per objective (default %(default)s)")
    p.add_argument("--work-limit", type=int, default=WORK_LIMIT,
                   help="bounded: candidate plans checked per objective before the best accepted one is taken "
                        "(default %(default)s; 0 = unlimited)")
    p.add_argument("--accept", default=None, metavar="MODE",
                   help="bounded acceptance test: v14 (default; env GFXC_ACCEPT): the v1.4 check, one "
                        "comparison on the whole calibration split; fast: reject candidates on the first 256 samples, "
                        "accept only on the whole split (about 0.7x compile time on 1000-sample sets, plans can lose "
                        "a little gain); safe: also require the upper 95 %% confidence bound of the loss within the "
                        "budget (far fewer held-out budget breaches, smaller gains). Advanced: "
                        "seq[:rule=point|bound,alpha=A,interim=lcb|point|none,subset=N,screen=N,...] (gfxc.seqtest)")
    p.add_argument("--time-limit", type=float, default=None,
                   help="bounded: wall-clock limit for planning, in seconds (default none); since v1.4.1 "
                        "only reported (search.over_time_limit, a note) so plans do not depend on machine speed; "
                        "GFXC_TIME_LIMIT=stop restores the v1.4 stop")
    p.add_argument("--exact-silu", action=argparse.BooleanOptionalAction, default=True,
                   help="exact mode: run LOGISTIC followed by MUL(x, sigmoid(x)) as one engine lookup table where a "
                        "check over all 256 inputs shows it bit-identical (default on)")
    p.add_argument("--prefix", default=None,
                   help="C symbol prefix of the generated code (default: from the model name), e.g. kws -> "
                        "kws_plan_energy, KWS_BATCH; give each model its own to link several into one firmware")
    p.add_argument("--const-place", default=None, choices=list(CONST_PLACE_MODES),
                   help="constant placement: auto = internal RAM / PSRAM where the board table has a fit "
                        "(default; env GFXC_CONST_PLACE), off = all constants in flash (flash-only reference)")
    p.add_argument("--acc-split", default=None, choices=list(ACC_SPLIT_MODES),
                   help="GPU conv accumulators: auto = an arena of their own in its own SRAM block where the board "
                        "has the block geometry (RA8P1; lists up to 10 %% faster), falling back to one shared arena "
                        "when it does not fit (default; env GFXC_ACC_SPLIT); off = one shared engine arena")
    p.add_argument("--mem-decisions", default=None, choices=list(MEM_DECISION_MODES),
                   help="time (default; env GFXC_MEM_DECISIONS): when cpu_free (or opt-in latency) is planned, the "
                        "CPU-arena and constant-placement decisions follow the cpu_free (and latency) plans and "
                        "energy / edp plans "
                        "fit the RAM they leave (without them, the decisions follow the requested plans); all = from "
                        "every requested objective's plans (the earlier behaviour)")
    p.add_argument("--plain-cpu", default=None, choices=list(C.PLAINC_MODES),
                   help="auto (default; env GFXC_PLAIN_CPU): int8 conv / depthwise steps may also run as the "
                        "generated plain-C loop where the board table has a measured row of it at the step's shape "
                        "and it is cheaper; off = CMSIS-NN kernels only")
    p.add_argument("--io-mem", default=None,
                   help="memory of the caller's input/output buffers run(in, out) copies from/to, costed every "
                        "frame (default sram = the fastest on-chip data RAM; e.g. flash, psram)")
    p.add_argument("--engine-wait", default=None, choices=["poll", "irq"],
                   help="how the CPU waits for engine work: poll = busy-polls (the wait counts as CPU-busy time for "
                        "cpu_free; build the ESP32-P4 runtime with GFX_PPA_WAIT_POLL), irq = sleeps; default: the "
                        "board descriptor's engine.wait (irq on apollo4p, ra8p1 and esp32p4)")
    p.add_argument("--nband", nargs="?", const="on", default=None, metavar="N",
                   help="batch 1: also offer each GPU conv as n = 3..8 output-row bands, n per step by the cost model "
                        "(gpu_nband; default on, env GFXC_NBANDS); --nband N forces N bands, --no-nband off")
    p.add_argument("--no-nband", dest="nband", action="store_const", const="off")
    p.add_argument("--row-bands", action=argparse.BooleanOptionalAction, default=None,
                   help="batch 1: also offer each GPU conv as two output-row bands whose CPU pack / combine overlap "
                        "the engine (gpu_rows; default on, env GFXC_ROW_BANDS)")
    p.add_argument("--traceback", action="store_true", help="show the Python traceback on errors (for bug reports)")
    return ap


def main(argv=None) -> int:
    """gfxc compile. Errors with the user's input print one line 'gfxc compile: ...' and return 1; internal errors
    return 2 (the traceback with --traceback)."""
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["compile"]:                       # python -m gfxc.pipeline compile ... (older form)
        argv = argv[1:]
    ap = build_parser()
    a = ap.parse_args(argv)
    from .deps import check_scipy
    from .errors import GfxcError
    try:
        check_scipy()
        if os.path.isfile(a.out):
            raise GfxcError(f"--out {a.out} is a file; give a directory")
        r = compile(a.model, a.board, [o.strip() for o in a.objective.split(",") if o.strip()], a.quality,
                    a.frame_period, a.out, a.batch, a.k, a.calib, a.acc_budget, baseline=a.baseline,
                    work_limit=a.work_limit or None, time_limit_s=a.time_limit, exact_silu=a.exact_silu,
                    allow_random_calib=a.allow_random_calib, prefix=a.prefix,
                    allow_weak_calib=a.allow_weak_calib,
                    const_place=a.const_place, engine_wait=a.engine_wait, io_mem=a.io_mem,
                    min_agree_pct=a.min_agreement,
                    min_gain_pct=a.min_gain, clock=a.clock, row_bands=a.row_bands, nband=a.nband,
                    plain_cpu=a.plain_cpu,
                    acc_split=a.acc_split, mem_decisions=a.mem_decisions, output_kinds=a.output_kind,
                    out_tol=a.out_tol, heldout=a.heldout, accept_spec=a.accept, out_criteria=a.out_criteria)
    except GfxcError as e:
        if a.traceback:
            raise
        print(f"gfxc compile: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("gfxc compile: interrupted", file=sys.stderr)
        return 130
    except Exception as e:                            # a bug in gfxc, not in the input
        if a.traceback:
            raise
        print(f"gfxc compile: internal error ({type(e).__name__}: {e}); re-run with --traceback and report it",
              file=sys.stderr)
        return 2
    print(f"board {r.board}: {clock_text(r.clock)}")
    for p in r.plans:
        m = p.metrics
        acc = r.accuracy[p.name]
        en = (f"energy {m['energy_J']*1e6:.2f} uJ, avg power {m['avg_power_W']*1e3:.3f} mW" if r.energy_model else
              "energy n/a, avg power n/a")
        print(f"{p.name:10s} for [{','.join(p.objectives) or 'baseline'}] latency {m['latency_s']*1e3:.3f} ms, {en}, "
              f"CPU busy {m['cpu_busy_s']*1e3:.3f} ms; GPU steps "
              f"{sum(c != 'cpu' and not c.startswith('cpu_') for c in p.choices)}/{len(p.choices)}; sim vs ref "
              f"{'bit-exact' if acc['bit_exact'] else 'max %d LSB' % acc['max_abs_lsb']}"
              f"{score_text(acc, r.calib_info, r.accuracy_test.get(p.name))}"
              f"{' [held-out: outside the criterion]' if r.accuracy_test_ok.get(p.name) is False else ''}")
    ci = r.calib_info
    print(f"accuracy check: {ci['data']}{'' if ci.get('real_data', True) or r.quality == 'exact' else ' (NOT real data)'}"
          f" ({ci['n']} calibration samples"
          f"{', %d held-out test' % ci['n_test'] if ci.get('n_test') else ''}); {ci['criterion']}"
          f"{'; ' + ci['why'] if ci.get('why') else ''}")
    for name, o in r.report.objectives.items():
        print("search:", format_search(name, o.search))
    order = [r.baseline] + [b for b in BASELINE_NAMES if b != r.baseline]
    print(f"CPU-only baselines (model-predicted; reference {r.baseline}, gains vs {BASELINE_NAMES[r.baseline]} "
          f"first; saving = (baseline - plan) / baseline):")
    for obj, c in r.cpu_baselines.items():
        col = {"latency": "latency_ms", "energy": "energy_uJ", "cpu_free": "cpu_busy_ms", "edp": "edp_uJms"}[obj]
        parts = [f"{BASELINE_NAMES[b]} " + (f"{c[b][col]:.4g} {col.split('_')[-1]}" if c[b] else "infeasible")
                 for b in order]
        gains = [f"{c['saving_pct'][b]:+.1f} % vs {BASELINE_NAMES[b]}" for b in order if c["saving_pct"][b] is not None]
        print(f"  {obj:8s} {', '.join(parts)}; plan '{obj}': {', '.join(gains)}")
    for obj in r.objectives_skipped:
        print(f"  {obj:8s} n/a (no energy model for {r.board})")
    print(f"wrote {len(r.files)} files to {a.out}")
    for n in r.notes:
        print("note:", n)
    for w in r.warnings():                       # last, and on stderr too, so they are not lost in the notes
        print("WARNING:", w)
        print("gfxc compile: WARNING:", w, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
