"""Simulation check: every applicable recipe of every step, executed on the board's engine simulator, against the
CPU reference.

Per step and recipe (usable in the quality mode): the step's reference inputs are fed to the lowered program on the
simulator (strict in exact mode, non-strict in best-effort mode). Exact recipes must be bit-identical (any
difference is a violation); best-effort recipes report max |error| and the mismatch rate.
Per model: a chained plan (each step takes its first usable recipe that lowers and runs, exact recipes first; CPU
otherwise) is run end to end; exact mode must reproduce the reference output bit-exactly, best-effort mode reports
the output error, top-1 agreement and, with labels, accuracy of both.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import numpy as np

from . import legality, ops, reference
from .quality import canon_quality
from .lower import NotLowerable, engine_for, run_recipe
from .sim import SimError


@dataclass
class RecipeCheck:
    step: int
    op: str
    recipe: str
    exactness: str
    ok: bool                         # ran
    equal: bool = False
    max_abs: int = 0
    mean_abs: float = 0.0
    p99_abs: float = 0.0
    mismatch_rate: float = 0.0
    status: str = ""                 # weakest simulator evidence
    draws: int = 0
    error: str = ""

    @property
    def violation(self) -> bool:
        return self.ok and self.exactness == "exact" and not self.equal


def _inputs(op, vals, g):
    return [vals[n] for n in op.inputs if n and not g.t(n).is_const]


def _cmp(a: np.ndarray, b: np.ndarray, full: bool = False):
    fl = np.issubdtype(b.dtype, np.floating) or np.issubdtype(a.dtype, np.floating)
    wt = np.float64 if fl else np.int64
    d = np.abs(a.astype(wt).reshape(b.shape) - b.astype(wt))
    mx = (float(d.max()) if fl else int(d.max())) if d.size else 0
    r = (bool((d == 0).all()), mx, float((d != 0).mean()) if d.size else 0.0)
    if full:
        r += (round(float(d.mean()), 4) if d.size else 0.0, float(np.percentile(d, 99)) if d.size else 0.0)
    return r


def check_model(g, board, mode: str, X: list[np.ndarray], labels=None, chain: bool = True) -> dict:
    t0 = time.time()
    mode = canon_quality(mode)
    strict = mode == "exact"
    eng = engine_for(board, strict)
    vals = reference.run(g, X, keep=True)
    rep = legality.check(g, board)
    checks: list[RecipeCheck] = []
    chosen: dict[int, str] = {}
    for r, op in zip(rep, g.ops):
        recipes = {x.name: x for x in ops.get(op.type).recipes}
        usable = r.usable(mode)
        usable.sort(key=lambda v: v.exactness != "exact")
        for v in usable:
            rc = RecipeCheck(r.index, op.type, v.recipe, v.exactness, False)
            try:
                res = run_recipe(recipes[v.recipe], op, g, board, _inputs(op, vals, g), strict, eng)
                rc.ok = True
                rc.equal, rc.max_abs, rc.mismatch_rate, rc.mean_abs, rc.p99_abs = _cmp(res.y, vals[op.outputs[0]], True)
                rc.status, rc.draws = res.status, res.draws
                chosen.setdefault(r.index, v.recipe)
            except (NotLowerable, SimError) as e:
                rc.error = f"{type(e).__name__}: {e}"[:300]
            checks.append(rc)
    out = {"graph": g.name, "board": board.name, "mode": mode, "n": int(X[0].shape[0]), "steps": len(g.ops),
           "placed": len(chosen), "placed_engine": sum(1 for k, v in chosen.items() if not v.endswith(".view")),
           "recipes_run": sum(c.ok for c in checks), "recipes_failed": sum(not c.ok for c in checks),
           "exact_checked": sum(c.ok and c.exactness == "exact" for c in checks),
           "exact_violations": sum(c.violation for c in checks),
           "best_effort_max_abs": max([c.max_abs for c in checks if c.ok and c.exactness != "exact"], default=0),
           "best_effort_mean_abs": round(float(np.mean([c.mean_abs for c in checks if c.ok and c.exactness != "exact"]))
                                         if any(c.ok and c.exactness != "exact" for c in checks) else 0.0, 4),
           "checks": [asdict(c) for c in checks], "plan": chosen}
    if chain:
        out.update(_chain(g, board, mode, X, vals, chosen, eng, strict, labels))
    out["seconds"] = round(time.time() - t0, 2)
    return out


def _chain(g, board, mode, X, ref_vals, chosen, eng, strict, labels):
    vals = {n: t.data for n, t in g.tensors.items() if t.is_const}
    vals.update(zip(g.inputs, X))
    for i, op in enumerate(g.ops):
        xs = [vals[n] if n else None for n in op.inputs]
        rn = chosen.get(i)
        y = None
        if rn is not None:
            rec = next(x for x in ops.get(op.type).recipes if x.name == rn)
            try:
                y = run_recipe(rec, op, g, board, [vals[n] for n in op.inputs if n and not g.t(n).is_const],
                               strict, eng).y
            except (NotLowerable, SimError):
                y = None
        if y is None:
            y = ops.get(op.type).ref(op, g, xs)[0]
        vals[op.outputs[0]] = y.reshape(ref_vals[op.outputs[0]].shape)
    eq, mx, rate, mean = True, 0, 0.0, 0.0
    for name in g.outputs:                                   # every graph output; float outputs compared as floats
        o_eq, o_mx, o_rate, o_mean, _ = _cmp(vals[name], ref_vals[name], True)
        eq, mx, rate, mean = eq and o_eq, max(mx, o_mx), max(rate, o_rate), max(mean, o_mean)
    yo, yr = vals[g.outputs[0]], ref_vals[g.outputs[0]]
    res = {"chain_equal": eq, "chain_max_abs": mx, "chain_mean_abs": mean, "chain_mismatch_rate": round(rate, 6),
           "outputs": len(g.outputs)}
    if yr.ndim == 2 and yr.shape[1] > 1:
        p_ref, p_sim = yr.argmax(1), yo.reshape(yr.shape).argmax(1)
        res["top1_agreement"] = round(float((p_ref == p_sim).mean()), 4)
        if labels is not None:
            res["acc_ref"] = round(float((p_ref == labels).mean()), 4)
            res["acc_sim"] = round(float((p_sim == labels).mean()), 4)
    return res


# ================================================================ stable API for gfxc.pipeline (INTEGRATION)
def variant_stats(graph, board, quality: str, calib_inputs: list[np.ndarray]) -> dict:
    """Per step index -> per usable recipe name -> stats of that recipe on `board` against the CPU reference, measured
    on `calib_inputs` (list of arrays in graph.inputs order, batch on axis 0). quality: "exact" | "bounded".
    Stats: exact (bool: class exact on this board AND bit-identical on the calibration data), err_mean, err_max,
    mismatch_rate (|y_sim - y_ref| over all output elements), draws (engine draws per batch run, all images), status
    (weakest simulator evidence), ok (lowered and ran), error (message when not ok).
    Steps without a usable recipe are absent (CPU only)."""
    r = check_model(graph, board, quality, list(calib_inputs), chain=False)
    out: dict = {}
    for c in r["checks"]:
        out.setdefault(c["step"], {})[c["recipe"]] = {
            "exact": bool(c["ok"] and c["exactness"] == "exact" and c["equal"]), "err_mean": c["mean_abs"],
            "err_max": c["max_abs"], "mismatch_rate": c["mismatch_rate"], "draws": c["draws"], "status": c["status"],
            "ok": c["ok"], "error": c["error"]}
    return out


def simulate_plan(graph, board, plan_choices: dict, inputs: list[np.ndarray], labels=None,
                  quality: str = "bounded") -> dict:
    """Run a whole plan: plan_choices = {step index: recipe name | "cpu"} (missing steps run on the CPU). Engine steps
    run on the board simulator (strict when quality == "exact"); errors propagate step to step.
    -> {outputs: [arrays in graph.outputs order], equal, max_abs, mean_abs, mismatch_rate, top1_agreement (if the
    first output is [N, classes>1]), acc_ref / acc_sim (if labels), failed_steps: {index: message} (ran on CPU)}."""
    strict = quality == "exact"
    eng = engine_for(board, strict)
    X = list(inputs)
    ref_vals = reference.run(graph, X, keep=True)
    vals = {n: t.data for n, t in graph.tensors.items() if t.is_const}
    vals.update(zip(graph.inputs, X))
    failed: dict = {}
    for i, op in enumerate(graph.ops):
        xs = [vals[n] if n else None for n in op.inputs]
        rn = plan_choices.get(i, "cpu")
        y = None
        if rn and rn != "cpu":
            rec = next((x for x in ops.get(op.type).recipes if x.name == rn), None)
            if rec is None:
                failed[i] = f"unknown recipe {rn} for {op.type}"
            else:
                try:
                    y = run_recipe(rec, op, graph, board, [vals[n] for n in op.inputs if n and not graph.t(n).is_const],
                                   strict, eng).y
                except (NotLowerable, SimError) as e:
                    failed[i] = f"{type(e).__name__}: {e}"[:300]
        if y is None:
            y = ops.get(op.type).ref(op, graph, xs)[0]
        vals[op.outputs[0]] = y.reshape(ref_vals[op.outputs[0]].shape)
    outs = [vals[n] for n in graph.outputs]
    yo, yr = outs[0], ref_vals[graph.outputs[0]]
    eq, mx, rate, mean, _ = _cmp(yo, yr, True)
    res = {"outputs": outs, "equal": eq, "max_abs": mx, "mean_abs": mean, "mismatch_rate": round(rate, 6),
           "failed_steps": failed}
    if yr.ndim == 2 and yr.shape[1] > 1:
        p_ref, p_sim = yr.argmax(1), yo.argmax(1)
        res["top1_agreement"] = round(float((p_ref == p_sim).mean()), 4)
        if labels is not None:
            res["acc_ref"] = round(float((p_ref == labels).mean()), 4)
            res["acc_sim"] = round(float((p_sim == labels).mean()), 4)
    return res
