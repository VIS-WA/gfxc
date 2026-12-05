"""Headless sweep: one config in, one JSON file out (runs as a CPU-only batch / Slurm array job).

    gfxc sweep sweeps/smoke.yaml --out results/smoke.json [--shard 3/16]

Checks:
  oracle    gfxc CPU reference vs LiteRT BUILTIN_REF on seeded random single-op models and op chains
            (skipped with a note when LiteRT is absent);
  legality  recipe legality summary of every random chain on each configured board;
  sim       every usable recipe of every step executed on the board's engine simulator vs the CPU reference
            (exact recipes must be bit-identical), in each quality mode of `modes`.
A config with a `zoo:` key runs the sim check over the model zoo instead (models x boards x modes, gfxc.simcheck).
Every case is reproducible from (kind, seed); failing seeds are listed in the JSON.
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import yaml

from . import __version__, legality, oracle, reference, simcheck, testdata
from .board import load_board
from .frontend.tflite_import import load
from .quality import canon_list

DEFAULTS = dict(name="sweep", seed=0, kinds="all", cases_per_kind=50, batch=8, chains=20, chain_len=4,
                boards=["apollo4p", "ra8p1", "esp32p4"], checks=["oracle", "legality"], modes=["exact", "bounded"])
SIM_BOARDS = ("apollo4p", "ra8p1")               # boards with an engine simulator that runs recipes


class _NoProgress:
    def __init__(self, *a, **k): pass
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def update(self, n=1, msg=None): pass


def _progress(label, total):
    try:
        import cprog
        return cprog.Progress(label, total=total)
    except Exception:
        return _NoProgress()


def _kind_seed(kind: str) -> int:
    return zlib.crc32(kind.encode()) & 0xFFFF


def run_sweep(cfg: dict, shard: tuple[int, int] = (0, 1)) -> dict:
    c = {**DEFAULTS, **cfg}
    c["modes"] = canon_list(c["modes"], "sweep config modes")
    kinds = list(testdata.OP_KINDS) if c["kinds"] == "all" else list(c["kinds"])
    have_oracle = oracle.available()
    jobs = [("op", k, s) for k in kinds for s in range(c["cases_per_kind"])] + \
           [("chain", "chain", s) for s in range(c["chains"])]
    i, n = shard
    jobs = jobs[i::n]
    boards = [load_board(b) for b in c["boards"]] if "legality" in c["checks"] else []
    res = {"config": c, "shard": [i, n], "gfxc": __version__, "host": platform.node(), "python": sys.version.split()[0],
           "numpy": np.__version__, "oracle": "litert BUILTIN_REF" if have_oracle else "unavailable", "kinds": {},
           "legality": {b.name: {} for b in boards}, "failures": [], "sim": {}}
    sim_boards = [load_board(b) for b in c["boards"] if b in SIM_BOARDS] if "sim" in c["checks"] else []
    t0 = time.time()
    with _progress(f"gfxc sweep {c['name']}", len(jobs)) as p:
        for typ, kind, s in jobs:
            rng = np.random.default_rng([c["seed"], _kind_seed(kind), s])
            if typ == "op":
                model, feeds, desc = testdata.single_op_case(kind, rng, c["batch"])
            else:
                model, feeds, desc = testdata.random_chain_case(rng, c["chain_len"], c["batch"])
            g = load(model, name=f"{kind}#{s}", flavor="litert")
            ours = reference.run(g, feeds)[0]
            st = res["kinds"].setdefault(kind, {"cases": 0, "failing": 0, "elems": 0, "mismatch_elems": 0})
            st["cases"] += 1
            if "oracle" in c["checks"] and have_oracle:
                ref = oracle.run(model, feeds)[0].reshape(ours.shape)
                bad = int((ref != ours).sum())
                st["elems"] += int(ref.size)
                st["mismatch_elems"] += bad
                if bad:
                    st["failing"] += 1
                    res["failures"].append(dict(kind=kind, seed=s, desc=desc, mismatch_elems=bad))
            for b in sim_boards:
                for mode in c["modes"]:
                    r = simcheck.check_model(g, b, mode, feeds, chain=(typ == "chain"))
                    agg = res["sim"].setdefault(f"{b.name}/{mode}", {"cases": 0, "recipes_run": 0, "exact_checked": 0,
                                                                    "exact_violations": 0, "recipes_failed": 0,
                                                                    "best_effort_max_abs": 0})
                    agg["cases"] += 1
                    for k2 in ("recipes_run", "exact_checked", "exact_violations", "recipes_failed"):
                        agg[k2] += r[k2]
                    agg["best_effort_max_abs"] = max(agg["best_effort_max_abs"], r["best_effort_max_abs"])
                    if r["exact_violations"] or (mode == "exact" and r.get("chain_equal") is False):
                        res["failures"].append(dict(kind=kind, seed=s, board=b.name, mode=mode, check="sim",
                                                    detail=[x for x in r["checks"] if x["ok"] and x["exactness"] == "exact"
                                                            and not x["equal"]]))
            if typ == "chain":
                for b in boards:
                    sm = legality.summary(legality.check(g, b))
                    agg = res["legality"][b.name]
                    for k2, v in sm.items():
                        agg[k2] = agg.get(k2, 0) + v
            p.update(1, msg=f"{kind} {s}")
    res["seconds"] = round(time.time() - t0, 2)
    return res


# ------------------------------------------------------------------ zoo mode
def _rand_like(rng, t, n, ref=None):
    shape = (n,) + tuple(t.shape[1:])
    if t.dtype.startswith("float"):
        lo, hi = (float(ref.min()), float(ref.max())) if ref is not None and ref.size else (0.0, 1.0)
        return rng.uniform(lo, hi, size=shape).astype(np.float32)
    info = np.iinfo(np.dtype(t.dtype))
    return rng.integers(int(info.min), int(info.max) + 1, size=shape).astype(t.dtype)


def _zoo_inputs(m: dict, zoo_dir: Path, n_random: int, seed: int, g):
    """Inputs for one zoo entry: labelled project data for MNIST CNN/CIFAR-10 CNN when present, else the zoo reference inputs (npz key
    `input`, or `input_0`, `input_1`, ... for several graph inputs), plus n_random seeded random inputs per graph input
    (integer: full dtype range; float: the reference input's range). -> (X list in g.inputs order, labels, desc)."""
    data = Path(__file__).resolve().parents[1] / "tests" / "data"
    if m["name"].startswith("a1_") and (data / "a1_w1_ref.npz").is_file():
        d = np.load(data / "a1_w1_ref.npz")
        k = int(m.get("_n_real", 200))
        return [(d["lut_in"][d["img"][:k]] - 128).astype(np.int8)[..., None]], d["lbl"][:k], f"MNIST test images ({k})"
    if m["name"].startswith("a2_") and (data / "a2_q1_ref.npz").is_file():
        d = np.load(data / "a2_q1_ref.npz")
        return [(d["img"].astype(np.int64) - 128).astype(np.int8)[..., None]], d["lbl"], "VWW board images (64)"
    refs = [None] * len(g.inputs)
    if m.get("reference") and (zoo_dir / m["reference"]).is_file():
        d = np.load(zoo_dir / m["reference"])
        keys = ["input"] if len(g.inputs) == 1 and "input" in d.files else [f"input_{k}" for k in range(len(g.inputs))]
        if all(k in d.files for k in keys):
            refs = [d[k] for k in keys]
    rng = np.random.default_rng([seed, zlib.crc32(m["name"].encode()) & 0xFFFF])
    X = []
    for n, ref in zip(g.inputs, refs):
        t = g.t(n)
        parts = ([ref.astype(t.dtype)] if ref is not None else []) + [_rand_like(rng, t, n_random, ref)]
        X.append(np.concatenate(parts))
    have = "zoo reference inputs + " if refs[0] is not None else ""
    return X, None, f"{have}{n_random} seeded random"


def _load_entry(m: dict, zoo_dir: Path, flavor: str):
    """A zoo model (.tflite) or pipeline (builder 'module:function', importable from the zoo directory)."""
    if m.get("builder"):
        import importlib
        if str(zoo_dir) not in sys.path:
            sys.path.insert(0, str(zoo_dir))
        mod, fn = m["builder"].split(":")
        g = getattr(importlib.import_module(mod), fn)()
        g.flavor = flavor
        return g
    return load(str(zoo_dir / m["file"]), name=m["name"], flavor=flavor)


def _select(entries, want):
    if want in (None, "none") or want == []:
        return []
    return [m for m in entries if want == "all" or m["name"] in want]


def run_zoo(cfg: dict, shard: tuple[int, int] = (0, 1)) -> dict:
    c = {**DEFAULTS, "boards": list(SIM_BOARDS), "n_random": 4, "flavor": "tflm", "models": "all",
         "pipelines": "all", **cfg}
    c["modes"] = canon_list(c["modes"], "sweep config modes")
    zoo_yaml = Path(c["zoo"])
    if not zoo_yaml.is_absolute():
        zoo_yaml = Path(__file__).resolve().parents[1] / zoo_yaml
    z = yaml.safe_load(zoo_yaml.read_text())
    entries = _select(z.get("models", []), c["models"]) + _select(z.get("pipelines", []), c["pipelines"])
    jobs = [(m, b, mode) for m in entries for b in c["boards"] for mode in c["modes"]]
    i, n = shard
    jobs = jobs[i::n]
    res = {"config": c, "shard": [i, n], "gfxc": __version__, "host": platform.node(), "numpy": np.__version__,
           "results": [], "skipped": []}
    t0 = time.time()
    graphs: dict = {}
    with _progress(f"gfxc zoo sim {c['name']}", len(jobs)) as p:
        for m, b, mode in jobs:
            name = m["name"]
            if name not in graphs:
                try:
                    g = _load_entry(m, zoo_yaml.parent, c["flavor"])
                    graphs[name] = (g,) + _zoo_inputs(m, zoo_yaml.parent, c["n_random"], c["seed"], g)
                except Exception as e:                     # noqa: BLE001 - report the entry, keep sweeping
                    graphs[name] = None
                    res["skipped"].append({"model": name, "stage": "load", "error": f"{type(e).__name__}: {e}"[:300]})
                    print(f"skipped {name}: {type(e).__name__}: {e}"[:300], file=sys.stderr)
            if graphs[name] is None:
                p.update(1, msg=f"{name} skipped")
                continue
            g, X, labels, desc = graphs[name]
            try:
                r = simcheck.check_model(g, load_board(b), mode, X, labels)
            except Exception as e:                         # noqa: BLE001
                res["skipped"].append({"model": name, "board": b, "mode": mode, "stage": "sim",
                                       "error": f"{type(e).__name__}: {e}"[:300]})
                print(f"skipped {name} {b} {mode}: {type(e).__name__}: {e}"[:300], file=sys.stderr)
                p.update(1, msg=f"{name} {b} {mode} failed")
                continue
            r["inputs"] = desc
            r["kind"] = m.get("kind", "model")
            res["results"].append(r)
            p.update(1, msg=f"{name} {b} {mode}")
    res["seconds"] = round(time.time() - t0, 2)
    return res


def zoo_table(res: dict) -> str:
    L = [f"{'model':28s} {'board':8s} {'mode':11s} {'placed':>7s} {'rec run':>7s} {'exact viol':>10s} "
         f"{'be max|e|':>9s} {'be mean|e|':>10s} {'chain max|e|':>12s} {'top1 agr':>8s} {'acc ref/sim':>11s} {'n':>4s}"]
    for r in res["results"]:
        acc = f"{r['acc_ref']:.3f}/{r['acc_sim']:.3f}" if "acc_ref" in r else "-"
        top1 = f"{r['top1_agreement']:.3f}" if "top1_agreement" in r else "-"
        L.append(f"{r['graph']:28s} {r['board']:8s} {r['mode']:11s} {r['placed_engine']:>3d}/{r['steps']:<3d} "
                 f"{r['recipes_run']:>7d} {r['exact_violations']:>10d} {r['best_effort_max_abs']:>9d} "
                 f"{r['best_effort_mean_abs']:>10.3f} "
                 f"{r['chain_max_abs']:>12g} {top1:>8s} {acc:>11s} {r['n']:>4d}")
    for s in res.get("skipped", []):
        L.append(f"{s['model']:28s} {s.get('board', '-'):8s} {s.get('mode', '-'):11s} SKIPPED ({s['stage']}): "
                 f"{s['error'][:90]}")
    return "\n".join(L)


def main_sweep(config: str, out: str | None, shard: str = "0/1") -> int:
    cfg = yaml.safe_load(Path(config).read_text()) if config else {}
    i, n = (int(v) for v in shard.split("/"))
    if cfg and cfg.get("zoo"):
        res = run_zoo(cfg, (i, n))
        out = out or f"results/{res['config']['name']}_{i}of{n}.json"
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(res, indent=1, default=str))
        print(zoo_table(res))
        viol = sum(r["exact_violations"] for r in res["results"])
        bad_chain = sum(1 for r in res["results"] if r["mode"] == "exact" and not r["chain_equal"])
        print(f"{len(res['results'])} jobs, exact violations {viol}, exact chains not bit-equal {bad_chain}, "
              f"{len(res['skipped'])} skipped, {res['seconds']} s -> {out}")
        return 1 if viol or bad_chain else 0
    res = run_sweep(cfg or {}, (i, n))
    out = out or f"results/{res['config']['name']}_{i}of{n}.json"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1, default=str))
    tot = sum(v["failing"] for v in res["kinds"].values())
    cases = sum(v["cases"] for v in res["kinds"].values())
    print(f"{cases} cases, {tot} failing vs oracle ({res['oracle']}), {res['seconds']} s -> {out}")
    return 1 if tot else 0
