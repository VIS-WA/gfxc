"""gfxc command line.

    gfxc inspect <model.tflite | zoo-name> --board apollo4p [--mode exact|bounded] [--flavor tflm|litert|plainc] [-v]
                 [--json]
    gfxc boards [--check]
    gfxc ops
    gfxc sweep <config.yaml> [--out results/x.json] [--shard i/n]
    gfxc compile <model> --board B [--objective O,..] [--quality exact|bounded] --out DIR   (gfxc compile -h)
"""
from __future__ import annotations

import argparse
import json
import sys

from . import legality, ops
from .board import BoardError, list_boards, load_board
from .errors import GfxcError
from .quality import argparse_type


def _load_model(spec: str, flavor: str):
    from .pipeline import load_model                 # zoo graph or TFLite file; plainc via gfxc.reference.apply_flavor
    return load_model(spec, flavor)


def cmd_inspect(a) -> int:
    g = _load_model(a.model, a.flavor)
    boards = list_boards() if a.board == "all" else [a.board]
    out = []
    for b in boards:
        B = load_board(b)
        rep = legality.check(g, B)
        if a.json:
            out.append(legality.to_dict(rep, g, B))
        else:
            print(legality.format_text(rep, g, B, a.mode, a.verbose))
            print()
    if a.json:
        print(json.dumps(out if len(out) > 1 else out[0], indent=1, default=str))
    return 0


def cmd_boards(a) -> int:
    rc = 0
    for b in list_boards():
        try:
            B = load_board(b)
            ms = sum(f.status == "M" for f in B.fields.values())
            print(f"{b:10s} {B.engine:10s} {len(B.fields)} fields ({ms} measured), {len(B.unknowns)} unknown  {B.title}")
        except BoardError as e:
            rc = 1
            print(f"{b:10s} INVALID: {e}")
    return rc


def cmd_ops(a) -> int:
    for n, d in sorted(ops.all_ops().items()):
        print(f"{n:24s} [{d.domain}] {d.doc}")
        for r in d.recipes:
            print(f"    {r.describe()}")
    return 0


def cmd_compile(a) -> int:
    from .pipeline import main as pipeline_main          # the end-to-end compile and its own argument parser
    return pipeline_main(list(a.rest))


def cmd_sweep(a) -> int:
    from .sweep import main_sweep
    return main_sweep(a.config, a.out, a.shard)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="gfxc")
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("inspect", help="legality report: which recipes each step can use on a board")
    p.add_argument("model")
    p.add_argument("--board", default="apollo4p", help="board name, descriptor path, or 'all'")
    p.add_argument("--mode", default="bounded", type=argparse_type("--mode"), choices=["exact", "bounded"],
                   help="quality mode (bounded was called best-effort up to v1.4.1; the old spelling is deprecated)")
    p.add_argument("--flavor", default="tflm", choices=["tflm", "litert", "plainc"])
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_inspect)
    p = sp.add_parser("boards", help="list and validate board descriptors")
    p.set_defaults(fn=cmd_boards)
    p = sp.add_parser("ops", help="list registered ops and their recipes")
    p.set_defaults(fn=cmd_ops)
    p = sp.add_parser("compile", add_help=False,
                      help="compile a model to C plans: <model> --board B --objective O --quality Q --out DIR")
    p.add_argument("rest", nargs=argparse.REMAINDER)
    p.set_defaults(fn=cmd_compile)
    p = sp.add_parser("sweep", help="headless sweep: config -> JSON results")
    p.add_argument("config")
    p.add_argument("--out")
    p.add_argument("--shard", default="0/1")
    p.set_defaults(fn=cmd_sweep)
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["compile"]:                          # forward everything (incl. --help) to the pipeline parser
        return cmd_compile(argparse.Namespace(rest=argv[1:]))
    a = ap.parse_args(argv)
    try:
        return a.fn(a)
    except GfxcError as e:                               # the user's input: one line, exit code 1
        print(f"gfxc {a.cmd}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
