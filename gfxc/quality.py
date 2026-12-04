"""The compiler's quality modes: "exact" and "bounded" (called "best-effort" up to v1.4.1).

canon_quality() is the single place that maps every accepted spelling to the canonical value. The old spellings
(best-effort, best_effort, be) stay accepted as deprecated aliases; when `source` names where the value came from (a CLI
flag, an environment variable, a yaml field) the alias prints a one-line notice on stderr, once per source and spelling.
Readers of stored records use canon_quality(q) without `source`: old and new records are equal for every comparison.
"""
from __future__ import annotations

import sys

QUALITIES = ("exact", "bounded")
LEGACY = "best-effort"                     # the v1.4.1 spelling of "bounded"
_ALIASES = {"best-effort", "best_effort", "besteffort", "be"}
_noticed: set = set()


def canon_quality(q, source: str | None = None) -> str:
    """'exact' | 'bounded' for any accepted spelling (case-insensitive); ValueError otherwise. Passing `source`
    prints the deprecation notice for an old spelling (stderr, once per (source, spelling))."""
    s = str(q).strip().lower()
    if s in QUALITIES:
        return s
    if s in _ALIASES:
        if source is not None and (source, s) not in _noticed:
            _noticed.add((source, s))
            print(f"gfxc: {source}: quality {q!r} is deprecated, use 'bounded' (renamed from best-effort in v1.4.2)",
                  file=sys.stderr)
        return "bounded"
    raise ValueError(f"quality must be exact or bounded, not {q!r}")


def canon_list(qs, source: str | None = None) -> list[str]:
    """canon_quality over a list or a comma-separated string, order kept, duplicates dropped."""
    if isinstance(qs, str):
        qs = [x for x in qs.split(",") if x.strip()]
    out: list[str] = []
    for q in qs:
        c = canon_quality(q, source)
        if c not in out:
            out.append(c)
    return out


def legacy_quality(q) -> str:
    """The v1.4.1 spelling of a quality (exact | best-effort): digests of stored reference records hash this form."""
    c = canon_quality(q)
    return LEGACY if c == "bounded" else c


def argparse_type(flag: str):
    """argparse `type=` for a quality option: canonical value, deprecation notice (naming the flag) for an alias."""
    import argparse

    def conv(s):
        try:
            return canon_quality(s, flag)
        except ValueError as e:
            raise argparse.ArgumentTypeError(str(e)) from None
    conv.__name__ = "quality"
    return conv
