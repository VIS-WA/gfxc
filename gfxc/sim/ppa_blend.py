"""ESP32-P4 PPA blend: the closed-form rule and the measured table it was fitted to (option B).

The blend engine's opaque-background lerp (fg alpha fixed to a, bg alpha 255) is the integer rule rules.ppa_srcover
(sign-magnitude lerp with k = 256 a / (65280 + a) and the rounding bit taken from k (1 - a/256); a = 255 gives f).
It equals the full measured function out[a][b][f] (prof_diag3) on every one of its 16,777,216 entries, so
the simulator, the lerp-chain planner and the host runtime use the rule and need no table.

The table stays an optional cross-check (tests/test_lerp_ppa.py asserts rule == table when it is installed):
$GFXC_PPA_BLEND_TABLE, else <project>/ (array "out", uint8 [256, 256, 256]
indexed [a, b, f], plus "src" = the console log it was decoded from). Build it with
    python3 -m gfxc.profile.ppa_gen blendtable LOG -o <path>
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from ..paths import project_root
from .. import rules as RL

DEFAULT = project_root() / "boards" / "esp32p4" / "ppa_blend_table.npz"   # <project>/boards (gfxc.paths, GFXC_PROJECT)
_cache: dict = {}


def lerp(b, f, a) -> np.ndarray:
    """The PPA opaque-background blend out(a, b, f) (broadcasting): the closed-form rule, no table needed."""
    return RL.ppa_srcover(b, f, a)


def table_path() -> Path:
    return Path(os.environ.get("GFXC_PPA_BLEND_TABLE") or DEFAULT)


def load_table() -> np.ndarray | None:
    """uint8 [256, 256, 256] (a, b, f) -> out, or None when no measured table is installed."""
    p = table_path()
    key = str(p)
    if key in _cache:
        return _cache[key]
    t = None
    if p.exists():
        with np.load(p) as z:
            t = np.ascontiguousarray(z["out"], dtype=np.uint8)
        if t.shape != (256, 256, 256):
            raise ValueError(f"{p}: blend table shape {t.shape}, expected (256, 256, 256)")
    _cache[key] = t
    return t


def available() -> bool:
    """True when the measured table is installed (only the cross-check needs it)."""
    return load_table() is not None


def table_lerp(b, f, a) -> np.ndarray:
    """out = table[a, b, f] (broadcasting); raises if no table is installed."""
    t = load_table()
    if t is None:
        raise FileNotFoundError(f"no measured PPA blend table at {table_path()} (GFXC_PPA_BLEND_TABLE)")
    return t[np.asarray(a, np.int64), np.asarray(b, np.int64), np.asarray(f, np.int64)].astype(np.int64)


def rule_table() -> np.ndarray:
    """The rule as a uint8 [256, 256, 256] (a, b, f) table (for comparison with the measured one)."""
    a = np.arange(256)[:, None, None]
    b = np.arange(256)[None, :, None]
    f = np.arange(256)[None, None, :]
    return RL.ppa_srcover(b, f, a).astype(np.uint8)


def save_table(path, out: np.ndarray, src: str = "") -> None:
    out = np.asarray(out, np.uint8)
    assert out.shape == (256, 256, 256)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, out=out, src=np.array(src))
    _cache.clear()
