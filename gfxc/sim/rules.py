"""Compatibility shim: the engine simulators' integer rules now live in gfxc.rules (one rules module).

Kept so `from . import rules as R` in base.py / nema.py / dave.py and external `gfxc.sim.rules` imports keep working.
"""
from ..rules import (INDEX_MAPS, MUL_RULES, RULE_STATUS, dave_bl2_2to1, dave_floor255, expand5, expand6, i64,  # noqa: F401
                     identity, lerp8_floor,
                     luma_2_5_1_shr3, mul_rule, nema_ambiguous, nema_bilinear, nema_c1_shr8, nibble_swap, w4_7_9)
