"""Named engine arithmetic rules: the single rules module of gfxc (descriptors + simulators).

A board descriptor picks a rule id (e.g. `caps.blend.mul_const.rule: shr8_cplus1`); the engine simulators in
gfxc.sim apply the same functions; CPU references may adopt a rule (exact-by-rule recipes). All functions are pure
numpy, take integer arrays and return int64 arrays with values already in range (callers cast). Both spellings of the
multiply rules are accepted: catalogue ids (`shr8_cplus1`, `floor_div255`) and interface ids (`nema_c1_shr8`,
`dave_floor255`).

`RULE_STATUS` records the evidence of every rule with the simulators' vocabulary (gfxc.sim.core.STATUS_ORDER:
measured / documented / inferred / unmeasured); the simulators keep their per-semantic statuses and strict
mode on top of these functions.
"""
from __future__ import annotations

import numpy as np


def i64(x):
    return np.asarray(x, dtype=np.int64)


_u = i64


# ---------------------------------------------------------------- constant / tensor multiply (value v, factor f)
def shr8_cplus1(x, c):
    """NEMA pico blender term ((c+1)*x)>>8."""
    return (i64(x) * (i64(c) + 1)) >> 8


def floor_div255(x, c):
    """D/AVE 2D texop multiply floor(x*c/255)."""
    return (i64(x) * i64(c)) // 255


nema_c1_shr8 = shr8_cplus1
dave_floor255 = floor_div255


def texop_lerp_trunc0(x, c1, c2):
    """D/AVE texture op with constants (c1, c2): c1 + trunc0(x*(c2-c1)/255), rounding toward c1.
    (c1, c2) = (0, c) is floor_div255; (255, 0) is the complement 255 - x."""
    x, c1, c2 = i64(x), i64(c1), i64(c2)
    p = x * (c2 - c1)
    return c1 + np.sign(p) * (np.abs(p) // 255)


def shr8_splus1(s, d):
    """NEMA pico tensor x tensor (ZERO, SRCCOLOR): ((s+1)*d)>>8."""
    return ((i64(s) + 1) * i64(d)) >> 8


# ---------------------------------------------------------------- add / subtract / complement
def sat255(a, b):
    return np.minimum(i64(a) + i64(b), 255)


def sat0_sub(a, b):
    """max(0, a-b) (NEMA complements + add; D/AVE invert/add/invert)."""
    return np.maximum(i64(a) - i64(b), 0)


def inv255(a):
    return 255 - i64(a)


# ---------------------------------------------------------------- resample
def w4_7_9_2to1(a, b):
    """NEMA 2:1 bilinear tap pair t=(7a+9b)>>4 (a = even sample, b = odd sample)."""
    return (7 * i64(a) + 9 * i64(b)) >> 4


w4_7_9 = w4_7_9_2to1


# ---------------------------------------------------------------- colour conversion (RGB -> grey) and unpacking
def luma_2_5_1_shr3(r, g, b):
    """NEMA RGB->L8 (2R+5G+B)>>3, exact on the board (RES:19); at most 255 for 8-bit inputs."""
    return (2 * i64(r) + 5 * i64(g) + i64(b)) >> 3


def bt601_q8(r, g, b):
    """BT.601 luma (77R+150G+29B)>>8; the CPU formula that did NOT match NEMA."""
    return (77 * i64(r) + 150 * i64(g) + 29 * i64(b)) >> 8


def gray_85_86_85(r, g, b):
    """ESP32-P4 newer silicon RGB2GRAY reset weights (85R+86G+85B)>>8; rounding unmeasured."""
    return (85 * i64(r) + 86 * i64(g) + 85 * i64(b)) >> 8


def gray_w_shr8(r, g, b, w=(85, 86, 85)):
    """ESP32-P4 rev >= 3 programmable RGB2GRAY (wr R + wg G + wb B) >> 8, weights summing to 256 (IDF master
    ppa_set_rgb2gray_formula). Documented formula; not available on rev < 3."""
    wr, wg, wb = w
    return (wr * i64(r) + wg * i64(g) + wb * i64(b)) >> 8


# ---------------------------------------------------------------- ESP32-P4 PPA blend: opaque-background lerp candidates
# Cout = Cb (1 - a) + Cf a with Ab = 255 (TRM p.2265); the integer rule is undocumented. These are the
# candidate rules the profiler fits (gfxc.profile.ppa_gen); ppa_srcover (below) is the exact one, and the
# "position-dependent rounding" of is its non-monotone dependence on |f - b|.
def lerp_rnd255(b, f, a):
    return (i64(b) * (255 - i64(a)) + i64(f) * i64(a) + 127) // 255


def lerp_floor255(b, f, a):
    return (i64(b) * (255 - i64(a)) + i64(f) * i64(a)) // 255


def _a1(a):
    a = i64(a)
    return a + (a >> 7)


def lerp_shr8_a1(b, f, a):
    return (i64(b) * (256 - _a1(a)) + i64(f) * _a1(a)) >> 8


def lerp_shr8_a1_rnd(b, f, a):
    return (i64(b) * (256 - _a1(a)) + i64(f) * _a1(a) + 128) >> 8


def lerp_parity255(b, f, a, x=0):
    """Bench fit at a = 128 only (re-fit): ceil on even x, floor on odd x of the /255 lerp. Not a general rule."""
    v = i64(b) * (255 - i64(a)) + i64(f) * i64(a)
    return np.where((i64(x) & 1) == 0, (v + 254) // 255, v // 255)


def ppa_srcover_mag(x, a):
    """|out - b| of the ESP32-P4 PPA opaque-background blend for |f - b| = x and foreground alpha a in 0..254.

    TRM source-over with both alphas read as a/256 and the opaque background as Ab = 255/256 (no 255 -> 256
    correction): 65536 Aout = 256 Ab + Af (256 - Ab) = 65280 + a, lerp coefficient k = (a/256) / Aout = 256 a / D,
    D = 65280 + a. The magnitude is floor(x k) plus the half bit of x k (1 - a/256) = x a (256 - a) / D, i.e. the
    rounding bit comes from the background-weighted part of x k, not from x k itself (non-monotone in x)."""
    x, a = i64(x), i64(a)
    D = 65280 + a
    return (256 * a * x) // D + (((2 * a * (256 - a) * x) // D) & 1)


def ppa_srcover(b, f, a):
    """ESP32-P4 PPA blend, opaque background (Ab = 255), foreground alpha a, 8-bit lanes: a sign-magnitude
    lerp out = b + sign(f - b) ppa_srcover_mag(|f - b|, a); a = 255 gives f (the formula would not). Equals the
    measured out[a][b][f] table on all 16,777,216 entries and the 64x64 dumps at a = 77, 128."""
    b, f, a = i64(b), i64(f), i64(a)
    d = f - b
    out = b + np.sign(d) * ppa_srcover_mag(np.abs(d), np.minimum(a, 254))
    return np.where(a >= 255, f, out)


LERP_RULES = {"lerp_rnd255": lerp_rnd255, "lerp_floor255": lerp_floor255, "lerp_shr8_a1": lerp_shr8_a1,
              "lerp_shr8_a1_rnd": lerp_shr8_a1_rnd, "lerp_parity255": lerp_parity255, "ppa_srcover": ppa_srcover}


def alpha_scale_shr8(a, v):
    """PPA alpha pre-op 'scale': A' = (A * v) >> 8 (TRM Table 39.5-2, ppa_types.h)."""
    return (i64(a) * i64(v)) >> 8


def box2_rnd(a, b, c, d):
    """ESP32-P4 SRM scale 0.5: (a + b + c + d + 2) >> 2, the rounded 2x2 box mean (64x64 RGB888)."""
    return (i64(a) + i64(b) + i64(c) + i64(d) + 2) >> 2


def ppa_srm_coords(n_out: int, n_in: int, s16: int):
    """ESP32-P4 SRM sample taps along one axis at scale s16 / 16: centre phase p = ((2j+1) 16 - s16) /
    (2 s16) exact, p < 0 -> 0; i0 = floor(p), f = floor(frac(p) * 256); i0 >= n_in - 1 -> i0 = n_in - 1, f = 0;
    i1 = min(i0 + 1, n_in - 1). -> (i0, i1, f) int64 arrays."""
    j = np.arange(n_out, dtype=np.int64)
    num = np.maximum((2 * j + 1) * 16 - s16, 0)
    den = 2 * s16
    i0 = num // den
    f = ((num - i0 * den) * 256) // den
    edge = i0 >= n_in - 1
    i0 = np.where(edge, n_in - 1, i0)
    f = np.where(edge, 0, f)
    return i0, np.minimum(i0 + 1, n_in - 1), f


def ppa_srm(v, sx16: int, sy16: int):
    """ESP32-P4 SRM scale (sx16 / 16, sy16 / 16) of lanes v (..., H, W, L) (0 mismatches over
    4,290,705 values, scales 4..20/16, RGB888 and ARGB8888 incl. alpha; and the dumps): output
    floor(n s16 / 16) per axis; joint 4-tap sum out = (sum (p wx wy) >> 4 + 2048) >> 12 with 8-bit weights
    (wx = 256 - fx | fx), no intermediate rounding. Scale 0.5 reduces to box2_rnd, 0.25 to box2_rnd of taps 4k+1, 4k+2."""
    a = np.asarray(v).astype(np.int64)
    H, W = a.shape[-3], a.shape[-2]
    y0, y1, fy = ppa_srm_coords(H * sy16 // 16, H, sy16)
    x0, x1, fx = ppa_srm_coords(W * sx16 // 16, W, sx16)
    fx = fx[None, :, None]
    fy = fy[:, None, None]
    r0, r1 = a[..., y0, :, :], a[..., y1, :, :]
    s = ((r0[..., :, x0, :] * (256 - fx) * (256 - fy)) >> 4) + ((r0[..., :, x1, :] * fx * (256 - fy)) >> 4) \
        + ((r1[..., :, x0, :] * (256 - fx) * fy) >> 4) + ((r1[..., :, x1, :] * fx * fy) >> 4)
    return (s + 2048) >> 12


def nema_bl_axis(S: int, N: int):
    """NEMA pico bilinear rect_fit taps along one axis, S source -> N destination texels: u = (k + 1/2)
    S / N - 1/2 exact; i0 = floor(u); f4 = floor(16 frac(u)); weight of i0 + 1: w = f4 + (f4 >> 3) (0..7, 9..16);
    taps clamped to the source. -> (a, b, w) int64."""
    k = np.arange(N, dtype=np.int64)
    num = (2 * k + 1) * S - N
    den = 2 * N
    i0 = num // den
    f4 = ((num - i0 * den) * 16) // den
    return np.clip(i0, 0, S - 1), np.clip(i0 + 1, 0, S - 1), f4 + (f4 >> 3)


def nema_bilinear(v, H_out: int, W_out: int):
    """NEMA pico bilinear rect_fit of lanes v (..., S_h, S_w, L) to (..., H_out, W_out, L) (0 mismatches
    on 2,036,736 output px, L8 + RGBA8888, 13 geometries): per axis (a (16 - w) + b w) >> 4, x first (8-bit result)
    then y. The 2:1 case is w4_7_9 ((7a + 9b) >> 4). Samples exactly on a 1/16 boundary with a non-dyadic S / N resolve
    either way on the board (nema_ambiguous)."""
    a = np.asarray(v).astype(np.int64)
    ax, bx, wx = nema_bl_axis(a.shape[-2], W_out)
    ay, by, wy = nema_bl_axis(a.shape[-3], H_out)
    wx = wx[:, None]
    t = (a[..., :, ax, :] * (16 - wx) + a[..., :, bx, :] * wx) >> 4
    wy = wy[:, None, None]
    return (t[..., ay, :, :] * (16 - wy) + t[..., by, :, :] * wy) >> 4


def nema_ambiguous(S: int, N: int, filt: str) -> list[int]:
    """Destination indices whose NEMA sample lies exactly on a decision boundary with a non-dyadic scale S / N (the board resolves those either way): point = (k + 1/2) S / N an integer; bilinear = 16 u an integer, u not."""
    from fractions import Fraction as Fr
    d = Fr(S, N).denominator
    if d & (d - 1) == 0:
        return []
    out = []
    for k in range(N):
        p = Fr(2 * k + 1, 2) * Fr(S, N)
        if filt == "point":
            if p.denominator == 1:
                out.append(k)
        else:
            u = p - Fr(1, 2)
            if (u * 16).denominator == 1 and u.denominator != 1:
                out.append(k)
    return out


def lerp8_floor(a, b, w):
    """D/AVE 2D texture filter, one axis: floor((a (256 - w) + b w) / 256), w = 8-bit weight = the 16.16 texture
    coordinate's fraction >> 8 (truncated) (0 mismatches on u and v sweeps over 16,384 fractions x 4 lanes)."""
    w = i64(w)
    return (i64(a) * (256 - w) + i64(b) * w) >> 8


def dave_bl2_2to1(a, b, c, d):
    """D/AVE 2D 2:1 bilinear (texture coordinate 2k + 0.5 on both axes, weight 128): a b top row, c d bottom row.
    Per axis floor((p + q) / 2), measured exhaustively on each axis alone; 2-D = u first with an 8-bit
    intermediate (0/262,144 lanes on random and near-equal 2x2 blocks; v-first and the 4-tap floor differ)."""
    if DAVE_BL2_COMPOSE == "uv_sep_8bit":
        return ((((i64(a) + i64(b)) >> 1) + ((i64(c) + i64(d)) >> 1)) >> 1)
    if DAVE_BL2_COMPOSE == "vu_sep_8bit":
        return ((((i64(a) + i64(c)) >> 1) + ((i64(b) + i64(d)) >> 1)) >> 1)
    return (i64(a) + i64(b) + i64(c) + i64(d)) >> 2          # "full": floor of the 4-tap mean


DAVE_BL2_COMPOSE = "uv_sep_8bit"


def expand5(v):
    v = i64(v)
    return (v << 3) | (v >> 2)


def expand6(v):
    v = i64(v)
    return (v << 2) | (v >> 4)


# ---------------------------------------------------------------- LUT index maps
def identity(i):
    return i64(i)


def nibble_swap(i):
    """NEMA LUT reads palette entry ((i&15)<<4)|(i>>4) for index i."""
    i = i64(i)
    return ((i & 15) << 4) | (i >> 4)


INDEX_MAPS = {"nibble_swap": nibble_swap, "identity": identity}
MUL_RULES = {"shr8_cplus1": shr8_cplus1, "nema_c1_shr8": shr8_cplus1,
             "floor_div255": floor_div255, "dave_floor255": floor_div255}


def mul_rule(name: str):
    try:
        return MUL_RULES[name]
    except KeyError:
        raise KeyError(f"unknown rounding rule {name!r}; known: {sorted(MUL_RULES)}") from None


def measured_table(b, f, a):
    """ESP32-P4 PPA opaque-background lerp read from the measured out[a][b][f] table (gfxc.sim.ppa_blend, prof_diag3);
    kept as the cross-check of ppa_srcover (identical on every entry). Raises when no table is installed."""
    from .sim import ppa_blend
    return ppa_blend.table_lerp(b, f, a)


RULES: dict[str, dict] = {
    "mul_const": dict(MUL_RULES),
    "mul_tensor": {"shr8_splus1": shr8_splus1},
    "texop": {"texop_lerp_trunc0": texop_lerp_trunc0},
    "add": {"sat255": sat255},
    "satsub": {"sat0_sub": sat0_sub},
    "complement": {"inv255": inv255},
    "resample": {"w4_7_9_2to1": w4_7_9_2to1, "box2_rnd": box2_rnd, "dave_bl2_2to1": dave_bl2_2to1},
    "lerp": {**LERP_RULES, "measured_table": measured_table},
    "alpha_scale": {"alpha_scale_shr8": alpha_scale_shr8},
    "cconv": {"luma_2_5_1_shr3": luma_2_5_1_shr3, "bt601_q8": bt601_q8, "gray_85_86_85": gray_85_86_85,
              "gray_w_shr8": gray_w_shr8},
    "lut_index": dict(INDEX_MAPS),
    # compare capabilities are recipe enablers, not arithmetic: listed so descriptors can be validated
    "compare": {"satsub_minmax": None, "colorkey_equal": None, "colorkey_range": None},
}

# evidence per rule id (gfxc.sim status vocabulary); engine-specific statuses live in the simulators' semantics
RULE_STATUS: dict[str, tuple[str, str]] = {
    "shr8_cplus1": ("measured", "(NEMA)"),
    "floor_div255": ("measured", "(D/AVE, 262,144 cases)"),
    "texop_lerp_trunc0": ("measured", "(D/AVE, 67,108,864 cases)"),
    "shr8_splus1": ("measured", "(NEMA)"),
    "sat255": ("measured", "RES:16, (NEMA); c=255 (D/AVE)"),
    "sat0_sub": ("measured", "(NEMA), (D/AVE)"),
    "inv255": ("measured", "(NEMA), (D/AVE)"),
    "w4_7_9_2to1": ("measured", "(NEMA, 2:1 only)"),
    "luma_2_5_1_shr3": ("measured", "RES:19, (NEMA, RGB565 input)"),
    "bt601_q8": ("documented", "BT.601 (CPU formula only; not an engine rule)"),
    "gray_85_86_85": ("documented", "(ESP32-P4 newer silicon; rounding unmeasured)"),
    "gray_w_shr8": ("documented", "IDF master ppa_set_rgb2gray_formula; ESP32-P4 rev >= 3 only"),
    "dave_bl2_2to1": ("measured", "(per axis, exhaustive), (2-D composition u first, 8-bit)"),
    "box2_rnd": ("measured", "(ESP32-P4 rev v1.3 SRM 0.5, 64x64 RGB888, 3 runs; full coverage pending)"),
    "lerp_rnd255": ("unmeasured", "candidate; bench +-1 LSB, position-dependent"),
    "lerp_floor255": ("unmeasured", "candidate"),
    "lerp_shr8_a1": ("unmeasured", "candidate"),
    "lerp_shr8_a1_rnd": ("unmeasured", "candidate"),
    "lerp_parity255": ("unmeasured", "fits the dump at a = 128 only; fails at a = 77"),
    "measured_table": ("measured", "prof_diag3 phase B: out[a][b][f] for a = 1..254, all b, f (ESP32-P4 v1.3)"),
    "ppa_srcover": ("measured", "equals the prof_diag3 table on all 16,777,216 (a, b, f) and the "
                                "64x64 dumps at a = 77, 128 (ESP32-P4 v1.3, opaque background)"),
    "alpha_scale_shr8": ("documented", "TRM Table 39.5-2; ppa_types.h"),
    "nibble_swap": ("measured", "(NEMA)"),
    "identity": ("measured", "(D/AVE CLUT)"),
}


def rule(kind: str, name: str):
    return RULES[kind][name]
