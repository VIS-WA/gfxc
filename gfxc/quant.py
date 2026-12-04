"""TFLite integer arithmetic, vectorised in numpy int64.

Matches the TFLite reference kernels as built by default (TFLITE_SINGLE_ROUNDING not defined):
QuantizeMultiplier, SaturatingRoundingDoublingHighMul, RoundingDivideByPOT, MultiplyByQuantizedMultiplier and the
activation-range helper. Everything here is deterministic integer code; floats appear only where TFLite's Prepare
step derives integer parameters from tensor scales (done once per op, see `derive_*`).
"""
from __future__ import annotations

import math

import numpy as np

INT32_MIN, INT32_MAX = -(1 << 31), (1 << 31) - 1
DTYPE_RANGE = {"int8": (-128, 127), "uint8": (0, 255), "int16": (-32768, 32767), "uint16": (0, 65535),
               "int32": (INT32_MIN, INT32_MAX)}


def tfl_round(x: float) -> int:
    """std::round / TfLiteRound: round half away from zero (Python round() is half-to-even)."""
    a = abs(float(x))
    f = math.floor(a)
    r = f + 1 if a - f >= 0.5 else f
    return int(r) if x >= 0 else -int(r)


def quantize_multiplier(m: float) -> tuple[int, int]:
    """real multiplier (double) -> (int32 q, shift), shift > 0 = left. TFLite QuantizeMultiplier."""
    if m == 0.0:
        return 0, 0
    q, shift = math.frexp(m)
    qf = tfl_round(q * (1 << 31))
    if qf == (1 << 31):
        qf //= 2
        shift += 1
    if shift < -31:
        return 0, 0
    return qf, shift


def srdhm(a, b):
    """SaturatingRoundingDoublingHighMul(int32 a, int32 b), elementwise, int64 arrays."""
    a = np.asarray(a, np.int64)
    b = np.asarray(b, np.int64)
    # gemmlowp: (ab + (ab >= 0 ? 2^30 : 1 - 2^30)) / 2^31 truncated toward zero. For ab < 0 that numerator is negative
    # and truncation = floor((ab + 2^30) / 2^31), for ab >= 0 it is floor too, so one arithmetic shift does both
    # (equal to the two-branch form on int32 inputs, tests/test_oracle_memo.py)
    out = (a * b + np.int64(1 << 30)) >> 31
    sat = (a == INT32_MIN) & (b == INT32_MIN)
    return np.where(sat, np.int64(INT32_MAX), out) if sat.any() else out


def rdbpot(x, exponent):
    """RoundingDivideByPOT(x, exponent >= 0): round half away from zero."""
    x = np.asarray(x, np.int64)
    e = np.asarray(exponent, np.int64)
    # gemmlowp's (x >> e) + (rem > (mask >> 1) + (x < 0)) as one shift: add half (less one for negative x), floor
    # (equal for |x| < 2^62, tests/test_oracle_memo.py)
    half = (np.int64(1) << e) >> 1
    return (x + half - ((x < 0) & (e > 0))) >> e


def wrap32(x):
    """Two's-complement wrap of int64 values to int32 (what a 32-bit multiply / shift leaves)."""
    x = np.asarray(x, np.int64)
    return ((x + np.int64(1 << 31)) & np.int64(0xFFFFFFFF)) - np.int64(1 << 31)


def mbqm(x, m, shift):
    """MultiplyByQuantizedMultiplier(x, m, shift); m/shift broadcast (per-channel on the last axis).
    TFLite (int32 x * (1 << left_shift)) and CMSIS-NN arm_nn_requantize compute the left shift in int32, so a shifted
    value beyond int32 wraps;: the same wrap here (values that fit are unchanged; before, int64
    kept them and 158 / 816 outputs of a shift-41 layer differed from TFLite while bit_exact read True)."""
    x = np.asarray(x, np.int64)
    shift = np.asarray(shift, np.int64)
    ls = np.maximum(shift, 0)
    rs = np.maximum(-shift, 0)
    xs = x << np.minimum(ls, 32)
    xs = np.where(ls > 0, wrap32(xs), x)
    return rdbpot(srdhm(xs, m), rs)


def mbqm_single(x, m, shift):
    """MultiplyByQuantizedMultiplier as built with TFLITE_SINGLE_ROUNDING: (x*m + 2^(30-shift)) >> (31-shift).
    LiteRT 2.2.0's FULLY_CONNECTED reference kernel behaves like this (checked against BUILTIN_REF)."""
    x = np.asarray(x, np.int64)
    ts = 31 - np.asarray(shift, np.int64)
    return (x * np.asarray(m, np.int64) + (np.int64(1) << (ts - 1))) >> ts


def act_range(act: str, scale: float, zp: int, dtype: str) -> tuple[int, int]:
    """CalculateActivationRangeQuantized: fused activation -> [qmin, qmax] (float32 x/scale as in TFLite)."""
    qmin, qmax = DTYPE_RANGE[dtype]
    q = lambda f: zp + tfl_round(float(np.float32(f) / np.float32(scale)))
    if act in (None, "NONE"):
        return qmin, qmax
    if act == "RELU":
        return max(qmin, q(0.0)), qmax
    if act == "RELU6":
        return max(qmin, q(0.0)), min(qmax, q(6.0))
    if act == "RELU_N1_TO_1":
        return max(qmin, q(-1.0)), min(qmax, q(1.0))
    raise ValueError(f"unsupported fused activation {act}")


def real_multiplier(q: int, shift: int) -> float:
    return q * 2.0 ** (shift - 31)
