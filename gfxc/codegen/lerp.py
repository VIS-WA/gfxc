"""Option B on the ESP32-P4 PPA: convolution as convex lerp chains on the blend engine (revisit).

The PPA blend has no multiply-accumulate, but source-over with a fixed foreground alpha is a lerp
y <- (1 - a) y + a u. A chain over the taps of one output channel and one weight sign, with stick-breaking alphas
a_k = |w_k| / (|w_0| + ... + |w_k|) (taps in ascending |w|, so the largest weight is blended last), leaves
y ~ sum_k (|w_k| / W) u_k with W = sum |w_k|. The CPU then combines the two signs:
    out = clamp(zp_out + M (W_P y_P - W_N y_N + bias - (off + zp_in) sum w))       (u = x + off, off = 128 for int8)
in integers: (G_P y_P - G_N y_N + C) >> SH with G = round(M W 2^SH), C carrying bias, offsets, zp_out and rounding.

Data layout. The blend works on RGB888 pixels; its three lanes carry three neighbouring OUTPUT columns of one plane
(3 positions per pixel; the alpha is shared by the lanes, so lanes cannot carry different channels). A tap (ky, kx)
then reads input column sx*(3P + j) + kx for lane j of pixel P: the CPU builds, per input channel c, column phase
q in [0, 3 sx) and row phase r in [0, sy), the phase plane
    Q[c, q, r][ry][P] lane j = u_pad[sy*ry + r][3 sx P + q + sx j]
(u_pad = u with the conv padding and a right / bottom margin filled with off + zp_in, i.e. real 0), so every tap is
a plain pixel-aligned DMA block of a phase plane: kx = 3 sx m + q, ky = sy mr + r -> plane (c, q, r) at pixel offset m,
row offset mr. Only phases some nonzero tap uses are built; the planes hold 3x the input bytes at most.

Per chain: the first tap is a gfx_copy into the chain's accumulator image (ho rows x ceil(wo/3) RGB888 pixels), then
one gfx_ppa_lerp per further tap, in place. Everything here is integer, and each pass follows the blend engine's exact
rule (gfxc.rules.ppa_srcover, equal to the measured out[a][b][f] table on every entry), so simulate()
reproduces the generated C bit for bit with no table installed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

from ..ir import Graph, Op
from ..ops.ml import _pair, out_and_pad
from .. import rules as RL

ALPHA_MAX = 255


@dataclass
class LerpPlan:
    kind: str                          # conv | dw
    n_in: tuple                        # (H, W, Cin)
    ho: int
    wo: int
    co: int
    sy: int
    sx: int
    pt: int
    pl: int
    off: int                           # u = x + off (128 for int8, 0 for uint8)
    pad_u: int                         # u value of the padding (off + zp_in)
    pw: int                            # accumulator pixels per row = ceil(wo / 3)
    qh: int                            # phase plane rows
    qw: int                            # phase plane pixels per row
    planes: list = field(default_factory=list)        # [(c, q, r)]
    # passes in execution order (chain by chain): plane index, pixel offset m, row offset mr, alpha (first = copy)
    p_plane: np.ndarray = None
    p_m: np.ndarray = None
    p_mr: np.ndarray = None
    p_alpha: np.ndarray = None
    chains: list = field(default_factory=list)        # [(o, sign, first pass, n passes)]
    acc_of: np.ndarray = None          # [co, 2] accumulator index of (o, +) / (o, -), -1 = none
    n_acc: int = 0
    g: np.ndarray = None               # [n_acc] int64 gains G = round(M W 2^SH) (sign carried by the combine)
    c: np.ndarray = None               # [co] int64 constants
    sh: int = 16
    act_min: int = -128
    act_max: int = 127
    out_dtype: str = "int8"
    rule: str = "ppa_srcover"          # blend rule of every lerp pass (gfxc.rules.LERP_RULES; DMA2D: lerp_floor255)

    @property
    def n_passes(self) -> int:
        return int(len(self.p_plane))

    @property
    def plane_bytes(self) -> int:
        return len(self.planes) * self.qh * self.qw * 3

    @property
    def acc_bytes(self) -> int:
        return self.n_acc * self.ho * self.pw * 3

    @property
    def px_per_pass(self) -> int:
        return self.ho * self.pw


def _mult(op: Op, co: int) -> np.ndarray:
    a = op.attrs
    m0 = np.broadcast_to(np.asarray(a["m0"], np.int64), (co,))
    sh = np.broadcast_to(np.asarray(a["shift"], np.int64), (co,))
    return np.array([float(Fraction(int(m), 1 << (31 - int(s)))) for m, s in zip(m0, sh)])


def why_not(op: Op, g: Graph) -> str:
    """'' if the op has a lerp-chain plan, else the reason."""
    if op.type not in ("CONV_2D", "DEPTHWISE_CONV_2D"):
        return f"{op.type} is not CONV_2D / DEPTHWISE_CONV_2D"
    x, w, y = g.t(op.inputs[0]), g.t(op.inputs[1]), g.t(op.outputs[0])
    if x.dtype not in ("int8", "uint8") or y.dtype not in ("int8", "uint8") or len(x.shape) != 4:
        return "needs 8-bit NHWC activations"
    if w.data is None:
        return "weights are not constant"
    if _pair(op.attrs.get("dilation", 1)) != (1, 1):
        return "dilation != 1"
    kh, kw = (w.shape[1], w.shape[2])
    if kh * kw == 1:
        return "pointwise (1x1): one pass per (input, output) channel pair, never cheaper than the CPU"
    if op.type == "CONV_2D" and w.shape[3] != x.shape[3]:
        return "grouped CONV_2D"
    if "m0" not in op.attrs:
        return "op not prepared (no requantisation multipliers)"
    if not np.any(w.data.astype(np.int64) - int(op.attrs.get("w_zp", 0))):
        return "all weights are zero (output = bias only): no lerp chain to run"
    return ""


def plan(op: Op, g: Graph) -> LerpPlan:
    why = why_not(op, g)
    if why:
        raise ValueError(why)
    a = op.attrs
    xt, wt, yt = g.t(op.inputs[0]), g.t(op.inputs[1]), g.t(op.outputs[0])
    _, H, W, cin = xt.shape
    w = wt.data.astype(np.int64) - int(a.get("w_zp", 0))
    sy, sx = _pair(a.get("stride", 1))
    if op.type == "DEPTHWISE_CONV_2D":
        _, kh, kw, co = w.shape
        mult = co // cin
        taps_of = lambda o: [(o // mult, ky, kx, int(w[0, ky, kx, o])) for ky in range(kh) for kx in range(kw)]
    else:
        co, kh, kw, _ = w.shape
        taps_of = lambda o: [(c, ky, kx, int(w[o, ky, kx, c])) for c in range(cin) for ky in range(kh) for kx in range(kw)]
    ho, pt, _ = out_and_pad(H, kh, sy, 1, a.get("padding", "SAME"))
    wo, pl, _ = out_and_pad(W, kw, sx, 1, a.get("padding", "SAME"))
    off = 128 if xt.dtype == "int8" else 0
    zin, zo = int(a["in_zp"]), int(a["out_zp"])
    pw = -(-wo // 3)
    p = LerpPlan("dw" if op.type == "DEPTHWISE_CONV_2D" else "conv", (H, W, cin), ho, wo, co, sy, sx, pt, pl, off,
                 off + zin, pw, ho + (kh - 1) // sy, pw + (kw - 1) // (3 * sx))
    pidx: dict = {}
    pp, pm, pmr, pa = [], [], [], []
    acc_of = -np.ones((co, 2), np.int64)
    Wsum = []
    for o in range(co):
        for si, sign in enumerate((1, -1)):
            terms = sorted((abs(v), c, ky, kx) for c, ky, kx, v in taps_of(o) if v * sign > 0)
            if not terms:
                continue
            first = len(pp)
            cum = 0
            for k, (wa, c, ky, kx) in enumerate(terms):
                cum += wa
                alpha = ALPHA_MAX if k == 0 else max(1, min(ALPHA_MAX, int(math.floor(255 * wa / cum + 0.5))))
                q, m = kx % (3 * sx), kx // (3 * sx)
                r, mr = ky % sy, ky // sy
                key = (c, q, r)
                if key not in pidx:
                    pidx[key] = len(p.planes)
                    p.planes.append(key)
                pp.append(pidx[key]); pm.append(m); pmr.append(mr); pa.append(alpha)
            acc_of[o, si] = len(p.chains)
            p.chains.append((o, sign, first, len(terms)))
            Wsum.append(cum)
    p.p_plane, p.p_m, p.p_mr, p.p_alpha = (np.array(v, np.int64) for v in (pp, pm, pmr, pa))
    p.acc_of, p.n_acc = acc_of, len(p.chains)
    M = _mult(op, co)
    bias = (g.t(op.inputs[2]).data.astype(np.int64) if len(op.inputs) > 2 and op.inputs[2] else np.zeros(co, np.int64))
    wsum = np.array([sum(v for *_, v in taps_of(o)) for o in range(co)], np.int64)
    gr = np.array([M[o] * Wsum[i] for i, (o, *_r) in enumerate(p.chains)])
    cr = M * (bias - p.pad_u * wsum)
    # shift: |G| * 255 * 2 + |C| + rounding < 2^30 keeps the C combine in int32
    big = max(float(np.max(np.abs(gr), initial=0)) * 255 * 2 + float(np.max(np.abs(cr), initial=0)) + abs(zo) + 1, 1e-9)
    p.sh = int(max(0, min(16, math.floor(math.log2(2 ** 30 / big)))))
    p.g = np.round(gr * (1 << p.sh)).astype(np.int64)
    p.c = (np.round(cr * (1 << p.sh)).astype(np.int64) + (zo << p.sh) + ((1 << p.sh) >> 1)).astype(np.int64)
    p.act_min, p.act_max, p.out_dtype = int(a["act_min"]), int(a["act_max"]), yt.dtype
    return p


def phase_planes(p: LerpPlan, x: np.ndarray) -> np.ndarray:
    """[N, n_planes, qh, qw, 3] uint8 phase planes of the input x [N, H, W, Cin] (int8 / uint8)."""
    n = x.shape[0]
    H, W, _ = p.n_in
    u = x.astype(np.int64) + p.off
    rows = p.sy * p.qh + p.sy
    cols = 3 * p.sx * p.qw + 3 * p.sx
    up = np.full((n, max(rows, p.pt + H), max(cols, p.pl + W), x.shape[-1]), p.pad_u, np.int64)
    up[:, p.pt:p.pt + H, p.pl:p.pl + W] = u
    out = np.empty((n, len(p.planes), p.qh, p.qw, 3), np.uint8)
    ry, pp, j = np.arange(p.qh)[:, None, None], np.arange(p.qw)[None, :, None], np.arange(3)[None, None, :]
    for i, (c, q, r) in enumerate(p.planes):
        out[:, i] = up[:, p.sy * ry + r, 3 * p.sx * pp + q + p.sx * j, c]
    return out


def simulate(p: LerpPlan, x: np.ndarray, lerp=None) -> np.ndarray:
    """The generated code's values: phase planes, chains (copy + rule lerps), integer combine. x [N, H, W, Cin]."""
    if lerp is None:
        lerp = RL.LERP_RULES[p.rule]
    Q = phase_planes(p, x).astype(np.int64)
    n = x.shape[0]
    acc = np.zeros((n, p.n_acc, p.ho, p.pw, 3), np.int64)
    for ci, (o, sign, first, k) in enumerate(p.chains):
        y = None
        for t in range(first, first + k):
            m, mr = int(p.p_m[t]), int(p.p_mr[t])
            u = Q[:, p.p_plane[t], mr:mr + p.ho, m:m + p.pw, :]
            y = u.copy() if y is None else lerp(y, u, int(p.p_alpha[t]))
        acc[:, ci] = y
    return combine(p, acc)


def combine(p: LerpPlan, acc: np.ndarray) -> np.ndarray:
    """acc [N, n_acc, ho, pw, 3] -> output [N, ho, wo, co] (int64 arithmetic shift, as the C combine)."""
    n = acc.shape[0]
    flat = acc.reshape(n, p.n_acc, p.ho, p.pw * 3)[..., :p.wo]           # lane j of pixel P = column 3P + j
    tot = np.broadcast_to(p.c[None, None, None, :], (n, p.ho, p.wo, p.co)).copy()
    for o in range(p.co):
        for si, sign in enumerate((1, -1)):
            i = p.acc_of[o, si]
            if i >= 0:
                tot[..., o] += sign * p.g[i] * flat[:, i]
    out = np.clip(tot >> p.sh, p.act_min, p.act_max)
    return out.astype(np.int8 if p.out_dtype == "int8" else np.uint8)


def _merged(wins: list) -> tuple[int, int]:
    """(windows, bytes) left after the runtime's coalesce (gfx_ppa.c: sort by start, merge overlapping / touching)"""
    out = []
    for lo, h in sorted(wins):
        if out and lo <= out[-1][1]:
            out[-1][1] = max(out[-1][1], h)
        else:
            out.append([lo, h])
    return len(out), sum(h - lo for lo, h in out)


def sync_calls(p: LerpPlan, chunk: int = 128, line: int = 128) -> tuple[int, int]:
    """esp_cache_msync calls of one gfx_lerp_run (runtime/ppa/gfx_ppa.c gfx_cl_submit / cl_wait): per list of
    `chunk` passes, the coalesced source windows (C2M; a lerp reads the chain's accumulator and a phase-plane block,
    a chain-start copy the block alone), the coalesced destination windows (C2M) and the line-aligned destination
    windows (M2C). Windows as gfx_layers.c lerp_run builds the views: plane block rows mr..mr+ho-1, pixels m..m+pw-1 of
    plane p_plane (planes qh rows x qw px RGB888, back to back); accumulator = the chain's ho x pw image. One msync
    costs ~1300 CPU cycles whatever its size, so lists whose blocks do not touch pay one call per pass
    (MiniResNetV2 s14: 36,448 passes, c2m 127 ms / frame). Plane and accumulator buffers are taken as not
    adjacent. -> (calls, bytes synced)."""
    P = 1 << 40                                       # accumulator buffer base, far from the planes (base 0)
    pix = 3
    first = {c[2] for c in p.chains}
    ch_of = np.zeros(p.n_passes, np.int64)
    for i, c in enumerate(p.chains):
        ch_of[c[2]:c[2] + c[3]] = i
    n = nb = 0
    for s in range(0, p.n_passes, chunk):
        src, dst, dal = [], [], []
        for k in range(s, min(s + chunk, p.n_passes)):
            r0 = int(p.p_plane[k]) * p.qh + int(p.p_mr[k])
            lo = (r0 * p.qw + int(p.p_m[k])) * pix
            blk = (lo, ((r0 + p.ho - 1) * p.qw + int(p.p_m[k])) * pix + p.pw * pix)
            a_lo = P + int(ch_of[k]) * p.ho * p.pw * pix
            acc = (a_lo, a_lo + p.ho * p.pw * pix)
            src += [blk] if k in first else [acc, blk]
            dst.append(acc)
            dal.append((acc[0] // line * line, -(-acc[1] // line) * line))
        for w in (src, dst, dal):
            c, b = _merged(w)
            n, nb = n + c, nb + b
    return n, nb
