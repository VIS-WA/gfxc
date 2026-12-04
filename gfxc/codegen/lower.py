"""Lowering: graph steps -> the concrete per-step variants the code generator can emit.

Every step gets a CPU variant (CMSIS-NN / table kernels, bit-exact to the gfxc CPU reference, flavor tflm). GPU
variants are offered when the legality check admits the op's recipe in the requested quality mode AND the C runtime
(compiler/runtime) has the kernel:

  conv2d.mac_blend / dwconv.mac_blend  -> gfx_conv (P/N accumulators, CPU pack + combine), best-effort
      gpu          one recorded list for all B images (stacking)
      gpu_batched  B >= 2: two half-batch lists; the CPU packs/combines one half while the engine runs the other
      gpu_rows     B = 1: the same pipeline over two output-row bands (StepInfo.conv_rows,
                   conv_row_bands): each band is an ordinary gfx_conv_t (rows of the input it reads, own planes / accumulators / list,
                   the layer's taps, bias and gmul), so its values are those of gpu; the CPU packs band B while the
                   engine runs band A and combines band A while it runs band B (the gpu_batched schedule). Off with
                   GFXC_ROW_BANDS=0 / compile(row_bands=False) / --no-row-bands
      gpu_nband    B = 1: the gpu_rows pipeline over n = 3..8 output-row bands (conv_n_bands; StepInfo.nband):
                   the engine runs band k while the CPU combines band k-1 and packs band k+1, so only the pack of
                   band 0 and the combine of band n-1 stay exposed; n per step by the cost model (cost.nband_choose:
                   shortest step, offered only when it beats two bands), same values as gpu (value twin). Off with
                   GFXC_NBANDS=0 / compile(nband=False) / --no-nband; GFXC_NBANDS=n forces n bands
      gpu_chained  input arrives already packed: the producing GPU conv's combine wrote this layer's planes
      <v>_g1       best-effort twin of each conv variant above: the hand-written code's gamma = 1
                   coefficients (gamma_mode GAMMA1_MODE "ge1": gamma = max(1, max M|w|) per output channel, i.e. 1
                   wherever the weights allow, as p1w1.c / p1_sim.py gpu_coefs) instead of the default "min" gamma; unit gamma lets the runtime combine take its cheap SIMD mode (u8sat: three byte ops per
                   4 channels) where the default needs gen. Offered only where it changes the combine modes or
                   the tap count for the better (g1_offer); its own tables (StepInfo.conv_g1, emitted as <p>_conv_g1)
                   and simulator program; the accuracy oracle checks it like any best-effort variant
      gpu_inlut    single-source-plane layers (cin 1; stride 1, 2, 4): the input pack runs on the engine instead of
                   the CPU (gfx_conv_init_inlut: per input phase an exact s:1 point decimation, then a LUT blit
                   u8 = byte ^ 0x80 into the zero-point padded broadcast plane; the hand-written MNIST CNN records its input
                   LUT the same way, p1w1.c list A). Same values as gpu (the pack only moves bytes); NEMA only
                   (LUT into RGBA); MNIST CNN-gap study
  avgpool.bilinear_2to1 (2x2 / 2 VALID) -> gpu_pool: CPU NHWC -> 4-channel u8 group planes (gfx_c4_from_nhwc), one
                   engine 2:1 bilinear resample over the stacked planes (NEMA rule (7a+9b)>>4 per axis),
                   CPU planes -> NHWC (gfx_c4_to_nhwc); best-effort (the engine rule is not the int8 average); the
                   hand-written MNIST CNN pools on the engine the same way (p1w1.c lists B, C)
  avgpool.dave_bl2 (2x2 / 2 VALID, RA8P1 D/AVE) -> gpu_pool: the same planes and list; the D/AVE 2:1 filter is the
                   per-axis floor mean (rules.dave_bl2_2to1); best-effort
  <op>.lut (any unary 8-bit table op)  -> gfx_lut on the tensor bytes viewed as an L8 image, exact
      (NEMA L8 LUT; D/AVE I8 texture + 256-entry CLUT into an A8 framebuffer, the alpha lane of the entry;
      PPA L8 + CLUT into RGB565 pixels whose low byte is the table byte, then a CPU unpack, StepInfo.lut_unpack; all exact on the boards)
  silu.lut (MUL(x, LOGISTIC(x)), int8) -> gpu_silu on the MUL: one gfx_lut pass over the x bytes with the
      silu_fused   composed table (silu_table: the two steps' own references on all 256 x values), silu_fused on the
                   LOGISTIC: no work, no output tensor; exact where the per-instance 256-input proof holds,
                   else best-effort only; engines with a byte LUT (caps lut_l8: NEMA, D/AVE, PPA); see silu_pattern
  pad.fill_copy (spatial PAD)          -> gfx_fill + gfx_copy on the NHWC bytes as L8 images, exact (NEMA only, as LUT)
      gpu_pad      one list: fill the output with the pad byte, copy each sample's rows into the interior
                   (STM32N6 DMA2D unit, impl blit, preproc.pad_plan: R2M fills of the border rectangles + one
                   M2M interior copy per sample on ARGB8888 / RGB888 views, no 1-byte output)
  absdiff.satsub (ABSDIFF)             -> gfx_absdiff_rec on the tensor bytes viewed as RGBA (lane-wise, any engine),
      gpu_absdiff  exact; int8 inputs are first turned into offset bytes (CPU xor 0x80, as the conv pack). Offered
                   only when the cost table has rows for every engine op it records (cost.gpu_rows_measured); the
                   sat-sub is not profiled on either board yet, so it is unmeasured (estimated cost) and kept out of
                   exact mode

  crop / resize blits (gfxc.codegen.preproc) -> one recorded list of plain engine blits over the step's own
      gpu_copy     STRIDED_SLICE with unit strides over the whole channel axis: one gfx_copy of the crop rectangle per
                   sample (RGBA words, NEMA L8 strips, PPA RGB888 / words); exact
      gpu_resize   RESIZE_NEAREST_NEIGHBOR / RESIZE_BILINEAR: gfx_resample / gfx_decimate on C-byte pixels; exact
                   where the per-instance proof holds (preproc.resize_plan), else best-effort (2:1 bilinear only until
                   other ratios are characterised)

CPU kernels of the image / signal ops (gfx_layers.c, bit-exact to the gfxc reference): COLOR_CONVERT gfx_cconv_cpu
(rule weights CCONV_WEIGHTS), RESIZE_BILINEAR gfx_resize_bilinear_cpu (index/weight tables from the reference's own
_interp10), ABSDIFF gfx_absdiff_cpu, FIR / CONV_1D the CMSIS-NN depthwise / conv path (1 x K kernel), BIQUAD
gfx_biquad_cpu, RGB565_UNPACK gfx_rgb565_unpack_cpu.

Coefficients are engine-native bytes for the board's MAC rule (NEMA (x*(c+1))>>8, D/AVE floor(x*c/255)), taken from
the lowering gfxc.lower.conv_plan (see `lower_conv`).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

from ..errors import GfxcError
from .. import legality, ops
from ..board import UNIT_SEP, Board
from ..ir import Graph, Op
from ..reference import prepare

RULE_NEMA, RULE_DAVE, RULE_PPA, RULE_DMA2D = 0, 1, 2, 3
ENGINE_RULE = {"nema_pico": RULE_NEMA, "dave2d": RULE_DAVE, "ppa": RULE_PPA, "dma2d": RULE_DMA2D}
# what the runtime backend records; pool_c3: 2x2 average pool as SRM 0.5 on RGB888 3-channel planes (ESP32-P4,
# runtime/ppa/gfx_ppa.c: no 1-byte output on chip rev < 3, no MAC)
ENGINE_CAPS = {"nema_pico": {"lut_l8": True, "l8_write": True,
                             "lut_rgba": True, "resample_bl2": True, "pool_c3": False},
               # dave2d lut_l8: gfx_lut I8 + CLUT -> A8 framebuffer (the alpha lane), exact on the board
               #; other L8 destinations (fill / copy: gpu_pad) stay unsupported in runtime/dave/gfx_dave.c
               "dave2d": {"lut_l8": True, "l8_write": False, "lut_rgba": False, "resample_bl2": True,
                          "pool_c3": False},
               # ppa lut_l8: chip rev v1.3 has no 1-byte output, so the LUT writes RGB565 pixels whose low byte
               # is table[x] (gfx_ppa_lut_build565; the blend output truncates ARGB8888 -> RGB565) and the CPU unpacks
               # every 2nd byte after the list (gfx_ppa_lut_unpack); lut_unpack = bytes per engine output pixel
               "ppa": {"lut_l8": True, "lut_unpack": 2, "l8_write": False, "lut_rgba": False, "resample_bl2": False,
                       "pool_c3": True, "lerp_chain": True},   # option B: gfx_ppa_lerp chains (gfxc.codegen.lerp)
               # STM32N6 DMA2D (secondary unit): no 1-byte output, so the LUT is the PPA trick (L8 + CLUT
               # -> RGB565 whose low byte is the table byte: ARGB -> RGB565 truncates) with a CPU unpack; lerp
               # chains with the measured floor(x/255) rule; no 2:1 resample (no scaling). Blits (preproc,
               #): only crops (M2M copies) and RGB565_UNPACK (PFC + output red/blue swap); "blit" names the
               # step kinds (the other engines' default True = every blit kind); "pad": spatial PAD as R2M border
               # fills + an M2M interior copy on ARGB8888 / RGB888 views (preproc.pad_plan, variant gpu_pad, impl blit)
               "dma2d": {"lut_l8": True, "lut_unpack": 2, "l8_write": False, "lut_rgba": False, "resample_bl2": False,
                         "pool_c3": False, "lerp_chain": True, "blit": ("slice", "rgb565", "pad")}}
LERP_RECIPES = {"CONV_2D": "conv2d.lerp_chain", "DEPTHWISE_CONV_2D": "dwconv.lerp_chain"}
LERP_RECIPES_ALT = {"CONV_2D": "conv2d.lerp_chain_d2d", "DEPTHWISE_CONV_2D": "dwconv.lerp_chain_d2d"}   # DMA2D rule
PPA_MAX_WH = 16383                  # 2D-DMA picture height / width limit (gfx_ppa.c view_ok)
POOL3_RECIPES = ("avgpool.srm_box2", "avgpool.srm_box2_tflite")
# 2:1 bilinear pools on stacked RGBA group planes (gpu_pool, gfx_avgpool2_rec): NEMA (7a+9b)>>4, D/AVE floor mean
POOL4_RECIPES = ("avgpool.bilinear_2to1", "avgpool.dave_bl2")
POOL3_MAX_ROWS = 8190      # input rows of one stacked SRM blit: scaled block <= 8191 rows (TRM p.2266), even
INLUT_STRIDES = (1, 2, 4)  # gfx_conv_init_inlut: stride 1 (LUT only) or the HAL's exact decimation ratios (gfx_decimate)
POOL_MAX_ROWS = 1024       # rows of one stacked-plane resample blit (the L8 width cap, GPU_L8_MAX_W, used as a height cap)
GPU_L8_MAX_W = 1024        # widest L8 view emitted (the LUT path's cap; Apollo4 max_w undocumented, boards/apollo4p.yaml)


# Engine surface limits (S1/S2 of the Fable audit): the largest surface one engine op of the runtime backend
# may take, (max_w, max_h, semantics, source). Each backend enforces the same numbers (gfx_max_rows / gfx_max_cols in
# runtime/{nema,dave,ppa}/gfx_*.c and the host emulator per rule); stacked conv planes / accumulators taller than
# max_h are recorded in row bands (runtime/src/gfx_layers.c conv_init). "view": the op's rectangle (NEMA binds it;
# D/AVE binds the allocation, from the view's first row when it is taller than max_h, and the allocation width must
# fit); "alloc": the whole allocation (PPA 2D-DMA picture).
RUNTIME_LIMITS = {
    "nema_pico": (2048, 2048, "view", "board-measured: source textures read correctly up to "
                  "2048 px per dimension (MAC past texture row 2048 and copy / LUT past column 2048 wrong), "
                  "destinations bind to 32,767 rows (fill exact); one limit for every view, so a destination-only "
                  "fill taller than 2048 rows is banded like the sources"),
    "dave2d": (2048, 1024, "view", "(blit <= 2048 x 1024 px); d2_point s16 1:11:4 wraps at row 2048"),
    "ppa": (16383, 16383, "alloc", "TRM p.831-832 (2D-DMA size fields 14 bit; gfx_ppa.c view_ok)"),
    "dma2d": (16383, 65535, "alloc", "(STM32N6 DMA2D: PL 16383 px per line, NL 65535 lines measured)"),
}
MAX_STACK_ROWS = 65535               # gfx_buf_t bh (uint16_t); gfx_layers conv_init refuses taller stacks


def engine_limits(board: Board) -> tuple[int, int, str, str]:
    """(max_w, max_h, semantics, source) of one engine op's surface on this board: the runtime backend's limits
    (RUNTIME_LIMITS), lowered further by the descriptor's limits.max_w / max_h where those are known."""
    w, h, sem, src = RUNTIME_LIMITS[board.engine]
    bw, bh = board.value("limits.max_w"), board.value("limits.max_h")
    if bw is not None and int(bw) < w:
        w, src = int(bw), src + f"; descriptor max_w {bw}"
    if bh is not None and int(bh) < h:
        h, src = int(bh), src + f"; descriptor max_h {bh}"
    return w, h, sem, src


def row_bands(rows: int, max_h: int) -> list[int]:
    """Row counts of the bands gfx_layers conv_init records a stacked surface of `rows` rows in (one band if it fits)."""
    return [min(max_h, rows - r) for r in range(0, rows, max_h)] or [0]


def variant_surfaces(s: "StepInfo", v: "VariantSpec", g: Graph, batch: int) -> list[tuple[str, int, int]]:
    """(what, w, h) of every engine surface the emitted code / runtime records for this GPU variant that the board's
    engine_limits must hold, after the runtime's row banding of conv stacks. Allocation widths are included for
    every engine (D/AVE binds them); allocation heights only matter on "alloc" engines (listed as 'alloc ...')."""
    out = []
    if v.impl == "conv":
        L = s.conv
        B = batch // 2 if v.name.startswith("gpu_batched") else batch
        G = L.geom(B)
        out += [("accumulator width", G["AW"], 1), ("plane width", G["PW"], 1)]   # rows: banded (row_bands)
        if v.name.startswith("gpu_inlut"):
            st = L.stride
            HP, WP = (L.ho - 1) * st + L.k, (L.wo - 1) * st + L.kw
            hmax, wmax = min(L.h, HP - L.pad_t), min(L.w, WP - L.pad_l)
            cnt = lambda n, p0: (n - p0 + st - 1) // st if n > p0 else 0
            if st == 1:
                out.append(("input LUT view", wmax, hmax))
            else:
                out += [("input decimation view", st * cnt(wmax, px), st * cnt(hmax, py))
                        for py in range(st) for px in range(st)]
    elif v.impl == "lut":
        from .simexec import l8_shape
        x = g.t(s.lut_in if v.name == "gpu_silu" and s.lut_in is not None else s.ins[0])
        w, h = l8_shape(int(x.size) * batch, x.shape[-1] * (x.shape[-2] if len(x.shape) >= 3 else 1))
        out.append(("LUT view", w, h))
    elif v.impl == "pad":
        pv, _ = gpu_pad_geometry(s.op, g)
        if pv is not None:
            h, w, c, pt, pb, pl, pr, _, _ = pv
            out += [("pad fill view", min(GPU_L8_MAX_W, (w + pl + pr) * c), (h + pt + pb) * batch),
                    ("pad copy view", min(GPU_L8_MAX_W, w * c), h)]
    elif v.impl == "blit" and s.blit is not None:      # per-sample views (the code loops over samples)
        out += s.blit.surfaces(s.blit.engine)
    elif v.impl == "absdiff":
        rv = rgba_view(g.t(s.out).size * batch)
        if rv is not None:
            out.append(("RGBA view", rv[0], rv[1]))
    elif v.impl == "maxpool":              # plane width, one chunk view (rows banded by blk)
        geo, _ = gpu_maxpool_geometry(s.op, g, batch, s.mp_lim)
        if geo is not None:
            out += [("max pool plane width", geo["Wp"], 1), ("max pool chunk view", geo["Wp"], geo["blk"] * geo["Hp"])]
    elif v.impl == "pool":
        geo = pool_geometry_for(v, s.op, g, batch)
        if geo is not None:
            out += [("pool plane width", geo["W"], 1), ("pool output width", geo["ostride"], 1)]
            out += [("pool chunk view", geo["W"], ng * geo["rows"]) for _, ng in geo["chunks"]]
            if geo.get("c3"):                     # PPA binds the stacked allocations
                out += [("alloc pool input planes", geo["W"], geo["G"] * geo["rows"]),
                        ("alloc pool output planes", geo["ostride"], geo["G"] * (geo["rows"] // 2))]
    return out


def limit_check(s: "StepInfo", v: "VariantSpec", g: Graph, batch: int, lim: tuple) -> str:
    """'' if every engine surface of the variant fits the board's engine limits (engine_limits), else why not."""
    mw, mh, sem, _ = lim
    if v.impl == "conv":
        B = batch // 2 if v.name.startswith("gpu_batched") else batch
        G = s.conv.geom(B)
        prow, arow = G["nsrc"] * G["nph"] * B * G["PH"], 2 * G["G"] * G["AH"]
        if max(prow, arow) > MAX_STACK_ROWS:
            return f"stacked conv buffers {prow} / {arow} rows > {MAX_STACK_ROWS} (gfx_buf_t)"
    if v.impl == "pad":                  # F9: the output image is one L8 gfx_buf (bw / bh uint16_t)
        pv, _ = gpu_pad_geometry(s.op, g)
        if pv is not None:
            h, w, c, pt, pb, pl, pr, _, _ = pv
            ow, oh = (w + pl + pr) * c, (h + pt + pb) * batch
            if max(ow, oh) > MAX_STACK_ROWS:
                return f"pad image {ow} x {oh} bytes > {MAX_STACK_ROWS} (gfx_buf_t)"
    if v.impl == "pool":                 # F8: the stacked group planes are one gfx_buf (bh uint16_t)
        geo = pool_geometry_for(v, s.op, g, batch)
        if geo is not None and geo["G"] * geo["rows"] > MAX_STACK_ROWS:
            return f"stacked pool planes {geo['G']} x {geo['rows']} rows > {MAX_STACK_ROWS} (gfx_buf_t)"
    for what, w, h in variant_surfaces(s, v, g, batch):
        if what.startswith("alloc ") and sem != "alloc":
            continue
        if w > mw or h > mh:
            return f"{what} {w} x {h} px exceeds the engine limit {mw} x {mh}"
    return ""


def espnn_check(steps: list, g: Graph) -> None:
    """ESP32-P4: every conv / depthwise step's CPU kernel (ESP-NN through runtime/espnn/gfx_espnn.c, the cpu_only
    plan's and every plan's fallback) must run with the kernel layer's static scratch; a layer that needs more and
    cannot be split fails at run time on the board, so the compile refuses the model (gfxc.codegen.espnn)."""
    from . import espnn as EN
    from .emit import _cpu_desc, cpu_plain_conv
    bad = []
    for s in steps:
        if s.kind in ("conv", "dw") and s.op.type in ("CONV_2D", "DEPTHWISE_CONV_2D") and not cpu_plain_conv(s, g):
            ok, why = EN.runs_on_board(_cpu_desc(s, g), s.kind)
            if not ok:
                bad.append(f"{s.op.name}: {why}")
            elif why and why not in s.notes:
                s.notes.append(why)
    if bad:
        raise CompileError("ESP32-P4 CPU kernel cannot run: " + "; ".join(bad))


def dw_as_conv(s, g: Graph) -> bool:
    """a CMSIS-NN depthwise step with one input channel and channel multiplier > 1 is a 1-input-channel conv
    (output channel o = tap weights w[0, :, :, o] on the one input plane), so its CPU variant calls
    arm_convolve_wrapper_s8 with the weights in OHWI order instead of arm_depthwise_conv_wrapper_s8, whose
    multiplier > 1 path is CMSIS-NN's generic arm_depthwise_conv_s8. Same int32 sums and the same per-channel
    requantisation, so the bytes are identical (STM32N6, CIFAR-10 CNN step 0 3x3 s2 x8: 13.21 vs 16.18 ms at 96 MHz,
    bit-identical). Plain-C loop steps (uint8, asymmetric weights, dilation) are not CMSIS-NN calls."""
    if s.kind != "dw" or s.op.type != "DEPTHWISE_CONV_2D":
        return False
    from .emit import cpu_plain_conv
    return (not cpu_plain_conv(s, g) and int(g.t(s.ins[0]).shape[-1]) == 1 and int(g.t(s.out).shape[-1]) > 1)


def l8_strips(total: int, cap: int = GPU_L8_MAX_W) -> list[tuple[int, int]]:
    """[(offset, width)] column strips of at most cap bytes covering `total` (both multiples of 8)."""
    return [(o, min(cap, total - o)) for o in range(0, total, cap)]
CONV_RECIPES = {"conv2d.mac_blend": "CONV_2D", "dwconv.mac_blend": "DEPTHWISE_CONV_2D", "conv1d.mac_blend": "CONV_1D",
                "fir.mac_blend": "FIR"}
RGBA_MAX_W = GPU_L8_MAX_W // 4       # widest RGBA view emitted for byte-wise ops (same byte width as the L8 cap)


class CompileError(GfxcError, ValueError):
    """The model cannot be compiled for the board (reported by the CLI as one line, exit code 1)."""


# ---------------------------------------------------------------- GPU conv lowering (mirrors runtime gfx_conv_t)
@dataclass
class ConvLowering:
    kind: int                             # 0 conv, 1 depthwise
    k: int
    stride: int
    pad_t: int
    pad_l: int
    mult: int
    h: int
    w: int
    cin: int
    ho: int
    wo: int
    cout: int
    zp_in: int
    zp_out: int
    act_min: int
    act_max: int
    shift: int
    bias: np.ndarray                      # int64 [cout], Q(shift), without zp_out
    gmul: np.ndarray                      # int64 [cout], Q(shift)
    taps: np.ndarray                      # int64 [n, 6]: g, src, ky, kx, neg, coef word (byte j = lane j)
    gamma: np.ndarray                     # float [cout], per-channel scale folded out of the coefficients
    # kernel width: k is the kernel height kh; kw the width (runtime gfx_conv_t.kw, 0 there = k).
    # 0 here = square (set to k); emitted only when it differs from k, so square layers keep their v1.4.3 tables
    kw: int = 0

    def __post_init__(self):
        if not self.kw:
            self.kw = self.k

    def geom(self, batch: int) -> dict:
        """runtime/src/gfx_layers.c geom()."""
        s, k = self.stride, self.k
        G = (self.cout + 3) // 4
        nsrc = self.cin if self.kind == 0 else (1 if self.cin == 1 else G)
        PH = self.ho - 1 + (k + s - 1) // s
        PW = (self.wo - 1 + (self.kw + s - 1) // s + 1) & ~1
        AW = (self.wo + 1) & ~1
        AH = (batch - 1) * PH + self.ho
        return dict(G=G, nsrc=nsrc, nph=s * s, PH=PH, PW=PW, AW=AW, AH=AH,
                    plane_words=nsrc * s * s * batch * PH * PW, acc_words=2 * G * AH * AW)


def rgba_view(total: int, cap: int = RGBA_MAX_W) -> tuple[int, int] | None:
    """RGBA view (w, h) of `total` contiguous bytes for lane-wise engine ops: w even (row stride 4w a multiple of 8,
    gfx_host.c dst_ok) and at most cap pixels, w * h * 4 == total; None if total is not a multiple of 8."""
    if total % 8:
        return None
    px = total // 4
    w = next(w for w in range(min(cap, px) // 2 * 2, 1, -2) if px % w == 0)
    return w, px // w


def pad_view(x_shape, pads) -> tuple:
    """PAD on a rank <= 4 tensor as (h, w, c, pt, pb, pl, pr, pc0, pc1): non-batch axes right-aligned to H, W, C."""
    dims, pp = list(x_shape[1:]), [tuple(int(v) for v in p) for p in pads[1:]]
    while len(dims) < 3:
        dims.insert(0, 1)
        pp.insert(0, (0, 0))
    (h, w, c), ((pt, pb), (pl, pr), (c0, c1)) = dims, pp
    return h, w, c, pt, pb, pl, pr, c0, c1


def gpu_pad_geometry(op: Op, g: Graph) -> tuple[tuple | None, str]:
    """GPU PAD (pad.fill_copy on the NHWC bytes as one L8 image per sample: fill the output rows with the pad byte,
    copy the input rows into the interior rectangle) -> (pad_view tuple, "") or (None, why not). Conservative
    view rules (no hardware run yet): spatial padding only, rows, row strides and the interior column offset
    multiples of 8 bytes (NEMA RGBA strides must be, gfx_host.c dst_ok); wider rows are drawn as column strips of at
    most GPU_L8_MAX_W bytes (l8_strips; the row stride stays the full tensor row)."""
    pv = pad_view(g.t(op.inputs[0]).shape, op.attrs["paddings"])
    h, w, c, pt, pb, pl, pr, c0, c1 = pv
    if c0 or c1:
        return None, "channel padding"
    if (w * c) % 8 or ((pl + w + pr) * c) % 8 or (pl * c) % 8:
        return None, f"L8 rows not 8-byte aligned (W*C {w * c}, Wo*C {(pl + w + pr) * c}, pl*C {pl * c})"
    if not any((pt, pb, pl, pr)):
        return None, "no padding (CPU copy)"
    return pv, ""


def inlut_geometry(L: "ConvLowering", board) -> str:
    """'' if the conv can take its input pack on the engine (gfx_conv_init_inlut), else why not: one source plane
    (cin 1), stride 1 or an exact decimation ratio the board has measured, and every phase's decimation view inside
    its image (mirrors runtime gfx_layers.c conv_init)."""
    s = L.stride
    if L.cin != 1:
        return f"cin {L.cin} (engine pack needs one broadcast source plane)"
    if s not in INLUT_STRIDES:
        return f"stride {s} (engine decimation takes 2 or 4)"
    if s > 1 and not board.value("caps.resample.point_decimation_exact"):
        return "point decimation not established exact on this board"
    HP, WP = (L.ho - 1) * s + L.k, (L.wo - 1) * s + L.kw
    hmax, wmax = min(L.h, HP - L.pad_t), min(L.w, WP - L.pad_l)
    cnt = lambda n, p0: (n - p0 + s - 1) // s if n > p0 else 0
    if s > 1 and any(s * cnt(hmax, p) > L.h or s * cnt(wmax, p) > L.w for p in range(s)):
        return f"input {L.h}x{L.w} not a whole number of {s}:1 phases"
    return ""


def inlut_tmp_bytes(L: "ConvLowering", batch: int) -> int:
    """runtime gfx_conv_inlut_tmp_bytes: L8 phase scratch (rows padded to 8 bytes), 0 for stride 1."""
    s = L.stride
    if s <= 1:
        return 0
    HP, WP = (L.ho - 1) * s + L.k, (L.wo - 1) * s + L.kw
    hmax, wmax = min(L.h, HP - L.pad_t), min(L.w, WP - L.pad_l)
    cnt = lambda n, p0: (n - p0 + s - 1) // s if n > p0 else 0
    return batch * sum(cnt(hmax, py) * ((cnt(wmax, px) + 7) & ~7) for py in range(s) for px in range(s))


def inlut_ops(L: "ConvLowering", batch: int) -> tuple[list[int], list[int]]:
    """Engine ops gfx_conv_init_inlut records: (decimation px per op, LUT px per op), B images."""
    s = L.stride
    HP, WP = (L.ho - 1) * s + L.k, (L.wo - 1) * s + L.kw
    hmax, wmax = min(L.h, HP - L.pad_t), min(L.w, WP - L.pad_l)
    if s == 1:
        return [], [hmax * wmax] * batch
    cnt = lambda n, p0: (n - p0 + s - 1) // s if n > p0 else 0
    px = [cnt(hmax, py) * cnt(wmax, px_) for py in range(s) for px_ in range(s)]
    px = [p for p in px if p] * batch
    return px, px


def gpu_pool_geometry(op: Op, g: Graph, batch: int) -> tuple[dict | None, str]:
    """gpu_pool (avgpool.bilinear_2to1 on the engine) geometry, or (None, why not). NHWC 8-bit [B, H, W, C] with H, W
    even, 2x2 filter, stride 2, VALID, no fused clamp, output quantisation = input (TFLite AVERAGE_POOL_2D int8 does
    not requantise). Planes: G = ceil(C/4) groups of B*H rows x W RGBA px in, B*H/2 rows x ostride px out (ostride =
    W/2 rounded up to even: RGBA strides are multiples of 8 bytes); one resample per chunk of whole groups of at most
    POOL_MAX_ROWS input rows (stacked: H even, so a 2:1 row pair never straddles two planes)."""
    x, y = g.t(op.inputs[0]), g.t(op.outputs[0])
    a = op.attrs
    if x.dtype not in BYTE_TYPES or y.dtype != x.dtype or len(x.shape) != 4:
        return None, f"needs 8-bit NHWC in and out ({x.dtype} {x.shape})"
    if _pair(a["filter"]) != (2, 2) or _pair(a.get("stride", a["filter"])) != (2, 2) or \
            a.get("padding", "VALID") != "VALID":
        return None, "only 2x2 / stride 2 / VALID"
    _, H, W, C = x.shape
    if H % 2 or W % 2:
        return None, f"input {H}x{W} not even"
    lo, hi = (-128, 127) if x.dtype == "int8" else (0, 255)
    if a.get("act_min", lo) != lo or a.get("act_max", hi) != hi:
        return None, "fused activation clamp"
    if (x.quant is None) != (y.quant is None) or (x.quant is not None and
                                                  (x.quant.s != y.quant.s or x.quant.zp != y.quant.zp)):
        return None, "output quantisation differs from the input"
    G, rows = (C + 3) // 4, batch * H
    if rows > POOL_MAX_ROWS:
        return None, f"{rows} rows per plane > {POOL_MAX_ROWS}"
    per = max(1, POOL_MAX_ROWS // rows)
    chunks = [(g0, min(per, G - g0)) for g0 in range(0, G, per)]
    return dict(H=H, W=W, C=C, G=G, rows=rows, ho=H // 2, wo=W // 2, ostride=(W // 2 + 1) & ~1, chunks=chunks,
                xorv=0x80808080 if x.dtype == "int8" else 0), ""


def gpu_pool3_geometry(op: Op, g: Graph, batch: int) -> tuple[dict | None, str]:
    """gpu_pool on the ESP32-P4 PPA (avgpool.srm_box2*): the gpu_pool_geometry checks, RGB888 planes of G = ceil(C/3)
    groups (channel 3g+j in byte j), B*H rows x W px in, B*H/2 rows x W/2 px out (the 2D-DMA stride is the picture
    width, no padding), one SRM 0.5 per chunk of whole groups of at most POOL3_MAX_ROWS input rows."""
    geo, why = gpu_pool_geometry(op, g, batch)
    if geo is None:
        return None, why
    C, rows = geo["C"], geo["rows"]
    if rows > POOL3_MAX_ROWS:
        return None, f"{rows} rows per plane > {POOL3_MAX_ROWS}"
    G = (C + 2) // 3
    per = max(1, POOL3_MAX_ROWS // rows)
    chunks = [(g0, min(per, G - g0)) for g0 in range(0, G, per)]
    return dict(geo, G=G, ostride=geo["wo"], chunks=chunks, xorv=geo["xorv"] & 0xFF, c3=True), ""


MAXPOOL_RECIPE = "maxpool.satsub_phase"


def gpu_maxpool_geometry(op: Op, g: Graph, batch: int, lim: tuple | None = None,
                         stack_limit: bool = True) -> tuple[dict | None, str]:
    """gpu_maxpool (maxpool.satsub_phase; runtime gfx_mpool_*) geometry, or (None, why not). 8-bit NHWC in and
    out of one dtype, any window and stride (<= GFX_MAX_STRIDE), VALID or SAME; the fused clamp is applied in the CPU
    unpack (the reference does no requantisation: y = clip(max)). Phase planes: nphy x nphx = min(k, s) per axis,
    Hp = ho + (kh-1)//sh rows and Wp = even(wo + (kw-1)//sw) columns per block (block = channel group x image); one
    engine chunk = blk blocks, blk*Hp <= the engine's max rows (lim: engine_limits). stack_limit=False skips the
    gfx_buf_t stack-height check: the simulator stacks every calibration sample as one batch (each sample's own
    blocks and chunks are unchanged), which is not a buffer the generated code allocates."""
    from ..ops.ml import out_and_pad
    x, y = g.t(op.inputs[0]), g.t(op.outputs[0])
    a = op.attrs
    if x.dtype not in BYTE_TYPES or y.dtype != x.dtype or len(x.shape) != 4:
        return None, f"needs 8-bit NHWC in and out of one dtype ({x.dtype} {x.shape} -> {y.dtype})"
    kh, kw = _pair(a["filter"])
    sh, sw = _pair(a.get("stride", a["filter"]))
    pad = a.get("padding", "VALID")
    if max(sh, sw) > 8 or min(kh, kw, sh, sw) < 1:
        return None, f"stride {sh}x{sw} (runtime phases <= 8 per axis)"
    _, H, W, C = x.shape
    ho, pt, _ = out_and_pad(H, kh, sh, 1, pad)
    wo, pl, _ = out_and_pad(W, kw, sw, 1, pad)
    if ho < 1 or wo < 1:
        return None, "empty output"
    if max(pt, pl) > 255:
        return None, "padding > 255"
    nphy, nphx = min(kh, sh), min(kw, sw)
    Hp, Wp = ho + (kh - 1) // sh, wo + (kw - 1) // sw
    Wp += Wp & 1
    G = (C + 3) // 4
    NB = G * batch
    mw, mh = (lim or (2048, 1024))[:2]
    if Hp > mh:
        return None, f"{Hp} plane rows per block > the engine's {mh}"
    if Wp > mw:
        return None, f"plane width {Wp} > the engine's {mw}"
    if stack_limit and nphy * nphx * NB * Hp > MAX_STACK_ROWS:
        return None, f"stacked phase planes {nphy * nphx * NB * Hp} rows > {MAX_STACK_ROWS} (gfx_buf_t)"
    blk = max(1, min(NB, mh // Hp))
    lo, hi = (-128, 127) if x.dtype == "int8" else (0, 255)
    off = 128 if x.dtype == "int8" else 0
    amin, amax = max(lo, int(a.get("act_min", lo))), min(hi, int(a.get("act_max", hi)))
    return dict(h=H, w=W, c=C, ho=ho, wo=wo, kh=kh, kw=kw, sh=sh, sw=sw, pt=pt, pl=pl, nphy=nphy, nphx=nphx,
                Hp=Hp, Wp=Wp, G=G, NB=NB, blk=blk, batch=batch, xorv=0x80808080 if x.dtype == "int8" else 0,
                lo=amin + off, hi=amax + off), ""


def maxpool_schedule(geo: dict) -> list[tuple]:
    """Engine steps of gfx_mpool_rec, in order: (chunk block k0, rows nr, m view, a view) with views (plane, x, y, w, h)
    relative to the chunk; each step is m = max(m, a) = satsub + add (the runtime's mpool_max)."""
    NB, blk, Hp, wo = geo["NB"], geo["blk"], geo["Hp"], geo["wo"]
    nx, out = geo["nphx"], []

    def doubling(n):
        w = 1
        while w < n:
            d = min(w, n - w)
            yield w, d
            w += d
    for k0 in range(0, NB, blk):
        nr = min(blk, NB - k0) * Hp
        for py in range(geo["nphy"]):
            for px in range(nx):
                n = (geo["kw"] - px + geo["sw"] - 1) // geo["sw"]
                for w, d in doubling(n):
                    cnt = wo + n - w - d
                    out.append((k0, nr, (py * nx + px, 0, 0, cnt, nr), (py * nx + px, d, 0, cnt, nr)))
            for px in range(1, nx):
                out.append((k0, nr, (py * nx, 0, 0, wo, nr), (py * nx + px, 0, 0, wo, nr)))
        for py in range(geo["nphy"]):
            n = (geo["kh"] - py + geo["sh"] - 1) // geo["sh"]
            for w, d in doubling(n):
                out.append((k0, nr, (py * nx, 0, 0, wo, nr - d), (py * nx, 0, d, wo, nr - d)))
        for py in range(1, geo["nphy"]):
            out.append((k0, nr, (0, 0, 0, wo, nr), (py * nx, 0, 0, wo, nr)))
    return out


def maxpool_pack(geo: dict, x: np.ndarray) -> np.ndarray:
    """gfx_mpool_pack in numpy: [B, H, W, C] 8-bit -> planes (nph*NB*Hp, Wp, 4) u8 (lane j of a word = byte j)."""
    B = x.shape[0]
    u = x.view(np.uint8) ^ np.uint8(geo["xorv"] & 0xFF)
    G, C, Hp, Wp = geo["G"], geo["c"], geo["Hp"], geo["Wp"]
    sh, sw, pt, pl = geo["sh"], geo["sw"], geo["pt"], geo["pl"]
    # padded canvas big enough for every phase-plane cell
    Hc, Wc = max(Hp * sh + sh, pt + geo["h"]), max(Wp * sw + sw, pl + geo["w"])
    cv = np.zeros((B, Hc, Wc, 4 * G), np.uint8)
    cv[:, pt:pt + geo["h"], pl:pl + geo["w"], :C] = u
    cv = cv.reshape(B, Hc, Wc, G, 4).transpose(3, 0, 1, 2, 4)            # (G, B, Hc, Wc, 4)
    planes = []
    for py in range(geo["nphy"]):
        for px in range(geo["nphx"]):
            p = cv[:, :, py::sh, px::sw][:, :, :Hp, :Wp]                 # (G, B, Hp, Wp, 4)
            planes.append(p.reshape(-1, Wp, 4))
    return np.ascontiguousarray(np.concatenate(planes, 0))


def maxpool_unpack(geo: dict, planes: np.ndarray, dtype) -> np.ndarray:
    """gfx_mpool_unpack in numpy: plane (0, 0) rows < ho, cols < wo -> [B, ho, wo, C] (clamp in the u8 domain)."""
    G, B, Hp, ho, wo, C = geo["G"], geo["batch"], geo["Hp"], geo["ho"], geo["wo"], geo["c"]
    p = planes[:G * B * Hp].reshape(G, B, Hp, -1, 4)[:, :, :ho, :wo]
    u = np.clip(p, geo["lo"], geo["hi"]).astype(np.uint8)
    u = u.transpose(1, 2, 3, 0, 4).reshape(B, ho, wo, 4 * G)[..., :C] ^ np.uint8(geo["xorv"] & 0xFF)
    return np.ascontiguousarray(u).view(dtype)


def pool_geometry(s, g: Graph, batch: int) -> dict:
    """Geometry of a step's gpu_pool variant: RGB888 3-channel planes for the PPA recipes, else RGBA 4-channel."""
    v = next(v for v in s.variants if v.name == "gpu_pool")
    return pool_geometry_for(v, s.op, g, batch)


def pool_geometry_for(v, op: Op, g: Graph, batch: int) -> dict | None:
    fn = gpu_pool3_geometry if v.recipe in POOL3_RECIPES else gpu_pool_geometry
    return fn(op, g, batch)[0]


def _pair(v):
    return (int(v), int(v)) if np.isscalar(v) else (int(v[0]), int(v[1]))


def _pads(n_in, n_out, k, s, padding):
    if padding == "VALID":
        return 0
    total = max((n_out - 1) * s + k - n_in, 0)
    return total // 2


def row_bands_enabled(flag: bool | None = None) -> bool:
    """gpu_rows switch: the argument when given, else env GFXC_ROW_BANDS (default on; 0 / off / no = off)."""
    if flag is not None:
        return bool(flag)
    return os.environ.get("GFXC_ROW_BANDS", "1").strip().lower() not in ("0", "off", "no", "false")


def conv_row_bands(L: ConvLowering) -> tuple | None:
    """Two output-row bands of a GPU conv for gpu_rows -> (A, B, r0_in, r0_out) or None.
    A = output rows [0, ho_a), ho_a = ceil(ho / 2), on input rows [0, h_a) (every row its taps read, the real top
    padding); B = output rows [ho_a, ho) on input rows [r0_in, h), r0_in = ho_a * stride - pad_t, top padding 0 (its
    first tap row is a real row) and the real bottom padding (rows past h stay pad value, as in the whole layer).
    Each band is the layer itself on a row window (same taps, bias, gmul; the runtime pack clips to h and keeps the
    zero-point borders), so every output pixel gets the same engine operations as in gpu. None when the layer has
    fewer than 2 output rows or band B would start above the input (top padding wider than band A's rows)."""
    from dataclasses import replace
    ho, s, k, pt = L.ho, L.stride, L.k, L.pad_t
    if ho < 2:
        return None
    ho_a = (ho + 1) // 2
    r0 = ho_a * s - pt
    h_a = min(L.h, (ho_a - 1) * s + k - pt)
    if r0 < 0 or r0 >= L.h or h_a < 1:
        return None
    A = replace(L, ho=ho_a, h=h_a)
    B = replace(L, ho=ho - ho_a, h=L.h - r0, pad_t=0)
    return A, B, r0, ho_a


NBAND_MIN, NBAND_MAX = 3, 8          # gpu_nband: band counts the cost model chooses from (2 = gpu_rows)


def nband_setting(flag: bool | int | None = None) -> int | None:
    """gpu_nband switch: the argument when given, else env GFXC_NBANDS. -> 0 = off, -1 = on with the band
    count chosen per step by the cost model (default; "auto" / "on" / 1), n >= 2 = force n bands on every step that
    has that many output rows (tests, board checks; n is clipped to NBAND_MAX)."""
    if flag is None:
        flag = os.environ.get("GFXC_NBANDS", "auto").strip().lower()
    if isinstance(flag, str):
        if flag in ("0", "off", "no", "false"):
            return 0
        if flag in ("", "1", "on", "yes", "true", "auto"):
            return -1
        flag = int(flag)
    if flag is True or flag is False:
        return -1 if flag else 0
    n = int(flag)
    if n in (0, 1):
        return -1 if n else 0
    if n < 2 or n > NBAND_MAX:
        raise ValueError(f"GFXC_NBANDS / nband: band count {n} outside 2..{NBAND_MAX}")
    return n


def conv_n_bands(L: ConvLowering, n: int) -> list | None:
    """n output-row bands of a GPU conv (generalising conv_row_bands) -> [(band, r0_in, r0_out), ...] or None.
    Band k covers output rows [e_k, e_k+1), e_k = ceil(k ho / n) (n = 2: conv_row_bands' split), and reads input rows
    [r0_in, r0_in + h) of the layer: r0_in = max(0, e_k stride - pad_t), its own top padding max(0, pad_t - e_k
    stride) (the layer's real padding where the band's first tap row lies above the input), h = every row its taps
    read (the last band: up to the layer's h, as conv_row_bands band B; rows past h stay pad value). Each band is the
    layer on a row window (same taps, bias, gmul), so every output pixel gets the engine operations it gets in gpu.
    None when n < 2, n > ho, or a band would read no real input row."""
    from dataclasses import replace
    ho, s, k, pt = L.ho, L.stride, L.k, L.pad_t
    if n < 2 or n > ho:
        return None
    e = [-(-j * ho // n) for j in range(n + 1)]
    out = []
    for j in range(n):
        a, b = e[j], e[j + 1]
        r0 = a * s - pt
        top = max(0, -r0)
        r0 = max(0, r0)
        r1 = L.h if j == n - 1 else min(L.h, (b - 1) * s + k - pt)
        if b <= a or r0 >= L.h or r1 - r0 < 1:
            return None
        out.append((replace(L, ho=b - a, h=r1 - r0, pad_t=top), r0, a))
    return out


def lower_conv(op: Op, g: Graph, rule: int, gamma_mode: str | None = None) -> ConvLowering:
    """Engine coefficients, bias and gmul from the lowering (gfxc.lower.conv_plan), the single source shared with
    the simulator check (gfxc.simcheck), so the per-recipe errors measured there describe exactly the emitted
    tables. Folding (conv_plan docstring): per output channel gamma by DEFAULT_GAMMA_MODE
    "min": the smaller of max(1, max M|w|) and the no-saturation gamma max(sum pos M|w|, sum neg M|w|); coefficient = round(M|w|/gamma)
    on the rule's grid (NEMA (c+1)/256, D/AVE c/255), bias = round(256 M (b - (128+zp_in) sum w)) + gamma/2 per used
    tap and sign; the runtime combine is y = clamp(zp_out + ((bias + gmul (P-N) + 128) >> 8))."""
    from ..lower import NotLowerable, conv_plan
    if g.t(op.inputs[0]).dtype != "int8" or g.t(op.outputs[0]).dtype != "int8":
        raise CompileError(f"{op.name}: GPU conv needs int8 input and output")
    try:
        P = conv_plan(op, g, "nema" if rule == RULE_NEMA else "dave", gamma_mode)
    except NotLowerable as e:
        raise CompileError(f"{op.name}: {e}") from None
    if max(P.kh, P.kw) > 255:
        raise CompileError(f"{op.name}: kernel {P.kh}x{P.kw} (runtime gfx_conv_t k / kw are uint8_t)")
    kh, kw, pt, pl, h, w, ho, wo = P.kh, P.kw, P.pt, P.pl, P.h, P.w, P.ho, P.wo
    taps = P.taps.astype(np.int64)
    if row_1d(P):                       # a 1-D layer along H laid out along the row (same NHWC bytes)
        kh, kw, pt, pl, h, w, ho, wo = 1, P.kh, 0, P.pt, 1, P.h, 1, P.ho
        taps = taps.copy()
        taps[:, [2, 3]] = taps[:, [3, 2]]               # (ky, 0) -> (0, ky): the table order is unchanged
    return ConvLowering(kind=0 if P.kind == "conv" else 1, k=kh, kw=kw, stride=P.s, pad_t=pt, pad_l=pl, mult=P.mult,
                        h=h, w=w, cin=P.cin, ho=ho, wo=wo, cout=P.cout, zp_in=P.zp_in, zp_out=P.zp_out,
                        act_min=P.act_min, act_max=P.act_max, shift=P.shift, bias=P.bias.astype(np.int64),
                        gmul=P.gmul.astype(np.int64), taps=taps,
                        gamma=P.gmul.astype(np.float64) / (1 << P.shift))


def row_1d(P) -> bool:
    """a conv over an H x 1 input with a kh x 1 kernel (one output column, no left padding, more than one
    input row), e.g. the MLPerf Tiny str_ww depthwise layers. Its NHWC bytes are those of the 1 x H layer with a
    1 x kh kernel, so the runtime runs it transposed: one MAC blit of ho x 1 per tap instead of 1 x ho (blits one
    pixel wide pay the per-row engine cost on every output; Apollo4 / RA8P1 conv_blit grids: w 24 x h 1 costs 144 / 63
    cycles, w 2 / 1 x h 25 180 / 87). Every output pixel gets the same taps, coefficients and order, so the values are
    those of the untransposed layer (gfxc.sim runs the op as given; the host C test compares the two)."""
    return P.w == 1 and P.wo == 1 and P.kw == 1 and P.pl == 0 and P.h > 1


def byte_table(op: Op, g: Graph) -> np.ndarray:
    """256-entry byte table indexed by the raw input byte (int8 two's complement), for gfx_lut / gfx_lut_cpu.
    Ops without a table function (8-bit QUANTIZE = requantize) are tabulated through their reference on all 256
    input values, so the table is the reference by construction."""
    d = ops.get(op.type)
    xin = g.t(op.inputs[0]).dtype
    lo = -128 if xin == "int8" else 0
    idx = np.arange(256)
    val = idx.astype(np.int8).astype(np.int64) if xin == "int8" else idx
    if d.table is None:
        from ..ir import NP_DTYPE
        y = d.ref(op, g, [val.astype(NP_DTYPE[xin])])[0]
        return (np.asarray(y, np.int64) & 0xFF).astype(np.uint8)
    t = np.asarray(d.table(op, g), np.int64)
    return (t[val - lo] & 0xFF).astype(np.uint8)


# ---------------------------------------------------------------- per-step variants
CPU_KINDS = {"CONV_2D": "conv", "DEPTHWISE_CONV_2D": "dw", "FULLY_CONNECTED": "fc", "AVERAGE_POOL_2D": "avgpool",
             "MAX_POOL_2D": "maxpool", "MUL": "mul", "ADD": "add", "SUB": "add", "RESHAPE": "reshape", "SOFTMAX": "softmax",
             "PAD": "pad", "QUANTIZE": "quantize", "DEQUANTIZE": "dequantize",
             "RESIZE_NEAREST_NEIGHBOR": "resize_nn", "RESIZE_BILINEAR": "resize_bl", "COLOR_CONVERT": "cconv",
             "ABSDIFF": "absdiff", "FIR": "dw", "CONV_1D": "conv", "BIQUAD": "biquad",
             "RGB565_UNPACK": "rgb565", "CONCATENATION": "concat", "MEAN": "mean", "STRIDED_SLICE": "slice",
             "TRANSPOSE": "transpose", "PRELU": "prelu", "TRANSPOSE_CONV": "tconv",
             "MIRROR_PAD": "mirror_pad", "SUM": "mean", "REDUCE_MAX": "reduce_max", "DIV": "div",
             "GATHER": "gather"}
MINMAX = ("MINIMUM", "MAXIMUM")                   # one activation + scalar bound = table, else kind "minmax"
BYTE_TYPES = ("int8", "uint8")
TWO_INPUT_KINDS = ("mul", "add", "absdiff", "minmax", "div")   # CPU step functions taking (x, x2, y, B)
N_INPUT_KINDS = ("concat",)                       # CPU step functions taking (x, x2, ..., xN, y, B)
# COLOR_CONVERT rules (gfxc.rules.CCONV) as y = (wr R + wg G + wb B) >> shift (tests/test_codegen_pipelines.py checks
# every entry against the rule function)
CCONV_WEIGHTS = {"luma_2_5_1_shr3": (2, 5, 1, 3), "bt601_q8": (77, 150, 29, 8), "gray_85_86_85": (85, 86, 85, 8)}


@dataclass
class VariantSpec:
    name: str                             # cpu | gpu | gpu_batched | gpu_rows | gpu_chained | gpu_inlut | gpu_lut |
                                          # gpu_pad | gpu_absdiff | gpu_pool | gpu_silu | silu_fused | gpu_lerp |
                                          # gpu_copy | gpu_resize (impl blit) | gpu_maxpool
    engine: str                           # planner engine: cpu | gpu | gpu_batched
    impl: str                             # cpu | conv | lut | pad | absdiff | pool | maxpool | lerp | none (silu_fused)
    memory: str | None                    # unused since placements come from the cost model
    exact: bool
    recipe: str = ""
    layout_in: str = "nhwc"
    layout_out: str = "nhwc"
    err_est: float = 0.0
    cost: dict = field(default_factory=dict)     # cycles / seconds filled by the cost model
    measured: bool = True                         # False: some engine op has no profiled cost row (estimated cost)
    unit: str | None = None                       # L1: secondary engine unit of the board (None = primary);
                                                  # its name is <base name>@<unit> (unit_variant)


@dataclass
class StepInfo:
    index: int
    op: Op
    kind: str                             # conv | dw | fc | avgpool | maxpool | mul | add | reshape | table | pad |
                                          # quantize (float -> 8 bit) | dequantize | resize_nn | softmax | concat |
                                          # mean | slice | transpose | minmax | prelu | tconv |
                                          # mirror_pad | reduce_max | div | gather
    ins: list[str]                        # activation inputs
    out: str
    variants: list[VariantSpec]
    conv: ConvLowering | None = None
    table: np.ndarray | None = None
    notes: list[str] = field(default_factory=list)
    lut_in: str | None = None             # tensor the step's LUT variant reads (None = ins[0]); gpu_silu: x
    # bytes per engine output pixel of the step's LUT variant when the engine cannot write L8 (ESP32-P4: 2,
    # RGB565 with table[x] in the low byte, unpacked by the CPU after the list); 0 = the engine writes the L8 bytes
    lut_unpack: int = 0
    conv_g1: ConvLowering | None = None   # tables of the <v>_g1 conv variants (gamma_mode GAMMA1_MODE)
    lerp: object = None                   # gfxc.codegen.lerp.LerpPlan of the gpu_lerp variant (ESP32-P4 option B)
    conv_rows: tuple | None = None        # gpu_rows: (band A, band B, first input / output row of band B)
    # gpu_nband: band count n of the step's n-band variant (conv_n_bands), chosen by the cost model
    # (cost.nband_choose) or forced (GFXC_NBANDS=n); None until costed / when not offered
    nband: int | None = None
    nband_force: int | None = None        # GFXC_NBANDS=n / compile(nband=n): the forced band count (lower)
    # (N6 band fit, pipeline._n6_band_fit): the largest band count nband_choose may pick (None = no
    # cap); nband_lo = the smallest count of the step that beats two bands (set by nband_choose when offered)
    nband_cap: int | None = None
    nband_lo: int | None = None
    # LUT input as each inexact producer variant makes it {(producer step index, variant): [N, ...] array}
    # (pipeline.lut_calibration, a calibration subset); costs the palette-cache model per producer
    lut_producers: dict = field(default_factory=dict)
    lut_ref: object = None                # the LUT input from the CPU reference run ([N, ...], same subset)
    blit: object = None                   # gfxc.codegen.preproc.BlitPlan of the gpu_copy / gpu_resize variant
    mp_lim: tuple | None = None           # engine (max_w, max_h) the gpu_maxpool geometry was made for
    units: dict = field(default_factory=dict)    # L1: secondary unit -> this step as lowered for that unit's engine
    unit_engine: str | None = None        # L1: on a unit's step (units[u]), the engine it was lowered for (emit's
                                          # runtime backend, gfxc.codegen.emit.UNIT_RUNTIME); None = primary
    # cpu_conv1_ok: a depthwise step with one input channel and channel multiplier > 1 on a CMSIS-NN board
    # (dw_as_conv), whose CPU variant can run as the 1-input-channel conv it is (arm_convolve_wrapper_s8, OHWI
    # weights; gfxc.codegen.emit.cpu_call_desc). cpu_conv1: it does (the cost model's choice, cost.conv1_choice)
    cpu_conv1_ok: bool = False
    cpu_conv1: bool = False


G1 = "_g1"                                # variant-name suffix of the gamma = 1 conv twins


def base_variant(name: str) -> str:
    """Variant name without the gamma = 1 suffix: gpu_inlut_g1 -> gpu_inlut (structure, buffers, code shape)."""
    return name[:-len(G1)] if name.endswith(G1) else name


def is_g1(name: str) -> bool:
    return name.endswith(G1)


def step_for(s: StepInfo, name: str) -> StepInfo:
    """The step as variant `name` sees it: for a gamma = 1 twin a shallow copy whose conv is s.conv_g1 (notes, table
    and variants stay shared), else s itself."""
    if is_g1(name) and s.conv_g1 is not None:
        from dataclasses import replace
        return replace(s, conv=s.conv_g1)
    return s


COMBINE_RANK = {"u8sat": 0, "u8sat_act": 1, "s16": 2, "gen": 3, "scalar": 4}   # cheapest first


def g1_offer(L: ConvLowering, L1: ConvLowering) -> tuple[bool, str]:
    """(offer, note): offer the gamma = 1 twin when its tables differ from the default ones and it is cheaper by
    construction: lower total combine-mode rank (runtime cgrp_setup modes, cost.combine_modes), or the same rank
    with fewer MAC blits. A twin that is no cheaper could only add error, so it is not offered (keeps the MILP and
    the accuracy loop small)."""
    from .cost import combine_modes
    if np.array_equal(L.gmul, L1.gmul) and np.array_equal(L.bias, L1.bias) and np.array_equal(L.taps, L1.taps):
        return False, "gamma 1 tables equal the default (gamma_mode min already picks the ge1 gamma)"
    m0, m1 = combine_modes(L), combine_modes(L1)
    r0, r1 = sum(COMBINE_RANK[m] for m in m0), sum(COMBINE_RANK[m] for m in m1)
    cnt = lambda md: ", ".join(f"{k} x{md.count(k)}" for k in dict.fromkeys(md))
    what = f"combine {cnt(m0)} -> {cnt(m1)}, taps {len(L.taps)} -> {len(L1.taps)}"
    ok = r1 < r0 or (r1 == r0 and len(L1.taps) < len(L.taps))
    return ok, what


def step_kind(op: Op, g: Graph) -> str:
    x, y = g.t(op.inputs[0]), g.t(op.outputs[0])
    if op.type == "QUANTIZE" and x.dtype in BYTE_TYPES:  # 8-bit requantize: a byte table (reference-tabulated)
        return "table"
    if op.type == "QUANTIZE" and (x.dtype != "float32" or y.dtype not in BYTE_TYPES):
        raise CompileError(f"{op.name}: QUANTIZE {x.dtype} -> {y.dtype} has no CPU kernel")
    if op.type == "DEQUANTIZE" and (x.dtype not in BYTE_TYPES or y.dtype != "float32"):
        raise CompileError(f"{op.name}: DEQUANTIZE {x.dtype} -> {y.dtype} has no CPU kernel")
    if op.type in ("PAD", "RESIZE_NEAREST_NEIGHBOR") and (x.dtype not in BYTE_TYPES or len(x.shape) > 4):
        raise CompileError(f"{op.name}: {op.type} needs an 8-bit tensor of rank <= 4 (got {x.dtype} {x.shape})")
    if op.type in ("RESIZE_BILINEAR", "ABSDIFF", "BIQUAD") and (x.dtype not in BYTE_TYPES or y.dtype not in BYTE_TYPES
                                                                or len(x.shape) != 4):
        raise CompileError(f"{op.name}: {op.type} needs 8-bit NHWC tensors (got {x.dtype} {x.shape} -> {y.dtype})")
    if op.type == "COLOR_CONVERT":
        if x.dtype != "uint8" or x.shape[-1] != 3 or y.dtype not in BYTE_TYPES:
            raise CompileError(f"{op.name}: COLOR_CONVERT needs uint8 RGB888 input (got {x.dtype} {x.shape})")
        if op.attrs.get("rule", "bt601_q8") not in CCONV_WEIGHTS:
            raise CompileError(f"{op.name}: COLOR_CONVERT rule {op.attrs.get('rule')} has no CPU kernel weights")
    if op.type == "CONCATENATION":
        if all(g.t(n).is_const for n in op.inputs if n):     # constant inputs are copied from static
            raise CompileError(f"{op.name}: CONCATENATION of constants only has no CPU kernel")    # arrays (emit)
        if len(set(op.inputs)) != len(op.inputs):
            raise CompileError(f"{op.name}: CONCATENATION reads one tensor twice; not supported")
    if op.type == "RGB565_UNPACK" and (x.dtype != "uint16" or y.dtype != "uint8"):
        raise CompileError(f"{op.name}: RGB565_UNPACK needs uint16 -> uint8 (got {x.dtype} -> {y.dtype})")
    if op.type in MINMAX:                         # MINIMUM(x, scalar) is a unary table (importer attrs.bound)
        k = "table" if len(op.inputs) == 1 else "minmax"
    else:
        k = CPU_KINDS.get(op.type) or ("table" if ops.get(op.type).table is not None else None)
    if k is None:
        raise CompileError(f"layer '{op.name}' ({op.type}) has no CPU kernel in the code generator")
    if k not in ("quantize", "dequantize", "reshape", "cconv", "rgb565"):
        n_in = len(op.inputs) if k in N_INPUT_KINDS else 2 if k in TWO_INPUT_KINDS else 1
        bad = [f"'{n}' {g.t(n).dtype}" for n in [*op.inputs[:n_in], op.outputs[0]]
               if n and not g.t(n).is_const and g.t(n).dtype not in BYTE_TYPES]
        if bad:                                       # CMSIS-NN s8 kernels and 256-entry tables: 8-bit data only
            raise CompileError(f"layer '{op.name}' ({op.type}): data type {', '.join(bad)} is not supported; "
                               "gfxc compiles 8-bit (int8 / uint8) activations only")
    return k


SILU_LAYOUT = "silu_elided"       # layout_out of silu_fused; only gpu_silu (layout_in None) accepts it: no conversion
                                  # from it exists, so the planner cannot pair silu_fused with the CPU MUL


def silu_match(s: StepInfo, by_out: dict, g: Graph) -> tuple[StepInfo, str] | None:
    """(LOGISTIC step, x) if step s is MUL(x, LOGISTIC(x)) (either operand order) on int8 tensors of one shape, the
    MUL with its TFLite integer semantics (no engine-rule attr), else None."""
    op = s.op
    if op.type != "MUL" or op.attrs.get("rule") or len(s.ins) != 2 or len(op.inputs) != 2:
        return None
    y = g.t(s.out)
    for k in (0, 1):
        sig, x = s.ins[k], s.ins[1 - k]
        p = by_out.get(sig)
        if p is None or p.op.type != "LOGISTIC" or p.ins != [x]:
            continue
        if all(g.t(n).dtype == "int8" for n in (x, sig, s.out)) and g.t(x).shape == g.t(sig).shape == y.shape:
            return p, x
    return None


def silu_table(mul: Op, logistic: Op, x: str, g: Graph) -> np.ndarray:
    """256-entry byte table of SiLU = MUL(x, LOGISTIC(x)) indexed by the raw x byte: the composition of the two steps'
    own integer references on all 256 x values (LOGISTIC table of the graph's flavour, then the MUL requantisation
    with its fused clamp). Both steps are elementwise on the same x bytes, so y[k] = table[x[k]] reproduces the CPU
    two-step result bit for bit."""
    v = np.arange(256).astype(np.uint8).view(np.int8)
    sig = byte_table(logistic, g).view(np.int8)[v.view(np.uint8)]
    xs = [v if n == x else sig for n in mul.inputs]
    y = ops.get("MUL").ref(mul, g, xs)[0]
    return (np.asarray(y, np.int64) & 0xFF).astype(np.uint8)


def silu_proof(s: StepInfo, lg: StepInfo, g: Graph, board: Board) -> int:
    """Compile-time exactness proof of one pattern instance: all 256 int8 x values through the reference kernels
    (LOGISTIC, then MUL, the graph's flavour) vs the engine LUT pass with s.table on the bit-exact engine simulator
    (strict), exactly as gpu_silu runs. -> number of mismatching inputs (0 = proven bit-identical)."""
    from ..lower import engine_for
    from .simexec import lut_gpu
    from .. import sim
    x = s.lut_in
    v = np.arange(-128, 128, dtype=np.int8)
    sig = ops.get("LOGISTIC").ref(lg.op, g, [v])[0]
    ref = np.asarray(ops.get("MUL").ref(s.op, g, [v if n == x else sig for n in s.op.inputs])[0]).astype(np.int8)
    eng = engine_for(board, True)
    y = lut_gpu(s.table, v.reshape(1, 1, 32, 8), eng, sim.Trace(), unpack=s.lut_unpack).reshape(-1)
    return int((y != ref).sum())


def silu_pattern(steps: list[StepInfo], g: Graph, caps: dict, eng: str, board: Board, mode: str,
                 exact_silu: bool = True) -> None:
    """best-effort pattern "SiLU as one GPU LUT": MUL(x, LOGISTIC(x)) on one int8 tensor -> one engine LUT pass
    over x (silu_table). Not general fusion: only this pair, recognised on the graph. Two coupled variants:
      MUL       gpu_silu   one gfx_lut list over the x bytes (the gpu_lut machinery; table in s.table, read tensor
                           s.lut_in = x); layout_in None (no conversion on its edges), so it is also valid after a
                           LOGISTIC that runs normally (its output then simply goes unused)
      LOGISTIC  silu_fused no work and no output tensor; only offered when the MUL is its sole consumer and its
                           output is not a graph output. layout_out SILU_LAYOUT has no conversion to any other layout,
                           so the planner can only pick it together with gpu_silu (the elided tensor stays counted in
                           the planner's residency, a conservative over-count like a gpu_chained edge)
    Offered where the step's LOGISTIC LUT recipe is usable on the engine (L8 LUT: NEMA; not D/AVE). Exactness is a
    compile-time proof per instance (silu_proof: all 256 x values, reference kernels vs the simulated engine LUT):
    gpu_silu is exact=True only when it holds, else it is inexact and a plan using it goes through the accuracy check. silu_fused is exact=True (it changes no value itself; the oracle's inexact set is then {gpu_silu}).
    Mode: best-effort always offers the pattern; exact mode only for instances whose proof holds (on by
    default; the proof runs the graph's own reference flavour, cmsis-nn or plainc), unless exact_silu is off
    (compile(exact_silu=False), CLI --no-exact-silu)."""
    by_out = {s.out: s for s in steps}
    for s in steps:
        m = silu_match(s, by_out, g)
        if m is None:
            continue
        lg, x = m
        if not caps["lut_l8"]:
            s.notes.append(f"silu.lut: engine {eng} cannot write 8-bit pixels (runtime backend), CPU MUL only")
            continue
        if not any(v.name == "gpu_lut" for v in lg.variants):
            s.notes.append(f"silu.lut: {lg.op.name} has no usable engine LUT on this board, CPU MUL only")
            continue
        s.table, s.lut_in = silu_table(s.op, lg.op, x, g), x
        s.lut_unpack = caps.get("lut_unpack", 0)
        bad = silu_proof(s, lg, g, board)
        s.notes.append(f"silu.lut: exactness proof over 256 inputs: " +
                       ("bit-identical to LOGISTIC -> MUL" if not bad else f"{bad} inputs differ (inexact)"))
        if mode == "exact" and not (exact_silu and not bad):
            s.table, s.lut_in = None, None
            s.notes.append("silu.lut: exact mode " + ("with --no-exact-silu" if not exact_silu else
                                                       "and the proof fails (best-effort only)") + ": not offered")
            continue
        s.variants.append(VariantSpec("gpu_silu", "gpu", "lut", None, not bad, "silu.lut", None, "nhwc"))
        sig = lg.out
        if len(g.consumers(sig)) == 1 and sig not in g.outputs:
            lg.variants.append(VariantSpec("silu_fused", "gpu", "none", None, True, "silu.lut", "nhwc", SILU_LAYOUT))
        else:
            lg.notes.append(f"silu_fused not offered: {sig} has other readers (LOGISTIC still runs; MUL may use gpu_silu)")


# ---------------------------------------------------------------- several engines per board (L1)
# A schema-1 board (gfxc.board) has a primary engine (the Board itself) and secondary units (Board.unit(u)). Each
# unit is lowered on its own, exactly as a one-engine board (_lower_engine on the unit's view); its engine variants
# then join the primary step as <name>@<unit> with VariantSpec.unit = u, and the unit's own StepInfo (its conv
# tables, LUT, blit plan, ...) is kept in StepInfo.units[u]. Code that needs a variant's artifacts asks
# unit_step(s, name) for the (step, base name) pair the variant was made from, so every per-engine path (cost,
# simulator, emit) runs on the unit's step and view unchanged. Engine-specific layouts (acc, planes, ...) of a unit
# get the unit suffix, so a unit's intermediate layouts never feed another engine's variants without a conversion
# (cost.board_model adds the unit's acc -> nhwc conversions). Planner, MILP and timeline are unchanged: a unit
# variant is an ordinary engine variant with its own costs and powers; the engines run one after the other (one
# in-flight engine slot) under one shared engine power state (plan level L1). Units whose engine has no code
# generator backend yet (UNIT_BACKENDS) are not offered unless lower(units=True) forces them (planning studies,
# tests); a one-engine board has no units, so its lowering is _lower_engine itself.
UNIT_BACKENDS: frozenset = frozenset({"dma2d"})   # secondary engines emit + runtime support (the STM32N6
                                                  # DMA2D, gfxc.codegen.emit.UNIT_RUNTIME)
NHWC_LAYOUTS = ("nhwc",)                   # layouts every engine shares (no unit suffix)


def unit_variant(name: str, unit: str | None) -> str:
    return name if unit is None else f"{name}{UNIT_SEP}{unit}"


def split_unit(name: str) -> tuple[str, str | None]:
    """gpu_lut@dma2d -> ("gpu_lut", "dma2d"); a primary variant -> (name, None)."""
    b, sep, u = name.partition(UNIT_SEP)
    return (b, u) if sep else (name, None)


def unit_step(s: StepInfo, name: str) -> tuple[StepInfo, str]:
    """(the step the variant `name` was lowered on, its name there): (s.units[u], base) for a unit variant,
    (s, name) otherwise."""
    b, u = split_unit(name)
    return (s, name) if u is None else (s.units[u], b)


def unit_layout(layout: str | None, unit: str) -> str | None:
    return layout if layout is None or layout in NHWC_LAYOUTS else f"{layout}{UNIT_SEP}{unit}"


def unit_offer(board: Board, unit: str, units: bool | None) -> str:
    """'' if the secondary unit's variants are offered, else why not."""
    if units is False:
        return "engine units off (lower(units=False))"
    eng = board.unit(unit).engine
    if units is None and eng not in UNIT_BACKENDS:
        return f"engine {eng} has no code generator backend for a secondary unit yet (UNIT_BACKENDS)"
    return ""


def merge_unit(steps: list[StepInfo], usteps: list[StepInfo], unit: str, engine: str | None = None) -> None:
    """Add a secondary unit's engine variants to the primary steps (unit_variant names, unit layouts) and keep the
    unit's steps in StepInfo.units (engine: the unit's engine name, kept as StepInfo.unit_engine)."""
    from dataclasses import replace
    for s, us in zip(steps, usteps):
        assert s.index == us.index and s.op is us.op
        us.unit_engine = engine
        ev = [v for v in us.variants if v.engine != "cpu"]
        if not ev:
            continue
        s.units[unit] = us
        for v in ev:
            s.variants.append(replace(v, name=unit_variant(v.name, unit), unit=unit,
                                      layout_in=unit_layout(v.layout_in, unit),
                                      layout_out=unit_layout(v.layout_out, unit)))
        s.notes += [f"[{unit}] {n}" for n in us.notes if n not in s.notes]


def lower(g: Graph, board: Board, quality: str, batch: int = 1, exact_silu: bool = True,
          row_bands: bool | None = None, nband: bool | int | None = None, units: bool | None = None) -> list[StepInfo]:
    """Variants per step; their memory placements and per-memory costs come from the cost model.
    exact_silu: exact mode may use the SiLU LUT pattern where its per-instance proof holds (silu_pattern).
    row_bands: offer gpu_rows at batch 1 (None = env GFXC_ROW_BANDS, default on).
    nband: offer gpu_nband at batch 1 (None = env GFXC_NBANDS, default on; an int n forces n bands).
    units: secondary engine units of a multi-engine board (L1; None = those with a backend in UNIT_BACKENDS, True =
    all, False = none). A one-engine board has none: the result is _lower_engine's."""
    steps = _lower_engine(g, board, quality, batch, exact_silu, row_bands, nband)
    if board.engine != "ppa":                # CMSIS-NN CPU kernels (runtime/src/gfx_cpu_nn.c): every board but the
        for s in steps:                      # ESP32-P4 (ESP-NN, espnn_check)
            s.cpu_conv1_ok = dw_as_conv(s, g)
    for u in board.units:
        why = unit_offer(board, u, units)
        if why:
            if steps:
                steps[0].notes.append(f"engine unit {u} not offered: {why}")
            continue
        merge_unit(steps, _lower_engine(g, board.unit(u), quality, batch, exact_silu, row_bands, nband), u,
                   board.unit(u).engine)
    return steps


def _lower_engine(g: Graph, board: Board, quality: str, batch: int = 1, exact_silu: bool = True,
                  row_bands: bool | None = None, nband: bool | int | None = None) -> list[StepInfo]:
    """lower() for one engine: the board's primary engine, or a secondary unit's view (Board.unit)."""
    rows_on = row_bands_enabled(row_bands)
    nb_on = nband_setting(nband)
    prepare(g)
    eng = board.engine
    if eng not in ENGINE_RULE:
        raise CompileError(f"no code generator backend for engine {eng}")
    rule, caps = ENGINE_RULE[eng], ENGINE_CAPS[eng]
    lim = engine_limits(board)
    from ..quality import canon_quality
    mode = canon_quality(quality)
    reports = legality.check(g, board)
    if not g.inputs or not g.outputs:
        raise CompileError("graph needs at least one input and one output")
    steps = []
    for rep, op in zip(reports, g.ops):
        kind = step_kind(op, g)
        ins = [n for n in op.inputs if n and not g.t(n).is_const]
        info = StepInfo(rep.index, op, kind, ins, op.outputs[0], [])
        info.variants.append(VariantSpec("cpu", "cpu", "cpu", None, True))
        usable = {v.recipe: v for v in rep.usable(mode)}
        for rname, optype in CONV_RECIPES.items():
            if rname in usable and op.type == optype:
                try:
                    info.conv = lower_conv(op, g, rule)
                except CompileError as e:
                    info.notes.append(f"{rname} not emitted: {e}")
                    continue
                if info.conv.kw != info.conv.k:       # rectangular kernel (runtime gfx_conv_t.kw)
                    L_ = info.conv
                    tr = len(g.t(op.inputs[0]).shape) == 4 and g.t(op.inputs[0]).shape[1] != L_.h
                    info.notes.append(f"{rname}: {L_.k}x{L_.kw} kernel" +
                                      (f"; 1-D layer run along the row ({L_.kw}x1 kernel on {L_.w}x1 input as "
                                       f"1x{L_.kw} on 1x{L_.w})" if tr else ""))
                ex = usable[rname].exactness == "exact"
                info.variants.append(VariantSpec("gpu", "gpu", "conv", None, ex, rname, "nhwc", "acc"))
                if batch >= 2 and batch % 2 == 0:
                    info.variants.append(VariantSpec("gpu_batched", "gpu_batched", "conv", None, ex, rname,
                                                     "nhwc", "acc_b"))
                if batch == 1 and rows_on:            # two row bands, pack/combine overlapped
                    info.conv_rows = conv_row_bands(info.conv)
                    if info.conv_rows is not None:
                        info.variants.append(VariantSpec("gpu_rows", "gpu_batched", "conv", None, ex, rname,
                                                         "nhwc", "acc_b"))
                    else:
                        info.notes.append(f"gpu_rows not offered: {info.conv.ho} output rows / top padding "
                                          f"{info.conv.pad_t} (no two row bands)")
                if batch == 1 and nb_on:              # n row bands (n by the cost model, NBAND_MIN..MAX)
                    nmin = 2 if nb_on > 0 else NBAND_MIN     # forced n: clipped to the step's rows (nband_choose)
                    if any(conv_n_bands(info.conv, n) for n in range(nmin, (nb_on if nb_on > 0 else NBAND_MAX) + 1)):
                        info.nband_force = nb_on if nb_on > 0 else None
                        info.variants.append(VariantSpec("gpu_nband", "gpu_batched", "conv", None, ex, rname,
                                                         "nhwc", "acc_b"))
                    else:
                        info.notes.append(f"gpu_nband not offered: {info.conv.ho} output rows (no "
                                          f"{nmin} row bands)")
                if info.conv.cin == 1:                  # engine input pack (MNIST CNN gap: hand MNIST CNN list A)
                    why = "engine cannot LUT into RGBA (runtime backend)" if not caps["lut_rgba"] else \
                        inlut_geometry(info.conv, board)
                    if why:
                        info.notes.append(f"gpu_inlut not emitted: {why}")
                    else:
                        info.variants.append(VariantSpec("gpu_inlut", "gpu", "conv", None, ex, rname, "nhwc", "acc"))
        tname = f"{op.type.lower()}.lut"
        if kind == "table" and tname in usable:
            info.table = byte_table(op, g)
            if caps["lut_l8"]:
                info.variants.append(VariantSpec("gpu_lut", "gpu", "lut", None,
                                                 usable[tname].exactness == "exact", tname))
                info.lut_unpack = caps.get("lut_unpack", 0)
            else:
                info.notes.append(f"{tname}: engine {eng} cannot write 8-bit pixels (runtime backend), CPU only")
        if kind == "pad" and "pad.fill_copy" in usable and isinstance(caps.get("blit"), tuple) and "pad" in caps["blit"]:
            from . import preproc                # (STM32N6 DMA2D): border fills + interior copy as engine blits
            bp, why = preproc.plan_for(op, g, eng, mode)
            if bp is None:
                info.notes.append(f"pad.fill_copy not emitted: {why}")
            else:
                info.blit = bp
                info.notes.append(f"{bp.variant} ({bp.recipe}): {bp.note}")
                info.variants.append(VariantSpec(bp.variant, "gpu", "blit", None,
                                                 bp.exact and usable["pad.fill_copy"].exactness == "exact", bp.recipe))
        elif kind == "pad" and "pad.fill_copy" in usable:
            pv, why = gpu_pad_geometry(op, g)
            if not caps["l8_write"]:
                info.notes.append(f"pad.fill_copy: engine {eng} cannot write 8-bit pixels (runtime backend), CPU only")
            elif pv is None:
                info.notes.append(f"pad.fill_copy not emitted: {why}")
            else:
                info.variants.append(VariantSpec("gpu_pad", "gpu", "pad", None,
                                                 usable["pad.fill_copy"].exactness == "exact", "pad.fill_copy"))
        if kind == "absdiff" and "absdiff.satsub" in usable:
            from .cost import gpu_rows_measured
            nb = g.t(op.outputs[0]).size * batch
            measured, why = gpu_rows_measured(board.name, "absdiff")
            if rgba_view(nb) is None:
                info.notes.append(f"absdiff.satsub not emitted: {nb} bytes per frame not a multiple of 8 (RGBA view)")
            elif not measured and mode == "exact":
                info.notes.append(f"absdiff.satsub (gpu_absdiff): unmeasured ({why}); kept out of exact mode")
            else:
                v = VariantSpec("gpu_absdiff", "gpu", "absdiff", None, usable["absdiff.satsub"].exactness == "exact",
                                "absdiff.satsub")
                v.measured = measured
                if not measured:
                    info.notes.append(f"absdiff.satsub (gpu_absdiff): unmeasured ({why}); estimated cost")
                info.variants.append(v)
        bk = caps.get("blit", True)               # True: every blit kind; a tuple: those step kinds (dma2d)
        if kind in ("slice", "resize_nn", "resize_bl", "cconv", "rgb565") and (bk is True or kind in bk):
            from . import preproc
            bp, why = preproc.plan_for(op, g, eng, mode, board.value("caps.format.rgb24_read") is False)
            if bp is None:
                info.notes.append(f"engine {kind} not offered: {why}")
            elif mode == "exact" and not bp.exact:
                info.notes.append(f"{bp.variant} ({bp.recipe}) best-effort only: {bp.note}")
            else:
                info.blit = bp
                info.notes.append(f"{bp.variant} ({bp.recipe}): {bp.note}")
                info.variants.append(VariantSpec(bp.variant, "gpu", "blit", None, bp.exact, bp.recipe))
        p4 = next((r for r in POOL4_RECIPES if r in usable), None)
        if kind == "avgpool" and p4:            # MNIST CNN gap (NEMA); D/AVE: hand MNIST CNN pools on the engine
            geo, why = gpu_pool_geometry(op, g, batch)
            if not caps["resample_bl2"]:
                info.notes.append(f"{p4}: engine {eng} has no 2:1 bilinear resample (runtime backend)")
            elif geo is None:
                info.notes.append(f"{p4} (gpu_pool) not emitted: {why}")
            else:
                info.variants.append(VariantSpec("gpu_pool", "gpu", "pool", None, usable[p4].exactness == "exact", p4))
        if kind == "maxpool" and MAXPOOL_RECIPE in usable:   # exact max pool on phase planes
            geo, why = gpu_maxpool_geometry(op, g, batch, lim)
            if geo is not None and not maxpool_schedule(geo):
                geo, why = None, f"{geo['kh']}x{geo['kw']} window: no engine work (a CPU subsample)"
            if geo is None:
                info.notes.append(f"{MAXPOOL_RECIPE} (gpu_maxpool) not emitted: {why}")
            else:
                info.mp_lim = lim[:2]
                info.variants.append(VariantSpec("gpu_maxpool", "gpu", "maxpool", None,
                                                 usable[MAXPOOL_RECIPE].exactness == "exact", MAXPOOL_RECIPE))
                info.notes.append(f"gpu_maxpool ({MAXPOOL_RECIPE}): {geo['nphy']}x{geo['nphx']} phase planes "
                                  f"{geo['Hp']}x{geo['Wp']} per block, {len(maxpool_schedule(geo))} in-place max "
                                  "steps (sat-sub + add each); CPU pack / unpack")
        lr = LERP_RECIPES.get(op.type)
        if lr not in usable and LERP_RECIPES_ALT.get(op.type) in usable:      # the same chains, DMA2D blend rule
            lr = LERP_RECIPES_ALT[op.type]
        if lr in usable and caps.get("lerp_chain"):                       # ESP32-P4 option B
            from . import lerp as LP
            why = "batch > 1 (one sample per lerp list)" if batch != 1 else LP.why_not(op, g)
            if not why:
                lp = LP.plan(op, g)
                lp.rule = board.value("caps.blend.lerp.rule") or lp.rule   # PPA ppa_srcover, DMA2D lerp_floor255
                if lp.qh * len(lp.planes) > PPA_MAX_WH or lp.ho * lp.n_acc > PPA_MAX_WH or lp.qw > PPA_MAX_WH:
                    why = f"stacked planes / accumulators exceed {PPA_MAX_WH} rows"
            if why:
                info.notes.append(f"{lr} (gpu_lerp) not emitted: {why}")
            else:
                info.lerp = lp
                info.variants.append(VariantSpec("gpu_lerp", "gpu", "lerp", None, False, lr))
        p3 = next((r for r in POOL3_RECIPES if r in usable), None)
        if kind == "avgpool" and p3 and caps.get("pool_c3"):               # ESP32-P4 SRM 0.5
            geo, why = gpu_pool3_geometry(op, g, batch)
            if geo is None:
                info.notes.append(f"{p3} (gpu_pool) not emitted: {why}")
            else:
                info.variants.append(VariantSpec("gpu_pool", "gpu", "pool", None, usable[p3].exactness == "exact", p3))
        if kind == "table" and info.table is None:
            info.table = byte_table(op, g)
        # engine surface limits: a GPU variant whose surfaces the board's engine cannot take is not offered
        keep = []
        for v in info.variants:
            why = limit_check(info, v, g, batch, lim) if v.engine != "cpu" else ""
            if why:
                info.notes.append(f"{v.name} ({v.recipe}) not emitted: {why} ({lim[3]})")
            else:
                keep.append(v)
        info.variants = keep
        steps.append(info)
    if eng == "ppa":                         # ESP32-P4 CPU kernels: ESP-NN with a static scratch (M24)
        espnn_check(steps, g)
    silu_pattern(steps, g, caps, eng, board, mode, exact_silu)
    # a GPU conv whose only activation input comes straight from another GPU-capable conv (sole consumer)
    # that runs immediately before it: the producer's combine writes the planes of the NEXT step (emit:
    # gfx_conv_combine_into). F6: with a step in between the planes were never written and the generated C did
    # not compile (forced [gpu, cpu, gpu_chained]); not offered there.
    by_out = {s.out: (k, s) for k, s in enumerate(steps)}
    for k, s in enumerate(steps):
        if s.conv is None or len(s.ins) != 1:
            continue
        kp, p = by_out.get(s.ins[0], (None, None))
        if p is not None and kp == k - 1 and p.conv is not None and len(g.consumers(s.ins[0])) == 1 \
                and s.ins[0] not in g.outputs and (p.conv.ho, p.conv.wo) == (s.conv.h, s.conv.w) \
                and any(v.name == "gpu" for v in s.variants) and any(v.impl == "conv" for v in p.variants):
            base = next(v for v in s.variants if v.name == "gpu")
            s.variants.append(VariantSpec("gpu_chained", "gpu", "conv", None, base.exact, base.recipe,
                                          "planes", "acc"))
    if mode == "bounded":
        g1_twins(steps, g, rule)
    return steps


def g1_twins(steps: list[StepInfo], g: Graph, rule: int) -> None:
    """a gamma = 1 twin <v>_g1 of every conv variant of a step whose gamma = 1 tables are cheaper (g1_offer).
    Same engine, layouts and memories as the base variant; never exact by construction claim beyond the recipe's
    class (the per-variant simulator check marks it inexact when its values differ)."""
    from ..lower import GAMMA1_MODE
    for s in steps:
        if s.conv is None:
            continue
        base = [v for v in s.variants if v.impl == "conv"]
        if not base:
            continue
        L1 = lower_conv(s.op, g, rule, GAMMA1_MODE)
        ok, what = g1_offer(s.conv, L1)
        if not ok:
            s.notes.append(f"gamma 1 twin not offered: {what}")
            continue
        s.conv_g1 = L1
        s.notes.append(f"gamma 1 twin: {what}")
        for v in base:
            s.variants.append(VariantSpec(v.name + G1, v.engine, v.impl, None, v.exact, v.recipe, v.layout_in,
                                          v.layout_out))
