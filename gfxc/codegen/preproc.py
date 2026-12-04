"""engine variants for camera pre-processing (crop, resize) as plain engine blits.

A pre-processing step that only moves or resamples pixels becomes one recorded command list of blits over the step's
own tensors (variant impl "blit"; no CPU pack / unpack, no scratch buffers):

  STRIDED_SLICE (unit strides, whole channel axis)  -> gpu_copy    one gfx_copy of the crop rectangle per sample
  RESIZE_NEAREST_NEIGHBOR                            -> gpu_resize  one point-sampled gfx_resample (any ratio) or an
                                                                    exact r:1 gfx_decimate per sample
  RESIZE_BILINEAR                                    -> gpu_resize  one bilinear gfx_resample per sample

Views. A sample's NHWC bytes are one engine image whose pixel is F bytes: F = C when the engine has a C-byte format
(L8 = 1, PPA RGB888 = 3, RGBA8888 = 4), so every engine pixel is one tensor pixel (needed for resampling); a crop may
also view the bytes with any F that divides the byte geometry (it only moves bytes): RGBA8888 where the row bytes,
offsets and strides allow it (4x fewer pixels), else L8 in column strips of at most GPU_L8_MAX_W bytes.

Exactness is decided per instance, never by class alone:
  copy      a byte move; exact on every engine (NEMA copy measured PROTO:16-17 /; D/AVE copy;
            PPA BLEND bypass, documented TRM p.2265 and run bit-exactly in every board MNIST CNN plan's chain-start copies).
  nearest   pure data movement, so exact iff the engine's sample index equals the reference's on every output row and
            column (index maps compared here, no data needed): NEMA rect_fit point sampling
            floor((k + 0.5) * in / out) (measured at non-integer ratios, rect_fit texel edges exact);
            NEMA r:1 decimation any phase; D/AVE r:1 decimation at the measured phases only.
  bilinear  exact only where the engine's rule equals the reference's arithmetic at every output: PPA SRM 0.5 =
            (a+b+c+d+2)>>2 (box2_rnd) equals TFLite's uint8 RESIZE_BILINEAR at 2:1 with half-pixel centres
            (every axis weight 512/1024 at taps 2k, 2k+1: (2^18 s + 2^19) >> 20 = (s+2)>>2; float kernel: s/4 + 0.5
            truncated, exact in float32). NEMA ((7a+9b)>>4 at 2:1) and D/AVE (floor means) differ:
            best-effort; other ratios use the simulator's unmeasured model (best-effort only, strict mode refuses).

PAD on the DMA2D (STM32N6 unit; the NEMA gpu_pad is lower.gpu_pad_geometry's L8 list): the DMA2D has no 1-byte
output, so a spatial PAD of an 8-bit NHWC tensor views each sample's bytes as F-byte engine pixels, ARGB8888
words (F = 4) where the input row bytes, output row bytes and left-padding bytes are multiples of 4, else RGB888 (F = 3)
where they are multiples of 3, else not offered: R2M fills of the pad byte over the border rectangles (top and bottom
bands over the whole output row, left and right strips beside the interior rows; every engine pixel's bytes are the pad
byte, so the lane order does not matter) and one M2M copy of the input rows into the interior. Fills and copies are
byte moves, exact on the board (R2M / M2M).

RGB888 on the D/AVE: the engine has no 3-byte pixel format (RGB888 textures read 32-bit words), so
a 3-channel uint8 resize runs as CPU expand -> engine resample of RGBX words -> CPU drop: gfx_rgb_to_rgbx_cpu writes
the input as ARGB8888 words (bytes R, G, B, 0xFF) into the step's scratch g<i>_rgbx (pitch rounded up to 8 bytes),
the list resamples them into g<i>_cvt (bilinear per lane, nearest by index proof) and gfx_rgbx_to_rgb_cpu
keeps bytes 0..2 of every word. Expand and drop are byte moves (exact); the engine lanes are independent, so the
three colour lanes see exactly the L8 filter. Plan fields pre / post name the CPU steps.
The STM32N6 GPU2D takes the same path: its NEMA core reads RGB24 sources wrong (
caps.format.rgb24_read false), so a 3-channel uint8 resize resamples RGBX words as RGBA8888 (the NEMA filter, lanes
independent, rect_fit point sampling for nearest) between the same CPU expand and drop. Vendor practice is the
same shape: ST's GPU2D NN-input resize keeps 24 bpp off the GPU2D (RGBA8888 in the middle, GFXMMU packing or DMA2D PFC
for the 3-byte side; x-cube-n6-ai-visual-object-tracking app.c).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import rules as R
from ..ir import Graph, Op

FMT_C = {1: "GFX_L8", 2: "GFX_RGB565", 3: "GFX_RGB888", 4: "GFX_RGBA8888"}
# engine pixel bytes -> simulator (source, destination) formats; D/AVE L8 = I8 texture (no CLUT) -> A8 framebuffer
SIM_FMT = {"nema_pico": {1: ("L8", "L8"), 3: ("RGB24", "RGB24"), 4: ("RGBA8888", "RGBA8888")},
           "dave2d": {1: ("I8", "A8"), 4: ("ARGB8888", "ARGB8888")},
           "ppa": {3: ("RGB888", "RGB888"), 4: ("ARGB8888", "ARGB8888")},
           "dma2d": {3: ("RGB888", "RGB888"), 4: ("ARGB8888", "ARGB8888")}}     # STM32N6 DMA2D unit
DAVE_MAX_PITCH = 2048       # D/AVE texture pitch (texels) limit for fractional v steps (pitch mod 2048)
L8_MAX_W = 1024             # GPU_L8_MAX_W (lower.py): widest L8 view emitted
RGBA_STRIDE_ALIGN = 8       # NEMA / D/AVE RGBA row strides: multiples of 8 bytes (gfx_hal.h memory rules)
# engines whose bilinear filter at any ratio has a measured simulator rule and host emulation (micro-tests)
BILINEAR_ANY_RATIO: set[str] = {"nema_pico"}        # (D/AVE: explicit mappings, PPA: k/16 scales)


@dataclass(frozen=True)
class View:
    """A gfx_buf_t over one sample's tensor bytes (base = tensor + b * sample bytes) and its view rectangle."""
    bw: int
    bh: int
    stride: int            # bytes per row
    x: int = 0
    y: int = 0
    w: int = 0
    h: int = 0


@dataclass(frozen=True)
class Blit:
    op: str                # copy | resample | decimate | resample_map (D/AVE explicit 16.16 mapping) | fill (s None)
    fmt: int               # bytes per engine pixel: 1 L8, 3 RGB888, 4 RGBA8888
    s: View
    d: View
    filter: int = 0        # resample: 0 nearest (point), 1 bilinear
    r: int = 0             # decimate ratio and phase
    px: int = 0
    py: int = 0
    map: tuple = ()        # resample_map: (u0, v0, stepx, stepy) 16.16, relative to the source view origin
    dfmt: int = 0          # destination bytes per pixel when the blit converts formats (0 = fmt)
    rbs: bool = False      # DMA2D output red / blue swap (OPFCCR.RBS; gfx_copy_rb): RGB565 -> R, G, B bytes
    value: int = 0         # fill: the byte every destination byte gets (gfx_fill value = byte x 0x01010101; pad)


@dataclass
class BlitPlan:
    variant: str                          # gpu_copy | gpu_resize | gpu_convert | gpu_pad (DMA2D)
    recipe: str
    blits: list[Blit]                     # per sample
    exact: bool
    note: str                             # how exactness was decided (shown in the step notes)
    engine: str = ""                      # board engine the plan is for (set by plan_for)
    # CPU step after the list. "bgra_rgb": the blits write D/AVE ARGB8888 pixels (bytes B, G, R, A) into the
    # step's scratch g<i>_cvt (the blits' destination view), gfx_bgra_to_rgb_cpu then writes the RGB888 output
    post: str = ""
    # CPU step before the list. "rgb_rgbx" (D/AVE 3-channel resize): gfx_rgb_to_rgbx_cpu writes the RGB888
    # input as RGBX words (R, G, B, 0xFF) into the step's scratch g<i>_rgbx, the blits' source allocation; post is then
    # "rgbx_rgb" (gfx_rgbx_to_rgb_cpu: bytes 0..2 of every destination word, same order)
    pre: str = ""

    def surfaces(self, eng: str = "") -> list[tuple[str, int, int]]:
        """Engine surfaces for lower.limit_check: views, allocations ('alloc ...': checked on "alloc" engines) and,
        on the D/AVE (binds the allocation width, lower.RUNTIME_LIMITS), the allocation widths."""
        out = []
        for b in self.blits:
            if b.s is None:                    # fill: destination only
                out += [(f"{b.op} destination view", b.d.w, b.d.h), (f"alloc {b.op} destination", b.d.bw, b.d.bh)]
                continue
            out += [(f"{b.op} source view", b.s.w, b.s.h), (f"{b.op} destination view", b.d.w, b.d.h),
                    (f"alloc {b.op} source", b.s.bw, b.s.bh), (f"alloc {b.op} destination", b.d.bw, b.d.bh)]
            if eng == "dave2d":
                out += [(f"{b.op} source allocation width", b.s.bw, 1), (f"{b.op} destination allocation width",
                                                                        b.d.bw, 1)]
        return out


def _strips(total: int, cap: int) -> list[tuple[int, int]]:
    return [(o, min(cap, total - o)) for o in range(0, total, cap)]


# ---------------------------------------------------------------- crop (STRIDED_SLICE)
def crop_geometry(op: Op, g: Graph) -> tuple[tuple | None, str]:
    """(H, W, C, top, left, h, w) of a unit-stride spatial crop of an 8-bit NHWC tensor, or (None, why)."""
    x, y = g.t(op.inputs[0]), g.t(op.outputs[0])
    if len(x.shape) != 4 or x.dtype not in ("int8", "uint8") or y.dtype != x.dtype:
        return None, f"needs an 8-bit NHWC tensor (got {x.dtype} {x.shape})"
    a = op.attrs
    b, n, st = list(a["begin"]), list(a["size"]), list(a["stride"])
    if any(int(v) != 1 for v in st[1:]):
        return None, f"strides {st} (only unit strides are a copy)"
    _, H, W, C = x.shape
    if int(b[3]) != 0 or int(n[3]) != C:
        return None, "channel slice (only spatial crops: the whole channel axis)"
    return (H, W, C, int(b[1]), int(b[2]), int(n[1]), int(n[2])), ""


def crop_plan(op: Op, g: Graph, eng: str, no_rgb24: bool = False) -> tuple[BlitPlan | None, str]:
    geo, why = crop_geometry(op, g)
    if geo is None:
        return None, why
    H, W, C, top, left, h, w = geo
    sb, db, off = W * C, w * C, left * C               # source row bytes, crop row bytes, byte offset in the row
    blits = []
    rgba_ok = all(v % 4 == 0 for v in (sb, db, off)) and sb % RGBA_STRIDE_ALIGN == 0 and db % RGBA_STRIDE_ALIGN == 0
    if eng == "dma2d":
        # STM32N6 DMA2D: M2M copy of one layer, explicit line offsets, any start offset (gfx_d2d.h view
        # rules): ARGB8888 words where the row bytes and the offset are multiples of 4 (4-byte aligned addresses,
        #), else RGB888 pixels of 3 bytes; an M2M copy without conversion is a byte move (copies exact)
        F = 4 if all(v % 4 == 0 for v in (sb, db, off)) else 3 if all(v % 3 == 0 for v in (sb, db, off)) else None
        if F is None:
            return None, (f"DMA2D needs 4-byte words or 3-byte RGB888 pixels over the row bytes (row {sb} B, crop {db} B, "
                          f"offset {off} B); no 1-byte output")
        blits.append(Blit("copy", F, View(sb // F, H, sb, off // F, top, db // F, h), View(db // F, h, db, 0, 0, db // F, h)))
    elif eng == "ppa":
        # 2D-DMA pictures have implicit strides (stride = width * bytes per pixel): pixel = C bytes (RGB888) or a
        # 4-byte ARGB word view of the bytes
        F = 3 if C == 3 else 4 if all(v % 4 == 0 for v in (sb, db, off)) else None
        if F is None:
            return None, f"PPA needs RGB888 pixels or 4-byte aligned row bytes (row {sb} B, crop {db} B, offset {off} B)"
        blits.append(Blit("copy", F, View(sb // F, H, sb, off // F, top, db // F, h), View(db // F, h, db, 0, 0, db // F, h)))
    elif rgba_ok:                                        # NEMA / D/AVE: RGBA8888 words (4x fewer engine pixels)
        blits.append(Blit("copy", 4, View(sb // 4, H, sb, off // 4, top, db // 4, h), View(db // 4, h, db, 0, 0, db // 4, h)))
    elif eng == "nema_pico" and C == 3 and w <= L8_MAX_W and not no_rgb24:   # NEMA RGB24 pixels
        blits.append(Blit("copy", 3, View(W, H, sb, left, top, w, h), View(w, h, db, 0, 0, w, h)))
    elif eng == "nema_pico":                             # L8 bytes in column strips
        for o, sw in _strips(db, L8_MAX_W):
            blits.append(Blit("copy", 1, View(sb, H, sb, off + o, top, sw, h), View(db, h, db, o, 0, sw, h)))
    elif sb <= DAVE_MAX_PITCH:                           # D/AVE L8: I8 texture -> A8 framebuffer, whole
        blits.append(Blit("copy", 1, View(sb, H, sb, off, top, db, h), View(db, h, db, 0, 0, db, h)))   # allocation
    else:                                                # bound: <= 2048 bytes wide
        return None, (f"D/AVE L8 view {sb} B wide exceeds the {DAVE_MAX_PITCH}-pixel surface, and the row bytes / offset "
                      f"({sb} / {db} / {off}) do not allow RGBA words")
    return BlitPlan("gpu_copy", "strided_slice.copy", blits, True,
                    f"crop {h}x{w}x{C} at ({top}, {left}) as {len(blits)} {FMT_C[blits[0].fmt]} engine copies: "
                    "a byte move, exact"), ""


# ---------------------------------------------------------------- pad (DMA2D)
def pad_plan(op: Op, g: Graph, eng: str) -> tuple[BlitPlan | None, str]:
    """PAD (pad.fill_copy) as DMA2D blits per sample (module docstring): R2M fills of the border rectangles, one M2M
    copy of the input rows into the interior. Spatial padding of an 8-bit tensor only; (None, why) otherwise."""
    from .lower import pad_view
    if eng != "dma2d":
        return None, f"{op.type}: no blit plan on {eng} (the NEMA PAD is gpu_pad on L8 views)"
    x, y = g.t(op.inputs[0]), g.t(op.outputs[0])
    if x.dtype not in ("int8", "uint8") or y.dtype != x.dtype or len(x.shape) > 4:
        return None, f"needs an 8-bit tensor of rank <= 4 (got {x.dtype} {x.shape})"
    pads = op.attrs["paddings"]
    if tuple(int(v) for v in pads[0]) != (0, 0):
        return None, "batch padding"
    h, w, c, pt, pb, pl, pr, c0, c1 = pad_view(x.shape, pads)
    if c0 or c1:
        return None, "channel padding"
    if not any((pt, pb, pl, pr)):
        return None, "no padding (CPU copy)"
    ib, ob, off = w * c, (w + pl + pr) * c, pl * c          # input / output row bytes, interior offset in the row
    F = 4 if all(v % 4 == 0 for v in (ib, ob, off)) else 3 if all(v % 3 == 0 for v in (ib, ob, off)) else None
    if F is None:
        return None, (f"DMA2D needs 4-byte words or 3-byte RGB888 pixels over the row bytes (input row {ib} B, output "
                      f"row {ob} B, left pad {off} B); no 1-byte output")
    val = int(op.attrs.get("value", y.quant.zp if y.quant is not None else 0)) & 0xFF
    oh, OW, IW = h + pt + pb, ob // F, ib // F
    D = lambda x0, y0, w0, h0: View(OW, oh, ob, x0, y0, w0, h0)     # noqa: E731  (the output sample)
    blits = [Blit("fill", F, None, D(0, 0, OW, pt), value=val)] if pt else []
    if pb:
        blits.append(Blit("fill", F, None, D(0, pt + h, OW, pb), value=val))
    if pl:
        blits.append(Blit("fill", F, None, D(0, pt, off // F, h), value=val))
    if pr:
        blits.append(Blit("fill", F, None, D(off // F + IW, pt, pr * c // F, h), value=val))
    blits.append(Blit("copy", F, View(IW, h, ib, 0, 0, IW, h), D(off // F, pt, IW, h)))
    nf = len(blits) - 1
    return BlitPlan("gpu_pad", "pad.fill_copy", blits, True,
                    f"pad {h}x{w}x{c} by ({pt}, {pb}, {pl}, {pr}) as {nf} {FMT_C[F]} R2M fill(s) of 0x{val:02x} + one "
                    "M2M copy per sample: byte moves, exact"), ""


# ---------------------------------------------------------------- resize
def nn_ref_index(op: Op, g: Graph) -> tuple[np.ndarray, np.ndarray]:
    from ..ops.image import _nn_index
    x, y = g.t(op.inputs[0]), g.t(op.outputs[0])
    a = op.attrs
    al, hp = bool(a.get("align_corners", False)), bool(a.get("half_pixel_centers", False))
    return _nn_index(y.shape[1], x.shape[1], al, hp), _nn_index(y.shape[2], x.shape[2], al, hp)


def point_index(n_out: int, n_in: int) -> np.ndarray:
    """NEMA rect_fit point sample of a whole n_in view into n_out: floor((k + 0.5) * n_in / n_out), integer
    arithmetic (exact rational)."""
    k = np.arange(n_out, dtype=np.int64)
    return ((2 * k + 1) * n_in) // (2 * n_out)


def bilinear_box2_exact(op: Op, g: Graph) -> tuple[bool, str]:
    """True iff the reference RESIZE_BILINEAR at this geometry equals the PPA SRM rule on every output and every uint8
    input: r = 2 (scale 0.5, (a+b+c+d+2)>>2 of rows / cols 2k, 2k+1) or r = 4 (scale 0.25, the same of the
    middle taps 4k+1, 4k+2, micro-test). Proof on the reference's own weights: every tap pair r k + r/2 - 1,
    r k + r/2 at weight 512/1024."""
    from ..ops.image import _interp10, _scale10, resize_float_axis
    x, y = g.t(op.inputs[0]), g.t(op.outputs[0])
    _, H, W, C = x.shape
    _, ho, wo, _ = y.shape
    a = op.attrs
    al, hp = bool(a.get("align_corners", False)), bool(a.get("half_pixel_centers", False))
    if x.dtype != "uint8" or y.dtype != "uint8":
        return False, "uint8 only (int8 rounds half away from zero; the engine works on bytes)"
    r = next((k for k in (2, 4) if (H, W) == (k * ho, k * wo)), None)
    if r is None:
        return False, f"not 2:1 or 4:1 ({H}x{W} -> {ho}x{wo})"
    m = r // 2 - 1
    if a.get("kernel") == "float":
        for n, sz in ((ho, H), (wo, W)):
            lo, hi, fr = resize_float_axis(n, sz, al, hp)
            if not (np.array_equal(lo, r * np.arange(n) + m) and np.array_equal(hi, lo + 1) and np.all(fr == 0.5)):
                return False, f"float kernel taps are not {r}k+{m}, {r}k+{m + 1} at weight 0.5"
        return True, f"{r}:1 float kernel: weights 0.25 each, s / 4 + 0.5 truncated = (s + 2) >> 2 (exact in float32)"
    for n, sz in ((ho, H), (wo, W)):
        sv, lo, hi = _interp10(n, _scale10(sz, n, al), hp, sz)
        if not (np.array_equal(lo, r * np.arange(n) + m) and np.array_equal(hi, lo + 1)
                and np.all(sv - 1024 * lo == 512)):
            return False, (f"reference taps are not {r}k+{m}, {r}k+{m + 1} at weight 512/1024 "
                           "(needs half_pixel_centers)")
    return True, f"{r}:1 integer kernel: every weight 2^18, (2^18 s + 2^19) >> 20 = (s + 2) >> 2 for s >= 0"


def dave_point_index(n_out: int, u0: int, step: int, n_in: int) -> np.ndarray:
    """D/AVE point sample index: clamp(floor((u0 + k step) / 65536), 0, n_in - 1)."""
    return np.clip((u0 + step * np.arange(n_out, dtype=np.int64)) >> 16, 0, n_in - 1)


def dave_nearest_map(ref: np.ndarray, n_in: int, hp: bool) -> tuple[int, int] | None:
    """(u0, step) 16.16 whose D/AVE point index equals the reference index `ref` at every output, or None: steps
    ceil / floor(65536 in / out), starts within 256 / 65536 of the exact one (as the micro-test's nearest_mapping)."""
    n_out = len(ref)
    ex_step = n_in * 65536 / n_out
    ex_u0 = 0.5 * ex_step if hp else 0.0
    for step in sorted({int(np.ceil(ex_step)), int(np.floor(ex_step))}, key=lambda v: (abs(v - ex_step), -v)):
        for d in sorted(range(-256, 257), key=lambda v: (abs(v), -v)):
            u0 = int(round(ex_u0)) + d
            if u0 >= 0 and np.array_equal(dave_point_index(n_out, u0, step, n_in), ref):
                return u0, step
    return None


def dave_bilinear_map(n_in: int, n_out: int, align: bool, hp: bool) -> tuple[int, int]:
    """(u0, step) 16.16 placing the D/AVE filter taps (floor(u), floor(u) + 1, weight frac(u)) at the reference's
    sample positions: (k + 0.5) s - 0.5 with half-pixel centres, k s otherwise, s = in / out ((in-1)/(out-1) aligned)."""
    s = (n_in - 1) / (n_out - 1) if align and n_out > 1 else n_in / n_out
    u0 = 0.5 * s - 0.5 if hp and not align else 0.0
    return int(round(u0 * 65536)), int(round(s * 65536))


def resize_plan(op: Op, g: Graph, eng: str, mode: str, no_rgb24: bool = False) -> tuple[BlitPlan | None, str]:
    x, y = g.t(op.inputs[0]), g.t(op.outputs[0])
    if len(x.shape) != 4 or x.dtype not in ("int8", "uint8") or y.dtype != x.dtype:
        return None, f"needs 8-bit NHWC tensors (got {x.dtype} {x.shape} -> {y.dtype})"
    if x.quant is not None and y.quant is not None and (x.quant.s, x.quant.zp) != (y.quant.s, y.quant.zp):
        return None, "input and output quantisation differ (the engine does not rescale)"
    _, H, W, C = x.shape
    _, ho, wo, _ = y.shape
    n6 = no_rgb24 and eng == "nema_pico" and C == 3   # STM32N6 GPU2D, RGB24 sources unusable
    F = C if C in SIM_FMT[eng] and not n6 else None
    rgbx = F is None and (eng == "dave2d" or n6) and C == 3   # RGBX words around the engine (module notes)
    if rgbx and mode == "exact":                      # offered in bounded mode only (exact mode unchanged)
        return None, ("3 channels: the GPU2D has no usable RGB24 pixels; the RGBX expand / drop path is offered "
                      "in bounded mode only" if n6 else
                      "3 channels: the D/AVE has no 3-byte pixel format; the RGBX expand / drop path is offered in "
                      "bounded mode only")
    if rgbx and x.dtype != "uint8":
        return None, ("3 channels: the GPU2D RGBX path filters unsigned bytes (uint8 only; RGB24 sources unusable, "
                      ")" if n6 else
                      "3 channels: the D/AVE RGBX path filters unsigned bytes (uint8 only; the engine has no 3-byte "
                      "pixel format)")
    if rgbx:
        F = 4
    if F is None:
        return None, (f"{C} channels: the engine has no {C}-byte pixel format (runtime backend: "
                      f"{', '.join(FMT_C[f] for f in SIM_FMT[eng])})")
    if F == 4 and eng != "ppa" and not rgbx and ((W * 4) % RGBA_STRIDE_ALIGN or (wo * 4) % RGBA_STRIDE_ALIGN):
        return None, f"RGBA row strides {W * 4} / {wo * 4} B are not multiples of {RGBA_STRIDE_ALIGN}"
    S, D = View(W, H, W * F, 0, 0, W, H), View(wo, ho, wo * F, 0, 0, wo, ho)
    if rgbx:                                             # scratch pitches rounded up to RGBA_STRIDE_ALIGN bytes
        we, wd = W + (W & 1), wo + (wo & 1)
        S, D = View(we, H, 4 * we, 0, 0, W, H), View(wd, ho, 4 * wd, 0, 0, wo, ho)
    if eng == "dave2d":
        bp, why = _dave_resize(op, g, H, W, ho, wo, F, S, D, mode)
        if bp is not None and rgbx:
            bp.pre, bp.post = "rgb_rgbx", "rgbx_rgb"
            bp.note += (f"; RGB888 runs as RGBX words (CPU expand {H}x{W} before, CPU drop {ho}x{wo} after: byte "
                        "moves, exact)")
        return bp, why
    bp, why = _engine_resize(op, g, eng, mode, H, W, ho, wo, F, S, D)
    if bp is not None and rgbx:                          # the structure on the N6 GPU2D
        bp.pre, bp.post = "rgb_rgbx", "rgbx_rgb"
        bp.note += (f"; RGB888 runs as RGBX words (CPU expand {H}x{W} before, CPU drop {ho}x{wo} after: byte moves, "
                    "exact; GPU2D RGB24 sources unusable)")
    return bp, why


def _dave_resize(op: Op, g: Graph, H: int, W: int, ho: int, wo: int, F: int, S: View, D: View,
                 mode: str) -> tuple[BlitPlan | None, str]:
    """D/AVE resize as one gfx_resample_map (explicit 16.16 mapping relative to the source view) per sample."""
    nearest = op.type == "RESIZE_NEAREST_NEIGHBOR"
    al = bool(op.attrs.get("align_corners", False))
    hp = bool(op.attrs.get("half_pixel_centers", False)) and not al
    if S.bw >= DAVE_MAX_PITCH:
        return None, f"D/AVE texture pitch {S.bw} >= {DAVE_MAX_PITCH} texels (fractional v steps misread)"
    if nearest:
        iy, ix = nn_ref_index(op, g)
        my, mx = dave_nearest_map(iy, H, hp), dave_nearest_map(ix, W, hp)
        if my is not None and mx is not None:
            b = Blit("resample_map", F, S, D, 0, map=(mx[0], my[0], mx[1], my[1]))
            return BlitPlan("gpu_resize", "resize_nn.resample", [b], True,
                            f"nearest {H}x{W} -> {ho}x{wo}: D/AVE point sampling with u0 / step {mx} x {my} "
                            "(16.16) equals the reference index on every row and column (exact by index "
                            "proof)"), ""
        if mode == "exact":
            return None, (f"nearest {H}x{W} -> {ho}x{wo}: no 16.16 mapping reproduces the reference index (its "
                          "float32 index differs from the exact rational floor)")
        (u0, sx), (v0, sy) = dave_bilinear_map(W, wo, al, False), dave_bilinear_map(H, ho, al, False)
        u0, v0 = (int(round(0.5 * sx)), int(round(0.5 * sy))) if hp else (0, 0)
        b = Blit("resample_map", F, S, D, 0, map=(u0, v0, sx, sy))
        return BlitPlan("gpu_resize", "resize_nn.resample", [b], False,
                        f"nearest {H}x{W} -> {ho}x{wo}: closest D/AVE mapping differs from the reference index "
                        "(best-effort)"), ""
    if mode == "exact":
        return None, "the D/AVE bilinear rule (floor lerps, 8-bit weights) is not the reference's (best-effort only)"
    (u0, sx), (v0, sy) = dave_bilinear_map(W, wo, al, hp), dave_bilinear_map(H, ho, al, hp)
    b = Blit("resample_map", F, S, D, 1, map=(u0, v0, sx, sy))
    return BlitPlan("gpu_resize", "resize_bilinear.resample", [b], False,
                    f"bilinear {H}x{W} -> {ho}x{wo}: D/AVE filter at the reference's sample positions (u0 / step "
                    f"{u0} / {sx} x {v0} / {sy}, 16.16), floor lerps with 8-bit weights (best-effort)"), ""


def _engine_resize(op: Op, g: Graph, eng: str, mode: str, H: int, W: int, ho: int, wo: int, F: int, S: View,
                   D: View) -> tuple[BlitPlan | None, str]:
    """NEMA / PPA resize: point sampling, decimation or the engine's bilinear filter, one blit per sample."""
    nearest = op.type == "RESIZE_NEAREST_NEIGHBOR"
    if nearest:
        iy, ix = nn_ref_index(op, g)
        cands = []
        if eng == "nema_pico":
            cands.append(("resample", 0, 0, 0))
        for r in (2, 4):
            if H >= r * ho and W >= r * wo:
                for py in range(r):
                    for px in range(r):
                        if eng == "nema_pico":
                            cands.append(("decimate", r, px, py))
        for kind, r, px, py in cands:
            if kind == "resample":
                ey, ex = point_index(ho, H), point_index(wo, W)
                Sv = S
            else:
                ey, ex = r * np.arange(ho) + py, r * np.arange(wo) + px
                Sv = View(W, H, W * F, 0, 0, r * wo, r * ho)
            amb = kind == "resample" and (R.nema_ambiguous(H, ho, "point") or R.nema_ambiguous(W, wo, "point"))
            if np.array_equal(ey, iy) and np.array_equal(ex, ix) and not amb:   # edge samples of a
                                                                               # non-dyadic scale go either way
                b = Blit(kind, F, Sv, D, 0, r, px, py)
                how = ("rect_fit point sampling floor((k + 0.5) * in / out)" if kind == "resample" else
                       f"{r}:1 decimation phase ({px}, {py})")
                return BlitPlan("gpu_resize", "resize_nn.point_decimate" if kind == "decimate" else "resize_nn.resample",
                                [b], True, f"nearest {H}x{W} -> {ho}x{wo}: engine {how} equals the reference index "
                                "on every row and column (exact by index proof)"), ""
        if eng != "nema_pico" or mode == "exact":
            return None, (f"nearest {H}x{W} -> {ho}x{wo}: no measured engine sampling equals the reference index "
                          "map" + ("" if eng == "nema_pico" else " (the PPA has no point sampling)"))
        ey, ex = point_index(ho, H), point_index(wo, W)
        d = int(max(np.abs(ey - iy).max(), np.abs(ex - ix).max()))
        return BlitPlan("gpu_resize", "resize_nn.resample", [Blit("resample", F, S, D, 0)], False,
                        f"nearest {H}x{W} -> {ho}x{wo}: engine point sampling differs from the reference index by up "
                        f"to {d} pixel(s) (best-effort)"), ""
    # bilinear
    if eng == "ppa":                                   # SRM: scale s16/16 per axis, measured rule
        ok, why = bilinear_box2_exact(op, g)
        if ok:
            return BlitPlan("gpu_resize", "resize_bilinear.srm_box2", [Blit("resample", F, S, D, 1)], True,
                            f"bilinear {H}x{W} -> {ho}x{wo} on the SRM: {why} (exact by proof)"), ""
        if (16 * ho) % H or (16 * wo) % W or 16 * ho < H or 16 * wo < W:
            return None, (f"PPA SRM scales are k/16 (output {ho}x{wo} from {H}x{W} is not); exact only at 0.5 / 0.25: "
                          f"{why}")
        if mode == "exact":
            return None, f"PPA SRM at {16 * ho // H}/16 x {16 * wo // W}/16 is not the reference's arithmetic: {why}"
        hp = bool(op.attrs.get("half_pixel_centers")) and not op.attrs.get("align_corners")
        return BlitPlan("gpu_resize", "resize_bilinear.resample", [Blit("resample", F, S, D, 1)], False,
                        f"bilinear {H}x{W} -> {ho}x{wo} on the SRM at {16 * wo // W}/16: measured rule, "
                        + ("same sample positions as the reference (centre phase), 8-bit weights" if hp else
                           "centre-phase samples vs the reference's corner-aligned ones") + " (best-effort)"), ""
    if mode == "exact":
        return None, "the engine's bilinear rule is not the reference's (best-effort only)"
    two = (H, W) == (2 * ho, 2 * wo)
    if not two and eng not in BILINEAR_ANY_RATIO:
        return None, (f"bilinear {H}x{W} -> {ho}x{wo}: the engine's filter is characterised at 2:1 only (other ratios "
                      "unmeasured; micro-test)")
    amb = len(R.nema_ambiguous(H, ho, "bilinear")) + len(R.nema_ambiguous(W, wo, "bilinear"))
    return BlitPlan("gpu_resize", "resize_bilinear.resample", [Blit("resample", F, S, D, 1)], False,
                    f"bilinear {H}x{W} -> {ho}x{wo} with the NEMA filter (same sample positions as the "
                    "reference's half-pixel centres, 4-bit weights w = f4 + (f4 >> 3), x then y; best-effort)"
                    + (f"; {amb} rows / columns sample exactly on a 1/16 boundary of a non-dyadic scale (board "
                       "resolves them either way)" if amb else "")), ""


def convert_plan(op: Op, g: Graph, eng: str, mode: str) -> tuple[BlitPlan | None, str]:
    """COLOR_CONVERT (RGB888 -> grey) and RGB565_UNPACK (-> RGB888) as one converting NEMA copy per sample: RGB24 ->
    L8 writes (2R+5G+B)>>3, RGB565 reads bit-replicated and RGB24 drops alpha: exact where the
    reference rule is the engine's (luma_2_5_1_shr3; the RGB565_UNPACK reference replicates bits), else best-effort."""
    x, y = g.t(op.inputs[0]), g.t(op.outputs[0])
    if eng == "dave2d" and op.type == "RGB565_UNPACK":     # RGB565 texture -> ARGB8888, CPU drops alpha
        _, H, W, C = x.shape
        we = W + (W & 1)                                   # ARGB pitch: multiple of 8 bytes
        S, D = View(W, H, 2 * W, 0, 0, W, H), View(we, H, 4 * we, 0, 0, W, H)
        return BlitPlan("gpu_convert", "rgb565_unpack.copy", [Blit("copy", 2, S, D, dfmt=4)], True,
                        f"RGB565 {H}x{W} -> ARGB8888 D/AVE copy (bit replication, 65,536 codes exact), then "
                        "the CPU drops alpha (B, G, R lanes -> R, G, B bytes; exact)", post="bgra_rgb"), ""
    if eng == "dma2d" and op.type == "RGB565_UNPACK":     # M2M_PFC RGB565 -> RGB888 with the output red /
        _, H, W, C = x.shape                               # blue swap, so the bytes are R, G, B (DMA2D RGB888 = B, G, R)
        S, D = View(W, H, 2 * W, 0, 0, W, H), View(W, H, 3 * W, 0, 0, W, H)
        return BlitPlan("gpu_convert", "rgb565_unpack.copy", [Blit("copy", 2, S, D, dfmt=3, rbs=True)], True,
                        f"RGB565 {H}x{W} -> RGB888 DMA2D PFC copy: bit replication (65,536 codes exact), output "
                        "red / blue swap (OPFCCR.RBS, pfc_out_rbs) writes R, G, B bytes (the reference rule)"), ""
    if eng != "nema_pico":
        return None, ("no engine colour conversion on this board (D/AVE: A8 stores one lane; PPA rev < 3: no GRAY8 "
                      "output)" if op.type == "COLOR_CONVERT" else
                      "the engine cannot write 3-byte RGB888 pixels from RGB565 exactly (PPA zero-fills the low "
                      "bits)")
    _, H, W, C = x.shape
    if op.type == "RGB565_UNPACK":
        S, D = View(W, H, 2 * W, 0, 0, W, H), View(W, H, 3 * W, 0, 0, W, H)
        return BlitPlan("gpu_convert", "rgb565_unpack.copy", [Blit("copy", 2, S, D, dfmt=3)], True,
                        f"RGB565 {H}x{W} -> RGB24: NEMA reads RGB565 by bit replication, the reference's "
                        "rule; RGB24 drops alpha (exact)"), ""
    rule = op.attrs.get("rule", "bt601_q8")
    exact = rule == "luma_2_5_1_shr3" and y.dtype == "uint8"
    if mode == "exact" and not exact:
        return None, f"COLOR_CONVERT rule {rule}: the NEMA L8 write is (2R+5G+B)>>3 (luma_2_5_1_shr3), best-effort only"
    S, D = View(W, H, 3 * W, 0, 0, W, H), View(W, H, W, 0, 0, W, H)
    return BlitPlan("gpu_convert", "color_convert.cconv", [Blit("copy", 3, S, D, dfmt=1)], exact,
                    f"RGB888 {H}x{W} -> grey as an RGB24 -> L8 NEMA copy, (2R+5G+B)>>3: "
                    + ("the reference rule (exact)" if exact else f"reference rule {rule} differs (best-effort)")), ""


def plan_for(op: Op, g: Graph, eng: str, mode: str, no_rgb24: bool = False) -> tuple[BlitPlan | None, str]:
    """no_rgb24: the board's NEMA core has no usable RGB24 pixels (descriptor caps.format.rgb24_read false: STM32N6
    GPU2D): no RGB24 surface in any blit (crops fall back to L8 strips; RGB888 conversions are not offered on
    this engine; 3-channel uint8 resizes run on RGBX words between a CPU expand and drop)."""
    if no_rgb24 and eng == "nema_pico" and op.type in ("COLOR_CONVERT", "RGB565_UNPACK"):
        return None, "the engine has no usable RGB24 pixels (caps.format.rgb24_read false)"
    if eng == "dma2d" and op.type in ("COLOR_CONVERT", "RESIZE_NEAREST_NEIGHBOR", "RESIZE_BILINEAR"):
        return None, ("the DMA2D has no scaling and no grey output")
    if op.type == "PAD":
        p, why = pad_plan(op, g, eng)
    elif op.type in ("COLOR_CONVERT", "RGB565_UNPACK"):
        p, why = convert_plan(op, g, eng, mode)
    elif op.type == "STRIDED_SLICE":
        p, why = crop_plan(op, g, eng, no_rgb24)
    elif op.type in ("RESIZE_NEAREST_NEIGHBOR", "RESIZE_BILINEAR"):
        p, why = resize_plan(op, g, eng, mode, no_rgb24)
    else:
        return None, f"{op.type}: no blit plan"
    if p is not None:
        p.engine = eng
    return p, why


# ---------------------------------------------------------------- simulation (the generated code's blits)
def _image(flat: np.ndarray, v: View, F: int) -> np.ndarray:
    """[N, bytes] sample bytes -> the engine allocation array [N, bh, bw(, F)] (stride padding dropped)."""
    n = flat.shape[0]
    need = v.bh * v.stride
    if flat.shape[1] < need:
        flat = np.concatenate([flat, np.zeros((n, need - flat.shape[1]), np.uint8)], 1)
    a = flat[:, :need].reshape(n, v.bh, v.stride)[:, :, :v.bw * F]
    return a.reshape(n, v.bh, v.bw, F) if F > 1 else a


def _sim_fmt(eng_name: str, F: int, role: int) -> str:
    """simulator format of an engine pixel of F bytes (role 0 source, 1 destination). NEMA RGB24 (F 3) runs as
    RGBA8888 with alpha 255 in / dropped out (read A = 255, write drops alpha; lanes independent)."""
    if F == 2:
        return "RGB565"
    if eng_name == "nema_pico" and F == 3:
        return "RGBA8888"
    return SIM_FMT[eng_name][F][role]


def _to_sim(a: np.ndarray, F: int, eng_name: str) -> np.ndarray:
    if F == 2:                                       # RGB565 little-endian 16-bit pixels
        return np.ascontiguousarray(a).view("<u2")[..., 0]
    if eng_name == "nema_pico" and F == 3:
        return np.concatenate([a, np.full(a.shape[:-1] + (1,), 255, np.uint8)], -1)
    return a


def _call(b: Blit, eng_name: str) -> tuple[str, dict]:
    if b.op == "fill":                                 # R2M: no source, every destination byte = b.value
        return "P.fill", {"x": b.d.x, "y": b.d.y, "w": b.d.w, "h": b.d.h, "value": b.value,
                          "dst_fmt": _sim_fmt(eng_name, b.fmt, 1)}
    sf, df = _sim_fmt(eng_name, b.fmt, 0), _sim_fmt(eng_name, b.dfmt or b.fmt, 1)
    reg = {"x": b.d.x, "y": b.d.y, "w": b.d.w, "h": b.d.h, "src_fmt": sf, "dst_fmt": df}
    if b.rbs:
        reg["rbs"] = True
    if b.op == "copy":
        return "P.copy", reg
    if b.op == "decimate":
        return "P.copy", dict(reg, step=(b.r, b.r), offset=(b.py, b.px))
    if eng_name == "ppa":
        return "P.resample", {"scale": (b.d.w / b.s.w, b.d.h / b.s.h), "x": b.d.x, "y": b.d.y, "src_fmt": sf,
                              "dst_fmt": df}
    if b.op == "resample_map":
        return "P.resample", dict(reg, filter="bilinear" if b.filter else "point", map=b.map)
    return "P.resample", dict(reg, filter="bilinear" if b.filter else "point")


def rgb_to_rgbx(x: np.ndarray, s: View) -> np.ndarray:
    """gfx_rgb_to_rgbx_cpu over every sample: [N, H, W, 3] bytes -> the scratch allocation bytes [N, bh * stride]
    (words R, G, B, 0xFF; the pitch padding the engine never reads is 0 here)."""
    n = x.shape[0]
    a = np.ascontiguousarray(x).view(np.uint8).reshape(n, s.h, s.w, 3)
    out = np.zeros((n, s.bh, s.stride // 4, 4), np.uint8)
    out[:, :s.h, :s.w, :3] = a
    out[:, :s.h, :s.w, 3] = 255
    return out.reshape(n, -1)


def _views(plan: BlitPlan, x: np.ndarray, eng_name: str = "") -> tuple[list[np.ndarray], np.ndarray]:
    """Source view arrays of every blit and the zeroed destination allocation (all samples), as the simulator takes
    them (after the plan's CPU pre step: the RGBX scratch)."""
    n = x.shape[0]
    src = (rgb_to_rgbx(x, plan.blits[0].s) if plan.pre == "rgb_rgbx" else
           np.ascontiguousarray(x).view(np.uint8).reshape(n, -1))
    b0 = plan.blits[0]
    d0, dF = b0.d, b0.dfmt or b0.fmt
    vs = []
    for b in plan.blits:
        assert (b.d.bw, b.d.bh, b.d.stride, b.dfmt or b.fmt) == (d0.bw, d0.bh, d0.stride, dF)
        if b.s is None:                                # fill: no source view
            vs.append(None)
            continue
        img = _image(src, b.s, b.fmt)
        vs.append(_to_sim(np.ascontiguousarray(img[:, b.s.y:b.s.y + b.s.h, b.s.x:b.s.x + b.s.w]), b.fmt, eng_name))
    return vs, _to_sim(_image(np.zeros((n, d0.bh * d0.stride), np.uint8), d0, dF), dF, eng_name)


def _unview(plan: BlitPlan, dst, out_shape: tuple, dtype, eng_name: str = "") -> np.ndarray:
    b0 = plan.blits[0]
    d0, dF = b0.d, b0.dfmt or b0.fmt
    dst = np.asarray(dst)
    if eng_name == "nema_pico" and dF == 3:
        dst = dst[..., :3]
    n = dst.shape[0]
    flat = np.ascontiguousarray(dst).view(np.uint8).reshape(n, d0.bh, -1)
    out = np.zeros((n, d0.bh, d0.stride), np.uint8)
    out[:, :, :flat.shape[2]] = flat
    nb = int(np.prod(out_shape[1:])) * np.dtype(dtype).itemsize
    return out.reshape(n, -1)[:, :nb].view(dtype).reshape((n,) + tuple(out_shape[1:]))


def _trace_rgb24(plan: BlitPlan, eng, eng_name: str, tr) -> None:
    if eng_name == "nema_pico" and tr is not None:
        for b in plan.blits:
            if b.fmt == 3:
                eng.use(tr, "P.copy", "nema.read.rgb24")
            if (b.dfmt or b.fmt) == 3:
                eng.use(tr, "P.copy", "nema.write.rgb24")


def _post(plan: BlitPlan, dst, out_shape: tuple, dtype, eng_name: str) -> np.ndarray:
    """The step's output from the blits' destination array: the plan's CPU post step (gfx_bgra_to_rgb_cpu: D/AVE
    ARGB8888 lanes B, G, R -> RGB888 bytes R, G, B), else the destination bytes as the tensor (_unview)."""
    if plan.post in ("bgra_rgb", "rgbx_rgb"):           # rgbx_rgb: gfx_rgbx_to_rgb_cpu keeps bytes 0..2 in order
        d = plan.blits[0].d
        a = np.asarray(dst)[:, :d.h, :d.w, :]
        a = a[..., [2, 1, 0]] if plan.post == "bgra_rgb" else a[..., :3]
        return np.ascontiguousarray(a).reshape((a.shape[0],) + tuple(out_shape[1:])).astype(dtype)
    return _unview(plan, dst, out_shape, dtype, eng_name)


def simulate(plan: BlitPlan, x: np.ndarray, out_shape: tuple, eng, eng_name: str, tr, out_dtype=None) -> np.ndarray:
    """The plan's blits on the board's engine simulator, all samples at once (engines broadcast leading axes)."""
    vs, dst = _views(plan, x, eng_name)
    for b, v in zip(plan.blits, vs):
        prim, params = _call(b, eng_name)
        dst = eng.run({"prim": prim, "params": params, "src": [] if v is None else [v], "dst": dst}, trace=tr)
    _trace_rgb24(plan, eng, eng_name, tr)
    return _post(plan, dst, out_shape, out_dtype or x.dtype, eng_name)


def program(op: Op, g: Graph, board):
    """lowering of the blit recipes (gfxc.lower LOWERINGS): the same blits as the generated code."""
    from ..lower import NotLowerable, Program
    plan, why = plan_for(op, g, board.engine, "bounded", board.value("caps.format.rgb24_read") is False)
    if plan is None:
        raise NotLowerable(why)
    yt = g.t(op.outputs[0])
    prog = Program()

    from ..ir import NP_DTYPE

    def views(bf):
        vs, bf["z"] = _views(plan, bf["in0"], board.engine)
        for k, v in enumerate(vs):
            bf[f"v{k}"] = v
    prog.cpu("views", views)
    for k, b in enumerate(plan.blits):
        prim, params = _call(b, board.engine)
        prog.prim(prim, params, [] if b.s is None else [f"v{k}"], "z", "z")
    prog.cpu("unview", lambda bf: bf.__setitem__("y", _post(plan, bf["z"], yt.shape, NP_DTYPE[yt.dtype],
                                                            board.engine)))
    return prog


# ---------------------------------------------------------------- code generation
def emit_init(plan: BlitPlan, i: int, src: str, dst: str, batch: int, in_bytes: int, out_bytes: int) -> list[str]:
    """C lines recording the step's list g<i>_cl (inside init(); e, cl declared there)."""
    L = [f"    if (!(g{i}_cl = gfx_cl_create())) return GFX_ENOMEM;",
         f"    if ((e = gfx_cl_begin(g{i}_cl))) return e;",
         f"    for (int b = 0; b < {batch}; b++) {{"]
    for b in plan.blits:
        s, d, f, df = b.s, b.d, FMT_C[b.fmt], FMT_C[b.dfmt or b.fmt]
        if b.op == "fill":                             # R2M fill of the destination view (DMA2D pad)
            L += ["        {",
                  f"            gfx_buf_t da = gfx_buf((uint8_t *){dst} + (size_t)b * {out_bytes}, {d.bw}, {d.bh}, "
                  f"{d.stride}, {df}, GFX_MEM_GPU), dv = gfx_view(&da, {d.x}, {d.y}, {d.w}, {d.h});",
                  f"            if ((e = gfx_fill(&dv, 0x{0x01010101 * (b.value & 0xFF):08x}u))) {{ gfx_cl_end(g{i}_cl); "
                  "return e; }",
                  "        }"]
            continue
        L += ["        {",
              f"            gfx_buf_t sa = gfx_buf((uint8_t *){src} + (size_t)b * {in_bytes}, {s.bw}, {s.bh}, {s.stride}, "
              f"{f}, GFX_MEM_GPU), sv = gfx_view(&sa, {s.x}, {s.y}, {s.w}, {s.h});",
              f"            gfx_buf_t da = gfx_buf((uint8_t *){dst} + (size_t)b * {out_bytes}, {d.bw}, {d.bh}, {d.stride}, "
              f"{df}, GFX_MEM_GPU), dv = gfx_view(&da, {d.x}, {d.y}, {d.w}, {d.h});"]
        call = {"copy": "gfx_copy_rb(&dv, &sv)" if b.rbs else "gfx_copy(&dv, &sv)",
                "resample": f"gfx_resample(&dv, &sv, {'GFX_FILTER_BILINEAR' if b.filter else 'GFX_FILTER_NEAREST'})",
                "decimate": f"gfx_decimate(&dv, &sv, {b.r}, {b.px}, {b.py})",
                "resample_map": (f"gfx_resample_map(&dv, &sv, {'GFX_FILTER_BILINEAR' if b.filter else 'GFX_FILTER_NEAREST'}, "
                                 + ", ".join(str(int(v)) for v in b.map) + ")") if b.map else ""}[b.op]
        L += [f"            if ((e = {call})) {{ gfx_cl_end(g{i}_cl); return e; }}", "        }"]
    L += ["    }", f"    if ((e = gfx_cl_end(g{i}_cl))) return e;"]
    return L
