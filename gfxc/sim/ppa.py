"""ESP32-P4 PPA (SRM + BLEND) and 2D-DMA simulator, parameterised where the integer rules are unknown.

Buffers (numpy, memory byte order; TRM Table 39.5-1):
  ARGB8888  (..., H, W, 4) uint8, bytes B, G, R, A          RGB888  (..., H, W, 3) uint8, bytes B, G, R
  RGB565    (..., H, W) uint16                               L8 / A8 / GRAY8  (..., H, W) uint8
Internally every input is converted to ARGB8888 (TRM p.2256-2257), lanes int64 (..., h, w, 4) = B, G, R, A.

Primitives (call API as gfxc.sim.base.Engine.run: {"prim", "params", "src", "dst"}):
  P.fill      BLEND fill: params color_word (ARGB word) or value (byte replicated), dst_fmt, rect x, y, w, h.
  P.copy      BLEND bypass (TRM p.2265 "directly outputs the background layer data"): src (BG) -> dst with a
              format conversion (ARGB8888 <-> RGB888 documented; RGB565 expansion unmeasured).
  P.lut       BLEND bypass with an L8 / L4 background through the BG CLUT (256 x ARGB8888): params palette (256
              uint32 ARGB words) or table (256 bytes, replicated into B, G, R, A=255).
  P.blend     BLEND: src = [bg, fg]; per-layer alpha pre-op (bg_alpha / fg_alpha = ("keep"|"fix"|"scale"|"invert",
              v)); fg_fmt A8 / A4 with fg_rgb (r, g, b); opaque background (Ab' = 255) uses the descriptor's lerp rule
              (caps.blend.lerp.rule); a non-opaque background uses the general formula with exact rational arithmetic
              rounded half up (always unmeasured).
  P.rop       colour key: kind "colorkey", bg_range / fg_range ((lo r,g,b), (hi r,g,b)), default_rgb, reverse.
  P.resample  SRM scale: params scale (sx, sy) in k/16 steps (driver truncation applied); rule box2_rnd for exactly
              (0.5, 0.5) (measured); other factors use the parameterised bilinear model (unmeasured).
  P.transform SRM rotate 0/90/180/270 CCW + mirror at scale 1 (exact data movement; rotate-90 CCW measured).
  P.cconv     SRM RGB888 -> GRAY8 with weights (wr, wg, wb), sum 256 (rev >= 3 only; documented formula).
  P.dma2d     2D-DMA CSC: 256 Q = A x + B y + C z + D per output byte (TRM p.838); rounding / clamp unmeasured.

Strict mode raises UnmeasuredError for every semantic whose status is "unmeasured" (gfxc.sim.core). The descriptor
(dict, via gfxc.lower.engine_for) can set: rev (int, e.g. 103 for v1.3), lerp_rule (+ lerp_status), resample_rule
(+ resample_status), colorkey_inclusive (bool, + colorkey_status), rgb565_expand ("replicate" | "zero").
"""
from __future__ import annotations

import numpy as np

from .. import rules as RL
from .base import Engine, pick_const
from .core import LimitError, Semantic, SimError, Trace, UnmeasuredError, UnsupportedError

TRM = "ESP32-P4 TRM v0.7"
FMTS = ("ARGB8888", "RGB888", "RGB565", "L8", "L4", "A8", "A4", "GRAY8")
REV3 = 300                      # IDF HAL_CONFIG(CHIP_SUPPORT_MIN_REV) >= 300 gates GRAY8 / RGB2GRAY (P4 ECO5)
_S = [
    Semantic("ppa.cvt.argb8888", "documented", "identity (bytes B,G,R,A)", f"{TRM} p.2257"),
    Semantic("ppa.cvt.rgb888", "documented", "B,G,R bytes; alpha 255 on input, dropped on output", f"{TRM} p.2257-2258"),
    Semantic("ppa.cvt.gray8", "documented", "GRAY8 in: g -> (g,g,g,255) (inferred); out: RGB2GRAY weights", "IDF master"),
    Semantic("ppa.fill", "measured", "BLEND fill writes the colour word (no conversion)", "(64x64 ARGB8888 exact)"),
    Semantic("ppa.copy", "documented", "BLEND bypass outputs the background", f"{TRM} p.2265"),
    Semantic("ppa.lut", "documented", "L8/L4 index -> BG CLUT ARGB8888 entry", f"{TRM} p.2260"),
    Semantic("ppa.alpha.fix", "documented", "A' = v", "ppa_types.h:77-85"),
    Semantic("ppa.alpha.scale", "documented", "A' = (A*v)>>8", "TRM Table 39.5-2"),
    Semantic("ppa.alpha.invert", "documented", "A' = 255 - A", "TRM Table 39.5-2"),
    Semantic("ppa.transform", "measured", "rotate 0/90/180/270 CCW + mirror, exact moves",
             "(rotate-90 RGB888 64x64 exact, CCW); 180/270/mirror documented TRM p.2263"),
    Semantic("ppa.resample.box2_rnd", "measured", "scale 0.5: (a+b+c+d+2)>>2", "(64x64 RGB888)"),
    Semantic("ppa.resample.box4_mid", "measured",
             "scale 0.25: (a+b+c+d+2)>>2 of the middle taps 4k+1, 4k+2 per axis",
             "(240x240 and offset block, 0/10,800)"),
    Semantic("ppa.resample.srm", "measured",
             "scale s16/16: centre phase, 8-bit weights, joint 4-tap sum (p wx wy >> 4 + 2048) >> 12 (rules.ppa_srm)",
             "(100 dumps, scales 4..20/16, 4,290,705 values, 0 mismatches; dumps 0/31,512)"),
    Semantic("ppa.resample.bilinear", "unmeasured", "general k/16 bilinear (phase, weight bits, rounding unknown)",
             ""),
    Semantic("ppa.resample.alpha_lane", "measured", "alpha lane interpolated like the colour lanes (no premultiply)",
             "(ARGB8888 SRM dumps, 0 mismatches)"),
    Semantic("ppa.cconv.rgb2gray", "documented", "(wr R + wg G + wb B) >> 8, sum 256", "IDF master ppa.h"),
    Semantic("ppa.blend.general", "unmeasured", "non-opaque background: exact rational, half up (model)", ""),
    Semantic("ppa.rgb565.expand", "unmeasured", "RGB565 -> 8 bit expansion rule", "not measured"),
    Semantic("ppa.cvt.rgb565_out", "measured", "BLEND output ARGB8888 -> RGB565 truncates: (R>>3)<<11 | (G>>2)<<5 | B>>3",
             "ESP32-P4 micro-test: random CLUT entries and 5 LUT tables x all 256 inputs exact"),
    Semantic("ppa.dma2d.csc", "unmeasured", "256 Q = A x + B y + C z + D, rounding / clamp model", ""),
    Semantic("ppa.limit", "documented", "DMA fields 14 bit (16383); SRM output <= 8191; scale [1/16, 256)",
             f"{TRM} p.831-832, p.2266-2267"),
]


def _status_sem(sid, status, rule, src):
    return Semantic(sid, status if status in ("measured", "documented", "inferred", "unmeasured") else "unmeasured",
                    rule, src)


def q16(s: float) -> float:
    """Driver scale truncation to 1/16 steps (ppa_srm.c:263-266)."""
    s = float(s)
    return int(s) + (int(s * 16) & 15) / 16.0


TABLE_RULE = "measured_table"        # caps.blend.lerp.rule value: the measured table (diag3); the board now names
                                     # its closed form ppa_srcover, which equals the table on every entry


class EspPpa(Engine):
    name = "esp32p4_ppa"
    boards = ("esp32p4", "esp32-p4", "ppa", "ppa_dma2d")
    native32 = "ARGB8888"
    chan = {"B": 0, "G": 1, "R": 2, "A": 3}
    formats_read = FMTS
    formats_write = ("ARGB8888", "RGB888", "RGB565", "GRAY8")
    max_wh = (16383, 16383)
    size_source = f"{TRM} p.831-832"
    SEM = {s.id: s for s in _S}

    def __init__(self, strict: bool = True, descriptor: dict | None = None):
        super().__init__(strict, descriptor)
        d = self.descriptor
        self.rev = d.get("rev")                                 # None = unknown -> conservative (rev < 3)
        lr = d.get("lerp_rule") or d.get("rounding_rule")
        self.lerp_rule = lr if lr in RL.LERP_RULES or lr == TABLE_RULE else None
        self.lerp_status = d.get("lerp_status", "unmeasured")
        self.resample_rule = d.get("resample_rule", "box2_rnd")
        self.colorkey_inclusive = d.get("colorkey_inclusive", True)
        self.colorkey_status = d.get("colorkey_status", "unmeasured")
        self.rgb565_expand = d.get("rgb565_expand", "replicate")
        self.rgb565_status = d.get("rgb565_status", "unmeasured")
        self.bl_phase = d.get("bilinear_phase", "center")       # parameterised bilinear model (unmeasured)
        self.bl_wbits = int(d.get("bilinear_wbits", 8))

    @property
    def rev3(self) -> bool:
        return self.rev is not None and int(self.rev) >= REV3

    def dispatch(self):
        return {"P.fill": self._fill, "P.copy": self._copy, "P.lut": self._lut, "P.blend": self._blend,
                "P.rop": self._rop, "P.resample": self._resample, "P.transform": self._transform,
                "P.cconv": self._cconv, "P.dma2d": self._dma2d}

    # ---------------------------------------------------------------- formats
    def fmt_of(self, a, given, role="src"):
        if given is not None:
            f = str(given).upper()
            f = {"NATIVE32": "ARGB8888", "ARGB": "ARGB8888", "RGB": "RGB888", "GRAY": "GRAY8"}.get(f, f)
            if f not in FMTS:
                raise UnsupportedError(f"esp32p4_ppa: format {given}")
            return f
        a = np.asarray(a)
        if a.dtype == np.uint16:
            return "RGB565"
        if a.ndim >= 3 and a.shape[-1] == 4:
            return "ARGB8888"
        if a.ndim >= 3 and a.shape[-1] == 3:
            return "RGB888"
        return "GRAY8" if role == "dst" else "L8"

    def gate(self, fmt, role):
        if fmt == "GRAY8" and not self.rev3:
            raise UnsupportedError(f"esp32p4_ppa: GRAY8 {role} needs chip rev >= 3.0 (P4 ECO5); board rev "
                                   f"{self.rev if self.rev is not None else 'unknown'}")
        if role == "dst" and fmt not in self.formats_write:
            raise UnsupportedError(f"esp32p4_ppa: cannot write {fmt}")

    @staticmethod
    def hw(a, fmt):
        a = np.asarray(a)
        if fmt in ("ARGB8888", "RGB888"):
            return a.shape[-3], a.shape[-2]
        return a.shape[-2], a.shape[-1]

    def to_lanes(self, a, fmt, tr, prim):
        a = np.asarray(a)
        if fmt == "ARGB8888":
            self.use(tr, prim, "ppa.cvt.argb8888")
            return a.astype(np.int64)
        if fmt == "RGB888":
            self.use(tr, prim, "ppa.cvt.rgb888")
            return np.concatenate([a.astype(np.int64), np.full(a.shape[:-1] + (1,), 255, np.int64)], -1)
        if fmt == "GRAY8":
            self.use(tr, prim, "ppa.cvt.gray8")
            g = a.astype(np.int64)[..., None]
            return np.concatenate([g, g, g, np.full(g.shape, 255, np.int64)], -1)
        if fmt == "RGB565":
            self.use(tr, prim, _status_sem("ppa.rgb565.expand", self.rgb565_status, self.rgb565_expand,
                                           "descriptor format.rgb565_read"))
            v = a.astype(np.int64)
            r5, g6, b5 = (v >> 11) & 31, (v >> 5) & 63, v & 31
            if self.rgb565_expand == "replicate":
                r, g, b = RL.expand5(r5), RL.expand6(g6), RL.expand5(b5)
            else:
                r, g, b = r5 << 3, g6 << 2, b5 << 3
            return np.stack([b, g, r, np.full(v.shape, 255, np.int64)], -1)
        raise UnsupportedError(f"esp32p4_ppa: {fmt} is not a colour input here (L8/L4 need P.lut, A8/A4 a blend FG)")

    def from_lanes(self, v, fmt, tr, prim, weights=None):
        if fmt == "ARGB8888":
            self.use(tr, prim, "ppa.cvt.argb8888")
            return v.astype(np.uint8)
        if fmt == "RGB888":
            self.use(tr, prim, "ppa.cvt.rgb888")
            return v[..., :3].astype(np.uint8)
        if fmt == "GRAY8":
            w = weights or (85, 86, 85)
            self.use(tr, prim, "ppa.cconv.rgb2gray")
            return RL.gray_w_shr8(v[..., 2], v[..., 1], v[..., 0], tuple(w)).astype(np.uint8)
        if fmt == "RGB565":
            self.use(tr, prim, "ppa.cvt.rgb565_out")
            r, g, b = v[..., 2] >> 3, v[..., 1] >> 2, v[..., 0] >> 3
            return ((r << 11) | (g << 5) | b).astype(np.uint16)
        raise UnsupportedError(f"esp32p4_ppa: cannot write {fmt}")

    # ---------------------------------------------------------------- rectangles
    def rect(self, p, dst, fmt, src=None, sfmt=None):
        H, W = self.hw(dst, fmt)
        y, x = int(p.get("y", 0)), int(p.get("x", 0))
        dy, dx = (int(v) for v in p.get("offset", (0, 0)))
        if src is not None:
            SH, SW = self.hw(src, sfmt)
            h, w = int(p.get("h", min(H - y, SH - dy))), int(p.get("w", min(W - x, SW - dx)))
            if dy < 0 or dx < 0 or dy + h > SH or dx + w > SW:
                raise LimitError(f"esp32p4_ppa: source block {h}x{w} at ({dy},{dx}) outside the {SH}x{SW} picture "
                                 "(2D-DMA blocks must lie inside the picture, TRM p.2266-2267)")
        else:
            h, w = int(p.get("h", H - y)), int(p.get("w", W - x))
        if y < 0 or x < 0 or h <= 0 or w <= 0 or y + h > H or x + w > W:
            raise LimitError(f"esp32p4_ppa: block y={y} x={x} h={h} w={w} outside the {H}x{W} output picture")
        if max(h, w, H, W) > 16383:
            raise LimitError("esp32p4_ppa: 2D-DMA size fields are 14 bit (TRM p.831-832)")
        return y, x, h, w, dy, dx

    @staticmethod
    def sl(a, fmt, y, x, h, w):
        return a[..., y:y + h, x:x + w, :] if fmt in ("ARGB8888", "RGB888") else a[..., y:y + h, x:x + w]

    def put(self, dst, fmt, y, x, enc):
        core = 3 if fmt in ("ARGB8888", "RGB888") else 2
        h, w = enc.shape[-core], enc.shape[-core + 1]
        batch = np.broadcast_shapes(dst.shape[:-core], enc.shape[:-core])
        out = np.array(np.broadcast_to(dst, tuple(batch) + dst.shape[dst.ndim - core:]), copy=True)
        if core == 3:
            out[..., y:y + h, x:x + w, :] = enc
        else:
            out[..., y:y + h, x:x + w] = enc
        return out

    # ---------------------------------------------------------------- primitives
    def _fill(self, p, srcs, dst, tr):
        fd = self.fmt_of(dst, p.get("dst_fmt", p.get("fmt")), "dst")
        self.gate(fd, "dst")
        if p.get("color_word") is not None:
            word = int(p["color_word"]) & 0xFFFFFFFF
        elif p.get("value") is not None:
            word = 0x01010101 * (int(p["value"]) & 255)
        else:
            raise SimError("P.fill needs color_word or value")
        y, x, h, w, _, _ = self.rect(p, dst, fd)
        self.use(tr, "P.fill", "ppa.fill", draws=1)
        b = [(word >> (8 * j)) & 255 for j in range(4)]
        if fd == "ARGB8888":
            enc = np.broadcast_to(np.array(b, np.uint8), (h, w, 4))
        elif fd == "RGB888":
            enc = np.broadcast_to(np.array(b[:3], np.uint8), (h, w, 3))
        elif fd == "RGB565":
            enc = np.full((h, w), word & 0xFFFF, np.uint16)
        else:                                                   # GRAY8: low byte (fill does no conversion)
            enc = np.full((h, w), b[0], np.uint8)
        return self.put(np.asarray(dst), fd, y, x, enc)

    def _copy(self, p, srcs, dst, tr):
        if len(srcs) != 1:
            raise SimError("P.copy needs one src")
        fs = self.fmt_of(srcs[0], p.get("src_fmt"))
        fd = self.fmt_of(dst, p.get("dst_fmt", p.get("fmt")), "dst")
        self.gate(fs, "src")
        self.gate(fd, "dst")
        y, x, h, w, dy, dx = self.rect(p, dst, fd, srcs[0], fs)
        self.use(tr, "P.copy", "ppa.copy", draws=1)
        v = self.to_lanes(self.sl(np.asarray(srcs[0]), fs, dy, dx, h, w), fs, tr, "P.copy")
        return self.put(np.asarray(dst), fd, y, x, self.from_lanes(v, fd, tr, "P.copy", p.get("gray_w")))

    def _palette(self, p):
        if p.get("palette") is not None:
            return self.palette_lanes(p["palette"])
        if p.get("table") is not None:
            t = np.asarray(p["table"], np.int64)
            if t.shape == (256,):
                return np.stack([t, t, t, np.full(256, 255, np.int64)], -1)
            return self.palette_lanes(t)
        raise SimError("P.lut needs palette or table")

    def _lut(self, p, srcs, dst, tr):
        if len(srcs) != 1 or np.asarray(srcs[0]).dtype != np.uint8:
            raise SimError("P.lut needs one L8 uint8 index src")
        fs = str(p.get("src_fmt", "L8")).upper()
        if fs not in ("L8", "L4"):
            raise UnsupportedError("esp32p4_ppa: CLUT inputs are L8 / L4")
        fd = self.fmt_of(dst, p.get("dst_fmt", p.get("fmt")), "dst")
        self.gate(fd, "dst")
        idx = np.asarray(srcs[0])
        y, x, h, w, dy, dx = self.rect(p, dst, fd, idx, "L8")
        if fs == "L4" and (w % 2 or dx % 2):
            raise LimitError("esp32p4_ppa: L4 block width and x offset must be even (TRM p.2260)")
        pal = self._palette(p)
        i = idx[..., dy:dy + h, dx:dx + w].astype(np.int64)
        if fs == "L4":
            i = i & 15
        self.use(tr, "P.lut", "ppa.lut", draws=1)
        return self.put(np.asarray(dst), fd, y, x, self.from_lanes(pal[i], fd, tr, "P.lut", p.get("gray_w")))

    def _alpha(self, A, mode, tr, prim):
        kind, v = (mode if isinstance(mode, (tuple, list)) else (mode, 0))
        kind = str(kind)
        if kind == "keep":
            return A
        if kind == "fix":
            self.use(tr, prim, "ppa.alpha.fix")
            return np.full_like(A, int(v))
        if kind == "scale":
            self.use(tr, prim, "ppa.alpha.scale")
            return RL.alpha_scale_shr8(A, int(v))
        if kind == "invert":
            self.use(tr, prim, "ppa.alpha.invert")
            return 255 - A
        raise SimError(f"alpha mode {mode!r}")

    def lerp_sem(self):
        if self.lerp_rule == TABLE_RULE:
            from . import ppa_blend
            if ppa_blend.available():
                return Semantic("ppa.blend.lerp.measured_table", "measured", "measured out[a][b][f] table "
                                f"({ppa_blend.table_path().name}, prof_diag3)", "diag3")
            return Semantic("ppa.blend.lerp.measured_table", "measured", "no table installed: its closed form "
                            "ppa_srcover (equal on all 16,777,216 entries)", "")
        if self.lerp_rule is None:
            return Semantic("ppa.blend.lerp", "unmeasured", "opaque-background lerp, integer rule unknown "
                            "(bench: +-1 LSB, position-dependent)", "")
        st = self.lerp_status if self.lerp_status in ("measured", "documented", "inferred") else \
            RL.RULE_STATUS.get(self.lerp_rule, ("unmeasured", ""))[0]
        return Semantic(f"ppa.blend.lerp.{self.lerp_rule}", st, self.lerp_rule, "descriptor caps.blend.lerp.rule")

    def _blend(self, p, srcs, dst, tr):
        if len(srcs) != 2:
            raise SimError("P.blend needs src = [bg, fg]")
        bg, fg = (np.asarray(s) for s in srcs)
        fb = self.fmt_of(bg, p.get("bg_fmt"))
        ff = self.fmt_of(fg, p.get("fg_fmt"))
        fd = self.fmt_of(dst, p.get("dst_fmt", p.get("fmt")), "dst")
        self.gate(fb, "src")
        self.gate(fd, "dst")
        y, x, h, w, dy, dx = self.rect(p, dst, fd, bg, fb)
        fdy, fdx = (int(v) for v in p.get("fg_offset", (dy, dx)))
        if fb in ("L8", "L4"):
            Bv = self._palette({"palette": p.get("bg_palette"), "table": p.get("bg_table")})[
                bg[..., dy:dy + h, dx:dx + w].astype(np.int64)]
            self.use(tr, "P.blend", "ppa.lut")
        else:
            Bv = self.to_lanes(self.sl(bg, fb, dy, dx, h, w), fb, tr, "P.blend")
        if ff in ("A8", "A4"):
            a = fg[..., fdy:fdy + h, fdx:fdx + w].astype(np.int64)
            if ff == "A4":
                a = (a & 15) * 17
            r, g, b = p.get("fg_rgb", (0, 0, 0))
            Fv = np.stack([np.full(a.shape, b), np.full(a.shape, g), np.full(a.shape, r), a], -1).astype(np.int64)
        elif ff in ("L8", "L4"):
            Fv = self._palette({"palette": p.get("fg_palette"), "table": p.get("fg_table")})[
                fg[..., fdy:fdy + h, fdx:fdx + w].astype(np.int64)]
            self.use(tr, "P.blend", "ppa.lut")
        else:
            if fdy < 0 or fdx < 0 or fdy + h > self.hw(fg, ff)[0] or fdx + w > self.hw(fg, ff)[1]:
                raise LimitError("esp32p4_ppa: foreground block outside its picture")
            Fv = self.to_lanes(self.sl(fg, ff, fdy, fdx, h, w), ff, tr, "P.blend")
        Ab = self._alpha(Bv[..., 3], p.get("bg_alpha", "keep"), tr, "P.blend")
        Af = self._alpha(Fv[..., 3], p.get("fg_alpha", "keep"), tr, "P.blend")
        Ab, Af = np.broadcast_arrays(Ab, Af)
        if p.get("bypass"):
            out = Bv.copy()
            if ff in ("A8", "A4"):
                out[..., 3] = Af
            self.use(tr, "P.blend", "ppa.copy", draws=1)
            return self.put(np.asarray(dst), fd, y, x, self.from_lanes(out, fd, tr, "P.blend", p.get("gray_w")))
        out = np.empty(np.broadcast_shapes(Bv.shape, Fv.shape), np.int64)
        if np.all(Ab == 255):
            sem = self.use(tr, "P.blend", self.lerp_sem(), draws=1)
            fn = RL.LERP_RULES.get(self.lerp_rule, RL.lerp_rnd255) if self.lerp_rule else RL.lerp_rnd255
            if self.lerp_rule == TABLE_RULE:                   # measured table, or its closed form if absent
                from . import ppa_blend
                fn = ppa_blend.table_lerp if ppa_blend.available() else RL.ppa_srcover
            xs = (np.arange(w) + x)[None, :]
            for c in range(3):
                if fn is RL.lerp_parity255:
                    out[..., c] = fn(Bv[..., c], Fv[..., c], Af, xs)
                else:
                    out[..., c] = fn(Bv[..., c], Fv[..., c], Af)
            out[..., 3] = 255
            del sem
        else:
            self.use(tr, "P.blend", "ppa.blend.general", draws=1)
            ab, af = Ab / 255.0, Af / 255.0
            ao = ab + af - ab * af
            for c in range(3):
                num = Bv[..., c] * ab * (1 - af) + Fv[..., c] * af
                out[..., c] = np.where(ao > 0, np.floor(num / np.where(ao > 0, ao, 1) + 0.5), 0).astype(np.int64)
            out[..., 3] = np.floor(ao * 255 + 0.5).astype(np.int64)
        out = np.clip(out, 0, 255)
        return self.put(np.asarray(dst), fd, y, x, self.from_lanes(out, fd, tr, "P.blend", p.get("gray_w")))

    def _rop(self, p, srcs, dst, tr):
        if str(p.get("kind", "colorkey")) != "colorkey" or len(srcs) != 2:
            raise UnsupportedError("esp32p4_ppa: only the colour key (src = [bg, fg]) exists")
        sem = _status_sem("ppa.colorkey", self.colorkey_status,
                          f"range test, inclusive={self.colorkey_inclusive}, AND over R,G,B", "")
        self.use(tr, "P.rop", sem)
        bg, fg = (np.asarray(s) for s in srcs)
        fb, ff = self.fmt_of(bg, p.get("bg_fmt")), self.fmt_of(fg, p.get("fg_fmt"))
        fd = self.fmt_of(dst, p.get("dst_fmt", p.get("fmt")), "dst")
        self.gate(fd, "dst")
        y, x, h, w, dy, dx = self.rect(p, dst, fd, bg, fb)
        Bv = self.to_lanes(self.sl(bg, fb, dy, dx, h, w), fb, tr, "P.rop")
        Fv = self.to_lanes(self.sl(fg, ff, dy, dx, h, w), ff, tr, "P.rop")

        def inr(v, rng):
            if rng is None:
                return np.zeros(v.shape[:-1], bool)
            lo, hi = (np.array([c[2], c[1], c[0]], np.int64) for c in rng)    # (r,g,b) -> lanes B,G,R
            if self.colorkey_inclusive:
                return np.all((v[..., :3] >= lo) & (v[..., :3] <= hi), -1)
            return np.all((v[..., :3] > lo) & (v[..., :3] < hi), -1)
        bi, fi = inr(Bv, p.get("bg_range")), inr(Fv, p.get("fg_range"))
        r, g, b = p.get("default_rgb", (0, 0, 0))
        dflt = np.array([b, g, r, 255], np.int64)
        if (~bi & ~fi).any():                                 # normal blend region needs the lerp rule
            blended = self._blend({**p, "y": 0, "x": 0, "offset": (dy, dx), "h": h, "w": w, "dst_fmt": "ARGB8888"},
                                  [bg, fg], np.zeros((h, w, 4), np.uint8), tr).astype(np.int64)
        else:
            blended = Bv
        out = np.where((fi & ~bi)[..., None], Bv,
                       np.where((bi & ~fi)[..., None], Fv if p.get("reverse") else Bv,
                                np.where((bi & fi)[..., None], dflt, blended)))
        return self.put(np.asarray(dst), fd, y, x, self.from_lanes(out, fd, tr, "P.rop"))

    def _transform(self, p, srcs, dst, tr):
        if len(srcs) != 1:
            raise SimError("P.transform needs one src")
        s = np.asarray(srcs[0])
        if np.shares_memory(s, dst):
            raise LimitError("esp32p4: SRM input and output buffers must differ (IDF PPA guide)")
        fs, fd = self.fmt_of(s, p.get("src_fmt")), self.fmt_of(dst, p.get("dst_fmt", p.get("fmt")), "dst")
        self.gate(fs, "src")
        self.gate(fd, "dst")
        v = self.to_lanes(s, fs, tr, "P.transform")
        rot = int(p.get("rotate", {"rot90": 90, "rot180": 180, "rot270": 270}.get(str(p.get("kind", "")), 0)))
        k = (rot // 90) % 4                    # CCW: (x, y) -> (y, W-1-x) for 90 = np.rot90 on (H, W)
        v = np.rot90(v, k, axes=(-3, -2))
        if p.get("mirror_x"):
            v = v[..., :, ::-1, :]
        if p.get("mirror_y"):
            v = v[..., ::-1, :, :]
        self.use(tr, "P.transform", "ppa.transform", draws=1)
        y, x = int(p.get("y", 0)), int(p.get("x", 0))
        H, W = self.hw(dst, fd)
        if y + v.shape[-3] > H or x + v.shape[-2] > W:
            raise LimitError("transformed block does not fit the output picture")
        return self.put(np.asarray(dst), fd, y, x, self.from_lanes(v, fd, tr, "P.transform", p.get("gray_w")))

    def _bilinear(self, v, sy, sx, oh, ow):
        """Parameterised bilinear model (unmeasured): sample point per bl_phase, weights quantised to bl_wbits."""
        H, W = v.shape[-3], v.shape[-2]
        q = 1 << self.bl_wbits

        def coords(n_out, n_in, s):
            o = np.arange(n_out, dtype=np.float64)
            pos = (o + 0.5) / s - 0.5 if self.bl_phase == "center" else o / s
            pos = np.clip(pos, 0, n_in - 1)
            i0 = np.floor(pos).astype(np.int64)
            i1 = np.minimum(i0 + 1, n_in - 1)
            f = np.floor((pos - i0) * q + 0.5).astype(np.int64)
            return i0, i1, f
        y0, y1, fy = coords(oh, H, sy)
        x0, x1, fx = coords(ow, W, sx)
        a = v[..., y0, :, :][..., :, x0, :]
        b = v[..., y0, :, :][..., :, x1, :]
        c = v[..., y1, :, :][..., :, x0, :]
        d = v[..., y1, :, :][..., :, x1, :]
        fx_ = fx[None, :, None]
        fy_ = fy[:, None, None]
        top = a * (q - fx_) + b * fx_
        bot = c * (q - fx_) + d * fx_
        return (top * (q - fy_) + bot * fy_ + (q * q // 2)) // (q * q)

    def _resample(self, p, srcs, dst, tr):
        if len(srcs) != 1:
            raise SimError("P.resample needs one src")
        s = np.asarray(srcs[0])
        if np.shares_memory(s, dst):
            raise LimitError("esp32p4: scaler input and output buffers must differ (IDF PPA guide)")
        fs, fd = self.fmt_of(s, p.get("src_fmt")), self.fmt_of(dst, p.get("dst_fmt", p.get("fmt")), "dst")
        self.gate(fs, "src")
        self.gate(fd, "dst")
        sx, sy = (q16(v) for v in p.get("scale", (0.5, 0.5)))
        if not (1 / 16 <= sx < 256 and 1 / 16 <= sy < 256):
            raise LimitError("esp32p4: SRM scale must be in [1/16, 256)")
        r0, c0, hh, ww = (int(v) for v in p.get("src_rect", (0, 0) + self.hw(s, fs)))
        oh, ow = int(sy * hh), int(sx * ww)                     # driver: floor(scale * block size), ppa_srm.c:212
        if oh == 0 or ow == 0 or oh > 8191 or ow > 8191:
            raise LimitError("esp32p4: scaled block size must be 1..8191 (TRM p.2266-2267)")
        v = self.to_lanes(s[..., r0:r0 + hh, c0:c0 + ww, :] if fs in ("ARGB8888", "RGB888")
                          else s[..., r0:r0 + hh, c0:c0 + ww], fs, tr, "P.resample")
        if fs == "ARGB8888" and fd == "ARGB8888":
            self.use(tr, "P.resample", "ppa.resample.alpha_lane")
        if (sx, sy) == (0.25, 0.25) and self.resample_rule == "box2_rnd":     # measured, middle taps
            self.use(tr, "P.resample", "ppa.resample.box4_mid", draws=1)
            v = v[..., :4 * oh, :4 * ow, :]
            out = RL.box2_rnd(v[..., 1::4, 1::4, :], v[..., 1::4, 2::4, :], v[..., 2::4, 1::4, :], v[..., 2::4, 2::4, :])
            if fs in ("RGB888", "RGB565", "GRAY8"):
                out[..., 3] = 255
        elif (sx, sy) == (0.5, 0.5) and self.resample_rule == "box2_rnd":
            self.use(tr, "P.resample", "ppa.resample.box2_rnd", draws=1)
            v = v[..., :2 * oh, :2 * ow, :]
            out = RL.box2_rnd(v[..., 0::2, 0::2, :], v[..., 0::2, 1::2, :], v[..., 1::2, 0::2, :], v[..., 1::2, 1::2, :])
            if fs in ("RGB888", "RGB565", "GRAY8"):
                out[..., 3] = 255
        elif self.resample_rule == "box2_rnd":   # the measured SRM rule at every k/16 scale
            self.use(tr, "P.resample", "ppa.resample.srm", draws=1)
            out = RL.ppa_srm(v, int(round(sx * 16)), int(round(sy * 16)))
            if fs in ("RGB888", "RGB565", "GRAY8"):
                out[..., 3] = 255
        else:
            self.use(tr, "P.resample", "ppa.resample.bilinear", draws=1)
            out = self._bilinear(v, sy, sx, oh, ow)
        y, x = int(p.get("y", 0)), int(p.get("x", 0))
        H, W = self.hw(dst, fd)
        if y + oh > H or x + ow > W:
            raise LimitError("esp32p4: scaled block does not fit the output picture")
        return self.put(np.asarray(dst), fd, y, x, self.from_lanes(out, fd, tr, "P.resample", p.get("gray_w")))

    def _cconv(self, p, srcs, dst, tr):
        if not self.rev3:
            raise UnsupportedError("esp32p4_ppa: RGB->GRAY8 needs chip rev >= 3.0 (P4 ECO5); this board is "
                                   f"rev {self.rev if self.rev is not None else 'unknown'}")
        w = tuple(int(v) for v in p.get("weights", (85, 86, 85)))
        if sum(w) != 256 or any(not 0 <= v <= 255 for v in w):
            raise LimitError("esp32p4: RGB2GRAY weights are 8 bit and must sum to 256")
        s = np.asarray(srcs[0])
        fs = self.fmt_of(s, p.get("src_fmt"))
        v = self.to_lanes(s, fs, tr, "P.cconv")
        out = self.from_lanes(v, "GRAY8", tr, "P.cconv", w)
        self.use(tr, "P.cconv", "ppa.cconv.rgb2gray", draws=1)
        return self.put(np.asarray(dst), "GRAY8", int(p.get("y", 0)), int(p.get("x", 0)), out)

    def _dma2d(self, p, srcs, dst, tr):
        """3-byte pixel CSC: rows of matrix (A, B, C, D) per output byte, signed; model floor((.)/256), clamp."""
        self.use(tr, "P.dma2d", "ppa.dma2d.csc", draws=1)
        m = np.asarray(p["matrix"], np.int64)                  # (3, 4)
        s = np.asarray(srcs[0]).astype(np.int64)               # (..., H, W, 3) raw bytes x, y, z
        q = (s[..., 0:1] * m[:, 0] + s[..., 1:2] * m[:, 1] + s[..., 2:3] * m[:, 2] + m[:, 3]) >> 8
        return np.clip(q, 0, 255).astype(np.uint8)


__all__ = ["EspPpa", "q16", "REV3"]
_ = (Trace, UnmeasuredError, pick_const)
