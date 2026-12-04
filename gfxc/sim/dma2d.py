"""STM32N6 DMA2D simulator (; secondary engine unit `dma2d` of the stm32n6 board).

The DMA2D datapath for the operations the compiler records is the same integer pipeline as the ESP32-P4 PPA BLEND
model in gfxc.sim.ppa (ARGB8888 little-endian words, bytes B, G, R, A; RGB888 bytes B, G, R; L8 + CLUT; source-over
with a fixed foreground alpha over an opaque background), with the N6 rules measured on the NUCLEO-N657:
  lerp       floor((a*fg + (255-a)*bg)/255) per lane, alpha 255 = gfxc.rules.lerp_floor255
             (0/16,777,216 per lane in M2M_BLEND alpha REPLACE, BLEND_FG and BLEND_BG)
  RGB565 in  bit replication; ARGB8888 -> RGB565 / RGB888 truncation / alpha drop (all 65,536 inputs)
  CLUT       identity index map, ARGB8888 and RGB888 entries (all 256 indices)
  copy/fill  exact
  limits     16383 px per line, 65535 lines; 4-byte ARGB alignment is the emitter's job
Not modelled: general blend with non-opaque layers (differs from floor(x/255) only at alpha 0 + 0), alpha
invert + COMBINE (mismatch vs the host rule), no scaling, rotation, colour keys or grey output (no such DMA2D
operation). The class reuses EspPpa's format codecs and rectangles; only its name, its primitive set, its limits and
its evidence differ, so traces say which engine and which measurement each value rests on."""
from __future__ import annotations

import numpy as np

from .core import SimError, Semantic, UnsupportedError
from .ppa import EspPpa

N6 = "NUCLEO-N657"
_S = [
    Semantic("ppa.cvt.argb8888", "measured", "identity (bytes B,G,R,A)", f"{N6}  (copy / PFC exact)"),
    Semantic("ppa.cvt.rgb888", "measured", "B,G,R bytes; alpha 255 on input, dropped on output", f"{N6} "),
    Semantic("ppa.fill", "measured", "R2M fill writes the colour word", ""),
    Semantic("ppa.copy", "measured", "M2M / M2M_PFC copy", ""),
    Semantic("ppa.lut", "measured", "L8 index -> CLUT entry (identity map), ARGB8888 / RGB888 entries", f"{N6} "),
    Semantic("ppa.alpha.fix", "measured", "alpha REPLACE: A' = v", f"{N6} "),
    Semantic("ppa.alpha.scale", "measured", "alpha COMBINE: A' = floor(A*v/255)", f"{N6} "),
    Semantic("ppa.alpha.invert", "measured", "A' = 255 - A", f"{N6} "),
    Semantic("ppa.blend.general", "unmeasured", "non-opaque background (floor(x/255) model; alpha 0+0 differs)",
             ""),
    Semantic("ppa.rgb565.expand", "measured", "RGB565 -> 8 bit by bit replication", f"{N6}  (65,536 codes)"),
    Semantic("ppa.cvt.rgb565_out", "measured", "ARGB8888 -> RGB565 truncation", f"{N6}  (65,536 words)"),
    Semantic("ppa.limit", "measured", "16383 px per line, 65535 lines", f"{N6} "),
    Semantic("d2d.out_rbs", "measured", "OPFCCR.RBS: output lanes R and B swapped (RGB888 bytes R, G, B)",
             f"{N6}  pfc_out_rbs (ARGB8888, 0 mismatches); RGB565 -> RGB888: C4 board check"),
]


class Dma2D(EspPpa):
    name = "stm32n6_dma2d"
    boards = ("dma2d", "stm32n6_dma2d")
    formats_write = ("ARGB8888", "RGB888", "RGB565")
    max_wh = (16383, 65535)
    size_source = "(NLR PL 14 bit, NL 16 bit)"
    SEM = {**EspPpa.SEM, **{s.id: s for s in _S}}

    def __init__(self, strict: bool = True, descriptor: dict | None = None):
        d = dict(descriptor or {})
        d.setdefault("lerp_rule", "lerp_floor255")
        d.setdefault("lerp_status", "measured")
        d.setdefault("rgb565_expand", "replicate")
        d.setdefault("rgb565_status", "measured")
        super().__init__(strict, d)

    def dispatch(self):
        full = super().dispatch()
        return {k: full[k] for k in ("P.fill", "P.copy", "P.lut", "P.blend")}

    def _copy(self, p, srcs, dst, tr):
        """M2M / M2M_PFC copy; params rbs: the output red / blue swap (OPFCCR.RBS, gfx_copy_rb) on a PFC copy."""
        if not p.get("rbs"):
            return super()._copy(p, srcs, dst, tr)
        if len(srcs) != 1:
            raise SimError("P.copy needs one src")
        fs = self.fmt_of(srcs[0], p.get("src_fmt"))
        fd = self.fmt_of(dst, p.get("dst_fmt", p.get("fmt")), "dst")
        if fs != "RGB565" or fd not in ("RGB888", "ARGB8888"):
            raise UnsupportedError("stm32n6_dma2d: the red / blue swap copy is RGB565 -> RGB888 / ARGB8888 only "
                                   "(gfx_copy_rb)")
        self.gate(fd, "dst")
        y, x, h, w, dy, dx = self.rect(p, dst, fd, srcs[0], fs)
        self.use(tr, "P.copy", "ppa.copy", draws=1)
        v = self.to_lanes(self.sl(np.asarray(srcs[0]), fs, dy, dx, h, w), fs, tr, "P.copy")
        self.use(tr, "P.copy", "d2d.out_rbs")
        v = v[..., [2, 1, 0, 3]]
        return self.put(np.asarray(dst), fd, y, x, self.from_lanes(v, fd, tr, "P.copy"))

    def gate(self, fmt, role):
        if fmt == "GRAY8":
            raise UnsupportedError("stm32n6_dma2d: no GRAY8 / 1-byte output (outputs ARGB8888, RGB888, RGB565, "
                                   "ARGB1555, ARGB4444)")
        super().gate(fmt, role)
