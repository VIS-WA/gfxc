"""D/AVE 2D (RA8P1 DRW, HW rev 0x0fbe0107 "D/AVE 2DT-S 1.7", Dave2D 3.8.0) bit-exact primitive simulator.

Native 32-bit format ARGB8888 as a little-endian word, so memory bytes are B,G,R,A (byte j = lane j; d2 colour
words and d2_settexopparam per-channel constants map the same way). Pipeline per pixel:
  texel (texture format -> ARGB8888, optional 256-entry CLUT)
  -> texop per channel with driver constants (c1, c2): t = c1 + trunc0(x*(c2-c1)/255)
     zero (0,0) one (255,255) replace (p1,p1) copy (0,255) invert (255,0) multiply (0,p1) invmultiply (p1,0)
     blend (p1,p2)
  -> blend dst' = min(255, Fs*t + Fd*d), Fs/Fd in {zero, one, alpha, one_minus_alpha} (alpha = source alpha)
     one/zero and one/one measured; alpha factors unmeasured.
Board sources: BOARD = boards/renesas_ra8p1/ / (project root).
"""
from __future__ import annotations

import numpy as np

from .base import Engine, lanes_of, pick_const
from .core import LimitError, MemoryRuleError, Semantic, SimError, Trace, UnsupportedError
from . import rules as R

_S = [
    Semantic("dave.read.argb8888", "measured", "identity (bytes B,G,R,A)", "(MNIST CNN plane)"),
    Semantic("dave.read.i8", "measured", "I8 without CLUT -> (i,i,i,i)", ""),
    Semantic("dave.read.a8", "measured", "A8 replicated on R,G,B: (a,a,a,a)",
             "(alpha8 texture copy / point / bilinear into A8 exact); UM p3720"),
    Semantic("dave.read.rgb565", "measured", "bit replication (r5<<3|r5>>2, g6<<2|g6>>4, b5<<3|b5>>2), A = expanded B",
             "(all 65,536 values into ARGB8888)"),
    Semantic("dave.write.argb8888", "measured", "identity", ""),
    Semantic("dave.write.a8", "measured", "A8 framebuffer stores the alpha lane",
             "(I8+CLUT texop copy -> A8 = CLUT alpha, 22 cases 0 mismatches, BGR random); UM p3695"),
    Semantic("dave.write.rgb565", "unmeasured", "assumed truncation", "; catalogue section 7 gap"),
    Semantic("dave.clut", "measured", "I8 + d2_mode_clut: texel = clut[index] (256 x ARGB8888, identity index)",
             ""),
    Semantic("dave.texop", "measured", "t = c1 + trunc0(x*(c2-c1)/255) per channel with the driver's (c1,c2)",
             "(134M cases)"),
    Semantic("dave.blend.one_zero", "measured", "dst' = t", "mul_dst0_one_zero"),
    Semantic("dave.blend.one_one", "measured", "dst' = min(255, d + t)", ""),
    Semantic("dave.blend.zero_one", "inferred", "dst' = d (no change)", "trivial; not run"),
    Semantic("dave.blend.zero_zero", "inferred", "dst' = 0", "trivial; not run"),
    Semantic("dave.blend.alpha", "unmeasured", "assumed floor(v*a/255) for alpha / one_minus_alpha factors",
             "(factors documented, rounding unmeasured; catalogue section 7)"),
    Semantic("dave.fill.colour", "documented", "d2_fm_color fill writes the colour", "UM p3695; DRV"),
    Semantic("dave.src.out_of_range", "unmeasured", "texels outside the texture with texturemode 0 (assumed not drawn)",
             "not exercised"),
    Semantic("dave.resample.bilinear_2to1", "measured",
             "2:1 bilinear (texture coordinate 2k + 0.5, weight 128): per axis floor((p + q) / 2), rules.dave_bl2_2to1",
             "(both axes exhaustive, 65,536 pairs x 4 lanes); (2-D: u first, 8-bit intermediate, "
             "0/262,144 lanes)"),
    Semantic("dave.resample.decimate", "measured", "point sampling s(r*k + phase), r = 2 or 4, any phase",
             "(2:1 phases (0,0), (1,1), (0,1) and 4:1 phase 3, 0/32,768 lanes each)"),
    Semantic("dave.resample.map_point", "measured",
             "explicit 16.16 mapping (gfx_resample_map): index = clamp(floor((u0 + k step) / 65536)), exact integer "
             "accumulation", "(26 cases incl. 240->96, 120->96, 160x120->96, 48->96, 96->224, 0 mismatches)"),
    Semantic("dave.resample.map_bilinear", "measured",
             "explicit 16.16 mapping: taps floor(u), floor(u)+1 each clamped, w = frac >> 8, per axis "
             "floor((a(256-w)+bw)/256), u first (8-bit intermediate) then v",
             "(17 cases incl. negative u0 upscales, 0 mismatches; texture pitch < 2048 texels)"),
    Semantic("dave.resample.other", "unmeasured",
             "other ratios: d2_blitcopy mapping (step floor(65536 sw / dw), start step/2, -0.5 texel when filtered), "
             "per-axis rules.lerp8_floor with clamped taps",
             "(per-axis weight rule and sampling point measured; edge clamping and composition not)"),
    Semantic("dave.transform", "documented", "rot90/180/270/mirror via affine texture mapping: data movement",
             "UM p3719; (translate only measured)"),
    Semantic("dave.rop.satsub", "measured", "max(0,a-b) = invert(sat(invert(a)+b)), 3 passes", ""),
    Semantic("dave.rop.max", "measured", "max4: max(a,b) = b + satsub(a,b), 4 passes, exact", ""),
    Semantic("dave.rop.min", "measured", "min5: min(a,b) = ~(~b + satsub(b,a)), 5 passes, exact", ""),
    Semantic("dave.rop.min6", "measured", "min6: min(a,b) = satsub(a, satsub(a,b)), 6 passes, exact", ""),
    Semantic("dave.limit.size", "documented", "source and destination at most 2048 x 1024", ""),
    Semantic("dave.mem.sdram", "measured", "SDRAM not usable in the project build", ""),
]

TEXOPS = ("zero", "one", "replace", "copy", "invert", "multiply", "invmultiply", "blend")
BLEND_F = ("zero", "one", "alpha", "one_minus_alpha")
MODES = {   # P.blend mode -> texop, colour/alpha blend (sf, df)
    "copy": ("copy", ("one", "zero")), "src": ("copy", ("one", "zero")),
    "add": ("copy", ("one", "one")),
    "mac": ("multiply", ("one", "one")),
    "mul_const": ("multiply", ("one", "zero")),
    "complement": ("invert", ("one", "zero")),
    "invmul": ("invmultiply", ("one", "zero")),
    "clear": ("zero", ("one", "zero")),
    "src_over": ("copy", ("alpha", "one_minus_alpha")),
}


def lerp_trunc0(x, c1, c2):
    """c1 + trunc0(x*(c2-c1)/255)."""
    x, c1, c2 = (np.asarray(v, np.int64) for v in (x, c1, c2))
    n = x * (c2 - c1)
    return c1 + np.sign(n) * (np.abs(n) // 255)


class Dave2D(Engine):
    name = "dave2d"
    boards = ("ra8p1", "ek-ra8p1", "dave2d", "drw")
    native32 = "ARGB8888"
    chan = {"B": 0, "G": 1, "R": 2, "A": 3}
    formats_read = ("ARGB8888", "A8", "I8", "RGB565")
    formats_write = ("ARGB8888", "A8", "RGB565")
    max_wh = (2048, 1024)
    size_source = ""
    limit_semantics = "view"     # rows of the drawn view, allocation width (runtime/dave gfx_dave.c, RUNTIME_LIMITS)
    rounding_rule = "dave_floor255"
    SEM = {s.id: s for s in _S}

    fused_mac = True

    def mac_coef(self, c, mask):
        """c per lane, 0 where the chain does not draw (floor(s*0/255) = 0)."""
        m = np.asarray(c, np.uint16)
        return m if mask is None else m * mask

    def mac_term(self, s, m, out):
        """texop multiply (c1, c2) = (0, c) of the mac mode: lerp_trunc0 = floor(s*c/255) for s, c >= 0 (uint16)."""
        np.multiply(s, m, out=out, dtype=np.uint16)
        return np.floor_divide(out, 255, out=out)

    def dispatch(self):
        return {"P.copy": self._copy, "P.fill": self._fill, "P.blend": self._blend, "P.lut": self._lut,
                "P.resample": self._resample, "P.transform": self._transform, "P.rop": self._rop}

    def default_1byte(self, role):
        return "A8"

    # ---------------------------------------------------------------- formats
    def decode(self, fmt, a, tr, prim):
        if fmt == "ARGB8888":
            self.use(tr, prim, "dave.read.argb8888")
            return a.astype(np.int64)
        a = np.asarray(a)
        out = np.empty(a.shape + (4,), np.int64)
        if fmt in ("I8", "A8"):
            self.use(tr, prim, "dave.read.i8" if fmt == "I8" else "dave.read.a8")
            out[...] = a[..., None]
        elif fmt == "RGB565":
            self.use(tr, prim, "dave.read.rgb565")
            v = a.astype(np.int64)
            out[..., 2] = R.expand5((v >> 11) & 31)
            out[..., 1] = R.expand6((v >> 5) & 63)
            out[..., 0] = R.expand5(v & 31)
            out[..., 3] = out[..., 0]                # alpha = expanded blue
        else:
            raise UnsupportedError(f"dave2d: cannot read {fmt}")
        return out

    def encode(self, fmt, v, tr, prim):
        if fmt == "ARGB8888":
            self.use(tr, prim, "dave.write.argb8888")
            return v.astype(np.uint8)
        if fmt == "A8":
            self.use(tr, prim, "dave.write.a8")
            return v[..., 3].astype(np.uint8)
        if fmt == "RGB565":
            self.use(tr, prim, "dave.write.rgb565")
            return (((v[..., 2] >> 3) << 11) | ((v[..., 1] >> 2) << 5) | (v[..., 0] >> 3)).astype(np.uint16)
        raise UnsupportedError(f"dave2d: cannot write {fmt} (framebuffer formats ARGB8888, A8, RGB565)")

    def check_placement(self, prim, call, p, srcs, dst, tr):
        mem = call.get("mem") or {}
        ms = [mem.get("dst")] + list(mem.get("src") or [])
        if any(m is not None and str(m).lower() == "sdram" for m in ms):
            self.use(tr, prim, "dave.mem.sdram")
            raise MemoryRuleError("dave2d: SDRAM is not usable in the project build")

    def check_size(self, prim, *whs):
        for (h, w) in whs:
            if w > 2048 or h > 1024:
                raise LimitError(f"dave2d: {prim} surface {w}x{h} exceeds 2048x1024")

    # ---------------------------------------------------------------- texop + blend
    def _texop_consts(self, p):
        """-> (c1, c2) int64 (4,) lanes in memory order (B,G,R,A)."""
        ops = p.get("texop", "copy")
        ops = [ops] * 4 if isinstance(ops, str) else list(ops)
        if len(ops) != 4:
            raise SimError("texop: one name or 4 names in memory lane order (B,G,R,A)")
        p1 = pick_const(p, "p1", 0)
        p2 = pick_const(p, "p2", 0)
        c1 = np.zeros(4, np.int64)
        c2 = np.zeros(4, np.int64)
        for j, op in enumerate(ops):
            op = str(op).lower()
            pair = {"zero": (0, 0), "one": (255, 255), "replace": (p1[j], p1[j]), "copy": (0, 255),
                    "invert": (255, 0), "multiply": (0, p1[j]), "invmultiply": (p1[j], 0),
                    "blend": (p1[j], p2[j])}.get(op)
            if pair is None:
                raise UnsupportedError(f"dave2d: texop {op} (known: {', '.join(TEXOPS)})")
            c1[j], c2[j] = pair
        return c1, c2

    def _bfn(self, sf, df, tr, prim):
        sf, df = sf.lower(), df.lower()
        for f in (sf, df):
            if f not in BLEND_F:
                raise UnsupportedError(f"dave2d: blend factor {f} (only {', '.join(BLEND_F)})")
        key = {("one", "zero"): "dave.blend.one_zero", ("one", "one"): "dave.blend.one_one",
               ("zero", "one"): "dave.blend.zero_one", ("zero", "zero"): "dave.blend.zero_zero"}.get((sf, df))
        if key is None:
            self.use(tr, prim, "dave.blend.alpha")

        def term(f, v, a):
            if f == "zero":
                return 0
            if f == "one":
                return v
            if f == "alpha":
                return (v * a) // 255
            return (v * (255 - a)) // 255

        def apply(t, d):
            if key is not None:
                self.use(tr, prim, key)
            a = t[..., 3:4]
            return np.minimum(term(sf, t, a) + term(df, d, a), 255)
        return apply

    def pipeline(self, p, tr, prim, mode=None):
        """compute(s, d) for texop + blend. Colour lanes use (sf, df); the alpha lane (asf, adf)."""
        if mode is not None:
            if mode not in MODES:
                raise UnsupportedError(f"dave2d: P.blend mode {mode} (known: {', '.join(list(MODES) + ['satsub'])})")
            texop, (sf, df) = MODES[mode]
            p = dict(p, texop=texop)
            if mode in ("mac", "mul_const", "invmul"):
                c = pick_const(p, "const")
                if c is None:
                    raise SimError(f"dave2d: mode {mode} needs const")
                p["p1"] = c
                p.pop("p1_word", None)
            asf, adf = sf, df
        else:
            sf, df = (str(v) for v in p.get("blend", (p.get("sf", "one"), p.get("df", "zero"))))
            asf, adf = (str(v) for v in p.get("alpha_blend", (p.get("asf", sf), p.get("adf", df))))
        c1, c2 = self._texop_consts(p)
        bc = self._bfn(sf, df, tr, prim)
        ba = self._bfn(asf, adf, tr, prim) if (asf, adf) != (sf, df) else None

        def compute(s, d):
            self.use(tr, prim, "dave.texop")
            t = lerp_trunc0(s, c1, c2)
            out = bc(t, d)
            if ba is not None:
                out[..., 3] = ba(t, d)[..., 3]
            return out
        return compute

    def _fmts(self, p, srcs, dst):
        dst_fmt = self.infer_fmt(dst, p.get("dst_fmt", p.get("fmt")), "dst")
        src_fmt = self.infer_fmt(srcs[0], p.get("src_fmt"), "src") if srcs else None
        return dst_fmt, src_fmt

    def _count(self, tr, prim, n):
        tr.add(prim, Semantic("dave.draw", "measured", "one engine draw", "-"), draws=n)

    # ---------------------------------------------------------------- primitives
    def _blend(self, p, srcs, dst, tr, prim="P.blend"):
        mode = p.get("mode")
        if mode == "satsub":
            if len(srcs) != 1:
                raise SimError("satsub needs one src")
            return self._rop(dict(p, kind="satsub"), [dst, srcs[0]], dst, tr)
        if mode in ("mul_tensor", "modulate"):
            raise UnsupportedError("dave2d: no tensor x tensor multiply (no src/dst colour blend factor)")
        if len(srcs) != 1:
            raise SimError(f"{prim} needs one src (texture)")
        dst_fmt, src_fmt = self._fmts(p, srcs, dst)
        f = self.pipeline(p, tr, prim, mode)
        out = self.draw(prim, p, dst, dst_fmt, srcs[0], src_fmt, f, tr, "dave.src.out_of_range")
        self._count(tr, prim, 1)
        return out

    def _copy(self, p, srcs, dst, tr):
        if tuple(int(v) for v in p.get("step", (1, 1))) != (1, 1):
            q = dict(p, filter="point", decimate=tuple(int(v) for v in p["step"]))
            q.pop("step")
            return self._resample(q, srcs, dst, tr, "P.copy")
        q = dict(p)
        q.setdefault("texop", "copy")
        q.setdefault("blend", ("one", "zero"))
        return self._blend(q, srcs, dst, tr, prim="P.copy")

    def _fill(self, p, srcs, dst, tr):
        dst_fmt = self.infer_fmt(dst, p.get("dst_fmt", p.get("fmt")), "dst")
        v = pick_const(p, "value")
        if v is None:
            v = pick_const(p, "color")
        if v is None:
            raise SimError("P.fill needs value / color_word")
        self.use(tr, "P.fill", "dave.fill.colour")
        out = self.draw("P.fill", p, dst, dst_fmt, None, None, lambda s, d: np.broadcast_to(v, d.shape), tr)
        self._count(tr, "P.fill", 1)
        return out

    def _lut(self, p, srcs, dst, tr):
        if len(srcs) != 1:
            raise SimError("P.lut needs one I8 index src")
        idx = np.asarray(srcs[0])
        if idx.dtype != np.uint8 or self.norm_fmt(p.get("src_fmt", "I8")) not in ("I8", "L8"):
            raise UnsupportedError("dave2d: CLUT input must be an I8 uint8 plane")
        if p.get("palette") is not None:
            pal = self.palette_lanes(p["palette"])
        elif p.get("table") is not None:
            pal = self.palette_lanes(self.table_to_palette(p["table"]))
        else:
            raise SimError("P.lut needs palette (CLUT words) or table")
        dst_fmt = self.infer_fmt(dst, p.get("dst_fmt", p.get("fmt")), "dst")
        if dst_fmt == "L8":                 # the runtime's L8 destination is the A8 framebuffer (gfx_dave.c)
            dst_fmt = "A8"
        q = dict(p)
        q.setdefault("texop", "copy")
        q.setdefault("blend", ("one", "zero"))
        f = self.pipeline(q, tr, "P.lut", q.get("mode"))
        self.use(tr, "P.lut", "dave.clut")
        # the CLUT expands I8 -> ARGB8888 before the texop: feed a decoded texture to draw()
        tex = pal[idx].astype(np.uint8)
        out = self.draw("P.lut", q, dst, dst_fmt, tex, "ARGB8888", f, tr, "dave.src.out_of_range")
        self._count(tr, "P.lut", 1)
        return out

    def _resample(self, p, srcs, dst, tr, prim="P.resample"):
        """Scale src (or src_rect = (sy, sx, sh, sw)) into the dst rectangle with the measured texture sampling: the d2_blitcopy mapping evaluated at each destination pixel's integer coordinate, bilinear per axis
        rules.lerp8_floor. decimate=(ry, rx) (P.copy with a step): s(sy + dy + ry*k, sx + dx + rx*k), offset = (dy, dx)
        the phase. 2:1 bilinear = rules.dave_bl2_2to1 (measured); other ratios use the same model, unmeasured."""
        if len(srcs) != 1:
            raise SimError(f"{prim} needs one src")
        dst_fmt, src_fmt = self._fmts(p, srcs, dst)
        self.check_fmt(src_fmt, "src", prim, srcs[0])
        self.check_fmt(dst_fmt, "dst", prim, dst)
        sb = self.to_bytes32(srcs[0])[0] if self.is32(src_fmt) else np.asarray(srcs[0])
        s = self.decode(src_fmt, sb, tr, prim)
        SH, SW = s.shape[-3], s.shape[-2]
        sy, sx, sh, sw = (int(v) for v in p.get("src_rect", (0, 0, SH, SW)))
        d32 = self.is32(dst_fmt)
        dbytes, packed = self.to_bytes32(dst) if d32 else (np.asarray(dst), False)
        H, W = self.hw(dbytes, dst_fmt)
        y, x, h, w, _, _ = self.region(dict(p, offset=(0, 0)), (H, W))
        self.check_size(prim, (h, W), (sh, SW))      # view rows (dst rectangle, source rectangle), allocation widths
        dy, dx = (int(v) for v in p.get("offset", (0, 0)))
        filt = str(p.get("filter", "bilinear")).lower()
        filt = {"nearest": "point", "ps": "point", "bl": "bilinear"}.get(filt, filt)
        if p.get("map") is not None:                 # gfx_resample_map: explicit 16.16 mapping (measured)
            u0, v0, stx, sty = (int(v) for v in p["map"])
            ss = s[..., sy:sy + sh, sx:sx + sw, :]
            u = u0 + stx * np.arange(w, dtype=np.int64)
            v = v0 + sty * np.arange(h, dtype=np.int64)
            iu, iv = u >> 16, v >> 16
            x0, x1 = np.clip(iu, 0, sw - 1), np.clip(iu + 1, 0, sw - 1)
            y0, y1 = np.clip(iv, 0, sh - 1), np.clip(iv + 1, 0, sh - 1)
            if filt == "point":
                self.use(tr, prim, "dave.resample.map_point")
                res = ss[..., y0, :, :][..., :, x0, :]
            else:
                self.use(tr, prim, "dave.resample.map_bilinear")
                wu, wv = ((u & 0xFFFF) >> 8)[:, None], ((v & 0xFFFF) >> 8)[:, None, None]

                def row(r):
                    return R.lerp8_floor(r[..., :, x0, :], r[..., :, x1, :], wu)
                res = R.lerp8_floor(row(ss[..., y0, :, :]), row(ss[..., y1, :, :]), wv)
        elif p.get("decimate") is not None:
            ry, rx = (int(v) for v in p["decimate"])
            iy, ix = sy + dy + ry * np.arange(h), sx + dx + rx * np.arange(w)
            if (ry, rx) not in ((2, 2), (4, 4)) or iy.min() < 0 or ix.min() < 0 or iy.max() >= SH or ix.max() >= SW:
                self.use(tr, prim, "dave.src.out_of_range" if (ry, rx) in ((2, 2), (4, 4)) else "dave.resample.other")
            iy, ix = np.clip(iy, 0, SH - 1), np.clip(ix, 0, SW - 1)
            self.use(tr, prim, "dave.resample.decimate")
            res = s[..., iy, :, :][..., :, ix, :]
        elif filt == "bilinear" and (sh, sw) == (2 * h, 2 * w) and (dy, dx) == (0, 0):
            self.use(tr, prim, "dave.resample.bilinear_2to1")
            ss = s[..., sy:sy + sh, sx:sx + sw, :]
            res = R.dave_bl2_2to1(ss[..., 0::2, 0::2, :], ss[..., 0::2, 1::2, :], ss[..., 1::2, 0::2, :],
                                  ss[..., 1::2, 1::2, :])
        else:
            self.use(tr, prim, "dave.resample.other")
            res = dave_resample(s[..., sy:sy + sh, sx:sx + sw, :], h, w, filt == "bilinear")
        out = self.write_back(dbytes, d32, packed, self.encode(dst_fmt, res, tr, prim), y, y + h, x, x + w)
        self._count(tr, prim, 1)
        return out

    def _transform(self, p, srcs, dst, tr):
        from .nema import _geom
        if len(srcs) != 1:
            raise SimError("P.transform needs one src")
        dst_fmt, src_fmt = self._fmts(p, srcs, dst)
        self.check_fmt(src_fmt, "src", "P.transform", srcs[0])
        self.check_fmt(dst_fmt, "dst", "P.transform", dst)
        sb = self.to_bytes32(srcs[0])[0] if self.is32(src_fmt) else np.asarray(srcs[0])
        t = _geom(self.decode(src_fmt, sb, tr, "P.transform"), str(p.get("kind", "rot90")).lower())
        self.use(tr, "P.transform", "dave.transform")
        d32 = self.is32(dst_fmt)
        dbytes, packed = self.to_bytes32(dst) if d32 else (np.asarray(dst), False)
        H, W = self.hw(dbytes, dst_fmt)
        self.check_size("P.transform", (H, W), t.shape[-3:-1])
        y, x = int(p.get("y", 0)), int(p.get("x", 0))
        h, w = t.shape[-3], t.shape[-2]
        if y + h > H or x + w > W:
            raise LimitError(f"transformed {h}x{w} does not fit dst {H}x{W} at ({y},{x})")
        out = self.write_back(dbytes, d32, packed, self.encode(dst_fmt, t, tr, "P.transform"), y, y + h, x, x + w)
        self._count(tr, "P.transform", 1)
        return out

    def _rop(self, p, srcs, dst, tr):
        """P.rop satsub/max/min with src=[a, b]: invert-blit / copy one-one / invert-blit passes."""
        kind = p.get("kind")
        if kind not in ("satsub", "max", "min", "min6"):
            raise UnsupportedError(f"dave2d: P.rop kind {kind} (satsub/max/min/min6 only; colour key is equality only)")
        if len(srcs) != 2:
            raise SimError("P.rop needs src=[a, b]")
        a, b = srcs
        base = {k: p[k] for k in ("x", "y", "w", "h", "fmt", "dst_fmt", "src_fmt") if k in p}
        sub = Trace()

        def run(call):
            return self.run(call, trace=sub)

        def satsub(out, x, y):
            out = run({"prim": "P.blend", "params": dict(base, mode="complement"), "src": [x], "dst": out})
            out = run({"prim": "P.blend", "params": dict(base, mode="add"), "src": [y], "dst": out})
            return run({"prim": "P.blend", "params": dict(base, mode="complement"), "src": [out], "dst": out})

        scratch = np.zeros_like(dst)
        if kind == "satsub":
            out = satsub(dst, a, b)
        elif kind == "max":                                  # max4: T = ~a; T += b; S = ~T; S += b
            out = satsub(dst, a, b)
            out = run({"prim": "P.blend", "params": dict(base, mode="add"), "src": [b], "dst": out})
        elif kind == "min":                                  # min5: S = satsub(b,a); S += ~b; O = ~S
            out = satsub(dst, b, a)
            out = run({"prim": "P.blend", "params": dict(base, texop="invert", blend=("one", "one")), "src": [b],
                       "dst": out})
            out = run({"prim": "P.blend", "params": dict(base, mode="complement"), "src": [out], "dst": out})
        else:                                                # min6: satsub(a, satsub(a,b))
            s = satsub(scratch, a, b)
            out = satsub(dst, a, s)
        self.use(tr, "P.rop", f"dave.rop.{kind}")
        tr.entries.extend(sub.entries)
        return out


def _blit_axis(n_src: int, n_dst: int, filt: bool):
    """d2_blitcopy texture mapping on one axis (dave_blit.c): step = floor(65536 n_src / n_dst) (1.0 if n_dst <= 1),
    start = step // 2, minus 0.5 texel when filtered; the coordinate of destination pixel k is start + k step."""
    step = (n_src << 16) // n_dst if n_dst > 1 else 1 << 16
    u0 = (step // 2 if n_dst > 1 else 0) - ((1 << 15) if filt else 0)
    return u0 + step * np.arange(n_dst, dtype=np.int64)


def dave_resample(s, h, w, bilinear: bool):
    """s (..., SH, SW, 4) -> (..., h, w, 4) with the D/AVE sampling model: integer texel = coordinate >> 16, bilinear
    weight = (coordinate >> 8) & 255 per axis (rules.lerp8_floor, u first with an 8-bit intermediate), taps clamped to
    the texture (texture mode clamp; edge behaviour unmeasured)."""
    SH, SW = s.shape[-3], s.shape[-2]
    v, u = _blit_axis(SH, h, bilinear), _blit_axis(SW, w, bilinear)
    iy, ix = v >> 16, u >> 16
    if not bilinear:
        return s[..., np.clip(iy, 0, SH - 1), :, :][..., :, np.clip(ix, 0, SW - 1), :]
    wy, wx = (v >> 8) & 255, (u >> 8) & 255
    y0, y1 = np.clip(iy, 0, SH - 1), np.clip(iy + 1, 0, SH - 1)
    x0, x1 = np.clip(ix, 0, SW - 1), np.clip(ix + 1, 0, SW - 1)
    wxb = wx[:, None]

    def row(r):
        return R.lerp8_floor(r[..., :, x0, :], r[..., :, x1, :], wxb)
    return R.lerp8_floor(row(s[..., y0, :, :]), row(s[..., y1, :, :]), wy[:, None, None])
