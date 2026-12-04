"""NEMA pico (Apollo4 Plus EVB, AmbiqSuite R4.3.0 NemaGFX) bit-exact primitive simulator.

Native 32-bit format RGBA8888, bytes R,G,B,A (byte j = lane j; nema_set_const_color / fill words use the same
byte order). Blender: dst' = min(255, term(SF, src) + term(DF, dst)) per lane, with
term(ZERO, v) = 0, term(ONE, v) = v, term(f, v) = ((f+1)*v) >> 8 for colour / constant factors f in 0..255
(measured for CONSTCOLOR, SRCCOLOR, INVSRCCOLOR on dst 255 and INVDESTCOLOR with src 255).
Board sources quoted below as BOARD = boards/apollo4p/ / (project root).
"""
from __future__ import annotations

import numpy as np

from .base import Engine, pick_const
from .core import LimitError, MemoryRuleError, Semantic, SimError, Trace, UnsupportedError
from . import rules as R

LOG0 = "board test log"

_S = [
    # formats
    Semantic("nema.read.rgba8888", "measured", "identity", f"{LOG0}:235 copy_rgba 0/4096"),
    Semantic("nema.read.l8", "measured", "L8 -> (L,L,L,255)", "PROTOTYPES.md:17; (conv2 L8 src)"),
    Semantic("nema.read.rgb565", "measured", "5/6-bit fields bit-replicated to 8 bits, A=255 (A inferred)",
             f"{LOG0} c565 dump 2048/2048 via L8; RES:19"),
    Semantic("nema.read.a8", "unmeasured", "assumed (0,0,0,A)", "NEMA-H nema_graphics.h; not exercised"),
    Semantic("nema.write.rgba8888", "measured", "identity", f"{LOG0}:235"),
    Semantic("nema.write.l8", "measured", "L = (2R+5G+B)>>3", f"{LOG0}:236 fill_l8=30, :239 lut_ronly=35"),
    Semantic("nema.write.a8.fill", "measured", "A8 fill writes the R byte of the colour", f"{LOG0}:237 fill_a8=16"),
    Semantic("nema.write.a8", "inferred", "A8 destination takes the R lane (fill measurement extended to blits)",
             f"{LOG0}:237"),
    Semantic("nema.write.rgb565", "unmeasured", "assumed truncation R>>3, G>>2, B>>3", "not exercised"),
    # draws
    Semantic("nema.fill", "measured", "BL_SRC fill writes the colour", "; phase0.log:236"),
    Semantic("nema.blend.copy", "measured", "BL_SRC: dst' = src", f"{LOG0}:234-235"),
    Semantic("nema.blend.add", "measured", "ONE,ONE: min(255, d+s)", f"{LOG0}:240 add_l8 0/4096; RES:16"),
    Semantic("nema.blend.mac", "measured", "CONSTCOLOR,ONE: min(255, d + ((s*(c+1))>>8))", ""),
    Semantic("nema.blend.modulate", "measured", "ZERO,SRCCOLOR: ((s+1)*d)>>8", f"; {LOG0} mul_out 4096/4096"),
    Semantic("nema.blend.comp_from", "measured", "ZERO,INVSRCCOLOR onto 255: 255-s", ""),
    Semantic("nema.blend.comp_inplace", "measured", "fill 255 with INVDESTCOLOR,ZERO: 255-d", ""),
    Semantic("nema.blend.colour_factor", "inferred",
             "min(255, ((Fs+1)*s>>8) + ((Fd+1)*d>>8)) for colour/constant factors outside the measured pairs",
             "rule shared by"),
    Semantic("nema.blend.alpha_factor", "unmeasured", "assumed ((a+1)*v)>>8 for SRC/DST/CONST alpha factors",
             "NEMA-H nema_blender.h:39-50 (documented factors, rounding not exercised)"),
    Semantic("nema.src.out_of_range", "measured", "source pixels outside the texture are not drawn",
             "PROTOTYPES.md:16"),
    Semantic("nema.lut", "measured", "dst = palette[((i&15)<<4)|(i>>4)] (RGBA8888 entry, then dst format)",
             f"; {LOG0} lut_id_l8/lut_id_rgba/lut_ch dumps"),
    Semantic("nema.lut.blend", "inferred", "LUT texel through a non-SRC blend", "not exercised"),
    Semantic("nema.resample.bilinear_2to1", "measured",
             "t=(7a+9b)>>4 along x (even,odd), then (7t+9t')>>4 along y", f"; {LOG0} pool dump 64/64"),
    Semantic("nema.resample.bilinear_2to1_32", "measured", "2:1 bilinear rule per lane on RGBA8888",
             ":  PN pool resample_bl2_rgba, 9 shapes up to 96 px wide, "
             "rule_bad 0 / mismatch 0 (was inferred from the L8 rule)"),
    Semantic("nema.resample.point", "measured",
             "point sample = floor(r0 + (k + 0.5 - o) * rlen / n) + bind offset per axis (exact real arithmetic); "
             "rect_fit 2:1 -> src[1::2, 1::2], 4:1 -> src[2::4, 2::4]",
             f"(175 cases); {LOG0} pool_ps_out 64/64"),
    Semantic("nema.resample.point_edge", "unmeasured",
             "quad-path sample exactly on a texel edge (o != 0): can land on either texel", ""),
    Semantic("nema.copy.decimate", "measured",
             "decimating copy dst(i,j) = src(dy + ry*i, dx + rx*j) via pointer-shifted rect_fit (any phase, incl. "
             "4:1 RGBA lane extraction)", ""),
    Semantic("nema.resample.other", "unmeasured",
             "bilinear at ratios other than 2:1: assumed float bilinear at pixel centres (NOT bit-exact)",
             "catalogue section 7 gap"),
    Semantic("nema.resample.bilinear", "measured",
             "rect_fit bilinear at any ratio: u = (k+1/2) S/N - 1/2, w = f4 + (f4>>3), (a(16-w)+bw)>>4, x then y, "
             "clamped taps (rules.nema_bilinear)", "(2,036,736 px, L8 + RGBA, 13 geometries, 0 mismatches)"),
    Semantic("nema.resample.boundary", "inferred",
             "sample exactly on a 1/16 boundary (bilinear) / texel edge (point) with a non-dyadic scale: the board "
             "resolves it either way (the model takes the exact value)", "(1,802 of 2,966 such samples below)"),
    Semantic("nema.read.rgb24", "measured", "RGB24 (byte 0 = R) -> (R,G,B,255)", ""),
    Semantic("nema.write.rgb24", "measured", "RGB24 destination drops alpha", ""),
    Semantic("nema.transform.rot90cw", "measured", "rotate 90 degrees clockwise, exact", "PROTOTYPES.md:18"),
    Semantic("nema.transform.other", "documented", "rot180/rot270/mirror: data movement", "NEMA-H nema_blit_rotate"),
    Semantic("nema.rop.satsub", "measured", "max(0,a-b) = C(sat(C(a)+b)), 4 draws", ""),
    Semantic("nema.rop.max", "measured", "max(a,b) = sat(b + (a-b)+), 6 draws", ""),
    Semantic("nema.rop.min", "measured", "min(a,b) = a - (a-b)+ (sat), 8 draws", ""),
    Semantic("nema.mem.same_memory", "measured", "src and dst of one blit in the same memory (width >= 12 hangs)",
             ""),
    Semantic("nema.mem.mixed_narrow", "unmeasured", "mixed-memory blits 7..11 px wide untested (6 px passed)",
             ""),
    Semantic("nema.mem.lut_index_tcm", "measured", "LUT index texture in TCM hangs", ""),
    Semantic("nema.align.acc32", "measured", "read-modify-write destination must be 32-byte aligned", ""),
]

COLOUR_FACTORS = ("SRCCOLOR", "INVSRCCOLOR", "DESTCOLOR", "INVDESTCOLOR", "CONSTCOLOR")
ALPHA_FACTORS = ("SRCALPHA", "INVSRCALPHA", "DESTALPHA", "INVDESTALPHA", "CONSTALPHA")
FACTORS = ("ZERO", "ONE") + COLOUR_FACTORS + ALPHA_FACTORS

MODES = {          # P.blend mode -> (SF, DF); recipes handled separately
    "copy": ("ONE", "ZERO"), "src": ("ONE", "ZERO"),
    "add": ("ONE", "ONE"),
    "mac": ("CONSTCOLOR", "ONE"),
    "mul_const": ("CONSTCOLOR", "ZERO"),
    "mul_tensor": ("ZERO", "SRCCOLOR"), "modulate": ("ZERO", "SRCCOLOR"),
    "src_over": ("SRCALPHA", "INVSRCALPHA"),
}
MEASURED_PAIRS = {("ONE", "ZERO"): "nema.blend.copy", ("ONE", "ONE"): "nema.blend.add",
                  ("CONSTCOLOR", "ONE"): "nema.blend.mac", ("ZERO", "SRCCOLOR"): "nema.blend.modulate"}


class NemaPico(Engine):
    name = "nema_pico"
    boards = ("apollo4p", "apollo4plus", "nema", "nema_pico")
    native32 = "RGBA8888"
    chan = {"R": 0, "G": 1, "B": 2, "A": 3}
    formats_read = ("RGBA8888", "L8", "A8", "RGB565")
    formats_write = ("RGBA8888", "L8", "A8", "RGB565")
    # NemaGFX documents no surface limit (catalogue section 4); sizes go to 16-bit register fields, so 65535 is the hard
    # bound of one call. The compiler's limit (2048 x 2048: sources read wrong past 2048 px on the board) is enforced
    # on the emitted surfaces by gfxc.codegen.lower.engine_limits / limit_check, the runtime and the host.
    max_wh = (65535, 65535)
    size_source = "16-bit register fields, NemaGFX_SDK nema_programHW.h YX16TOREG32"
    rounding_rule = "nema_c1_shr8"
    SEM = {s.id: s for s in _S}
    copy_identity_fmts = ("RGBA8888", "L8")    # L8: (L,L,L,255) -> (2L+5L+L)>>3 = L; RGBA8888: identity codecs

    def __init__(self, strict=True, descriptor=None):
        super().__init__(strict, descriptor)
        d = descriptor or {}
        rr = d.get("rounding_rule") or (((d.get("blend") or {}).get("mul_const") or {}).get("rule")) \
            or self.rounding_rule
        self.mul = R.mul_rule(rr)
        self.fused_mac = self.mul is R.nema_c1_shr8          # mac_term implements this rule only

    def mac_coef(self, c, mask):
        """(c+1) per lane, 0 where the chain does not draw ((s*0)>>8 = 0)."""
        m = np.asarray(c, np.uint16) + 1
        return m if mask is None else m * mask

    def mac_term(self, s, m, out):
        """CONSTCOLOR term of the mac blend, measured rule ((c+1)*s)>>8, in uint16 (<= 65280)."""
        np.multiply(s, m, out=out, dtype=np.uint16)
        return np.right_shift(out, 8, out=out)

    def dispatch(self):
        return {"P.copy": self._copy, "P.cconv": self._cconv, "P.fill": self._fill, "P.blend": self._blend,
                "P.lut": self._lut, "P.resample": self._resample, "P.transform": self._transform,
                "P.rop": self._rop}

    def index_map(self, i):
        return R.nibble_swap(i)

    # ---------------------------------------------------------------- formats
    def decode(self, fmt, a, tr, prim):
        if fmt == "RGBA8888":
            self.use(tr, prim, "nema.read.rgba8888")
            return a.astype(np.int64)
        a = np.asarray(a)
        out = np.empty(a.shape + (4,), np.int64)
        if fmt == "L8":
            self.use(tr, prim, "nema.read.l8")
            out[..., 0] = out[..., 1] = out[..., 2] = a
            out[..., 3] = 255
        elif fmt == "A8":
            self.use(tr, prim, "nema.read.a8")
            out[..., 0:3] = 0
            out[..., 3] = a
        elif fmt == "RGB565":
            self.use(tr, prim, "nema.read.rgb565")
            v = a.astype(np.int64)
            out[..., 0] = R.expand5((v >> 11) & 31)
            out[..., 1] = R.expand6((v >> 5) & 63)
            out[..., 2] = R.expand5(v & 31)
            out[..., 3] = 255
        else:
            raise UnsupportedError(f"nema: cannot read {fmt}")
        return out

    def encode(self, fmt, v, tr, prim):
        if fmt == "RGBA8888":
            self.use(tr, prim, "nema.write.rgba8888")
            return v.astype(np.uint8)
        if fmt == "L8":
            self.use(tr, prim, "nema.write.l8")
            return self.luma(v).astype(np.uint8)
        if fmt == "A8":
            self.use(tr, prim, "nema.write.a8.fill" if prim == "P.fill" else "nema.write.a8")
            return v[..., 0].astype(np.uint8)
        if fmt == "RGB565":
            self.use(tr, prim, "nema.write.rgb565")
            return (((v[..., 0] >> 3) << 11) | ((v[..., 1] >> 2) << 5) | (v[..., 2] >> 3)).astype(np.uint16)
        raise UnsupportedError(f"nema: cannot write {fmt}")

    # ---------------------------------------------------------------- placement rules
    def check_placement(self, prim, call, p, srcs, dst, tr):
        mem = call.get("mem") or {}
        if mem:
            dm = mem.get("dst")
            sm = mem.get("src") or []
            sm = [sm] if isinstance(sm, str) else list(sm)
            if prim == "P.lut" and any(str(m).lower() == "tcm" for m in sm):
                self.use(tr, prim, "nema.mem.lut_index_tcm")
                raise MemoryRuleError("nema: LUT index texture in TCM hangs the GPU")
            if dm is not None and sm:
                self.use(tr, prim, "nema.mem.same_memory")
                if any(m is not None and str(m).lower() != str(dm).lower() for m in sm):
                    w = p.get("w")
                    if w is None:
                        fmt = self.infer_fmt(dst, p.get("dst_fmt", p.get("fmt")), "dst")
                        w = self.hw(self.to_bytes32(dst)[0] if self.is32(fmt) else dst, fmt)[1] - int(p.get("x", 0))
                    if int(w) >= 12:
                        raise MemoryRuleError(f"nema: {prim} mixes memories {sm} -> {dm} at width {w} "
                                              "(hang/corruption at >= 12 px)")
                    if int(w) > 6:
                        self.use(tr, prim, "nema.mem.mixed_narrow")
        addr = call.get("addr") or {}
        if addr.get("dst") is not None and self._reads_dst(prim, p) and int(addr["dst"]) % 32:
            self.use(tr, prim, "nema.align.acc32")
            raise LimitError(f"nema: read-modify-write destination at 0x{int(addr['dst']):x} not 32-byte aligned "
                             "(hangs)")

    @staticmethod
    def _reads_dst(prim, p):
        if prim not in ("P.blend", "P.fill", "P.rop"):
            return False
        mode = p.get("mode")
        if mode in ("add", "mac", "mul_tensor", "modulate", "satsub", "max", "min", "complement"):
            return True
        df = str(p.get("df", "ZERO")).upper()
        sf = str(p.get("sf", "ONE")).upper()
        return df != "ZERO" or sf in ("DESTCOLOR", "INVDESTCOLOR", "DESTALPHA", "INVDESTALPHA")

    # ---------------------------------------------------------------- blender
    def _factor(self, name, s, d, c):
        if name == "ZERO":
            return "zero"
        if name == "ONE":
            return "one"
        A = 3
        if name == "SRCCOLOR":
            return s
        if name == "INVSRCCOLOR":
            return 255 - s
        if name == "DESTCOLOR":
            return d
        if name == "INVDESTCOLOR":
            return 255 - d
        if name == "CONSTCOLOR":
            return c
        if name == "SRCALPHA":
            return s[..., A:A + 1]
        if name == "INVSRCALPHA":
            return 255 - s[..., A:A + 1]
        if name == "DESTALPHA":
            return d[..., A:A + 1]
        if name == "INVDESTALPHA":
            return 255 - d[..., A:A + 1]
        if name == "CONSTALPHA":
            return c[A:A + 1]
        raise UnsupportedError(f"nema: unknown blend factor {name}")

    def _term(self, f, v):
        if isinstance(f, str):
            return 0 if f == "zero" else v
        return self.mul(v, f)

    def blend_fn(self, sf, df, const, tr, prim, fill_src=False):
        sf, df = sf.upper(), df.upper()
        for f in (sf, df):
            if f not in FACTORS:
                raise UnsupportedError(f"nema: unknown blend factor {f} (known: {', '.join(FACTORS)})")
        if (sf in ("CONSTCOLOR", "CONSTALPHA") or df in ("CONSTCOLOR", "CONSTALPHA")) and const is None:
            raise SimError("nema: CONSTCOLOR/CONSTALPHA blend needs params const / const_word")
        c = const if const is not None else np.zeros(4, np.int64)

        def compute(s, d):
            if s is None:
                raise SimError("blend without a source")
            if sf in ALPHA_FACTORS or df in ALPHA_FACTORS:
                self.use(tr, prim, "nema.blend.alpha_factor")
            elif (sf, df) in MEASURED_PAIRS:
                self.use(tr, prim, MEASURED_PAIRS[(sf, df)])
            elif (sf, df) == ("ZERO", "INVSRCCOLOR") and bool((d[..., :3] == 255).all()):
                self.use(tr, prim, "nema.blend.comp_from")
            elif (sf, df) == ("INVDESTCOLOR", "ZERO") and fill_src and bool((s == 255).all()):
                self.use(tr, prim, "nema.blend.comp_inplace")
            else:
                self.use(tr, prim, "nema.blend.colour_factor")
            fs, fd = self._factor(sf, s, d, c), self._factor(df, s, d, c)
            return np.minimum(self._term(fs, s) + self._term(fd, d), 255)
        compute.reads_dst = not (df == "ZERO" and sf not in ("DESTCOLOR", "INVDESTCOLOR", "DESTALPHA", "INVDESTALPHA"))
        compute.copies_src = (sf, df) == ("ONE", "ZERO")          # dst' = min(255, s + 0) = s
        return compute

    def _fmts(self, p, srcs, dst):
        dst_fmt = self.infer_fmt(dst, p.get("dst_fmt", p.get("fmt")), "dst")
        src_fmt = self.infer_fmt(srcs[0], p.get("src_fmt"), "src") if srcs else None
        return dst_fmt, src_fmt

    # ---------------------------------------------------------------- primitives
    def _copy(self, p, srcs, dst, tr, prim="P.copy"):
        if len(srcs) != 1:
            raise SimError(f"{prim} needs one src")
        step = tuple(int(v) for v in p.get("step", (1, 1)))
        if step != (1, 1):
            # decimating copy dst(i,j) = src(dy + sy*i, dx + sx*j): point-sampled rect_fit with the texture bound
            # at base + (phase - step/2) (pointer shift), exact for any phase
            q = dict(p, filter="point", decimate=step)
            q.pop("step")
            return self._resample(q, srcs, dst, tr, prim)
        dst_fmt, src_fmt = self._fmts(p, srcs, dst)
        f = self.blend_fn("ONE", "ZERO", None, tr, prim)
        out = self.draw(prim, p, dst, dst_fmt, srcs[0], src_fmt, f, tr, "nema.src.out_of_range")
        self._count(tr, prim, 1)
        return out

    def _cconv(self, p, srcs, dst, tr):
        rule = p.get("rule", "luma_2_5_1_shr3")
        if rule not in ("luma_2_5_1_shr3", None):
            raise UnsupportedError(f"nema: P.cconv rule {rule} not available (only RGB -> L8 luma_2_5_1_shr3)")
        q = dict(p)
        q.setdefault("dst_fmt", "L8")
        return self._copy(q, srcs, dst, tr, prim="P.cconv")

    def _count(self, tr, prim, n):
        tr.add(prim, Semantic("nema.draw", "measured", "one engine draw", "-"), draws=n)

    def _fill_lanes(self, p):
        v = pick_const(p, "value")
        if v is None:
            v = pick_const(p, "color")
        if v is None:
            raise SimError("P.fill needs value (int / 4 lanes) or color_word")
        return v

    def _fill(self, p, srcs, dst, tr):
        dst_fmt = self.infer_fmt(dst, p.get("dst_fmt", p.get("fmt")), "dst")
        col = self._fill_lanes(p)
        sf, df = (str(x).upper() for x in p.get("blend", ("ONE", "ZERO")))
        if (sf, df) == ("ONE", "ZERO"):
            self.use(tr, "P.fill", "nema.fill")

            def f(s, d):
                return np.broadcast_to(col, d.shape)
            f.reads_dst = False
            f.constant = True
        else:
            g = self.blend_fn(sf, df, pick_const(p, "const"), tr, "P.fill", fill_src=True)
            f = lambda s, d: g(np.broadcast_to(col, d.shape), d)
        out = self.draw("P.fill", p, dst, dst_fmt, None, None, f, tr)
        self._count(tr, "P.fill", 1)
        return out

    def _blend(self, p, srcs, dst, tr):
        mode = p.get("mode")
        if mode in ("complement", "satsub"):
            return self._recipe(mode, p, srcs, dst, tr)
        if mode is not None:
            if mode not in MODES:
                raise UnsupportedError(f"nema: P.blend mode {mode} (known: {', '.join(list(MODES) + ['complement', 'satsub'])})")
            sf, df = MODES[mode]
        else:
            sf, df = str(p.get("sf", "ONE")).upper(), str(p.get("df", "ZERO")).upper()
        if len(srcs) != 1:
            raise SimError("P.blend needs one src (use P.fill with blend=(SF,DF) for a constant source)")
        dst_fmt, src_fmt = self._fmts(p, srcs, dst)
        f = self.blend_fn(sf, df, pick_const(p, "const"), tr, "P.blend")
        out = self.draw("P.blend", p, dst, dst_fmt, srcs[0], src_fmt, f, tr, "nema.src.out_of_range")
        self._count(tr, "P.blend", 1)
        return out

    # recipes made of measured draws (complement, saturating subtract, max, min)
    def _sub(self, call, tr):
        return self.run(call, trace=tr)

    def _recipe(self, kind, p, srcs, dst, tr):
        base = {k: p[k] for k in ("x", "y", "w", "h", "fmt", "dst_fmt", "src_fmt") if k in p}
        dst_fmt = self.infer_fmt(dst, p.get("dst_fmt", p.get("fmt")), "dst")
        b1 = dict(base, value=255, blend=("INVDESTCOLOR", "ZERO"))

        def comp_inplace(buf):
            return self._sub({"prim": "P.fill", "params": b1, "dst": buf}, tr)

        def comp_from(buf, a):
            buf = self._sub({"prim": "P.fill", "params": dict(base, value=255), "dst": buf}, tr)
            return self._sub({"prim": "P.blend", "params": dict(base, sf="ZERO", df="INVSRCCOLOR",
                                                                 offset=p.get("offset", (0, 0))),
                              "src": [a], "dst": buf}, tr)

        def add(buf, b):
            return self._sub({"prim": "P.blend", "params": dict(base, mode="add"), "src": [b], "dst": buf}, tr)

        off = p.get("offset", (0, 0))
        if kind == "complement":
            if srcs:
                return comp_from(dst, srcs[0])
            return comp_inplace(dst)
        if kind == "satsub":                                   # dst' = max(0, dst - src), in place: 3 draws
            if len(srcs) != 1:
                raise SimError("satsub needs one src")
            if tuple(off) != (0, 0):
                raise UnsupportedError("nema satsub: source offset not supported in the recipe")
            self.use(tr, "P.blend", "nema.rop.satsub")
            d = comp_inplace(dst)
            d = add(d, srcs[0])
            return comp_inplace(d)
        raise UnsupportedError(kind)

    def _rop(self, p, srcs, dst, tr):
        """P.rop kind satsub/max/min: dst' = op(a, b) with a = src[0], b = src[1] (dst is the output buffer).
        Draw sequences are those of BOARD/src/maxmin.c, run through this simulator's own blender."""
        kind = p.get("kind")
        if kind not in ("satsub", "max", "min"):
            raise UnsupportedError(f"nema: P.rop kind {kind} not available (satsub/max/min)")
        if len(srcs) != 2:
            raise SimError("P.rop satsub/max/min needs src=[a, b]")
        a, b = srcs
        base = {k: p[k] for k in ("x", "y", "w", "h", "fmt", "dst_fmt", "src_fmt") if k in p}
        sub = Trace()

        def run(call):
            return self.run(call, trace=sub)

        def satsub(out, x, y):
            out = run({"prim": "P.fill", "params": dict(base, value=255), "dst": out})
            out = run({"prim": "P.blend", "params": dict(base, sf="ZERO", df="INVSRCCOLOR"), "src": [x], "dst": out})
            out = run({"prim": "P.blend", "params": dict(base, mode="add"), "src": [y], "dst": out})
            return run({"prim": "P.fill", "params": dict(base, value=255, blend=("INVDESTCOLOR", "ZERO")),
                        "dst": out})

        scratch = np.zeros_like(dst)
        if kind == "satsub":
            out = satsub(dst, a, b)
        elif kind == "max":
            s = satsub(scratch, a, b)
            out = run({"prim": "P.copy", "params": dict(base), "src": [b], "dst": dst})
            out = run({"prim": "P.blend", "params": dict(base, mode="add"), "src": [s], "dst": out})
        else:
            s = satsub(scratch, a, b)
            out = satsub(dst, a, s)
        self.use(tr, "P.rop", f"nema.rop.{kind}")
        tr.entries.extend(sub.entries)
        return out

    def _lut(self, p, srcs, dst, tr):
        if len(srcs) != 1:
            raise SimError("P.lut needs one index src")
        idx = np.asarray(srcs[0])
        sfmt = self.norm_fmt(p.get("src_fmt", "L8"))
        if sfmt != "L8" or idx.dtype != np.uint8:
            raise UnsupportedError(f"nema: LUT index must be an L8 uint8 plane (got {sfmt}, {idx.dtype})")
        if p.get("palette") is not None:
            pal = self.palette_lanes(p["palette"])
        elif p.get("table") is not None:
            pal = self.palette_lanes(self.table_to_palette(p["table"]))
        else:
            raise SimError("P.lut needs palette (as stored on the board) or table (logical)")
        dst_fmt = self.infer_fmt(dst, p.get("dst_fmt", p.get("fmt")), "dst")
        self.check_fmt(dst_fmt, "dst", "P.lut", dst)
        H, W = self.hw(np.asarray(dst) if dst_fmt != "RGBA8888" else self.to_bytes32(dst)[0], dst_fmt)
        y, x, h, w, dy, dx = self.region(p, (H, W), idx.shape[-2:])
        i0, i1, j0, j1 = self.src_window(idx.shape[-2:], h, w, dy, dx)
        if (i0, i1, j0, j1) != (0, h, 0, w):
            self.use(tr, "P.lut", "nema.src.out_of_range")
        self.use(tr, "P.lut", "nema.lut")
        sub = idx[..., dy + i0:dy + i1, dx + j0:dx + j1]
        texel = pal[self.index_map(sub)]
        sf, df = (str(v).upper() for v in p.get("blend", ("ONE", "ZERO")))
        if (sf, df) != ("ONE", "ZERO"):
            self.use(tr, "P.lut", "nema.lut.blend")
        g = self.blend_fn(sf, df, pick_const(p, "const"), tr, "P.lut")
        # draw with a pre-decoded texel: reuse draw() on a synthetic RGBA8888 source of the valid window
        q = dict(p, x=x + j0, y=y + i0, w=j1 - j0, h=i1 - i0, offset=(0, 0))
        tex = texel.astype(np.uint8)
        out = self.draw("P.lut", q, dst, dst_fmt, tex, "RGBA8888", g, Trace())
        self._count(tr, "P.lut", 1)
        # re-trace the destination codec on the real trace
        self.use(tr, "P.lut", {"RGBA8888": "nema.write.rgba8888", "L8": "nema.write.l8", "A8": "nema.write.a8",
                               "RGB565": "nema.write.rgb565"}[dst_fmt])
        return out

    def _resample(self, p, srcs, dst, tr, prim="P.resample"):
        """Scale src (or src_rect = (sy, sx, sh, sw)) into the dst rectangle (rect_fit / subrect_fit).
        point: sample = floor(r0 + (k + 0.5 - o) * rlen / n) + bind offset per axis, o = quad_offset
               (dst quad shift, (oy, ox)), bind offset = `offset` (dy, dx) (texture bound at a shifted base).
        decimate=(ry, rx) (from P.copy step): sample = offset + r*k.
        bilinear: 2:1 rule; other ratios unmeasured."""
        if len(srcs) != 1:
            raise SimError(f"{prim} needs one src")
        src = srcs[0]
        dst_fmt, src_fmt = self._fmts(p, srcs, dst)
        self.check_fmt(src_fmt, "src", prim, src)
        self.check_fmt(dst_fmt, "dst", prim, dst)
        s32 = self.is32(src_fmt)
        sb = self.to_bytes32(src)[0] if s32 else np.asarray(src)
        SH, SW = self.hw(sb, src_fmt)
        sy, sx, sh, sw = (int(v) for v in p.get("src_rect", (0, 0, SH, SW)))
        d32 = self.is32(dst_fmt)
        dbytes, packed = self.to_bytes32(dst) if d32 else (np.asarray(dst), False)
        H, W = self.hw(dbytes, dst_fmt)
        y, x, h, w, _, _ = self.region(dict(p, offset=(0, 0)), (H, W))
        dy, dx = (int(v) for v in p.get("offset", (0, 0)))
        oy, ox = p.get("quad_offset", (0, 0))
        filt = str(p.get("filter", "bilinear")).lower()
        filt = {"nearest": "point", "ps": "point", "bl": "bilinear"}.get(filt, filt)
        s = self.decode(src_fmt, sb, tr, prim)
        if filt == "point":
            if p.get("decimate") is not None:
                ry, rx = p["decimate"]
                iy, ix = dy + ry * np.arange(h), dx + rx * np.arange(w)
                ey = ex = False
                self.use(tr, prim, "nema.copy.decimate")
            else:
                iy, ey = _ps_index(sy, sh, h, oy)
                ix, ex = _ps_index(sx, sw, w, ox)
                iy, ix = iy + dy, ix + dx
                self.use(tr, prim, "nema.resample.point")
                if float(oy) == 0 and float(ox) == 0 and (R.nema_ambiguous(sh, h, "point")
                                                          or R.nema_ambiguous(sw, w, "point")):
                    self.use(tr, prim, "nema.resample.boundary")    # e.g. 200 -> 77 column 38
            if ey or ex:
                self.use(tr, prim, "nema.resample.point_edge")
            if iy.min() < 0 or ix.min() < 0 or iy.max() >= SH or ix.max() >= SW:
                raise LimitError(f"nema: point samples rows {iy.min()}..{iy.max()} cols {ix.min()}..{ix.max()} fall "
                                 f"outside the bound source {SH}x{SW} (contents there are not modelled)")
            res = s[..., iy, :, :][..., :, ix, :]
        elif (filt == "bilinear" and (sh, sw) != (2 * h, 2 * w) and (dy, dx) == (0, 0)
              and tuple(float(v) for v in (oy, ox)) == (0.0, 0.0)):        # the measured rule, any ratio
            self.use(tr, prim, "nema.resample.bilinear")
            if R.nema_ambiguous(sh, h, "bilinear") or R.nema_ambiguous(sw, w, "bilinear"):
                self.use(tr, prim, "nema.resample.boundary")
            res = R.nema_bilinear(s[..., sy:sy + sh, sx:sx + sw, :], h, w)
        elif (filt == "bilinear" and (sh, sw) == (2 * h, 2 * w) and (dy, dx) == (0, 0)
              and tuple(float(v) for v in (oy, ox)) == (0.0, 0.0)):
            self.use(tr, prim, "nema.resample.bilinear_2to1")
            if s32:
                self.use(tr, prim, "nema.resample.bilinear_2to1_32")
            ss = s[..., sy:sy + sh, sx:sx + sw, :]
            t0 = R.w4_7_9(ss[..., 0::2, 0::2, :], ss[..., 0::2, 1::2, :])
            t1 = R.w4_7_9(ss[..., 1::2, 0::2, :], ss[..., 1::2, 1::2, :])
            res = R.w4_7_9(t0, t1)
        else:
            self.use(tr, prim, "nema.resample.other")
            res = _approx_resample(s[..., sy:sy + sh, sx:sx + sw, :], h, w, filt)
        enc = self.encode(dst_fmt, res, tr, prim)
        out = self.write_back(dbytes, d32, packed, enc, y, y + h, x, x + w)
        self._count(tr, prim, 1)
        return out

    def _transform(self, p, srcs, dst, tr):
        if len(srcs) != 1:
            raise SimError("P.transform needs one src")
        kind = str(p.get("kind", "rot90")).lower()
        dst_fmt, src_fmt = self._fmts(p, srcs, dst)
        self.check_fmt(src_fmt, "src", "P.transform", srcs[0])
        self.check_fmt(dst_fmt, "dst", "P.transform", dst)
        s32 = self.is32(src_fmt)
        sb = self.to_bytes32(srcs[0])[0] if s32 else np.asarray(srcs[0])
        s = self.decode(src_fmt, sb, tr, "P.transform")
        t = _geom(s, kind)
        self.use(tr, "P.transform", "nema.transform.rot90cw" if kind in ("rot90", "rot90cw") else
                 "nema.transform.other")
        d32 = self.is32(dst_fmt)
        dbytes, packed = self.to_bytes32(dst) if d32 else (np.asarray(dst), False)
        H, W = self.hw(dbytes, dst_fmt)
        y, x = int(p.get("y", 0)), int(p.get("x", 0))
        h, w = t.shape[-3], t.shape[-2]
        if y + h > H or x + w > W:
            raise LimitError(f"transformed {h}x{w} does not fit dst {H}x{W} at ({y},{x})")
        enc = self.encode(dst_fmt, t, tr, "P.transform")
        out = self.write_back(dbytes, d32, packed, enc, y, y + h, x, x + w)
        self._count(tr, "P.transform", 1)
        return out


def _ps_index(r0, rlen, n, o):
    """floor(r0 + (k + 0.5 - o) * rlen / n) for k < n in exact rational arithmetic; also whether any sample
    of a shifted quad (o != 0) lands exactly on a texel edge."""
    from fractions import Fraction
    o = Fraction(o)
    v = [Fraction(r0) + (k + Fraction(1, 2) - o) * Fraction(rlen, n) for k in range(n)]
    idx = np.array([vv.numerator // vv.denominator for vv in v], dtype=np.int64)
    edge = o != 0 and any(vv.denominator == 1 for vv in v)
    return idx, edge


def _geom(s, kind):
    """s (..., H, W, 4) -> transformed. rot90 = clockwise."""
    if kind in ("rot90", "rot90cw", "rot270ccw"):
        return np.rot90(s, k=-1, axes=(-3, -2))
    if kind in ("rot180",):
        return np.rot90(s, k=2, axes=(-3, -2))
    if kind in ("rot270", "rot270cw", "rot90ccw"):
        return np.rot90(s, k=1, axes=(-3, -2))
    if kind in ("mirror_x", "flip_lr", "mirror"):
        return s[..., :, ::-1, :]
    if kind in ("mirror_y", "flip_ud"):
        return s[..., ::-1, :, :]
    raise UnsupportedError(f"transform kind {kind} (rot90/rot180/rot270/mirror_x/mirror_y)")


def _approx_resample(s, h, w, filt):
    """Assumed model for unmeasured ratios: pixel-centre sampling, float bilinear rounded down / nearest."""
    SH, SW = s.shape[-3], s.shape[-2]
    fy = (np.arange(h) + 0.5) * SH / h - 0.5
    fx = (np.arange(w) + 0.5) * SW / w - 0.5
    if filt == "point":
        iy = np.clip(np.floor(fy + 0.5).astype(int), 0, SH - 1)
        ix = np.clip(np.floor(fx + 0.5).astype(int), 0, SW - 1)
        return s[..., iy, :, :][..., :, ix, :]
    y0 = np.clip(np.floor(fy).astype(int), 0, SH - 1); y1 = np.clip(y0 + 1, 0, SH - 1)
    x0 = np.clip(np.floor(fx).astype(int), 0, SW - 1); x1 = np.clip(x0 + 1, 0, SW - 1)
    wy = np.clip(fy - y0, 0, 1)[:, None, None]; wx = np.clip(fx - x0, 0, 1)[None, :, None]
    a = s[..., y0, :, :]; b = s[..., y1, :, :]
    top = a[..., :, x0, :] * (1 - wx) + a[..., :, x1, :] * wx
    bot = b[..., :, x0, :] * (1 - wx) + b[..., :, x1, :] * wx
    return np.floor(top * (1 - wy) + bot * wy).astype(np.int64)
