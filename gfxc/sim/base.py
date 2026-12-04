"""Engine base class: call normalisation, buffer layout, regions, format codecs and strict-mode bookkeeping.

Buffers (numpy):
  32-bit formats  (..., H, W, 4) uint8 in memory byte order (byte j = lane j), or (..., H, W) uint32 packed words
                  (little-endian, byte j = (word >> 8j) & 255). The engine's native order says which byte is R/G/B/A:
                  NEMA RGBA8888 bytes R,G,B,A; D/AVE and PPA ARGB8888 (little-endian word) bytes B,G,R,A.
  8-bit formats   (..., H, W) uint8 (L8, A8, I8)
  RGB565          (..., H, W) uint16
Leading axes are batch axes (broadcast between src and dst), so one call can simulate many images at once.

Call: {"prim": "P.blend", "params": {...}, "src": [arr, ...] | arr | None, "dst": arr,
                       optional "mem": {"dst": "ssram", "src": ["ssram"]}, "addr": {"dst": int, "src": [int]}}
Common params:
  dst_fmt / fmt, src_fmt     pixel formats (inferred from dtype/shape when absent, see `infer_fmt`)
  x, y                       destination origin of the drawn rectangle (default 0, 0)
  w, h                       rectangle size (default: what fits in dst from the origin, and in src for blits)
  offset = (dy, dx)          source offset: dst pixel (y+i, x+j) reads src (i+dy, j+dx)
Constants: an int is broadcast to all lanes; a 4-sequence gives lanes in memory byte order; `*_word` keys take a
packed uint32 (byte j = lane j), i.e. the value the board API takes (nema_set_const_color, d2 colour words).
The returned array is a new array with the dst's layout (batch-broadcast if src had batch axes).
"""
from __future__ import annotations

import numpy as np

from .core import (LimitError, Semantic, SimError, Trace, UnmeasuredError, UnsupportedError)
from . import rules as R

ONE_BYTE = ("L8", "A8", "I8")


def lanes_of(v, n=4):
    """int -> broadcast; sequence of n -> as given; returns int64 array (n,)."""
    a = np.asarray(v, dtype=np.int64)
    if a.ndim == 0:
        a = np.full(n, int(a), np.int64)
    if a.shape != (n,):
        raise ValueError(f"constant must be an int or {n} lanes, got shape {a.shape}")
    if (a < 0).any() or (a > 255).any():
        raise ValueError(f"lane constants must be 0..255, got {a.tolist()}")
    return a


def word_lanes(word):
    w = int(word) & 0xFFFFFFFF
    return np.array([(w >> (8 * j)) & 255 for j in range(4)], np.int64)


def pick_const(p, key, default=None):
    """params[key] (int/lanes) or params[key+'_word'] (packed); None if neither and no default."""
    if p.get(key + "_word") is not None:
        return word_lanes(p[key + "_word"])
    if p.get(key) is not None:
        return lanes_of(p[key])
    return None if default is None else lanes_of(default)


FAST_DRAW = True        # see Engine._fast_draw


class Engine:
    name = "engine"
    boards: tuple = ()
    native32 = "RGBA8888"
    chan = {"R": 0, "G": 1, "B": 2, "A": 3}        # byte index of each channel in the native 32-bit format
    formats_read: tuple = ()
    formats_write: tuple = ()
    max_wh = None                                  # (max_w, max_h) or None if undocumented
    SEM: dict = {}                                 # id -> Semantic

    def __init__(self, strict: bool = True, descriptor: dict | None = None):
        self.strict = strict
        self.descriptor = descriptor or {}
        self.last_trace = Trace()

    # ---------------------------------------------------------------- public API
    def run(self, call: dict, strict: bool | None = None, trace: Trace | None = None):
        """Execute one primitive call; returns the new dst array. Semantics used go to `trace` / `self.last_trace`."""
        tr = Trace() if trace is None else trace
        old = self.strict
        if strict is not None:
            self.strict = strict
        try:
            prim = call["prim"]
            fn = self.dispatch().get(prim)
            if fn is None:
                raise UnsupportedError(f"{self.name}: primitive {prim} not available")
            params = dict(call.get("params") or {})
            src = call.get("src")
            if src is None:
                srcs = []
            elif isinstance(src, (list, tuple)):
                srcs = list(src)
            else:
                srcs = [src]
            dst = call.get("dst")
            if dst is None:
                raise SimError("call has no dst")
            self.check_placement(prim, call, params, srcs, dst, tr)
            out = fn(params, srcs, np.asarray(dst), tr)
        finally:
            self.strict = old
        self.last_trace = tr
        return out

    def run_traced(self, call: dict, strict: bool | None = None):
        tr = Trace()
        out = self.run(call, strict=strict, trace=tr)
        return out, tr

    def dispatch(self) -> dict:
        raise NotImplementedError

    # ---------------------------------------------------------------- fused MAC chains (simulation speed only)
    # A conv program is thousands of P.blend mode=mac draws onto a few accumulators. An engine whose MAC draw is
    # dst' = min(255, dst + term(src, const)) per lane (32-bit native format, source window inside the texture) sets
    # `fused_mac = True` and implements `mac_coef` / `mac_term`; `mac_chain` then runs many draws with a few numpy
    # operations each (gfxc.lower.execute uses it for conv/depthwise programs). Engines without it (fused_mac False,
    # the default) run every draw through `run`. Bit-identity with `run` is checked in tests/test_sim_fused.py; the
    # trace of the fused draws is the trace of one draw run through `run` (the caller replays it once per draw).
    fused_mac = False

    def mac_coef(self, c, mask):
        """Engine-ready multiplier of one fused step: c uint16 const lanes (..., 4) broadcastable to the accumulators,
        mask None or bool (False = that chain does not draw: its term must be 0)."""
        raise NotImplementedError

    def mac_term(self, s, m, out):
        """MAC term per lane into `out` (uint16, the accumulator shape): s uint8 source window (broadcastable), m from
        mac_coef. Values 0..255."""
        raise NotImplementedError

    def mac_chain(self, acc, steps):
        """Run MAC draws in order onto independent accumulators. acc: uint8 (..., h, w, 4), the drawn rectangles of
        every chain (leading axes: samples, chains); steps: list of (src, m): src uint8 (..., h, w, 4) source window
        broadcastable to acc, m = mac_coef(const lanes, mask) of that step. Returns the new uint8 acc."""
        if not self.fused_mac:
            raise NotImplementedError(f"{self.name}: no fused MAC")
        a = acc.astype(np.uint16)
        t = np.empty_like(a)
        for src, m in steps:
            self.mac_term(src, m, t)
            np.add(a, t, out=a)                        # t <= 255, a <= 255: no overflow in uint16
            np.minimum(a, 255, out=a)
        return a.astype(np.uint8)

    def semantics(self) -> dict:
        return dict(self.SEM)

    # ---------------------------------------------------------------- bookkeeping
    def use(self, tr: Trace, prim: str, sem_id: str | Semantic, draws: int = 0):
        sem = sem_id if isinstance(sem_id, Semantic) else self.SEM[sem_id]
        if sem.status == "unmeasured" and self.strict:
            raise UnmeasuredError(f"{self.name}: {sem.id} is unmeasured ({sem.rule}; {sem.source}); "
                                  f"run with strict=False to apply the assumed model")
        tr.add(prim, sem, draws)
        return sem

    def check_placement(self, prim, call, params, srcs, dst, tr):
        """Memory / alignment rules; engines override."""

    # ---------------------------------------------------------------- formats
    def norm_fmt(self, fmt):
        if fmt is None:
            return None
        f = str(fmt).upper()
        if f in ("RGBA", "ARGB", "32", "NATIVE32"):
            return self.native32
        return f

    def infer_fmt(self, arr, given, role):
        f = self.norm_fmt(given)
        if f is not None:
            return f
        a = np.asarray(arr)
        if a.dtype == np.uint16:
            return "RGB565"
        if a.dtype == np.uint32:
            return self.native32
        if a.ndim >= 3 and a.shape[-1] == 4:
            return self.native32
        return self.default_1byte(role)

    def default_1byte(self, role):
        return "L8"

    @staticmethod
    def is32(fmt):
        return fmt.endswith("8888")

    def core_ndim(self, fmt):
        return 3 if self.is32(fmt) else 2

    def hw(self, arr, fmt):
        a = np.asarray(arr)
        if self.is32(fmt) and a.dtype == np.uint32:
            return a.shape[-2], a.shape[-1]
        k = self.core_ndim(fmt)
        if a.ndim < k:
            raise SimError(f"{fmt} buffer needs >= {k} dims, got shape {a.shape}")
        return a.shape[-k], a.shape[-k + 1]

    def to_bytes32(self, a):
        a = np.asarray(a)
        if a.dtype == np.uint32:
            return np.stack([(a >> (8 * j)) & 255 for j in range(4)], axis=-1).astype(np.uint8), True
        if a.dtype != np.uint8 or a.shape[-1] != 4:
            raise SimError(f"32-bit buffer must be (...,H,W,4) uint8 or (...,H,W) uint32, got {a.dtype} {a.shape}")
        return a, False

    @staticmethod
    def from_bytes32(b):
        b = b.astype(np.uint32)
        return b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16) | (b[..., 3] << 24)

    def check_fmt(self, fmt, role, prim, arr):
        allowed = self.formats_read if role == "src" else self.formats_write
        if fmt not in allowed:
            raise UnsupportedError(f"{self.name}: {prim} cannot {'read' if role == 'src' else 'write'} {fmt} "
                                   f"(supports {', '.join(allowed)})")
        a = np.asarray(arr)
        want = np.uint16 if fmt == "RGB565" else (None if self.is32(fmt) else np.uint8)
        if want is not None and a.dtype != want:
            raise SimError(f"{fmt} buffer must be {np.dtype(want).name}, got {a.dtype}")

    def check_size(self, prim, *whs):
        if self.max_wh is None:
            return
        mw, mh = self.max_wh
        for (h, w) in whs:
            if w > mw or h > mh:
                raise LimitError(f"{self.name}: {prim} size {w}x{h} exceeds {mw}x{mh} ({self.size_source})")

    size_source = ""
    #: what max_wh bounds, as the runtime backend binds surfaces (gfxc.codegen.lower
    # RUNTIME_LIMITS): "alloc" = the whole source / destination arrays; "view" = the rows of the drawn rectangle and
    # the allocation widths (D/AVE binds the allocation from the view's first row; conv stacks are drawn in row bands)
    limit_semantics = "alloc"

    def check_surfaces(self, prim, rows: int, dst_hw, src_hw=None):
        """Engine size limits of one draw of `rows` rectangle rows on a dst (and src) surface of (H, W) (limit_semantics)."""
        if self.limit_semantics == "view":
            hws = [(rows, dst_hw[1])] + ([] if src_hw is None else [(rows, src_hw[1])])
        else:
            hws = [dst_hw] + ([] if src_hw is None else [src_hw])
        self.check_size(prim, *hws)

    # engines implement: decode(fmt, region_array, tr, prim) -> int64 (..., h, w, 4) native lanes
    #                    encode(fmt, lanes int64, tr, prim) -> array in fmt layout
    def decode(self, fmt, a, tr, prim):
        raise NotImplementedError

    def encode(self, fmt, v, tr, prim):
        raise NotImplementedError

    def luma(self, v):
        c = self.chan
        return R.luma_2_5_1_shr3(v[..., c["R"]], v[..., c["G"]], v[..., c["B"]])

    # ---------------------------------------------------------------- rectangles
    @staticmethod
    def region(p, dst_hw, src_hw=None):
        """-> (y, x, h, w, dy, dx): dst rectangle and source offset. Defaults fill dst (and src) from the origin."""
        y, x = int(p.get("y", 0)), int(p.get("x", 0))
        dy, dx = (int(v) for v in p.get("offset", (0, 0)))
        H, W = dst_hw
        h = p.get("h")
        w = p.get("w")
        if h is None:
            h = H - y if src_hw is None else min(H - y, src_hw[0] - dy)
        if w is None:
            w = W - x if src_hw is None else min(W - x, src_hw[1] - dx)
        h, w = int(h), int(w)
        if y < 0 or x < 0 or h <= 0 or w <= 0 or y + h > H or x + w > W:
            raise LimitError(f"rectangle y={y} x={x} h={h} w={w} outside dst {H}x{W} (clip to the destination)")
        return y, x, h, w, dy, dx

    @staticmethod
    def src_window(src_hw, h, w, dy, dx):
        """Valid part of the source window rows dy..dy+h, cols dx..dx+w -> (i0, i1, j0, j1) in rectangle coords."""
        SH, SW = src_hw
        i0, j0 = max(0, -dy), max(0, -dx)
        i1, j1 = min(h, SH - dy), min(w, SW - dx)
        return i0, i1, j0, j1

    @staticmethod
    def slice_core(a, fmt32, y0, y1, x0, x1):
        if fmt32:
            return a[..., y0:y1, x0:x1, :]
        return a[..., y0:y1, x0:x1]

    # ---------------------------------------------------------------- generic draw
    def draw(self, prim, p, dst, dst_fmt, src, src_fmt, compute, tr, src_out_of_range="clip"):
        """Read dst rect (+ src window), out = compute(s_lanes | None, d_lanes) (int64 native lanes), write back.

        Destination pixels whose source falls outside the source are not drawn. src_out_of_range names the
        engine's semantic for that case (recorded / strict-checked through `use` when it happens); "clip" = none.
        compute.reads_dst = False skips decoding the destination (BL_SRC-style draws).
        """
        self.check_fmt(dst_fmt, "dst", prim, dst)
        d32 = self.is32(dst_fmt)
        dbytes, packed = self.to_bytes32(dst) if d32 else (dst, False)
        H, W = self.hw(dbytes, dst_fmt)
        if src is not None:
            self.check_fmt(src_fmt, "src", prim, src)
            s32 = self.is32(src_fmt)
            sbytes, _ = self.to_bytes32(src) if s32 else (src, False)
            SH, SW = self.hw(sbytes, src_fmt)
            y, x, h, w, dy, dx = self.region(p, (H, W), (SH, SW))
            self.check_surfaces(prim, h, (H, W), (SH, SW))
            i0, i1, j0, j1 = self.src_window((SH, SW), h, w, dy, dx)
            if (i0, i1, j0, j1) != (0, h, 0, w):
                if src_out_of_range != "clip":
                    self.use(tr, prim, src_out_of_range)
            if i1 <= i0 or j1 <= j0:
                return np.array(dst, copy=True)
            sreg = self.slice_core(sbytes, s32, dy + i0, dy + i1, dx + j0, dx + j1)
            s = None if self._fast_copy(compute, src_fmt, dst_fmt) else self.decode(src_fmt, sreg, tr, prim)
        else:
            y, x, h, w, dy, dx = self.region(p, (H, W))
            self.check_surfaces(prim, h, (H, W))
            i0, i1, j0, j1 = 0, h, 0, w
            s = None
        dreg = self.slice_core(dbytes, d32, y + i0, y + i1, x + j0, x + j1)
        if src is not None and self._fast_copy(compute, src_fmt, dst_fmt):
            px = sreg[(0,) * (sreg.ndim - (3 if s32 else 2)) + (slice(0, 1), slice(0, 1))]
            core = px.shape[:-1] if s32 else px.shape     # one pixel through the codecs: the same trace
            self.encode(dst_fmt, compute(self.decode(src_fmt, px, tr, prim), np.zeros(core + (4,), np.int64)), tr,
                        prim)
            return self.write_back(dbytes, d32, packed, sreg, y + i0, y + i1, x + j0, x + j1)
        if src is None and FAST_DRAW and getattr(compute, "constant", False):
            core = dreg.shape[:-1] if d32 else dreg.shape  # constant colour: one pixel encoded, broadcast
            one = self.encode(dst_fmt, compute(None, np.zeros((1,) * len(core) + (4,), np.int64)), tr, prim)
            return self.write_back(dbytes, d32, packed, np.broadcast_to(one, dreg.shape), y + i0, y + i1, x + j0,
                                   x + j1)
        if getattr(compute, "reads_dst", True):
            d = self.decode(dst_fmt, dreg, tr, prim)
        else:                                  # BL_SRC-style draws never read the destination
            core = dreg.shape[:-1] if d32 else dreg.shape
            d = np.zeros(core + (4,), np.int64)
        res = compute(s, d)
        enc = self.encode(dst_fmt, res, tr, prim)
        return self.write_back(dbytes, d32, packed, enc, y + i0, y + i1, x + j0, x + j1)

    # Fast draws in `draw` (simulation speed only; FAST_DRAW = False runs every pixel through the codecs):
    # * constant draws (compute.constant: a fill that reads neither source nor destination): compute + encode of one
    #   pixel, broadcast over the rectangle;
    # * byte copies (compute.copies_src: dst' = src, BL_SRC) between equal formats whose decode -> encode round trip
    #   is the identity on every byte (`copy_identity_fmts`, checked exhaustively in tests/test_sim_fused.py): the
    #   source bytes are written as they are.
    # Both run decode/compute/encode on one pixel so the trace records the same semantics (and strict mode raises the
    # same errors) as the full draw.
    copy_identity_fmts: tuple = ()

    def _fast_copy(self, compute, src_fmt, dst_fmt) -> bool:
        return (FAST_DRAW and getattr(compute, "copies_src", False) and not getattr(compute, "reads_dst", True)
                and src_fmt == dst_fmt and src_fmt in self.copy_identity_fmts)

    def write_back(self, dbytes, d32, packed, enc, y0, y1, x0, x1):
        core = 3 if d32 else 2
        batch = np.broadcast_shapes(dbytes.shape[:-core] if dbytes.ndim > core else (),
                                    enc.shape[:-core] if enc.ndim > core else ())
        out = np.array(np.broadcast_to(dbytes, tuple(batch) + dbytes.shape[dbytes.ndim - core:]), copy=True)
        if d32:
            out[..., y0:y1, x0:x1, :] = enc
        else:
            out[..., y0:y1, x0:x1] = enc
        return self.from_bytes32(out) if packed else out

    # ---------------------------------------------------------------- LUT helper
    def palette_lanes(self, pal):
        """Palette as stored in memory -> (256, 4) int64 lanes. Accepts 256 uint32 words or (256, 4) uint8."""
        a = np.asarray(pal)
        if a.shape == (256,) and a.dtype != np.uint8:
            return np.stack([(a.astype(np.int64) >> (8 * j)) & 255 for j in range(4)], axis=-1)
        if a.shape == (256, 4):
            return a.astype(np.int64)
        raise SimError(f"palette must be 256 words or (256,4) bytes, got {a.dtype} {a.shape}")

    def table_to_palette(self, table):
        """Logical table (256 values -> broadcast to 4 lanes, or (256,4) lanes) -> palette as the board stores it
        (index map undone), as uint32 words. Use for `table=` params or to build board constants."""
        t = np.asarray(table, dtype=np.int64)
        if t.shape == (256,):
            t = np.repeat(t[:, None], 4, axis=1)
        if t.shape != (256, 4):
            raise SimError(f"table must be (256,) or (256,4), got {t.shape}")
        pal = np.zeros((256, 4), np.int64)
        pal[self.index_map(np.arange(256))] = t
        return (pal[:, 0] | (pal[:, 1] << 8) | (pal[:, 2] << 16) | (pal[:, 3] << 24)).astype(np.uint32)

    def index_map(self, i):
        return R.identity(i)
