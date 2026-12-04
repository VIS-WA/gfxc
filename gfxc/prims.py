"""Primitive vocabulary of 2D graphics engines.

Each primitive is a small frozen dataclass whose fields are its parameters. In recipe templates a field may
hold a symbolic string such as "w[oc,ky,kx,ic]" or "shift(ky,kx)"; a lowering step replaces them with
concrete values, and a per-board engine simulator (selected by the descriptor's rules) executes the concrete
primitives. `Cpu` is not an engine primitive: it marks host-side steps inside hybrid recipes (pack, combine, GEMM).
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, ClassVar

VOCAB = ("P.copy", "P.fill", "P.resample", "P.transform", "P.blend", "P.lut", "P.cconv", "P.rop", "P.raster",
         "P.dma2d")

Param = Any          # concrete value or symbolic string in a template


@dataclass(frozen=True)
class Prim:
    id: ClassVar[str] = ""
    fmt: Param = "L8"                    # pixel format of the destination (L8/A8 = 1 lane, RGBA8888 = 4 lanes)

    def params(self) -> dict[str, Param]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    def describe(self) -> str:
        p = ", ".join(f"{k}={v}" for k, v in self.params().items() if v not in (None, ""))
        return f"{self.id}({p})"


@dataclass(frozen=True)
class Copy(Prim):
    """Memory-to-memory blit, optional format change, source offset and step (strided view)."""
    id: ClassVar[str] = "P.copy"
    src: Param = "x"
    dst: Param = "y"
    src_fmt: Param = "L8"
    offset: Param = (0, 0)               # (dy, dx) source offset
    step: Param = (1, 1)                 # source step (decimation)


@dataclass(frozen=True)
class Fill(Prim):
    id: ClassVar[str] = "P.fill"
    dst: Param = "y"
    value: Param = 0                     # per-lane constant (int or tuple of 4)


@dataclass(frozen=True)
class Resample(Prim):
    id: ClassVar[str] = "P.resample"
    src: Param = "x"
    dst: Param = "y"
    filter: Param = "bilinear"           # nearest | bilinear | linear_u | linear_v
    scale: Param = (1.0, 1.0)            # (sy, sx) output / input


@dataclass(frozen=True)
class Transform(Prim):
    id: ClassVar[str] = "P.transform"
    src: Param = "x"
    dst: Param = "y"
    kind: Param = "rot90"                # rot90 | mirror | affine | perspective
    matrix: Param = None


@dataclass(frozen=True)
class Blend(Prim):
    """dst' = f(a*src + b*dst). `mode` names the sub-capability the recipe relies on:
    add (sat(d+s)), mac (sat(d + mul_const(s, c))), mul_const (mul_const(s, c)), mul_tensor (mul_tensor(s, d)),
    complement (255-d), satsub (max(0, d-s)), src_over (Porter-Duff). The integer rule of each mode comes from the
    board descriptor (e.g. blend.mul_const.rule), never from the recipe."""
    id: ClassVar[str] = "P.blend"
    src: Param = "x"
    dst: Param = "acc"
    mode: Param = "add"
    const: Param = None                  # per-lane constant for mac / mul_const
    offset: Param = (0, 0)               # source offset (shifted view, used by convolution taps)
    step: Param = (1, 1)


@dataclass(frozen=True)
class Lut(Prim):
    id: ClassVar[str] = "P.lut"
    src: Param = "x"                     # 8-bit index plane
    dst: Param = "y"
    table: Param = "T"                   # up to 4 tables packed in one 256 x 32-bit palette
    lanes: Param = 1


@dataclass(frozen=True)
class CConv(Prim):
    id: ClassVar[str] = "P.cconv"
    src: Param = "x"
    dst: Param = "y"
    rule: Param = "luma_2_5_1_shr3"      # rule id from gfxc.rules.CCONV


@dataclass(frozen=True)
class Rop(Prim):
    id: ClassVar[str] = "P.rop"
    src: Param = "x"
    dst: Param = "y"
    kind: Param = "colorkey_range"       # colorkey_equal | colorkey_range | max | min | satsub | and | or | xor
    args: Param = None                   # kind-specific arguments (key bounds, ...); not `params` (method name)


@dataclass(frozen=True)
class Raster(Prim):
    id: ClassVar[str] = "P.raster"
    dst: Param = "y"
    shape: Param = "rect"


@dataclass(frozen=True)
class Dma2d(Prim):
    id: ClassVar[str] = "P.dma2d"
    src: Param = "x"
    dst: Param = "y"
    matrix: Param = None                 # optional signed 3x3 + offset (ESP32-P4 2D-DMA)


@dataclass(frozen=True)
class Cpu(Prim):
    """Host-side step of a hybrid recipe (not an engine primitive)."""
    id: ClassVar[str] = "CPU"
    fn: Param = ""                       # pack | combine | gemm | decimate | requant ...
    fmt: Param = ""


PRIMS = {c.id: c for c in (Copy, Fill, Resample, Transform, Blend, Lut, CConv, Rop, Raster, Dma2d)}
assert tuple(PRIMS) == VOCAB
