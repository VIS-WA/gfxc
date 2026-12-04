"""Cost model: step variant x memory -> CPU/GPU seconds from the profiled cost table (gfxc.costtable/1), and the board
energy profile -> planner BoardModel (placement: every variant offers per-memory costs, Variant.mem_costs).

GPU primitive cost per op (engine cycles) = interpolation of the measured op_cycles over pixel count between size
classes (below the table's smallest class, 8x8 on Apollo, the profiler's small-blit rows gpu.small_blits, 2x2..6x6,
), fixed + cycles_per_px below the smallest measured size and the asymptotic slope beyond the largest;
plus the list launch per submitted list. A GPU variant is offered in a memory only if the table has a row for every primitive it
uses there (the profiler skips unsafe placements, e.g. NEMA MAC/fill/LUT with TCM buffers) and the descriptor does not
forbid it. CPU kernel cycles: the table's CMSIS row of the same op kind and memory, exact shape if present, else the
nearest shape (log MACs, input channels) scaled by cycles per MAC.
Energy: the measured profile (<board>_measured.yaml) over the base profile; values the measured file lacks come from
the base, values neither has are explicit assumptions; every substitution is listed in CostModel.notes.
"""
from __future__ import annotations

import math
from functools import lru_cache
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from ..plan import BoardModel, Conversion, Problem, Step, Variant
from ..plan.model import MemCost
from .alloc import ALIGN, aligned
from .lower import G1, CompileError, StepInfo, base_variant, is_g1, split_unit, step_for, unit_step, unit_variant

PKG = Path(__file__).resolve().parents[1]
TABLES = PKG / "profile" / "tables"


class MissingRowError(KeyError, CompileError):
    """A cost row the model needs is not in the board's table. Still a KeyError (the cost model's fallbacks catch it:
    a variant without its rows is not offered), and a CompileError where nothing does: the CLI reports it as one line
    naming the row and, for a table with a known gap (BOARDS table_gaps), what is missing."""
    def __str__(self):
        return str(self.args[0]) if self.args else ""
ENERGY = PKG / "boards" / "energy"

# board -> cost table, CPU memories (input memory first), engine-visible memory, GPU primitive rows, TCM-unsafe kinds.
# Multi-engine boards (L1, gfxc.board schema 1): "units": {<unit>: {keys overriding the board entry for that
# secondary engine: prims (its rows in the same cost table, engine-prefixed names such as d2d_copy_argb), gpu_mem,
# list_prim, forbid, satsub_est, engine_split, ...}}; its clock is the table's clocks.units.<unit>.gpu_hz (else
# clocks.gpu_hz). CostModel.unit(<unit>) is the cost model of that engine; the primary engine uses the entry itself.
BOARDS = {
    "apollo4p": dict(table="apollo4p_96m.yaml", cpu_mems=["tcm", "ssram"], gpu_mem="ssram",
                     prims={"mac": "mac_rgba", "fill": "fill_rgba", "lut": "lut_l8", "fill_l8": "fill_l8",
                            "copy_l8": "copy_l8", "add": "add_rgba", "copy": "copy_rgba", "satsub": "satsub_rgba",
                            "lut_rgba": "lut_l8_to_rgba", "decim_l8": "resample_ps2_l8",
                            "bl2_rgba": "resample_bl2_rgba", "bl2_l8": "resample_bl2_l8", "cconv565": "cconv_rgb565_l8"},
                     forbid={("lut", "tcm"): "limits.lut_index_not_tcm"},
                     # engine ops of one gfx_satsub in the board backend (runtime/nema/gfx_nema.c satsub_into: fill 255,
                     # complement blit, add, complement fill) costed with the nearest profiled rows while the
                     # sat-sub itself has no row [estimate]
                     satsub_est=("fill", "copy", "add", "add"),
                     # cost every sat-sub as that pass sequence even where satsub_rgba has a row (gpu_absdiff
                     # predicted 1.486 vs 1.963 ms measured on the board, the row under-states the runtime ops)
                     satsub_seq=True,
                     # MRAM read cache (board documentation: 64 kB NVM cache, AMAP4P datasheet): the profiling cold-start
                     # fit applies only when the model's constants exceed it (a model whose weights fit stays
                     # cached between frames; MNIST CNN fc 784x10 measured 0.558 ms vs 0.635 predicted with cold start)
                     cold_cache_bytes=64 * 1024),
    "ra8p1": dict(table="ra8p1_96m.yaml", cpu_mems=["dtcm", "sram"], gpu_mem="sram",
                  prims={"mac": "mac_argb", "fill": "fill_argb", "lut": "lut_i8_a8", "add": "add_argb", "copy": "copy_argb",
                         "satsub": "satsub_argb", "bl2_rgba": "resample_bl2_argb", "copy_a8": "copy_a8",
                         "ps2_a8": "resample_ps2_a8", "bl2_a8": "resample_bl2_a8",
                         "cvt565": "conv_rgb565_argb"}, forbid={},       # RGB565 -> ARGB8888 format copy
                  # runtime/dave/gfx_dave.c satsub_into: invert, add, invert (invert costed as a copy) [estimate]
                  satsub_est=("copy", "add", "copy"),
                  # the runtime sat-sub runs as exactly these rows (4 copy + 3 add = 79.4k vs 79.6k
                  # cycles measured for gpu_absdiff 128x128); the profiler's own satsub_argb row is 11-25 % cheaper
                  # than the runtime's passes, so the row stays as proof of exactness but is not used for cost
                  satsub_seq=True),
    # ESP32-P4 PPA: register path, CPU cycles (polled); no MAC. "list" = the row whose launch cost stands
    # for a list (fill: the cheapest op); CPU kernels: ESP-NN (PIE), the CMSIS-NN equivalent on this chip.
    # Default clock CPU 90 MHz = PPA / 2D-DMA 90 MHz, 1:1; 360m (CPU 360 / PPA 180 MHz) stays available as
    # an explicit clock (CLI --clock 360m, env GFXC_CLOCK=esp32p4=360m)
    "esp32p4": dict(table="esp32p4_90m.yaml", cpu_mems=["l2mem", "psram"], gpu_mem="l2mem",
                    prims={"fill": "fill_rgb888", "copy": "copy_rgb888", "lut": "lut_l8_rgb888", "copy_argb": "copy_argb",
                           # list launch from the copy row: the RGB888 L2 copy/lut/srm05 rows are the re-measure
                           # (registers rewritten per op, coalesced sync); the fill rows are still the code
                           "srm05": "srm05_rgb888", "list": "copy_rgb888", "lerp": "lerp_rgb888"},
                    # energy "measured": the base profile esp32p4.yaml is placeholder zeros, so the energy / power
                    # objectives exist only where a measured profile of the clock exists (
                    # esp32p4_measured.yaml at 360m, esp32p4_90m_measured.yaml)
                    forbid={}, cpu_impl="esp_nn", list_prim="list", energy="measured",
                    # ESP-NN static scratch of the CPU kernel layer (runtime/espnn/gfx_espnn.c): larger 1x1 / fc layers
                    # run as output-channel chunks (gfxc.codegen.espnn)
                    cpu_scratch_bytes=72 * 1024,
                    # PPA terms carry an engine-only part (row / fit engine cycles); with engine.wait irq
                    # only that part is CPU-free, the rest moves to the step's CPU work
                    engine_split=True,
                    # the planner's "psram" CPU memory is the CPU arena (gfxc_arena_cpu, GFX_CPU_MEM), which this
                    # runtime keeps in internal RAM (runtime/ppa/gfx_backend.h): its CPU kernels cost as L2MEM. The
                    # profiler's psram rows (buffers really in PSRAM, 2 shapes per kernel) under-predicted those steps
                    # 40-65 % on the board (HAR conv, AD fc)
                    cpu_mem_rows={"psram": "l2mem"},
                    # when the CPU arena really is in PSRAM (cpu_arena_psram), CPU rows come from the PSRAM
                    # profile (gfxc.profile.cpu_zoo --psram) measured in this cache state: rows of a (op, impl, psram)
                    # group that carry cache_state replace the group's older rows; kernels without a PSRAM row cost
                    # as their L2MEM row x cpu.psram_factor; copies between memories use the direction rows
                    psram_state="frame",
                    # measured copy classes by real memory (l2 = L2MEM, ps = PSRAM; _copy_class)
                    copy_class_mem={"l2mem": "l2", "psram": "l2"}),
    # STM32N6 (NUCLEO-N657X0-Q, descriptor boards/stm32n6.yaml): GPU2D = NEMA core, rows of the
    # board run (GPU2D, runtime, profiling; CPU kernels) under the Apollo4 row names; the engines reach
    # AXISRAM1 only (DTCM / AHBSRAM: GPU2D error IRQ, DMA2D TEIF), so engine rows exist only there and
    # DTCM is a CPU-only memory. Input memory axisram1 (engine-reachable). Timing-only until P4 (energy "none").
    "stm32n6": dict(table="stm32n6_96m.yaml", cpu_mems=["axisram1", "dtcm"], gpu_mem="axisram1",
                    prims={"mac": "mac_rgba", "fill": "fill_rgba", "lut": "lut_l8", "fill_l8": "fill_l8",
                           "copy_l8": "copy_l8", "add": "add_rgba", "copy": "copy_rgba", "satsub": "satsub_rgba",
                           "lut_rgba": "lut_l8_to_rgba", "decim_l8": "resample_ps2_l8",
                           "bl2_rgba": "resample_bl2_rgba", "bl2_l8": "resample_bl2_l8", "cconv565": "cconv_rgb565_l8"},
                    forbid={},
                    # the GPU2D runs runtime/nema/gfx_nema.c (-DGFX_NEMA_PORT_N6): the same satsub_into pass sequence
                    # as the Apollo4, so the same estimate and sequence costing
                    satsub_est=("fill", "copy", "add", "add"), satsub_seq=True,
                    # band schedules (gpu_rows / gpu_nband) clean list k's buffers while list k-1 runs
                    # (gfx_cl_prep), hold list k-1's post-wait maintenance until list k is kicked (gfx_cl_wait_held +
                    # gfx_cl_post); the engine idles between band lists only for nema_cl_submit (n6_band_serial)
                    band_maint="overlap",
                    #: energy "measured": the base profile stm32n6.yaml is placeholder zeros; the energy /
                    # edp objectives exist where a measured profile of the clock exists (stm32n6_measured.yaml at 96m,
                    # stm32n6_600m_measured.yaml; gfxc.profile.energy_stm32n6): whole-board 5 V, CPU spin states
                    energy="measured",
                    # the generated N6 image runs the Helium combine (N6_MAKE -DGFX_USE_MVE=1); the tables' runtime
                    # rows were profiled that way (rerun) and their cpu.elementwise rows come from the
                    # PE pass (AXISRAM1 + DTCM, D-cache on), so the tables have no known gaps
                    # secondary unit dma2d (L1): cost rows, CPU cycles of the polled register path
                    # (clocks.units.dma2d.gpu_hz = cpu_hz). PROXIES: lerp and lut cost as the ARGB8888 rows; the RGB888
                    # lerp and the L8 -> RGB565 CLUT the runtime runs are not profiled yet (~4.49 vs ~3.36 cycles/px,
                    # so these over-estimate); a later DMA2D profiler pass adds d2d_lerp_rgb888 / d2d_clut_l8_rgb565
                    units={"dma2d": dict(prims={"fill": "d2d_fill_argb", "copy": "d2d_copy_rgb888",
                                                "list": "d2d_copy_rgb888", "lerp": "d2d_lerp_argb",
                                                "lut": "d2d_clut_l8_argb",
                                                # crop / RGB565_UNPACK blits (BLIT_ROWS stm32n6@dma2d);
                                                # RGB888 copy / crop and RGB565 -> RGB888 from the runtime-
                                                # path rows (dc run)
                                                "copy_argb": "d2d_copy_argb", "cvt565": "d2d_cvt565_rgb888",
                                                "copy_rgb888_rt": "d2d_rt_copy_rgb888",
                                                # PAD blits (R2M border fills + M2M interior copy): runtime-path
                                                # ARGB8888 fill / copy rows of the same dc run
                                                "fill_rt_argb": "d2d_rt_fill_argb", "copy_rt_argb": "d2d_rt_copy_argb"},
                                         gpu_mem="axisram1", list_prim="list", engine_split=False, forbid={},
                                         # polled in gfx_cl_submit, engine time = CPU-busy time
                                         polled=True)}),
}
ENERGY_OBJECTIVES = ("energy", "edp")     # need an energy model (edp: opt-in, E * latency)
DEFAULT_TABLES = {b: cfg["table"] for b, cfg in BOARDS.items()}     # the boards' default clocks, before GFXC_CLOCK


def parse_clock_env(text: str | None) -> dict:
    """GFXC_CLOCK = 'board=clock[,board=clock...]' (e.g. 'esp32p4=360m') -> {board: clock}; empty / None -> {}."""
    out = {}
    for item in filter(None, (x.strip() for x in (text or "").split(","))):
        b, sep, clk = item.partition("=")
        b, clk = b.strip(), clk.strip()
        if not sep or not clk or b not in BOARDS:
            raise ValueError(f"GFXC_CLOCK: '{item}' is not board=clock with a board of {sorted(BOARDS)}")
        if not (TABLES / f"{b}_{clk}.yaml").exists():
            raise ValueError(f"GFXC_CLOCK: no cost table {b}_{clk}.yaml for clock {clk!r} on {b}")
        out[b] = clk
    return out


# GFXC_CLOCK changes a board's default clock (the cost table used when no table / clock is given) for every
# caller in this process and its children (sweeps, eval_baselines, eval zoo: tools without a clock option of their
# own); e.g. GFXC_CLOCK=esp32p4=360m runs the ESP32-P4 at the 360 MHz table. Unset = the defaults above.
for _b, _clk in parse_clock_env(os.environ.get("GFXC_CLOCK")).items():
    BOARDS[_b]["table"] = f"{_b}_{_clk}.yaml"


def default_clock(board: str) -> str:
    """The clock name of `board`'s default cost table (<board>_<clock>.yaml), GFXC_CLOCK applied."""
    return Path(BOARDS[board]["table"]).stem[len(board) + 1:]


def _profile_clock(path: Path) -> str | None:
    """The `clock` a measured energy profile states (top-level key, e.g. esp32p4_measured.yaml: 360m)."""
    try:
        with open(path) as fh:
            for line in fh:
                if line.startswith("clock:"):
                    return line.split(":", 1)[1].strip().strip("'\"") or None
    except OSError:
        pass
    return None


def measured_profile(board: str, table: str | None = None) -> Path | None:
    """The measured energy profile the cost model reads for `board` with cost table `table` (None: the board's
    default): <table stem>_measured.yaml when it exists (ra8p1_c1000_i250_measured.yaml, esp32p4_90m_measured.yaml),
    else <board>_measured.yaml; None if that does not exist. A board whose base profile is placeholder zeros
    (BOARDS energy "measured": ESP32-P4) takes <board>_measured.yaml only for the clock that file states
    (esp32p4_measured.yaml: clock 360m -> esp32p4_360m.yaml); another clock's profile never stands in."""
    cfg = BOARDS.get(board, {})
    stem = Path(table or cfg.get("table", "")).stem
    mp = ENERGY / f"{stem}_measured.yaml"
    if mp.exists():
        return mp
    mp = ENERGY / f"{board}_measured.yaml"
    if not mp.exists():
        return None
    if cfg.get("energy") == "measured":
        return mp if f"{board}_{_profile_clock(mp)}" == stem else None
    return mp


def has_energy_model(board: str, table: str | None = None) -> bool:
    """False for a timing-only board (BOARDS energy "none"), and for a board whose base profile is placeholder zeros
    (energy "measured": ESP32-P4) when no measured profile of the cost table's clock exists; such a board's
    energy and edp objectives are not planned or reported. ESP32-P4: measured at 360m and 90m
    since (default 90m since)."""
    e = BOARDS.get(board, {}).get("energy")
    if e == "none":
        return False
    if e == "measured":
        return measured_profile(board, table) is not None
    return True


def no_energy_text(board: str) -> str:
    return (f"{board} has no energy model for this clock (its base energy profile is placeholder zeros and no measured "
            f"profile exists); energy and edp objectives are not planned and their gains are not reported")


# engine ops recorded per GPU variant implementation (emit.emit_plan): absdiff = 2 sat-subs + 1 add (gfx_absdiff_rec)
GPU_IMPL_OPS = {"absdiff": ("satsub", "satsub", "add"),
                "maxpool": ("satsub", "add")}           # per in-place max step (gfx_mpool_rec mpool_max)
# CPU kernels without a profiled row of their own: the profiled row used as a proxy [estimate] (step kind -> op, impl,
# what it stands in for); every use is noted on the step
CPU_PROXY = {"absdiff": ("add", "plain_c", "byte loop over two inputs (cpu_add)"),
             "cconv": ("rgb565_l8", "plain_c", "per-pixel weighted channel sum (cpu_rgb565_gray)"),
             "resize_bl": ("resize565_l8_2to1", "plain_c", "per output element bilinear (cpu_resize_gray)"),
             "biquad": ("mac_const", "plain_c", "per element multiply-accumulate (taps)"),
             "rgb565": ("rgb565_l8", "plain_c", "per-pixel 565 decode")}
# CPU steps with no profiled row of their own and no proxy measured for them: costed with the row named here
# through the extrapolation path (cm.extrapolated), so their cycles carry the cost-model margin and plans
# gaining on them must clear it. step kind -> (op, impl, what it stands in for)
CPU_EST = {"transpose": ("copy", "memcpy", "permuted byte copy: memcpy of the innermost run, else a byte gather "
                                           "costed with the plain-C LUT loop row"),
           "mirror_pad": ("lut", "plain_c", "index-table byte copy: the plain-C LUT loop row (memcpy row when the "
                                            "innermost axis is unpadded)"),
           "minmax": ("add", "cmsis", "byte compare loop over two operands: the generated uint8 ADD loop row, else "
                                      "the CMSIS-NN ADD row"),
           "prelu": ("mul", "cmsis", "per-element requantisation with a per-channel alpha: the generated uint8 ADD "
                                     "loop row, else the CMSIS-NN MUL row"),
           "reduce_max": ("add", "cmsis", "byte compare loop over the input: the CMSIS-NN ADD row over "
                                          "the input elements"),
           "gather": ("copy", "memcpy", "constant-index block copy: the memcpy row over the output bytes"),
           "div": ("mul", "cmsis", "per element two int -> float conversions, two float32 divides and a rounding "
                                   "(fused DEQUANTIZE -> DIV -> QUANTIZE): 4 x the CMSIS-NN MUL row"),
           "tconv": ("conv2d", "cmsis", "transposed conv as a generated plain-C gather loop: the CMSIS-NN conv2d "
                                        "kernel fallback (nearest rows by MACs) at the scatter MAC count; optimistic "
                                        "for a plain-C loop")}
# the runtime kernels' own rows (gfx_layers.c, profiled by the gap images, impl gfx_rt); used instead of the
# proxy whenever the board table has them. resize_bl: one row per channel count (resize_bl_c1 / resize_bl_c3)
CPU_OWN = {"absdiff": "absdiff_rt", "cconv": "cconv_rt", "resize_bl": "resize_bl_c{c}", "rgb565": "rgb565_rt"}
# generated plain-C elementwise loops (compiler: uint8 / SUB / broadcast ADD, SUB, MUL; no
# CMSIS-NN kernel) - the measured p2_gauss_sobel uint8 ADD loop (impl plain_c_gfxc) when the table has it
PLAIN_ELT_ROW = ("addu8_plainc", "plain_c_gfxc")
# the generated loops' own rows (measured with generated profilers; int32 requantisation), per
# output element: MUL (any plain-C MUL: constant / broadcast operand, uint8) and ADD / SUB (constant / broadcast
# operand, SUB, int8 or uint8 with the full rescale); measured on a board check's real step inputs (the clamp branches
# make the loops data dependent: random inputs run 20-35 % faster). The same-shape uint8 ADD keeps
# PLAIN_ELT_ROW (its trivial multipliers fold into shifts, ~4x cheaper than the general loop).
PLAIN_MUL_ROW = ("mul_bc_plainc", "plain_c_gfxc")
PLAIN_ADD_ROW = ("add_bc_plainc", "plain_c_gfxc")
# MEAN = the generated loop (emit._mean_body). Row "mean_plainc": sizes measured at exact views (x shape +
# reduced axes; exact lookup) and a fit fixed + cycles_per_px per INPUT element + cycles_per_out per output [estimate
# off the measured views: GCC unrolls per constant trip count, no linear count model is within ~20 % on all shapes];
# impl plain_c_gfxc = the current loop, plain_c_gfxc_i64 = the int64-sum form measured before (an upper bound,
# used as [estimate] where the board has no current row); neither: the plain-C ADD row per input element [estimate]
MEAN_ROW, MEAN_IMPL, MEAN_IMPL_I64 = "mean_plainc", "plain_c_gfxc", "plain_c_gfxc_i64"


def plain_elt_row(cm: "CostModel", s: StepInfo, g, mem: str) -> tuple[tuple[str, str] | None, bool]:
    """(row (op, impl) a generated plain-C ADD / SUB / MUL loop step costs with in `mem`, exact) - exact False where
    the row only stands in for this loop [estimate]; (None, False) without any generated-loop row."""
    same_u8_add = s.op.type == "ADD" and all(g.t(n).shape == g.t(s.out).shape for n in s.ins[:2]) and \
        not any(g.t(n).is_const for n in s.op.inputs[:2])
    own = PLAIN_MUL_ROW if s.op.type == "MUL" else (None if same_u8_add else PLAIN_ADD_ROW)
    if own is not None and cm.has_elementwise(*own, mem):
        return own, True
    if cm.has_elementwise(*PLAIN_ELT_ROW, mem):
        return PLAIN_ELT_ROW, same_u8_add
    return None, False


def mean_view(s: StepInfo, g) -> tuple:
    """the exact-lookup key of a MEAN step's measured row sizes: input shape without the batch + reduced axes"""
    return tuple(int(d) for d in g.t(s.ins[0]).shape[1:]) + tuple(int(a) for a in s.op.attrs["axes"])


def mean_cycles(cm: "CostModel", s: StepInfo, g, mem: str) -> tuple[float, bool, str]:
    """(cycles per sample, measured exactly, how) of a MEAN step's generated loop."""
    n_in, n_out = g.t(s.ins[0]).size, g.t(s.out).size
    e = cm.elt_row(MEAN_ROW, MEAN_IMPL, mem)
    if e is not None:
        for z in e.get("sizes", []):
            if z.get("ok", True) and tuple(z.get("view") or ()) == mean_view(s, g):
                return float(z["cycles"]), True, f"measured MEAN loop row at this shape ({MEAN_ROW})"
        f = e["fit"]
        return (max(f["fixed_cycles"] + f["cycles_per_px"] * n_in + f.get("cycles_per_out", 0.0) * n_out, 0.0),
                False, f"MEAN loop fit over the measured shapes ({MEAN_ROW}, max fit error "
                       f"{100 * f.get('max_rel_err', 0):.0f} %) [estimate]")
    e = cm.elt_row(MEAN_ROW, MEAN_IMPL_I64, mem)
    if e is not None:
        f = e["fit"]
        return (f["fixed_cycles"] + f["cycles_per_px"] * n_in + f.get("cycles_per_out", 0.0) * n_out, False,
                f"the int64-sum MEAN loop measured before ({MEAN_ROW}/{MEAN_IMPL_I64}, per input element; "
                "the current int32 loop is faster: 1.4-2.2x on the ESP32-P4) [estimate]")
    return (cm.cpu_elementwise("add", "plain_c", n_in, mem), False,
            "no MEAN loop row: the plain-C ADD row per input element [estimate]")
# the generated plain-C loop (emit._plain_conv_body, the reference's own integer arithmetic) as a second CPU
# variant of the int8 conv / depthwise steps CMSIS-NN runs. Costed ONLY from the table's measured rows of that loop
# (impl plain_c_gfxc,..) at exactly the step's shape and memory, never extrapolated: offered only
# where such a row exists and is faster than the measured CMSIS-NN row there (offer_plainc / plainc_rows). Switch: compile(plain_cpu=), CLI --plain-cpu, env GFXC_PLAIN_CPU (auto | off).
PLAINC_VARIANT, PLAINC_IMPL = "cpu_plainc", "plain_c_gfxc"
PLAINC_MODES = ("auto", "off")
# geometry keys a generated-loop row must also match (the rows record the full _cpu_desc geometry): column stride,
# top / left padding, output size, depth multiplier
PLAINC_EXTRA_KEYS = ("sw", "pad", "pad_l", "ho", "wo", "mult")


def cpu_own_row(cm: "CostModel", s: StepInfo, g, mem: str) -> str | None:
    """Op name of the step kind's own measured runtime row in `mem` (CPU_OWN), or None (the proxy applies)."""
    if s.kind not in CPU_OWN:
        return None
    op = CPU_OWN[s.kind].format(c=int(g.t(s.ins[0]).shape[-1]))
    return op if cm.has_elementwise(op, "gfx_rt", mem) else None


def plain_elementwise(s: StepInfo, g) -> bool:
    """True if the step's CPU variant is a generated plain-C loop rather than arm_elementwise_*_s8 (uint8
    tensors, SUB, broadcast operands); mirrors gfxc.codegen.emit.cpu_plain_elementwise of the branch."""
    if s.kind not in ("add", "mul") or s.op.type not in ("ADD", "SUB", "MUL") or s.op.attrs.get("rule"):
        return False
    ts = [g.t(n) for n in s.op.inputs[:2]] + [g.t(s.out)]           # constant operands included
    return s.op.type == "SUB" or any(t.dtype != "int8" for t in ts) or any(t.shape != ts[2].shape for t in ts[:2]) \
        or any(t.is_const for t in ts[:2])


def plainc_shape(s: StepInfo, g) -> tuple[str, dict, float]:
    """(op kind, shape, MACs) of a conv / depthwise step as the generated-loop rows record it: _macs plus the full
    geometry (PLAINC_EXTRA_KEYS), so a row matches only the loop the code generator emits for this step."""
    from .emit import _cpu_desc
    kind, shape, macs = _macs(s, g)
    d = _cpu_desc(s, g)
    return kind, dict(shape, sw=int(d["sw"]), pad=int(d["pad_t"]), pad_l=int(d["pad_l"]), ho=int(d["ho"]),
                      wo=int(d["wo"]), mult=int(d["mult"])), macs


def plainc_rows(cm: "CostModel", s: StepInfo, g) -> dict:
    """{CPU memory: measured generated-loop row (impl plain_c_gfxc) at exactly this step's shape} for an int8 conv /
    depthwise step whose CPU variant is CMSIS-NN, kept only where it is measured faster than the CMSIS-NN row of the
    same shape and memory (both measured; elsewhere a slower loop would only win the average-power objective
    through its unmeasured power class); {} for any other step (a step that is already a plain-C loop,
    emit.cpu_plain_conv, has no second variant)."""
    if s.kind not in ("conv", "dw"):
        return {}
    from .emit import cpu_plain_conv
    if cpu_plain_conv(s, g):
        return {}
    kind, shape, macs = plainc_shape(s, g)
    k0, shape0, _ = _macs(s, g)
    out = {}
    for m in cm.cfg["cpu_mems"]:
        r = cm.cpu_row(kind, shape, m, macs, impl=PLAINC_IMPL)
        ref = cm.cpu_row(k0, shape0, m, macs)
        if r is not None and ref is not None and float(r["cycles"]) < float(ref["cycles"]):
            out[m] = r
    return out


def offer_plainc(cm: "CostModel", steps: list[StepInfo], g, mode: str | None = None) -> list[int]:
    """add the cpu_plainc variant (generated plain-C loop) to every step with a measured generated-loop row
    in some CPU memory (plainc_rows); mode "off" (or env GFXC_PLAIN_CPU=off) removes it. Idempotent; the variant is
    appended after the lowering's variants (indices of the others unchanged). -> indices of the steps offered it."""
    import os
    from .lower import VariantSpec
    mode = mode or os.environ.get("GFXC_PLAIN_CPU") or "auto"
    if mode not in PLAINC_MODES:
        raise ValueError(f"plain_cpu must be one of {PLAINC_MODES}, not {mode!r}")
    got = []
    for s in steps:
        s.variants[:] = [v for v in s.variants if v.name != PLAINC_VARIANT]
        if mode == "auto" and plainc_rows(cm, s, g):
            s.variants.append(VariantSpec(PLAINC_VARIANT, "cpu", "cpu", None, True))
            got.append(s.index)
    return got


def ra8p1_gate_level(clk: str) -> int:
    """DRW gate level (runtime GFX_DAVE_GATE) the measured RA8P1 profile of clock `clk` is costed with:
    board_model.gpu_gate.level (0 none, 1 module stop, 2 Graphics power domain); 0 without a profile."""
    for p in (ENERGY / f"ra8p1_{clk}_measured.yaml", ENERGY / "ra8p1_measured.yaml"):
        if p.exists() and (p.name != "ra8p1_measured.yaml" or clk == (_profile_clock(p) or DEFAULT_TABLES["ra8p1"][6:-5])):
            g = (_yaml(p).get("board_model") or {}).get("gpu_gate") or {}
            return int(g.get("level", 0))
    return 0


def gpu_rows_measured(board: str, impl: str) -> tuple[bool, str]:
    """(True, "") if the board's cost table has a GPU row (any memory) for every engine op the variant implementation
    records (GPU_IMPL_OPS), else (False, which rows are missing). Used by the lowering to keep unmeasured GPU variants
    out of exact mode."""
    cfg = BOARDS[board]
    table = _table(cfg["table"])
    have = {p["variant"] for p in table["gpu"]["primitives"]}
    miss = sorted({f"{k} ({cfg['prims'].get(k)})" for k in GPU_IMPL_OPS[impl] if cfg["prims"].get(k) not in have})
    return (not miss, "no cost-table row for " + ", ".join(miss) if miss else "")


_TABLES: dict = {}
_PARSED: dict = {}


def _yaml(path) -> dict:
    """yaml.safe_load(path), parsed once per file version (path, mtime, size) and handed out as a deep copy (callers
    may change their copy). A compile loads the board table several times (board, plain-C baseline);."""
    import copy
    p = Path(path)
    st = p.stat()
    k = (str(p.resolve()), st.st_mtime_ns, st.st_size)
    if k not in _PARSED:
        _PARSED[k] = yaml.load(p.read_text(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    return copy.deepcopy(_PARSED[k])


def _table(name: str) -> dict:
    if name not in _TABLES:
        _TABLES[name] = yaml.safe_load(open(TABLES / name))
    return _TABLES[name]
# per-variant CPU power: measured kernel classes (apollo4p_measured.yaml board_model.cpu_class, energy v3),
# p_w_ssram_off (SSRAM is charged separately through p_mem_*). Step kind -> class; GPU conv variants use the pack /
# combine classes weighted by their times. Kinds without a class keep the board p_cpu_active (busy loop).
CPU_CLASS = {"conv": "cmsis_conv", "pw": "cmsis_pw", "dw": "cmsis_dw", "fc": "cmsis_fc",
             # elementwise / pooling classes: only where the measured profile has them (RA8P1); else p_cpu_active
             "table": "cpu_eltwise", "mul": "cpu_eltwise", "add": "cpu_eltwise", "avgpool": "cpu_pool",
             "maxpool": "cpu_pool",
             # CPU byte moves run as memcpy; their measured class where the profile has one (Apollo4)
             "pad": "cpu_copy", "slice": "cpu_copy", "concat": "cpu_copy", "resize_nn": "cpu_copy",
             "transpose": "cpu_copy", "reshape": "cpu_copy"}
GENERIC_CLASS = "espnn_generic"   # ESP-NN generic (scalar) conv kernel class, where the profile has it
GPU_CLASS = {"conv": "mac_rgba", "lut": "lut_l8", "pad": "lut_l8",   # pad: L8 fill/copy, the L8 LUT class as proxy
             "absdiff": "add_rgba",                                   # absdiff: RGBA fills / blits / adds
             "maxpool": "add_rgba",                                   # gpu_maxpool: sat-sub passes + adds
             "pool": "resample_bl2_rgba",                             # gpu_pool: one 2:1 bilinear resample per chunk
             "lerp": "add_rgba",                                      # gpu_lerp (ESP32-P4: energy profile is timing-only)
             "blit": "copy_rgba"}                                     # gpu_copy / gpu_resize (bilinear: px class
                                                                      # resample_bl2_rgba, blit_costs)
# per-board names of the measured GPU energy classes (the planner's class keys above are the Apollo4 NEMA names):
# RA8P1 D/AVE ARGB8888 ops measured by the calibration image (gfxc.profile.energy_ra8p1); the conv lists'
# accumulator clear is a fill on the D/AVE (gfx_dave.c gfx_fill), a copy-class blit on the NEMA
ECLASS = {"ra8p1": {"mac_rgba": "mac_argb", "copy_rgba": "fill_argb", "add_rgba": "add_argb"},
          # ESP32-P4 PPA RGB888 classes (gfxc.profile.energy_esp32p4): gpu_lerp blends (lerp) + chain-start
          # copies, gpu_pool = SRM 0.5, gpu_lut / gpu_silu = L8 CLUT; px keys of those variants are these names
          "esp32p4": {"add_rgba": "lerp_rgb888", "resample_bl2_rgba": "srm05_rgb888", "lut_l8": "lut_l8_rgb888",
                      "copy_rgba": "copy_rgb888"}}
# CPU loops before / after an engine step with their own measured classes (ESP32-P4: gfx_lerp_phases /
# gfx_lerp_combine around gpu_lerp, gfx_c3_from_nhwc / gfx_c3_to_nhwc around gpu_pool); used where the profile has both
PRE_POST_CLASS = {"lerp": ("lerp_phases", "lerp_combine"), "pool": ("c3_from_nhwc", "c3_to_nhwc")}
# assumptions where no energy profile has a value (used only without a measured RA8P1 profile)
ASSUME = {"ra8p1": {"p_gpu_busy": (13.64e-3, "NEMA pico busy power (apollo4p.yaml) as DRW proxy"),
                    "p_gpu_idle": (2.25e-3, "NEMA pico powered-idle power as DRW proxy"),
                    "gpu_wake_s": (0.0, "DRW power-domain wake time unknown"),
                    "gpu_gate_s": (0.0, "unknown"), "gpu_wake_cost": (0.0, "unknown"),
                    "gpu_gate_cost": (0.0, "unknown")}}


def _merge_small(prim: dict, small: dict | None) -> dict:
    """The cost-table GPU row with the profiler's small-blit rows (gpu.small_blits, same variant and memory) placed
    below its smallest size class, so op cycles there are interpolated between measured small sizes instead of
    extrapolated from the first class (profiling timing). Unchanged without small rows."""
    if not small:
        return prim
    sc = sorted(prim["size_classes"], key=lambda r: r["px"])
    lo = sorted((r for r in small["size_classes"] if r["px"] < sc[0]["px"]), key=lambda r: r["px"])
    if not lo:
        return prim
    first = dict(lo[0])
    if small.get("fixed_cycles") is not None:
        first["fixed_cycles"] = small["fixed_cycles"]
    return {**prim, "size_classes": [first] + lo[1:] + sc}


def _interp_engine(prim: dict, px: float) -> float | None:
    """Engine part of one op (size-class engine_cycles: trigger -> EOF seen, ESP32-P4 register path), linear between
    the profiled sizes and extrapolated with the last two; None if the row has no engine split."""
    sc = sorted((s for s in prim["size_classes"] if s.get("engine_cycles") is not None), key=lambda s: s["px"])
    if not sc:
        return None
    if len(sc) == 1 or px <= sc[0]["px"]:
        a, b = sc[0], sc[min(1, len(sc) - 1)]
    else:
        a, b = next(((x, y) for x, y in zip(sc, sc[1:]) if px <= y["px"]), (sc[-2], sc[-1]))
    k = (b["engine_cycles"] - a["engine_cycles"]) / (b["px"] - a["px"]) if b["px"] != a["px"] else 0.0
    return max(0.0, a["engine_cycles"] + k * (px - a["px"]))


def _interp_op(prim: dict, px: float) -> float:
    sc = sorted(prim["size_classes"], key=lambda s: s["px"])
    if px <= sc[0]["px"]:
        return max(0.0, sc[0]["fixed_cycles"]) + sc[0]["cycles_per_px"] * px
    for a, b in zip(sc, sc[1:]):
        if px <= b["px"]:
            t = (px - a["px"]) / (b["px"] - a["px"])
            return a["op_cycles"] + t * (b["op_cycles"] - a["op_cycles"])
    last = sc[-1]
    return last["op_cycles"] + prim.get("cycles_per_px_asymptotic", last["cycles_per_px"]) * (px - last["px"])


def _interp_lines(prim: dict, px: float) -> float:
    """Lines (h) of the op shape _interp_op reads at px: the size classes' h with the same interpolation weights
    (the classes are mostly square, some are not, e.g. 2 x 25); sqrt(px) past the last class (square growth).."""
    sc = sorted(prim["size_classes"], key=lambda s: s["px"])
    if px <= sc[0]["px"]:
        return float(sc[0]["h"])
    for a, b in zip(sc, sc[1:]):
        if px <= b["px"]:
            t = (px - a["px"]) / (b["px"] - a["px"])
            return a["h"] + t * (b["h"] - a["h"])
    return math.sqrt(px)


_DATA_MISSES: dict = {}


def palette_misses(idx, pc: dict) -> tuple[int, int]:
    """(misses, line changes) of the engine's palette cache (lut_palette_cache: fully associative LRU of `lines` x
    `line_bytes`) over one L8 LUT pass reading `idx` in row-major order, palette aligned to line_bytes: the RGBA8888
    word of index i sits at 4 x swap_nibbles(i), so with 64 B lines the line is i & 15. Consecutive reads of
    the same line are hits; a line change is a read whose line differs from the previous read's."""
    b = np.asarray(idx).reshape(-1).astype(np.int64) & 255
    word = ((b & 15) << 4) | (b >> 4)
    ln = (4 * word) // int(pc["line_bytes"])
    if ln.size == 0:
        return 0, 0
    keep = np.ones(ln.size, bool)
    keep[1:] = ln[1:] != ln[:-1]
    cap, lru, miss = int(pc["lines"]), [], 0
    for x in ln[keep].tolist():
        if x in lru:
            lru.remove(x)
        else:
            miss += 1
            if len(lru) >= cap:
                lru.pop(0)
        lru.append(x)
    return miss, int(keep.sum()) - 1


def same_layer_row(rows: list[dict], key: dict) -> dict | None:
    """The runtime row of the same layer row-wise (every key field but the height h equal), the one nearest
    in h, or None. A gpu_rows band (lower.conv_row_bands) is its layer cut into fewer input rows: the pack / combine
    does the same work per row, so the layer's cycles per word price the band. The nearest-in-words rule picked other
    layers instead (RA8P1 CIFAR-10 CNN step 3 = 48x48x16 s2: both bands took the 48x48x8 s1 row, 11.46 instead of 6.96 cycles /
    word, pack A +0.22 ms = +9 % of the step; board gpu_rows +7 %). A band pack measured on the board (t81
    LF2, CIFAR-10 CNN s3 band A / mvww1 s15 band A) costs the layer's cycles per word within -3 / +5 %."""
    if "h" not in key:
        return None
    same = [r for r in rows if all(r.get(k) == v for k, v in key.items() if k != "h" and k in r)
            and r.get("h") is not None]
    return min(same, key=lambda r: abs(r["h"] - key["h"])) if same else None


def conv_1d_row(s) -> bool:
    """a 1-D rectangular conv step as the runtime runs it: one input / output row and a 1 x kw kernel with
    kw != k (the transposed kh x 1 layers of lower.row_1d and native 1 x kw ones). Square and 2-D layers never match."""
    L = getattr(s, "conv", None)
    return L is not None and L.kw not in (0, L.k) and L.h == 1 and L.ho == 1


def pool_1d_row(s, g) -> bool:
    """v1.5.3: a 1-D pooling step: one input row and a 1 x kw window with kw > 1 (HAR conv1d's 1 x 2 max pools on
    [1, 1, W, C]). 2-D pools never match."""
    if getattr(s, "kind", None) not in ("maxpool", "avgpool") or g is None or not getattr(s, "ins", None):
        return False
    f = ((getattr(s.op, "attrs", None) or {}).get("filter") or (0, 0))
    shp = g.t(s.ins[0]).shape
    return len(shp) == 4 and int(shp[1]) == 1 and int(f[0]) == 1 and int(f[1]) > 1


def _rt_pick(rows: list[dict], shape: tuple, words: float) -> tuple[float, str]:
    """CostModel.rt_cpw's choice among runtime rows: (cycles per word, how) with how = measured (same layer shape),
    band (same layer, other height:, priced like the layer) or nearest (nearest in words and cout)."""
    for r in rows:
        if (r["h"], r["w"], r["c"], r["cout"], r["stride"]) == tuple(shape):
            return float(r["cycles_per_word"]), "measured"
    rows = [r for r in rows if not r.get("exact_only")] or rows   # exact-only rows price their own layer only
    band = same_layer_row(rows, dict(h=shape[0], w=shape[1], c=shape[2], cout=shape[3], stride=shape[4]))
    if band is not None:
        return float(band["cycles_per_word"]), "band"
    r = min(rows, key=lambda r: abs(math.log(max(r["words"], 1) / max(words, 1)))
            + 0.5 * abs(math.log(max(r["cout"], 1) / max(shape[3], 1))))
    return float(r["cycles_per_word"]), "nearest"


def _rs_pick(rows: list[dict], key: dict, words: float) -> tuple[float, str]:
    """CostModel.rs_cycles's choice among runtime_shapes rows: (cycles, how), how as _rt_pick."""
    for r in rows:
        if all(r.get(k) == v for k, v in key.items()):
            return float(r["cycles"]), "measured"
    rows = [r for r in rows if not r.get("exact_only")] or rows   # exact-only rows price their own layer only
    band = same_layer_row(rows, key)
    if band is not None:
        return float(band["cycles_per_word"]) * words, "band"
    r = min(rows, key=lambda r: abs(math.log(max(r["words"], 1) / max(words, 1)))
            + 0.5 * abs(math.log(max(r["cout"], 1) / max(key.get("cout", r["cout"]), 1))))
    return float(r["cycles_per_word"]) * words, "nearest"


def step_geometry(shape: dict) -> dict:
    """The real layer geometry of a _macs shape (F1): vertical / horizontal stride sh, sw, dilation dh, dw,
    output size ho, wo, top / left padding pt, pl. Missing keys default to the square, undilated reading of `stride`."""
    sh = shape.get("sh", shape.get("stride", 1))
    return dict(sh=sh, sw=shape.get("sw", sh), dh=shape.get("dh", 1), dw=shape.get("dw", 1), ho=shape.get("ho"),
                wo=shape.get("wo"), pt=shape.get("pt"), pl=shape.get("pl"))


def row_geometry(rs: dict) -> dict:
    """The geometry a profiled CPU kernel row records (F1), None where it does not record a field. Rows record
    `stride` (Apollo4 / RA8P1 and the old ESP32-P4 rows: the real vertical stride; ESP32-P4 cpu_zoo rows: the _macs
    key, the filter size for pools, with the real strides in sh / sw), ho, wo (every table), the top padding as pad_t
    or pad and the left padding pad_l (every table; equal to the TFLite SAME split of the geometry), no dilation
    (all rows are undilated). A row without kw and sw does not record its column stride."""
    sh = rs.get("sh", rs.get("stride"))
    sw = rs.get("sw", sh if "kw" in rs else None)
    return dict(sh=sh, sw=sw, dh=rs.get("dh", 1), dw=rs.get("dw", 1), ho=rs.get("ho"), wo=rs.get("wo"),
                pt=rs.get("pad_t", rs.get("pad")), pl=rs.get("pad_l"))


def row_matches(rs: dict, shape: dict, macs: float | None = None, row_macs: float | None = None) -> bool:
    """True if CPU kernel row shape `rs` is the layer of _macs shape `shape` (F1): h, w, ci, co, kh equal; kw
    equal (a row without kw: square kh, or the same MAC count); output size ho x wo equal (it fixes the padding
    amount: SAME and VALID differ there) and the top / left padding where the row records it; dilation equal; the
    real stride along an axis with more than one output equal where the row records it (a 1-output axis, e.g. a
    global pool, does the same work at any stride). A row that fails any of these is another layer: the step is
    then costed by the extrapolating fallback (CostModel.cpu_kernel, estimated, cost-model margin)."""
    if any(rs.get(k) != shape.get(k) for k in ("h", "w", "ci", "co", "k")):
        return False
    kw = shape.get("kw", shape.get("k"))
    if not (rs.get("kw", rs.get("k")) == kw or ("kw" not in rs and macs is not None and row_macs == macs)):
        return False
    a, b = step_geometry(shape), row_geometry(rs)
    if a["ho"] is not None and (a["ho"], a["wo"]) != (b["ho"], b["wo"]):
        return False
    if (a["dh"], a["dw"]) != (b["dh"], b["dw"]):
        return False
    for k in ("pt", "pl"):
        if a[k] is not None and b[k] is not None and a[k] != b[k]:
            return False
    if (a["ho"] or 2) > 1 and b["sh"] is not None and a["sh"] != b["sh"]:
        return False
    if (a["wo"] or 2) > 1 and b["sw"] is not None and a["sw"] != b["sw"]:
        return False
    return True


@dataclass
class CostModel:
    # CPU kernels as the CMSIS-NN calls the code generator makes: a cpu_conv1 depthwise step (cin 1, multiplier
    # > 1) is costed as the conv it runs as (cpu_kernel_macs). The plain-C baseline model keeps the depthwise loop.
    CPU_CONV1 = True
    board: str
    f_cpu: float
    f_gpu: float
    table: dict
    desc: object
    cfg: dict
    energy: dict = field(default_factory=dict)
    measured: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    _kfit: dict = field(default_factory=dict, repr=False, compare=False)   # cpu_kernel fallback fits
    # F4: estimated engine-stage lookups (rt_cpw / rs_cycles / proxies) since the last mark, their error
    # charged per placement memory (est_charge), and the stage kinds' leave-one-out errors (stage_err)
    _est_marks: list = field(default_factory=list, repr=False, compare=False)
    _est_by_mem: dict = field(default_factory=dict, repr=False, compare=False)
    _est_mem: object = field(default=None, repr=False, compare=False)
    _stage_errs: dict | None = field(default=None, repr=False, compare=False)
    # conv lists cost with their accumulators in an SRAM block of their own (runtime_fit.conv_blit.grid); False
    # = planes and accumulators share a block (grid_same_block: the shared-arena layout, GFXC_ACC_SPLIT=off or the
    # pinned block does not fit; gfxc.pipeline.acc_pin)
    acc_split: bool = True

    @classmethod
    def load(cls, board_name: str, desc, table_path: str | None = None) -> "CostModel":
        cfg = BOARDS[board_name]
        table = _yaml(table_path or TABLES / cfg["table"])
        en = _yaml(ENERGY / f"{board_name}.yaml")
        # measured profile of the table's clock configuration when one exists (ra8p1_c1000_i250.yaml ->
        # ra8p1_c1000_i250_measured.yaml), else the board's default-clock profile <board>_measured.yaml
        mp = measured_profile(board_name, table_path)
        me = _yaml(mp) if mp is not None else {}
        clk = table["clocks"]
        m = cls(board_name, float(clk["cpu_hz"]), float(clk["gpu_hz"]), table, desc, cfg, en, me)
        m.table_name = Path(table_path or cfg["table"]).name
        m.notes.append(f"costs: {Path(table_path or cfg['table']).name} ({table.get('tag')}); energy: "
                       f"{board_name}.yaml" + (f" + {mp.name}" if me and mp is not None else " (no measured profile)"))
        m.notes.append("pack/combine: cost-table runtime section (measured cycles/word per pack path and combine mode)"
                       if m.has_runtime() else "pack/combine: no runtime section in the cost table; old scalar-combine "
                       "row and inferred pack")
        return m

    def unit(self, key: str | None) -> "CostModel":
        """Cost model of a secondary engine unit (L1): the board entry with BOARDS[board]["units"][key] laid over it,
        the unit's engine clock and descriptor view; CPU rows, energy profile and notes are shared with the board's
        model. None: the model itself."""
        if key is None:
            return self
        cache = self.__dict__.setdefault("_unit_models", {})
        if key not in cache:
            import copy
            ucfg = (self.cfg.get("units") or {}).get(key)
            if ucfg is None:
                raise KeyError(f"cost model {self.board}: no cost entry for engine unit {key!r} "
                               f"(BOARDS[{self.board!r}]['units'])")
            u = copy.copy(self)
            u.cfg = {**{k: v for k, v in self.cfg.items() if k != "units"}, **ucfg}
            uc = ((self.table.get("clocks") or {}).get("units") or {}).get(key) or {}
            u.f_gpu = float(uc.get("gpu_hz", self.f_gpu))
            u.desc = self.desc.unit(key) if hasattr(self.desc, "unit") else self.desc
            u._est_marks, u._est_by_mem, u._est_mem = [], {}, None
            u.__dict__["_unit_models"] = {}
            u.__dict__["unit_key"] = key
            cache[key] = u
        return cache[key]

    # ------------------------------------------------------------ GPU
    def _prim(self, kind: str, memory: str) -> dict:
        name = self.cfg["prims"].get(kind)
        for p in self.table["gpu"]["primitives"]:
            if name and p["variant"] == name and p["memory"] == memory:
                return p
        raise KeyError(f"no GPU row {kind} ({name}) in {memory}")

    def gpu_ok(self, kinds, memory: str) -> str | None:
        """None if every primitive kind can run with buffers in `memory`, else the reason."""
        for k in kinds:
            if (k, memory) in self.cfg["forbid"] and self.desc.value(self.cfg["forbid"][(k, memory)]):
                return f"descriptor {self.cfg['forbid'][(k, memory)]}"
            try:
                self._prim(k, memory)
            except KeyError as e:
                return str(e)
        return None

    def _small(self, kind: str, memory: str) -> dict | None:
        name = self.cfg["prims"].get(kind)
        for p in (self.table["gpu"].get("small_blits") or {}).get("primitives", []):
            if name and p["variant"] == name and p["memory"] == memory:
                return p
        return None

    def gpu_op(self, kind: str, px: float, memory: str) -> float:
        return _interp_op(_merge_small(self._prim(kind, memory), self._small(kind, memory)), px)

    def gpu_op_engine(self, kind: str, px: float, memory: str) -> float:
        """Part of gpu_op the CPU sleeps through when the engine is waited for by IRQ / WFI: the row's engine
        cycles (trigger -> EOF seen, polled profile) minus runtime_fit.ppa_wake_cycles_per_op (wake from WFI + the
        EOF check, measured by prof_clk ~230 cycles at 360 MHz, ~188 at 90); the whole op when the row has no
        setup / engine split."""
        e = _interp_engine(self._prim(kind, memory), px)
        if e is None:
            return self.gpu_op(kind, px, memory)
        return max(0.0, min(e, self.gpu_op(kind, px, memory)) - float(self.rt_fit("ppa_wake_cycles_per_op") or 0.0))

    def launch(self, memory: str) -> float:
        if self.n6("list") and getattr(self, "unit_key", None) is None:
            # (N6 GPU2D): the profiled empty-list wall (launch_cycles ~22.9k) is gfx_cl_submit's whole-cache
            # clean + gfx_cl_wait's clean + invalidate, both CPU work that list_cpu charges; adding it here as engine
            # time counted the clean twice (gpu_copy board runs x0.76-0.80)
            return 0.0
        return float(self._prim(self.cfg.get("list_prim", "mac"), memory)["launch_cycles_median"])

    def submit_cpu(self, memory: str) -> float:
        return float(self._prim(self.cfg.get("list_prim", "mac"), memory)["size_classes"][0]["submit_cpu_cycles"])

    def list_cpu(self, memory: str, whole: bool = False) -> float:
        """CPU cycles one submitted list costs the step: the launch call (submit_cpu) plus, where the cost table has
        runtime_fit.list_overhead_cpu_cycles (RA8P1), the runtime's cache maintenance around it:
        gfx_cl_submit cleans the whole D-cache, gfx_cl_wait runs d2_flushframe and a whole-cache clean+invalidate
        (~8.6k CPU cycles at 96 MHz, ~9.2k at 1 GHz; the profiler's list rows time execute + wait without them).
        whole: the step's list is a measured gfx_cl_submit + gfx_cl_wait row (profiling), which already contains it."""
        uk = getattr(self, "unit_key", None)
        n6l = self.n6("list") if uk is None else None
        if n6l and not whole:           # (N6 GPU2D): whole-cache clean (MK_CLEAN_ALL, no dirty lines)
            return (n6_pts(n6l["clean_pts"], 0) + float(n6l["maint"])   # + post-wait clean + invalidate
                    + float(n6l["submit_fixed"]))                       # + nema_cl_submit's fixed part
        d6 = self.n6("d2d_list") if uk == "dma2d" else None
        if d6 and not whole:            # (N6 DMA2D runtime list): gfx_d2d_cl_submit's whole-cache clean +
            return n6_pts(d6["launch_pts"], 0) + float(d6["wait_fixed"])   # the wait's fixed part (hull: n6_d2d_hull)
        o = 0.0 if whole else float(self.rt_fit("list_overhead_cpu_cycles") or 0.0)
        return self.submit_cpu(memory) + o

    # ------------------------------------------------------------ N6 component model ()
    def n6(self, key: str | None = None):
        """The STM32N6 component-model section of the cost table (n6_model;: serial per-call
        terms measured in list context / in situ), or one key of it. None on every table without the section (the
        Apollo4, RA8P1 and ESP32-P4 tables), so their costs never take an N6 path."""
        d = self.table.get("n6_model")
        if d is None or key is None:
            return d
        return d.get(key)

    def n6_eng(self, cycles: float) -> float:
        """GPU2D / DMA2D engine cycles (the AXI clock, n6_model.engine_hz) -> CPU cycles at this table's clock point:
        engine time is a fixed engine-clock count at every CPU clock."""
        return float(cycles) * self.f_cpu / float(self.n6("engine_hz"))

    def n6_submit_bytes(self, list_bytes: float) -> float:
        """nema_cl_submit's per-byte CPU cycles for a GPU2D list of list_bytes (n6_model.list.submit_per_byte:, fitted on the C3 MAC lists of per clock point; the fixed part is inside the list launch row);
        0 without the section and on a secondary unit (no NemaGFX list)."""
        n6l = self.n6("list") if getattr(self, "unit_key", None) is None else None
        return float(n6l["submit_per_byte"]) * float(list_bytes) if n6l else 0.0

    def n6_clock_index(self) -> int:
        """Index of this table's clock point in the N6 descriptor's [96, 600 MHz] lists."""
        hz = (self.desc.value("cpu.clock_hz") if self.desc is not None else None) or [self.f_cpu]
        return min(range(len(hz)), key=lambda i: abs(float(hz[i]) - self.f_cpu))

    def n6_hz_actual(self) -> float:
        """the real CPU clock of this clock point (HSI-fed PLL, cpu.clock_hz_actual), for converting
        cycles to seconds in energy and wall time only; the nominal f_cpu where the descriptor has no value."""
        v = self.desc.value("cpu.clock_hz_actual") if self.desc is not None else None
        return float(v[self.n6_clock_index()]) if v else float(self.f_cpu)

    def n6_engine_idle_w(self, engines) -> float:
        """idle power (W) of the engine clocks a plan enables, from its engine set ({'gpu2d', 'dma2d'} or a
        subset; energy.engine_idle_mw G / D / GD): one value per plan, charged while those clocks are on and
        idle. 0 for an engine-free plan or a board without the field."""
        t = self.desc.value("energy.engine_idle_mw") if self.desc is not None else None
        key = ("G" if "gpu2d" in engines else "") + ("D" if "dma2d" in engines else "")
        if not t or not key:
            return 0.0
        return float(t[key][self.n6_clock_index()]) * 1e-3

    def n6_d2d_hull(self, hull_bytes: float) -> float:
        """(N6 DMA2D): the per-byte part of gfx_d2d_cl_wait's clean + invalidate of the destination hull (by
        address up to wait_addr_max, else the whole cache; MK_CLINV_ADDR / MK_CLINV_ALL); 0 without the section
        or off the DMA2D unit."""
        d6 = self.n6("d2d_list") if getattr(self, "unit_key", None) == "dma2d" else None
        if not d6:
            return 0.0
        if hull_bytes > float(d6["wait_addr_max"]):
            return float(d6["wait_whole"]) - float(d6["wait_fixed"])
        return float(d6["wait_per_byte"]) * float(hull_bytes)

    def n6_maint_adj(self, src_bytes: float, dst_bytes: float) -> float:
        """(N6 runtime gfx_n6_ranges.h): CPU cycles that one list's buffer-ranged D-cache maintenance adds
        to the whole-cache terms list_cpu (and the measured whole-step rows, profiling) charge; negative = saved. Before the
        submit the list's src + dst bytes are cleaned by address (whole-cache clean above n6_model.ranged.clean_max);
        after a GPU2D wait the dst bytes are cleaned + invalidated by address (the whole cache above clinv_max; the
        DMA2D wait's hull term is n6_d2d_hull). 0 without n6_model.ranged (every other board / table)."""
        r = self.n6("ranged")
        if not r:
            return 0.0
        uk = getattr(self, "unit_key", None)
        if uk is None and self.n6("list"):
            n6l = self.n6("list")
            w_pre, w_post = n6_pts(n6l["clean_pts"], 0), float(n6l["maint"])
        elif uk == "dma2d" and self.n6("d2d_list"):
            w_pre, w_post = n6_pts(self.n6("d2d_list")["launch_pts"], 0), None
        else:
            return 0.0
        src_bytes, dst_bytes = float(src_bytes), float(dst_bytes)
        pre = (w_pre if src_bytes + dst_bytes > float(r["clean_max"]) else
               float(r["pre_fixed"]) + float(r["src_per_byte"]) * src_bytes + float(r["dst_per_byte"]) * dst_bytes)
        adj = pre - w_pre
        if w_post is not None:
            post = (w_post if dst_bytes > float(r["clinv_max"]) else
                    float(r["post_fixed"]) + float(r["post_per_byte"]) * dst_bytes)
            adj += post - w_post
        return adj

    def n6_maint_parts(self, src_bytes: float, dst_bytes: float) -> tuple[float, float]:
        """(N6 GPU2D list): absolute CPU cycles of one list's D-cache maintenance as the runtime runs it,
        (before the submit: clean of the src + dst ranges or the whole cache, after the wait: clean + invalidate of
        the dst ranges or the whole cache); the same terms list_cpu + n6_maint_adj charge in total ()."""
        n6l = self.n6("list")
        w_pre, w_post = n6_pts(n6l["clean_pts"], 0), float(n6l["maint"])
        r = self.n6("ranged")
        if not r:
            return w_pre, w_post
        src_bytes, dst_bytes = float(src_bytes), float(dst_bytes)
        pre = (w_pre if src_bytes + dst_bytes > float(r["clean_max"]) else
               float(r["pre_fixed"]) + float(r["src_per_byte"]) * src_bytes + float(r["dst_per_byte"]) * dst_bytes)
        post = (w_post if dst_bytes > float(r["clinv_max"]) else
                float(r["post_fixed"]) + float(r["post_per_byte"]) * dst_bytes)
        return pre, post

    def n6_band_mode(self) -> str | None:
        """how the N6 runtime sequences a band schedule's per-list CPU work (BOARDS band_maint;
        GFXC_N6_BAND_MAINT=whole|serial|overlap overrides it for A/B studies): 'overlap' (gfx_cl_prep / held wait /
        gfx_cl_post: only nema_cl_submit is serial with the engine), 'serial' (gfx_cl_submit / gfx_cl_wait: the
        list's ranged maintenance + submit are serial), 'whole' (the whole-cache serial term, before item 1).
        None off the N6 GPU2D (no n6_model.list section, or a secondary unit)."""
        if getattr(self, "unit_key", None) is not None or not self.n6("list"):
            return None
        return os.environ.get("GFXC_N6_BAND_MAINT") or self.cfg.get("band_maint") or "whole"

    def n6_band_serial(self, mem: str, parts: list) -> list[float] | None:
        """CPU cycles each list of an N6 band schedule (gpu_rows / gpu_nband; run order) keeps the
        engine idle: parts = [(src_bytes, dst_bytes, list_bytes), ...] per band. The engine starts list k only after
        the CPU has waited for list k-1 and submitted list k; what runs in that gap depends on the runtime sequence
        (n6_band_mode): 'serial' = list k-1's post-wait maintenance + list k's clean + nema_cl_submit (fixed + per
        byte), i.e. the list's own overhead list_cpu + n6_maint_adj + n6_submit_bytes as each band's CPU share holds
        it; 'overlap' = nema_cl_submit only, plus the first list's clean (nothing to overlap before list 0) and the
        last list's post-wait maintenance (nothing after it). Each band's CPU share is unchanged (it holds the same
        work, now overlapped with the neighbouring lists). None = 'whole' or off N6: the caller keeps
        list_serial_gpu_cycles."""
        mode = self.n6_band_mode()
        if mode not in ("serial", "overlap"):
            return None
        n6l = self.n6("list")
        out = []
        for k, (sb_, db_, lb) in enumerate(parts):
            pre, post = self.n6_maint_parts(sb_, db_)
            sub = float(n6l["submit_fixed"]) + self.n6_submit_bytes(lb)
            if mode == "serial":
                out.append(pre + post + sub)
            else:
                out.append(sub + (pre if k == 0 else 0.0) + (post if k == len(parts) - 1 else 0.0))
        return out

    def record_cpu(self, n_ops: int, memory: str) -> float:
        return n_ops * float(self._prim(self.cfg.get("list_prim", "mac"), memory)["record_cpu_cycles_median"])

    def record_bytes(self, variant: str, memory: str) -> float | None:
        """Command-list bytes one op of this cost-table GPU row adds (profiler record_bytes)."""
        for p in self.table["gpu"]["primitives"]:
            if p["variant"] == variant and p["memory"] == memory:
                sc = sorted(p["size_classes"], key=lambda r: r["px"])
                if sc and sc[0].get("record_bytes") is not None:
                    return float(sc[0]["record_bytes"])
        return None

    # ------------------------------------------------------------ energy profile values
    def bm(self, key: str):
        """board_model value: measured profile, else the base profile (None if neither has it)."""
        for d in (self.measured.get("board_model", {}), self.energy.get("board_model", {})):
            v = _val(d, key)
            if v is not None:
                return v
        return None

    def gpu_px_energy(self, cls: str) -> float | None:
        """GPU energy per written pixel above powered-idle (J/px) of a measured busy class (energy profile
        p_gpu_busy.per_class.<cls>.e_px_j: (P(busy) - P(idle)) * T / (lists * ops * px)). The ESP32-P4
        profile also has PSRAM classes (<cls>_psram); its engine variants are L2MEM-only (gpu_lerp,
        gpu_pool, gpu_lut / gpu_silu: engine memory), so the planner uses the L2MEM classes. The P4 LUT writes RGB565 and is priced with the measured RGB888 CLUT class lut_l8_rgb888 (same engine rate) [proxy]."""
        cls = ECLASS.get(self.board, {}).get(cls, cls)
        pc = self.measured.get("board_model", {}).get("p_gpu_busy", {}).get("per_class", {}).get(cls)
        return float(pc["e_px_j"]) if pc and pc.get("e_px_j") is not None else None

    def gpu_list_op_energy(self, px: float) -> float | None:
        """Energy above GPU powered-idle (J) of one MAC blit over a px-pixel plane inside a recorded runtime conv
        list (board_model.gpu_conv_list, profiling, 504 MAC blits + 1 accumulator fill per list at 3x3,
        6x6, 12x12 and 24x24 planes). The list's fill share (fill px per op x copy_rgba energy per pixel) is taken
        out, so the fill is charged separately like before. Piecewise linear in px between the measured planes
        (fixed + per-pixel energy, extended linearly below the smallest); above the largest plane the measured value
        there plus the large-blit per-pixel energy of the mac_rgba class, so the two models meet at 24x24.
        None without the section (then the per-pixel model)."""
        gl = self.measured.get("board_model", {}).get("gpu_conv_list", {}).get("per_plane")
        e_mac, e_fill = self.gpu_px_energy("mac_rgba"), self.gpu_px_energy("copy_rgba") or 0.0
        if not gl or e_mac is None:
            return None
        pts = sorted((float(d["px_per_op"]), float(d["e_op_j"]) - e_fill * float(d.get("fill_px_per_list", 0))
                      / float(d["ops_per_list"])) for d in gl.values()
                     if d.get("e_op_j") is not None and d.get("ops_per_list"))
        if len(pts) < 2:
            return None
        xs, ys = zip(*pts)
        if px >= xs[-1]:
            return ys[-1] + e_mac * (px - xs[-1])
        if px <= xs[0]:
            return max(0.0, ys[0] + (ys[1] - ys[0]) / (xs[1] - xs[0]) * (px - xs[0]))
        return float(np.interp(px, xs, ys))

    def gpu_list_idle(self) -> float | None:
        """GPU powered-idle power of the capture the list energies are measured above (gpu_conv_list.p_gpu_idle_v4)."""
        e = self.measured.get("board_model", {}).get("gpu_conv_list", {}).get("p_gpu_idle_v4")
        return _val({"x": e}, "x") if e is not None else None

    # ------------------------------------------------------------ CPU
    def pw_power(self, shape: dict) -> tuple[float, str] | None:
        """CMSIS pointwise CPU power (W, SSRAM off) for a 1x1 conv shape from the per-shape measurement
        (board_model.cpu_pw_a2, profiling): the mean over the data variants (random / real weights /
        real input differ <= 1.1 %) of the measured shape with the same h, w, ci, co; otherwise interpolated over
        log2(ci), the inner-loop length (MACs per output) that sets the share of time in the MAC loop vs the per-output
        requantise/store code, linear between measured ci and held at the end values outside them (no
        extrapolation). None without the section (then the cpu_class value, v3)."""
        steps = self.measured.get("board_model", {}).get("cpu_pw_a2", {}).get("steps") or {}
        pts = []
        for name, d in steps.items():
            sh = d.get("shape")
            vals = [float(d[k]["p_w"]) for k in ("rand", "realw", "real")
                    if isinstance(d.get(k), dict) and d[k].get("p_w") is not None and d[k].get("ssram", "off") == "off"]
            if sh and vals:
                pts.append((sh, float(np.mean(vals)), name))
        if not pts:
            return None
        for sh, p, name in pts:
            if all(int(sh[k]) == int(shape.get(k, -1)) for k in ("h", "w", "ci", "co")):
                return p, f"cpu_pw_a2.{name} (measured shape)"
        byci: dict[int, list] = {}
        for sh, p, _ in pts:
            byci.setdefault(int(sh["ci"]), []).append(p)
        cis = sorted(byci)
        x = math.log2(max(int(shape.get("ci", 1)), 1))
        p = float(np.interp(x, [math.log2(c) for c in cis], [float(np.mean(byci[c])) for c in cis]))
        return p, f"cpu_pw_a2 interpolated over log2(ci) at ci {shape.get('ci')}"

    def cold_start(self) -> tuple[float, float] | None:
        """Per-call cold-start CPU cycles of a weight-carrying kernel (cost table cpu.cold_start fit, profiling,
        whole 64 KB MRAM cache invalidated before the call minus warm back-to-back calls) as
        (fixed_cycles, cycles_per_weight_byte). None without the section."""
        f = ((self.table.get("cpu") or {}).get("cold_start") or {}).get("fit_cold_extra_vs_weight_bytes")
        if not f or f.get("fixed_cycles") is None:
            return None
        return float(f["fixed_cycles"]), float(f["cycles_per_weight_byte"])

    def rt_fit(self, key: str):
        """A term of the cost table's runtime_fit section (ESP32-P4, fitted to the ranking board runs of
        generated code), or None."""
        e = (self.table.get("runtime_fit") or {}).get(key)
        return None if e is None else (e.get("value") if isinstance(e, dict) else e)

    def model_const_bytes(self, g) -> int:
        """Constant bytes of the model's weight-carrying layers (weights + 12 B per output channel of bias /
        multiplier / shift), as const_stream_cpb counts them."""
        tot = 0
        for op in g.ops:
            if op.type in ("CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED") and len(op.inputs) > 1:
                w = g.t(op.inputs[1])
                d = getattr(w, "data", None)
                tot += (int(d.nbytes) if d is not None else int(w.size)) + 12 * int(g.t(op.outputs[0]).shape[-1])
        return tot

    def cold_applies(self, g) -> bool:
        """the per-call MRAM cold start (cpu.cold_start fit) is charged only when the model's constants do not
        fit the board's MRAM read cache (BOARDS cold_cache_bytes; no entry = always charged, the old model)."""
        cap = self.cfg.get("cold_cache_bytes")
        return cap is None or self.model_const_bytes(g) > cap

    def const_stream_cpb(self, g) -> float:
        """CPU cycles per constant byte a step whose constants are in flash pays when the model's constant data
        (weights + per-channel bias / multiplier / shift) read through the cache does not fit it
        (runtime_fit.const_stream: cache_bytes, cycles_per_byte; ESP32-P4 ~21.9 cycles/B at 360 MHz,
        knee 128 KB), else 0. A model-level all-or-nothing rule: a cyclic read of more than the cache misses almost
        everywhere under LRU, a set that fits stays resident after the first frame. Constants placed in internal RAM
        (const_place) bypass that cache and do not count; flash and PSRAM ones do."""
        cs = (self.table.get("runtime_fit") or {}).get("const_stream")
        if not cs:
            return 0.0
        return float(cs["cycles_per_byte"]) * self.const_miss_frac(g)

    def const_miss_frac(self, g) -> float:
        """Fraction of the externally read constant bytes that miss the cache each frame: 1 above the cache; with
        runtime_fit.const_place.cache_eff_bytes (CIFAR-10 CNN board run 1118: a 91 KB flash remainder that 'fits' the
        128 KB cache still missed, the code and other cached data take part of it) the bytes beyond that effective
        capacity miss, (R - C_eff) / R; 0 below it."""
        cs = (self.table.get("runtime_fit") or {}).get("const_stream")
        if not cs:
            return 0.0
        r = self.const_external_bytes(g)
        if r > float(cs["cache_bytes"]):
            return 1.0
        ce = (((self.table.get("runtime_fit") or {}).get("const_place") or {}).get("cache_eff_bytes"))
        return (r - float(ce)) / r if ce and r > float(ce) else 0.0

    def const_external_bytes(self, g) -> int:
        """Constant bytes read through the external-memory cache (flash or PSRAM placement)."""
        place = getattr(self, "const_place", None) or {}
        return sum(b for k, b in const_items(g).items() if place.get(k, "flash") != "iram")

    def const_step_cpb(self, g, op_name: str) -> float:
        """Cycles per constant byte of one weight-carrying op given its placement (const_place): flash -> the
        streaming rate when the external set exceeds the cache; psram -> runtime_fit const_place.psram_cycles_per_byte
        under the same condition; iram -> const_place.iram_cycles_per_byte (L1 misses to L2MEM, always)."""
        place = (getattr(self, "const_place", None) or {}).get(op_name, "flash")
        cp = (self.table.get("runtime_fit") or {}).get("const_place") or {}
        if cp.get("model") == "rate":        # RA8P1: rows read the weights from code MRAM; a placed op
            r = cp["cycles_per_byte"]        # pays its memory's rate instead (negative: a saving)
            return float(r[place]) - float(r[cp["rows_w_mem"]]) if place in r and place != "flash" else 0.0
        ks = self.const_stream_cpb(g)
        if place == "iram":
            return float(cp.get("iram_cycles_per_byte", 0.0))
        if place == "psram":
            return float(cp.get("psram_cycles_per_byte", ks)) * self.const_miss_frac(g) if ks else 0.0
        return ks

    def step_overheads(self) -> tuple[float, tuple[float, float] | None]:
        """(dispatch seconds charged to every variant, cold-start fit or None). With the cold-start fit and a
        board_model.step_dispatch_s: that dispatch remainder plus the cold start of CPU kernels that carry weights; otherwise the flat step_overhead_s and no cold-start term."""
        cs, disp = self.cold_start(), self.bm("step_dispatch_s")
        if cs is not None and disp is not None:
            return disp, cs
        return self.bm("step_overhead_s") or 0.0, None

    # ------------------------------------------------------------ per-step fixed + cold terms (all boards)
    def step_costs_cfg(self) -> dict:
        """The cost table's optional `step_costs` section, {} when absent (then step_extra is 0 for every
        step, i.e. the predictions are those of the tables without it). Keys, all optional:
          fixed_cycles: {KEY: CPU cycles}   charged to the CPU part of every matching step variant, always;
          cold_bytes:   {KEY: bytes}        code + tables the step refetches when its cache is cold, charged at
                                            cold_cycles_per_byte x the cold weight (cold_when);
          cold_cycles_per_byte: float       default runtime_fit.const_stream.cycles_per_byte (the flash stream rate);
          cold_when: stream | stream_any | always | after_big   (default stream)
            stream    = weight const_miss_frac(g) where the table has runtime_fit.const_stream (fraction of the
                        model's externally read constants that miss the cache every frame), else 1 if cold_applies(g)
                        (BOARDS cold_cache_bytes) else 0;
            stream_any = 1 when that weight is > 0 (any per-frame constant streaming evicts the step's code: the
                        cyclic stream passes through the whole cache), else 0;
            always    = weight 1;
            after_big = weight 1 when the previous step in graph order reads more constant + activation bytes than
                        big_bytes (default runtime_fit.const_stream.cache_bytes), else 0;
          first_step_cycles: float          extra CPU cycles of the frame's first step (index 0; frame-start cold);
          fixed_cycles_always: {KEY: CPU cycles} charged to every matching step variant whatever fixed_when
                                            says (per-call costs that are not code-cache misses, e.g. the Apollo4
                                            gpu_maxpool list on tiny planes); absent = 0;
          fixed_cycles_always_1d: {KEY: CPU cycles}  v1.5.3: replaces fixed_cycles_always for 1-D pools
                                            (pool_1d_row: one input row, 1 x kw window); keys it lacks fall back;
          fixed_cycles_1d: {KEY: CPU cycles} replaces fixed_cycles for 1-D rectangular conv steps
                                            (conv_1d_row: one output row, 1 x kw kernel with kw != k, which includes
                                            the transposed kh x 1 layers); keys it lacks fall back to fixed_cycles;
          fixed_when: always | cold         (default always) cold = fixed_cycles and first_step_cycles are
                                            charged only when cold_applies(g) (the model's constants exceed the
                                            board's cold_cache_bytes: they evict the steps' code every frame). Apollo4:
                                            WISDM (3 KB of constants, cache-resident) ran its first step at the kernel
                                            row (+1.3 k cycles, not +10.1 k) and SOFTMAX at 1,216 cycles in all;
          band_cycles_per_cout: {KEY: CPU cycles} gpu_nband only, CPU cycles per row band per output
                                            channel, added to every band's overlapped CPU share (nband_parts seg, so
                                            nband_choose sees it too); KEY also matches '<kind>_s<stride>/<variant>' and
                                            '<kind>_s<stride>' first (RA8P1 96 MHz: stride-2 depthwise bands);
          src: str                          provenance (not read).
        KEY lookup, most specific first: '<kind>/<variant>' (gamma-1 suffix stripped), '<kind>/<impl>', '<kind>',
        '<impl>', 'default' (kind = lower.StepInfo.kind, e.g. softmax, fc, maxpool; impl = cpu, lerp, pool, blit,
        conv, ...). Cycles are CPU cycles at the table's clock."""
        return self.table.get("step_costs") or {}

    @staticmethod
    def _step_key(d: dict, kind: str, variant: str, impl: str):
        for k in (f"{kind}/{variant}", f"{kind}/{impl}", kind, impl, "default"):
            if k in d:
                return float(d[k]), k
        return 0.0, None

    def band_cycles(self, s, variant: str = "gpu_nband") -> float:
        """CPU cycles per row band of a gpu_nband step (step_costs.band_cycles_per_cout x output channels), 0.0
        without the key. Lookup: '<kind>_s<stride>/<variant>', '<kind>_s<stride>', then the step_costs KEY order."""
        d = self.step_costs_cfg().get("band_cycles_per_cout") or {}
        L = getattr(s, "conv", None)
        if not d or L is None:
            return 0.0
        ks = f"{s.kind}_s{L.stride}"
        for k in (f"{ks}/{variant}", ks):
            if k in d:
                return float(d[k]) * L.cout
        return self._step_key(d, s.kind, variant, "conv")[0] * L.cout

    def step_cold_weight(self, s, g) -> float:
        """0..1: how cold step s's code and tables are each frame (step_costs.cold_when)."""
        sc = self.step_costs_cfg()
        when = sc.get("cold_when", "stream")
        if when == "always":
            return 1.0
        cs = (self.table.get("runtime_fit") or {}).get("const_stream")
        if when == "after_big":
            if s.index == 0:
                return 0.0
            prev = next((o for o in g.ops if o.outputs and s.ins and o.outputs[0] == s.ins[0]), None)
            if prev is None:
                return 0.0
            big = float(sc.get("big_bytes") or (cs or {}).get("cache_bytes") or 0.0)
            nb = sum(int(g.t(t).size) for t in list(prev.inputs) + list(prev.outputs) if t is not None)
            return 1.0 if big and nb > big else 0.0
        w = self.const_miss_frac(g) if cs else (1.0 if self.cold_applies(g) else 0.0)
        return (1.0 if w > 0 else 0.0) if when == "stream_any" else w

    def step_extra(self, s, g, variant: str, impl: str) -> tuple[float, str | None]:
        """(CPU cycles, note or None) the step_costs section adds to one step variant: fixed + cold bytes x rate x
        cold weight (+ first_step_cycles on step 0). 0.0 without the section."""
        sc = self.step_costs_cfg()
        if not sc:
            return 0.0, None
        fx, kf = self._step_key(sc.get("fixed_cycles") or {}, s.kind, variant, impl)
        if conv_1d_row(s):              # 1-D rectangular steps (1 x kw along the row, incl. transposed kh x 1)
            f1, k1 = self._step_key(sc.get("fixed_cycles_1d") or {}, s.kind, variant, impl)
            if k1 is not None:
                fx, kf = f1, "1d:" + k1
        cb, kc = self._step_key(sc.get("cold_bytes") or {}, s.kind, variant, impl)
        warm = sc.get("fixed_when", "always") == "cold" and not self.cold_applies(g)   # cache-resident model
        if warm:
            fx = 0.0
        cold = 0.0
        if cb:
            cs = (self.table.get("runtime_fit") or {}).get("const_stream") or {}
            cpb = float(sc.get("cold_cycles_per_byte") or cs.get("cycles_per_byte") or 0.0)
            cold = cb * cpb * self.step_cold_weight(s, g)
        first = float(sc.get("first_step_cycles") or 0.0) if s.index == 0 and not warm else 0.0
        fa, ka = self._step_key(sc.get("fixed_cycles_always") or {}, s.kind, variant, impl)
        if pool_1d_row(s, g):           # v1.5.3: 1-D pools (one input row, 1 x kw window) on the board's own value
            f1, k1 = self._step_key(sc.get("fixed_cycles_always_1d") or {}, s.kind, variant, impl)
            if k1 is not None:
                fa, ka = f1, "1d:" + k1
        tot = fx + cold + first + fa
        if not tot:
            return 0.0, None
        return tot, (f"step_costs: {variant} +{tot:.0f} cycles (fixed {fx:.0f} [{kf}], cold {cold:.0f} "
                     f"[{kc}: {cb:.0f} B]" + (f", first step {first:.0f}" if first else "")
                     + (f", always {fa:.0f} [{ka}]" if fa else "") + ")")

    def list_step_dispatch(self) -> float | None:
        """Dispatch remainder (s) of an engine step whose list is a measured whole-step row (gpu.step_lists, profiling:
        list_cycles = submit + wait of the runtime list, launch included) - board_model.list_step_dispatch_s, fitted
        on the board's per-step marks. None without it (then the general step_dispatch_s, as before)."""
        return self.bm("list_step_dispatch_s")

    def lut_activation_factor(self) -> float:
        """Scale on the engine op cycles (and the per-pixel energy above idle) of a gpu_lut / gpu_silu L8 LUT pass:
        the LUT rows were profiled over uniformly random indices, the worst case for the palette fetches, while real
        activations repeat palette entries (board_model.lut_activation_factor, fitted in situ). 1.0 without
        it."""
        v = self.bm("lut_activation_factor")
        return 1.0 if v is None else float(v)

    def lut_activation_energy_factor(self) -> float:
        """Scale on the per-pixel GPU energy above idle (lut_l8 e_px_j, random-index profile) of a gpu_lut / gpu_silu
        pass on activations (board_model.lut_activation_energy_factor, fitted in situ); without it the time
        factor."""
        v = self.bm("lut_activation_energy_factor")
        return self.lut_activation_factor() if v is None else float(v)

    def lut_palette_cache(self) -> dict | None:
        """board_model.lut_palette_cache (Apollo4 NEMA): {lines, line_bytes, px_cycles,
        miss_cycles, place_factor} of the data-aware LUT model, or None (boards without it keep the factor)."""
        for d in (self.measured.get("board_model", {}), self.energy.get("board_model", {})):
            e = d.get("lut_palette_cache")
            if isinstance(e, dict) and isinstance(e.get("value"), dict):
                return {k: float(x) for k, x in e["value"].items()}
        return None

    def lut_data_factor(self, data) -> float | None:
        """Scale on the engine op cycles of the measured (uniform-index) LUT row for one L8 LUT pass over index `data`
        ([N, ...] calibration samples, int8 / uint8): k0 + k_miss x misses / px + k_change x line changes / px of the
        palette cache (lut_palette_cache, palette aligned to its lines as emit places it); None without the model or
        the data. Uniform indices give ~0.96 (miss rate 0.64, change rate 0.94)."""
        pc = self.lut_palette_cache()
        if pc is None or data is None:
            return None
        a = np.asarray(data)
        if a.size == 0:
            return None
        a = a.reshape(a.shape[0] if a.ndim > 1 else 1, -1)
        mk = (hash(a.tobytes()), a.shape, pc["lines"], pc["line_bytes"])
        if mk not in _DATA_MISSES:
            r = np.array([palette_misses(x, pc) for x in a], float) / a.shape[1]
            _DATA_MISSES[mk] = tuple(r.mean(0))
        miss, chg = _DATA_MISSES[mk]
        return float(pc["k0"] + pc["k_miss"] * miss + pc["k_change"] * chg)

    def list_cycles(self, sl: dict, memory: str) -> float:
        """Engine-side cycles of a measured whole-step list row: list_cycles (submit + wait, as profiled) minus the
        row's own submit CPU cycles, which variant_costs charges again as the variant's CPU submit (before,
        the submit was counted twice)."""
        sub = sl.get("submit_cpu_cycles")
        return float(sl["list_cycles"]) - float(sub if sub is not None else self.submit_cpu(memory))

    def row_mem(self, memory: str) -> str:
        """The memory whose profiled CPU rows cost a CPU step placed in `memory` (BOARDS cpu_mem_rows). When the
        compile moved the CPU arena to real PSRAM (cpu_arena_psram: the arenas do not fit internal RAM), no alias."""
        if getattr(self, "cpu_arena_psram", False):
            return memory
        return (self.cfg.get("cpu_mem_rows") or {}).get(memory, memory)

    def state_rows(self, rows: list, memory: str) -> list:
        """rows of one (op, impl, memory) group as the cost model uses them. In PSRAM on a board with a
        psram_state (esp32p4), the rows measured in that cache state (cache_state, cpu_zoo --psram) replace the
        group's older rows (e.g. the warm 2-shape PSRAM rows) when the group has any; else all rows."""
        st = self.cfg.get("psram_state")
        if st and memory == "psram":
            new = [r for r in rows if r.get("cache_state") == st]
            if new:
                return new
        return rows

    def psram_factor(self, op_kind: str) -> float | None:
        """PSRAM / L2MEM cycle ratio of a CPU kernel kind measured by the PSRAM profile (cpu.psram_factor, per
        op kind, else its 'all' value), or None."""
        pf = (self.table.get("cpu") or {}).get("psram_factor") or {}
        v = pf.get(op_kind, pf.get("all"))
        return float(v["factor"] if isinstance(v, dict) else v) if v is not None else None

    def mem_ratio(self, op_kind: str, memory: str, other: str, macs: float | None = None) -> float | None:
        """cycles(memory) / cycles(other) of the op kind from its shapes measured in both CPU memories (>= 3 pairs):
        the median over the 3 pairs nearest in MACs when `macs` is given (the ratio drifts with size: RA8P1 pointwise
        DTCM / SRAM 0.95 small .. 0.85 at 6 M MACs), else over all pairs; None with fewer pairs.."""
        key = ("mem_pairs", op_kind, memory, other)
        if key not in self._kfit:
            impl = self.cfg.get("cpu_impl", "cmsis")
            rs = {m: [r for r in self.table["cpu"]["kernels"] if r["op"] == op_kind and r["impl"] == impl
                      and r["memory"] == m and r.get("ok", True)] for m in (memory, other)}
            self._kfit[key] = [(max(float(r.get("macs") or 1), 1.0), float(r["cycles"]) / float(o["cycles"]))
                               for r in rs[memory] for o in rs[other] if o["shape"] == r["shape"] and float(o["cycles"]) > 0]
        pr = self._kfit[key]
        if len(pr) < 3:
            return None
        if macs:
            pr = sorted(pr, key=lambda p: abs(math.log(p[0] / max(float(macs), 1.0))))[:3]
        q = sorted(x for _, x in pr)
        return q[len(q) // 2]

    def cross_mem_row(self, op_kind: str, shape: dict, macs: float, memory: str) -> float | None:
        """no row of this shape in `memory`, but one in another CPU memory of the board (the RA8P1 profiler's
        DTCM buffers are 40 KB, so the MiniResNetV2 7x7 Cin=1 conv and 3x3 max pool were measured in SRAM only, while
        the plans put them in DTCM; the geometric extrapolation said 16.2 / 0.73 ms, the board 18.9 / 1.12, the SRAM
        rows 19.4 / 1.15): that row x the kind's measured memory ratio near its size (mem_ratio; 1 without one). Still an
        estimate (the caller set extrapolated)."""
        for m in self.cfg.get("cpu_mems", []):
            m = self.row_mem(m)
            if m == memory:
                continue
            r = self.cpu_row(op_kind, shape, m, macs)
            if r is not None:
                return float(r["cycles"]) * (self.mem_ratio(op_kind, memory, m, macs) or 1.0)
        return None

    def cpu_kernel(self, op_kind: str, shape: dict, macs: float, memory: str) -> float:
        memory = self.row_mem(memory)
        rows = self.state_rows([r for r in self.table["cpu"]["kernels"]
                                if r["op"] == op_kind and r["impl"] == self.cfg.get("cpu_impl", "cmsis")
                                and r["memory"] == memory and r.get("ok", True)], memory)
        if not rows:
            raise KeyError(f"no CPU kernel rows for {op_kind}/{memory}")
        r = self.cpu_row(op_kind, shape, memory, macs)
        if r is not None:
            return float(r["cycles"])
        self.extrapolated = True        # no row of this shape; the cost below is an extrapolation
        if memory == "psram" and self.cfg.get("psram_state"):
            # no PSRAM row of this shape: its L2MEM row (exact geometry) x the measured PSRAM factor
            r2, fac = self.cpu_row(op_kind, shape, "l2mem", macs), self.psram_factor(op_kind)
            if r2 is not None and fac is not None:
                return float(r2["cycles"]) * fac
        xm = self.cross_mem_row(op_kind, shape, macs, memory)
        if xm is not None:
            return xm
        taps = lambda d: max(d.get("k", 1), 1) * max(d.get("kw", d.get("k", 1)), 1)

        # kernel-taps term: tables with board-fitted runtime terms (esp32p4, ra8p1 since); other boards
        # keep their nearest-row choice. combine_rows alone (apollo4p) does not switch it on.
        wt = 0.5 if set(self.table.get("runtime_fit") or {}) - {"combine_rows"} else 0.0

        def dist(r):             # nearest in MACs, input channels and kernel taps (per-output overhead vs per-MAC work)
            return abs(math.log(max(r["macs"], 1) / max(macs, 1))) + 0.5 * abs(
                math.log(max(r["shape"]["ci"], 1) / max(shape.get("ci", 1), 1))) + wt * abs(
                math.log(taps(r["shape"]) / taps(shape)))
        nr = min(rows, key=dist)
        # per op kind, the fallback the table's leave-one-out test chose (cpu.kernel_fallback, written by
        # tools/ /fallback_loo.py --write): mac = the nearest row's cycles per MAC (the old rule), fit = a
        # non-negative fit over the group (MACs, output elements, output pixels, input elements, per call), ratio =
        # the nearest row x fit(shape) / fit(nearest row). No entry = mac.
        how = ((self.table["cpu"].get("kernel_fallback") or {}).get(op_kind) or {}).get("method", "mac")
        if how in ("fit", "ratio"):
            win = fallback_window(self.table, op_kind)     # pool window features (Apollo4 maxpool2)
            if win:                  # the nearest row in window element-channels read (and input channels)
                wq = pool_window_elems(shape)
                nr = min(rows, key=lambda r: abs(math.log(max(pool_window_elems(r["shape"]), 1.0) / max(wq, 1.0)))
                         + 0.5 * abs(math.log(max(r["shape"]["ci"], 1) / max(shape.get("ci", 1), 1))))
            key = (op_kind, self.cfg.get("cpu_impl", "cmsis"), memory) + (("window",) if win else ())
            if key not in self._kfit:
                self._kfit[key] = fit_kernel_rows(op_kind, rows, win)
            fit = self._kfit[key]
            if fit is not None:
                fq = kernel_model(op_kind, fit, shape, macs, win)
                if how == "fit" and fq > 0:
                    return fq
                fn = kernel_model(op_kind, fit, nr["shape"], float(nr["macs"]), win)
                if how == "ratio" and fq > 0 and fn > 0:
                    return float(nr["cycles"]) * fq / fn
        return nr["cycles_per_mac"] * macs

    def generic_conv_cycles(self, shape: dict, macs: float, memory: str) -> tuple[float, dict] | None:
        """(cycles, row) for a conv ESP-NN runs on its generic kernel (gfxc.codegen.espnn.generic_route) with
        no row of its own: the nearest measured generic-kernel row (MACs, input channels, taps; rows of the step's
        row memory first, else l2mem) x its cycles per MAC. Rows of other ESP-NN paths are ~2.3x faster per MAC and
        are not used. The generic kernel is compute bound: the yolo-fastest board runs measured its 193 x 193 grey
        conv at 35.7 cycles / MAC in PSRAM and 35.5 in L2MEM, against 35.1 for the 128 x 128 L2MEM
        row. None without such rows."""
        from .espnn import generic_route
        impl = self.cfg.get("cpu_impl", "cmsis")
        rows = [r for r in self.table["cpu"]["kernels"]
                if r["op"] == "conv2d" and r["impl"] == impl and r.get("ok", True) and r.get("macs")
                and generic_route(r["shape"])]
        mem = self.row_mem(memory)
        rows = self.state_rows([r for r in rows if r["memory"] == mem], mem) or \
            [r for r in rows if r["memory"] == "l2mem"]
        if not rows:
            return None
        taps = lambda d: max(d.get("k", 1), 1) * max(d.get("kw", d.get("k", 1)), 1)
        nr = min(rows, key=lambda r: abs(math.log(r["macs"] / max(macs, 1))) + 0.5 * abs(
            math.log(max(r["shape"]["ci"], 1) / max(shape.get("ci", 1), 1))) + 0.5 * abs(
            math.log(taps(r["shape"]) / taps(shape))))
        return float(nr["cycles"]) / float(nr["macs"]) * macs, nr

    def cpu_row(self, op_kind: str, shape: dict, memory: str, macs: float | None = None,
                impl: str | None = None) -> dict | None:
        """The profiled CPU kernel row of exactly this layer geometry (row_matches: h, w, ci, co, kh, kw, the real
        strides, dilation, output size ho x wo and top / left padding), or None. A row that records fewer fields
        (no kw / sw: Apollo4 / RA8P1 rows record kh only, e.g. the KWS 10x4 conv, 320000 MACs) matches on the fields it
        has, its output size and its MACs. Among matching rows the one whose recorded `stride` field also equals the
        step's (the earlier key) is preferred, so a row matched before is still the one used. impl: the kernel
        implementation (default the board's CPU kernels, cpu_impl / cmsis; plain_c_gfxc, whose rows must also
        equal every PLAINC_EXTRA_KEYS field `shape` has, plainc_shape passes them). F1: before, only h, w, ci,
        co, k, stride and kw were compared (pools with stride = filter), so a VALID layer took the SAME row's cycles
        as a measured cost (RA8P1 depthwise 6x6x96 k5 VALID costed 1.62 ms, ~9x its work)."""
        extra = [k for k in PLAINC_EXTRA_KEYS if k in shape] if impl == PLAINC_IMPL else []
        memory = self.row_mem(memory)
        impl = impl or self.cfg.get("cpu_impl", "cmsis")
        found = None
        group = self.state_rows([r for r in self.table["cpu"]["kernels"]
                                 if r["op"] == op_kind and r["impl"] == impl and r["memory"] == memory], memory)
        for r in group:
            if (r.get("ok", True) and row_matches(r["shape"], shape, macs, r.get("macs"))
                    and all(r["shape"].get(k) == shape[k] for k in extra)):
                if r["shape"].get("stride") == shape.get("stride"):
                    return r
                found = found or r
        return found

    def elt_row(self, op: str, impl: str, memory: str, src: str | None = None, exact: bool = False) -> dict | None:
        """The elementwise row of op / impl with its buffers in `memory` (row memory, row_mem) or, with src, a copy
        from `src` to `memory` (direction rows carry src_memory; a row without it has both buffers in its
        memory). Rows measured in the board's PSRAM cache state replace older ones (state_rows). Rows marked
        exact_only (PAD views) are used only for exact lookups (exact=True, elt_exact)."""
        memory = self.row_mem(memory)
        src = self.row_mem(src) if src is not None else memory
        rows = [e for e in self.table["cpu"]["elementwise"] if e["op"] == op and e["impl"] == impl
                and e["memory"] == memory and e.get("src_memory", memory) == src and bool(e.get("exact_only")) == exact
                and (e.get("fit") or e.get("interp") or exact)]
        rows = self.state_rows(rows, memory)
        return rows[0] if rows else None

    @staticmethod
    def elt_points(e: dict) -> list:
        """(n, cycles) points of an interpolated elementwise row, sorted by n."""
        return sorted((float(z["n_out"]), float(z["cycles"])) for z in e["sizes"] if z.get("ok", True))

    def cpu_elementwise(self, op: str, impl: str, n: float, memory: str, src: str | None = None) -> float:
        e = self.elt_row(op, impl, memory, src)
        if e is None:
            gap = self.cfg.get("table_gaps", {}).get("elementwise")
            raise MissingRowError(f"no elementwise row {op}/{impl}/{memory}" + (f" from {src}" if src else "") +
                                  (f" in cost table {getattr(self, 'table_name', self.cfg['table'])}: {gap}" if gap
                                   else ""))
        if e.get("interp"):          # measured over sizes below and above the cache, piecewise linear
            from ..plan.model import interp_curve
            return interp_curve(self.elt_points(e), n)
        f = e["fit"]
        v = f["fixed_cycles"] + f["cycles_per_px"] * n
        # a fit with a negative intercept (esp32p4 psram MUL: the softmax proxy) goes negative for tiny n,
        # which the planner rejects (ValueError, a 1-element softmax); then charge the per-pixel
        # part alone. Positive values are unchanged.
        return v if v > 0 else max(f["cycles_per_px"] * n, 0.0)

    def elt_exact(self, op: str, impl: str, memory: str, view: tuple) -> float | None:
        """cycles of the elementwise row's size point measured at exactly this view (PAD: pad_view tuple),
        or None."""
        e = self.elt_row(op, impl, memory, exact=True)
        if e is None:
            return None
        for z in e.get("sizes", []):
            if z.get("ok", True) and tuple(z.get("view") or ()) == tuple(view):
                return float(z["cycles"])
        return None

    def has_elementwise(self, op: str, impl: str, memory: str) -> bool:
        # through row_mem like cpu_elementwise (a row only the real-PSRAM memory has must not be offered to
        # the internal-RAM CPU arena, which costs with the l2mem rows)
        return self.elt_row(op, impl, memory) is not None

    def combine(self, words: float, memory: str) -> float:
        """Old model (no runtime section): the profiler's scalar combine row, cycles per accumulator word."""
        memory = self.row_mem(memory)
        rows = [c["cycles_per_word"] for c in self.table["cpu"]["combine"] if c["variant"] == "scalar"]
        here = [c["cycles_per_word"] for c in self.table["cpu"]["combine"]
                if c["variant"] == "scalar" and c["memory"] == memory]
        return float(np.mean(here or rows)) * words

    # ------------------------------------------------------------ runtime stages (cost table `runtime` section)
    def has_runtime(self) -> bool:
        rt = self.table.get("runtime")
        return bool(rt and rt.get("entries") and rt.get("ok", rt.get("mismatch", 0) == 0))

    def rt_cpw(self, op: str, variant: str, memory: str, shape: tuple, words: float) -> float | None:
        """Cycles per word of a runtime stage (op pack | combine | combine_into, variant = pack layout or combine
        mode) in `memory`: the row of the same layer shape (h, w, cin, cout, stride) if profiled, else the row
        nearest in words and cout. None if the table has no such entry. F4: a value that is not a row of this
        layer (nearest row, or the entry's single cycles per word) is marked estimated (est_charge)."""
        if not self.has_runtime():
            return None
        memory = self.row_mem(memory)
        es = [e for e in self.table["runtime"]["entries"]                # used: false = kept, not run (Helium)
              if e["op"] == op and e["variant"] == variant and e["memory"] == memory and e.get("used", True)]
        rows = [r for e in es for r in e.get("rows", []) if r.get("cycles_per_word")]
        if not rows:
            cp = [e["cycles_per_word"] for e in es if e.get("cycles_per_word")]
            if cp:
                self._est_marks.append(("rt", op, variant, memory))
            return float(cp[0]) if cp else None
        v, how = _rt_pick(rows, tuple(shape), words)
        if how == "nearest":
            self._est_marks.append(("rt", op, variant, memory))
        return v

    # ------------------------------------------------------------ profiling rows (gfxc.profile.parse --merge-mr6)
    def rs_cycles(self, op: str, variant: str, src_mem: str, key: dict, words: float) -> tuple[float, str] | None:
        """CPU cycles of a runtime stage from the cost table's runtime_shapes section (profiling: gfx_c4_from_nhwc /
        gfx_c4_to_nhwc / gfx_conv_pack measured at step geometries, NHWC tensor in src_mem): (cycles, "measured")
        for the row whose fields equal `key`, else (cycles per word of the row nearest in words x words,
        "nearest"); None without a row of that op / variant / src_mem. F4: a nearest row that is not the same
        layer's band (same_layer_row) is marked estimated (est_charge)."""
        rows = [r for e in (self.table.get("runtime_shapes") or {}).get("entries", [])
                if e["op"] == op and e["variant"] == variant and e.get("src_memory") == src_mem
                and not e.get("mismatch") for r in e.get("rows", []) if r.get("cycles_per_word")]
        if not rows:
            return None
        if all(r.get("exact_only") for r in rows) and not any(all(r.get(k) == v for k, v in key.items()) for r in rows):
            return None                 # v1.5.3: a group of exact-only rows prices its own layers only (Apollo4 / RA8P1)
        v, how = _rs_pick(rows, key, words)
        if how == "nearest":
            self._est_marks.append(("rs", op, variant, src_mem))
        return v, ("measured" if how == "measured" else "nearest")

    # ------------------------------------------------------------ F4: error of the estimated parts
    def est_mark(self) -> int:
        return len(self._est_marks)

    def est_proxy(self) -> None:
        """Mark the stage being costed as a proxy (another op's row; no row of its own)."""
        self._est_marks.append(("proxy",))

    def est_charge(self, n0: int, value: float, base: float | None = None) -> float:
        """Charge the estimated lookups made since mark n0: the largest of their kinds' leave-one-out errors x the
        stage's cycles (base, default value) to the current placement memory (variant_costs). Returns value."""
        ks = self._est_marks[n0:]
        if ks:
            e = max(self.stage_err(k) for k in ks)
            self._est_by_mem[self._est_mem] = self._est_by_mem.get(self._est_mem, 0.0) + e * float(
                value if base is None else base)
            del self._est_marks[n0:]
        return value

    def kernel_kind_err(self, op_kind: str) -> float:
        """Leave-one-out error (mean |ln(pred / meas)|) of the CPU kernel fallback for this op kind: the table's
        cpu.kernel_fallback record of the method in use; the table mean (table_margin) without one."""
        e = ((self.table.get("cpu") or {}).get("kernel_fallback") or {}).get(op_kind)
        if isinstance(e, dict):
            m = e.get("method", "mac")      # the window-feature variant's own record (<method>_window)
            m = f"{m}_window" if fallback_window(self.table, op_kind) and m in ("fit", "ratio") else m
            v = (e.get("loo_mean_abs_log_err") or {}).get(m)
            if v is not None:
                return float(v)
        return table_margin(self)[0]

    def stage_err(self, key: tuple) -> float:
        """Leave-one-out error of an engine CPU stage's fallback: each row of the group (runtime: op, variant,
        memory; runtime_shapes: op, variant, source memory) predicted from the others by the same lookup
        (_rt_pick / _rs_pick), mean |ln(pred / meas)|. Groups with fewer than 3 rows and proxies take the mean over
        all groups' predictions (the table's CPU-kernel mean without any)."""
        if self._stage_errs is None:
            import math as _m
            errs: dict = {}
            for e in (self.table.get("runtime") or {}).get("entries", []) if self.has_runtime() else []:
                rows = [r for r in e.get("rows", []) if r.get("cycles_per_word") and not r.get("exact_only")]
                if not e.get("used", True) or len(rows) < 3:
                    continue
                k = ("rt", e["op"], e["variant"], e["memory"])
                for n, r in enumerate(rows):
                    v, _ = _rt_pick(rows[:n] + rows[n + 1:], (r["h"], r["w"], r["c"], r["cout"], r["stride"]),
                                    r.get("words", 0))
                    errs.setdefault(k, []).append(abs(_m.log(v / float(r["cycles_per_word"]))))
            for e in (self.table.get("runtime_shapes") or {}).get("entries", []):
                rows = [r for r in e.get("rows", []) if r.get("cycles_per_word") and r.get("cycles")
                        and not r.get("exact_only")]
                if e.get("mismatch") or len(rows) < 3:
                    continue
                k = ("rs", e["op"], e["variant"], e.get("src_memory"))
                for n, r in enumerate(rows):
                    key = {f: r[f] for f in ("h", "w", "c", "cout", "stride", "k", "pad_t", "pad_l", "pstride")
                           if f in r}
                    v, _ = _rs_pick(rows[:n] + rows[n + 1:], key, r["words"])
                    errs.setdefault(k, []).append(abs(_m.log(v / float(r["cycles"]))))
            # the gpu_maxpool pack / unpack rows (mpool_*) keep their own group error but stay out of the
            # pooled mean, so the other stages' margins are unchanged by them
            allv = [x for k, v in errs.items() if not str(k[1]).startswith("mpool_") for x in v]
            self._stage_errs = {k: sum(v) / len(v) for k, v in errs.items()}
            self._stage_errs["_pooled"] = sum(allv) / len(allv) if allv else table_margin(self)[0]
        return self._stage_errs.get(tuple(key), self._stage_errs["_pooled"])

    def step_list(self, case: str, memory: str, **geo) -> dict | None:
        """The measured engine step list (cost table gpu.step_lists, profiling) of `case` whose geometry equals geo
        (keys of the entry's geo dict, or w / h), or None."""
        for e in ((self.table.get("gpu") or {}).get("step_lists") or {}).get("entries", []):
            if e["case"] != case or e.get("memory") != memory or e.get("err") or e.get("mismatch"):
                continue
            if all((e["geo"].get(k) if k in e.get("geo", {}) else e.get(k)) == v for k, v in geo.items()):
                return e
        return None


# ---------------------------------------------------------------- per-variant costs
# ------------------------------------------------------------ CPU kernel fallback for shapes without a row
KFIT_MIN_ROWS = 8          # an (op, impl, memory) group needs this many measured rows for the structural fit


POOL_OPS = ("maxpool2", "avgpool2")


def pool_window_elems(shape: dict) -> float:
    """input element-channels a pool kernel reads (arm_max_pool_s8 / arm_avgpool_s8 clip each window at the
    borders): sum over output rows of the clipped window height x the same over output columns x channels. Window
    kh = k, kw (rows that record kh only: kw = k); vertical stride sh (step shapes; rows record it as 'stride'),
    horizontal sw (else the vertical one); top / left padding pt / pl (rows: pad / pad_l; 0 without)."""
    h, w, ci = int(shape.get("h", 1)), int(shape.get("w", 1)), int(max(shape.get("ci", 1), 1))
    kh = int(max(shape.get("k", 1), 1))
    kw = int(max(shape.get("kw") or kh, 1))
    sh = int(max(shape.get("sh") or shape.get("stride") or 1, 1))
    sw = int(max(shape.get("sw") or sh, 1))
    pt = int(shape.get("pt") if shape.get("pt") is not None else shape.get("pad") or 0)
    pl = int(shape.get("pl") if shape.get("pl") is not None else shape.get("pad_l", pt) or 0)
    ho = int(shape.get("ho") or max((h + 2 * pt - kh) // sh + 1, 1))
    wo = int(shape.get("wo") or max((w + 2 * pl - kw) // sw + 1, 1))
    r = sum(max(min(o * sh - pt + kh, h) - max(o * sh - pt, 0), 0) for o in range(ho))
    c = sum(max(min(o * sw - pl + kw, w) - max(o * sw - pl, 0), 0) for o in range(wo))
    return float(r * c * ci)


def kernel_features(op: str, shape: dict, macs: float, window: bool = False) -> list[float]:
    """Cost terms of a CPU layer kernel: conv / pointwise / depthwise / fc -> [MACs, output elements, output
    pixels, input elements, 1 per call]; pools -> [input elements, output elements, 1]. Output pixels from the MACs
    (exact: macs = pixels x co x taps (x ci)), so no padding rule is needed. window (a table's
    cpu.kernel_fallback.<pool op>.features: window): pools -> [window element-channels read (pool_window_elems),
    output elements, 1]: the work grows with the window, which input / output elements miss (Apollo4 YOLOv5n SPPF 5x5
    stride-1 pools on 5 x 5 x 128 ran 3.69 ms, the fallback said 0.52 ms; measured rows cost 7.6-8.2 cycles per window
    element-channel in TCM over 2x2 / 3x3 / 5x5 / 9x9 windows)."""
    h, w, ci = float(shape.get("h", 1)), float(shape.get("w", 1)), float(max(shape.get("ci", 1), 1))
    co = float(max(shape.get("co", 1), 1))
    if window and op in POOL_OPS:
        if shape.get("ho") is not None and shape.get("wo") is not None:
            out = float(shape["ho"]) * float(shape["wo"]) * ci
        else:
            st, sw = max(shape.get("stride", 1), 1), max(shape.get("sw", shape.get("kw", shape.get("stride", 1))), 1)
            out = math.ceil(h / st) * math.ceil(w / sw) * ci
        return [pool_window_elems(shape), out, 1.0]
    if op in ("maxpool2", "avgpool2", "gap"):
        if shape.get("ho") is not None and shape.get("wo") is not None:     # F1: the real output size
            out = 1.0 * ci if op == "gap" else float(shape["ho"]) * float(shape["wo"]) * ci
        else:
            st, sw = max(shape.get("stride", 1), 1), max(shape.get("sw", shape.get("kw", shape.get("stride", 1))), 1)
            out = 1.0 * ci if op == "gap" else math.ceil(h / st) * math.ceil(w / sw) * ci
        return [float(macs), out, 1.0]
    taps = float(max(shape.get("k", 1), 1) * max(shape.get("kw", shape.get("k", 1)), 1))
    px = macs / (co * taps * (ci if op in ("conv2d", "pwconv2d", "fc") else 1.0))
    return [float(macs), px * co, px, h * w * ci, 1.0]


def fit_kernel_rows(op: str, rows: list[dict], window: bool = False) -> list[float] | None:
    """Non-negative least-squares fit of cycles = coef . kernel_features over measured rows, on relative error (each
    equation divided by its cycles). None with fewer than KFIT_MIN_ROWS rows. window: pool window features."""
    rows = [r for r in rows if r.get("cycles") and r.get("macs")]
    if len(rows) < KFIT_MIN_ROWS:
        return None
    from scipy.optimize import nnls
    A = np.array([kernel_features(op, r["shape"], float(r["macs"]), window) for r in rows], dtype=float)
    y = np.array([float(r["cycles"]) for r in rows])
    A /= y[:, None]
    sc = np.maximum(np.abs(A).max(axis=0), 1e-30)
    x, _ = nnls(A / sc, np.ones(len(rows)))
    return list(x / sc)


def kernel_model(op: str, fit: list[float], shape: dict, macs: float, window: bool = False) -> float:
    return float(np.dot(fit, kernel_features(op, shape, macs, window)))


def fallback_window(table: dict, op_kind: str) -> bool:
    """the table's cpu.kernel_fallback.<op>.features is 'window' (pool window features for fit / ratio)."""
    e = ((table.get("cpu") or {}).get("kernel_fallback") or {}).get(op_kind)
    return isinstance(e, dict) and e.get("features") == "window" and op_kind in POOL_OPS


def _macs(s: StepInfo, g) -> tuple[str, dict, float]:
    """(CPU kernel kind, shape, MACs) of a layer step. shape: the row key h, w, ci, co, k (= kh), stride, kw (stride is
    the vertical stride for conv / depthwise, the filter height for pools: the key the profilers wrote rows with) plus
    the real geometry (F1, step_geometry): sh, sw, dh, dw, ho, wo, pt, pl."""
    from ..ops.ml import out_and_pad
    op = s.op
    x, y = g.t(s.ins[0]), g.t(s.out)
    a = op.attrs

    def pair(v):
        return (int(v), int(v)) if np.isscalar(v) else (int(v[0]), int(v[1]))

    def geo(kh, kw, st, dil, pad):
        (sh, sw), (dh, dw) = pair(st), pair(dil)
        H, W, ho, wo = int(x.shape[1]), int(x.shape[2]), int(y.shape[1]), int(y.shape[2])
        pt = pl = None
        if pad in ("SAME", "VALID"):
            pt, pl = out_and_pad(H, kh, sh, dh, pad)[1], out_and_pad(W, kw, sw, dw, pad)[1]
        return dict(sh=sh, sw=sw, dh=dh, dw=dw, ho=ho, wo=wo, pt=pt, pl=pl)

    if s.kind in ("conv", "dw"):
        w = g.t(op.inputs[1]).shape
        k = w[1]
        ci, co = x.shape[3], y.shape[3]
        st = a.get("stride", 1)
        st = st if np.isscalar(st) else st[0]
        macs = y.shape[1] * y.shape[2] * co * k * w[2] * (ci if s.kind == "conv" else 1)
        kind = "dwconv2d" if s.kind == "dw" else ("pwconv2d" if k * w[2] == 1 else "conv2d")
        return kind, dict(h=x.shape[1], w=x.shape[2], ci=ci, co=co, k=k, stride=int(st), kw=int(w[2]),
                          **geo(int(k), int(w[2]), a.get("stride", 1), a.get("dilation", 1),
                                a.get("padding", "SAME"))), macs
    if s.kind == "fc":
        w = g.t(op.inputs[1]).shape
        rows = g.t(s.ins[0]).size // w[1]          # FC over [1, R, D] runs R rows
        return "fc", dict(h=1, w=1, ci=w[1], co=w[0], k=1, stride=1, sh=1, sw=1, dh=1, dw=1, ho=1, wo=1, pt=0,
                          pl=0), w[0] * w[1] * rows
    if s.kind in ("avgpool", "maxpool"):
        f = a["filter"]
        f = (f, f) if np.isscalar(f) else tuple(f)
        n = int(np.prod(x.shape[1:]))
        gm = geo(int(f[0]), int(f[1]), a.get("stride", f), 1, a.get("padding", "VALID"))
        if s.kind == "avgpool" and y.shape[1] == 1 and y.shape[2] == 1:
            return "gap", dict(h=x.shape[1], w=x.shape[2], ci=x.shape[3], co=x.shape[3], k=f[0], stride=f[0], kw=f[1],
                               **gm), n
        kind = "avgpool2" if s.kind == "avgpool" else "maxpool2"
        return kind, dict(h=x.shape[1], w=x.shape[2], ci=x.shape[3], co=x.shape[3], k=f[0], stride=f[0], kw=f[1],
                          **gm), n
    raise KeyError(s.kind)


COMBINE_MODES = {0: "scalar", 1: "u8sat", 2: "s16", 3: "gen"}


def combine_modes(L) -> list[str]:
    """Combine mode of every 4-channel group, as runtime gfx_conv_combine_mode (gfx_layers.c cgrp_setup): unit gamma
    -> u8sat if every zp_out + (bias + rnd) >> shift fits int8 (u8sat_act when the activation clamps inside int8),
    else s16 if it fits +-32000, else scalar; other gamma -> gen if |gmul| < 2^15 and the folded constant fits 2^30,
    else scalar."""
    sh, co = int(L.shift), int(L.cout)
    one, rnd = 1 << sh, (1 << (sh - 1)) if sh else 0
    act = max(int(L.act_min), -128) > -128 or min(int(L.act_max), 127) < 127
    out = []
    for g in range((co + 3) // 4):
        nl = min(4, co - 4 * g)
        unit = u8 = s16 = gen = True
        for j in range(4):
            live, o = j < nl, 4 * g + j
            bias = int(L.bias[o]) if live else 0
            gm = int(L.gmul[o]) if live and L.gmul is not None else one
            bb = bias + rnd
            bq = int(L.zp_out) + (bb >> sh)
            c = bb + int(L.zp_out) * one
            unit &= gm == one
            u8 &= -128 <= bq <= 127
            s16 &= -32000 <= bq <= 32000
            gen &= -32768 < gm < 32768 and -(1 << 30) < c < (1 << 30)
        m = (1 if u8 else 2 if s16 else 0) if unit else (3 if gen else 0)
        name = COMBINE_MODES[m]
        out.append(name + "_act" if name == "u8sat" and act else name)
    return out


def _rt_shape(L) -> tuple:
    return (L.h, L.w, L.cin, L.cout, L.stride)


def _rt_exact_only(cm: CostModel, op: str, variant: str, mem: str, L) -> float | None:
    """v1.5.3: cycles per word of a board-measured exact_only row of the runtime section (op, variant, memory) for
    this conv layer: (h, w, c, cout, stride) equal and, where the row records them, kw and kind; else None. Only
    exact_only rows are read here, so layers without one keep their fitted costs."""
    if not cm.has_runtime():
        return None
    mem = cm.row_mem(mem)
    for e in cm.table["runtime"]["entries"]:
        if e["op"] != op or e["variant"] != variant or e["memory"] != mem or not e.get("used", True):
            continue
        for r in e.get("rows", []):
            if (r.get("exact_only") and r.get("cycles_per_word")
                    and (r["h"], r["w"], r["c"], r["cout"], r["stride"]) == _rt_shape(L)
                    and r.get("kw", L.kw) == L.kw and r.get("kind", L.kind) == L.kind):
                return float(r["cycles_per_word"])
    return None


def n6_combine_cycles(f: dict, modes: list[str], rows: int, wo: int) -> float:
    """(N6): CPU cycles of the Helium combine (runtime combine_out: cgrp_setup per 4-channel group, then one
    comb_row per output row) from the in-situ law n6_model.combine (cs1train ct rows, packcomb_fit2.py): per group
    per_group; a gen (or scalar) group runs the scalar SMLA loop, gen_row + gen_word x wo per row; a u8sat / s16 group
    the Helium loop of 4 words with a scalar tail, vec_row + vec_step x (wo // 4) + vec_tail x (wo % 4) per row (all
    tail below 4 words)."""
    vec = wo // 4 if wo >= 4 else 0
    tot = 0.0
    for m in modes:
        tot += float(f["per_group"])
        if m.removesuffix("_act") in ("u8sat", "s16"):
            tot += rows * (float(f["vec_row"]) + float(f["vec_step"]) * vec + float(f["vec_tail"]) * (wo - 4 * vec))
        else:
            tot += rows * (float(f["gen_row"]) + float(f["gen_word"]) * wo)
    return tot


def n6_pack_geo(L) -> tuple | None:
    """(N6): (path, input rows, pixels, vector steps) of one image's gfx_conv_pack_mve: b1 = one broadcast plane
    (conv or depthwise with cin 1; 4 samples per step along each column phase), bc = conv broadcast planes (cin > 1;
    ceil(cin / 4) scatter steps per pixel), dw = depthwise channel words (mult 1, cin % 4 == 0; ceil(nsrc / 4) steps
    per pixel); None for the scalar byte path (mode 2)."""
    s, kw = int(L.stride), int(L.kw)
    HP, WP = (L.ho - 1) * s + L.k, (L.wo - 1) * s + kw
    hmax, wmax = min(HP - L.pad_t, L.h), min(WP - L.pad_l, L.w)
    if L.kind == 0 or L.cin == 1:
        if L.kind == 0 and L.cin > 1:
            return "bc", hmax, hmax * wmax, hmax * wmax * -(-L.cin // 4)
        vs = 0
        for pcx in range(s):
            x0 = ((pcx - L.pad_l) % s + s) % s
            if x0 < wmax:
                vs += -(-((wmax - 1 - x0) // s + 1) // 4)
        return "b1", hmax, hmax * wmax, hmax * vs
    if L.mult in (0, 1) and L.cin % 4 == 0:
        return "dw", hmax, hmax * wmax, hmax * wmax * -(-L.geom(1)["nsrc"] // 4)
    return None


def combine_cycles(cm: CostModel, s: StepInfo, nimg: int, mem: str) -> float:
    """CPU combine of nimg images (runtime gfx_conv_combine): per 4-channel group its mode's measured cycles per
    accumulator word (cost table runtime section); without that section the old scalar-combine row."""
    L = s.conv
    gw = L.ho * L.wo * nimg                                 # accumulator words per sign of one group
    n6c = cm.n6("combine") if getattr(cm, "unit_key", None) is None else None
    if n6c:                    # (N6): the in-situ Helium combine law (n6_combine_cycles)
        return n6_combine_cycles(n6c, combine_modes(L), L.ho * nimg, L.wo)
    rf = (cm.table.get("runtime_fit") or {}).get("combine_rows")
    if rf:                     # per group, per output row and per word, by mode (gfx_layers.c
        tot = 0.0              # combine_out: one comb_row call per group and row; output words strided by cout)
        ind = (float(rf.get("indirect_cyc_per_px", 0.0)), float(rf.get("indirect_cyc_per_group", 0.0))) \
            if L.cout % 4 else (0.0, 0.0)           # v1.5.3: cout % 4 != 0 -> every group goes through tmp + memcpy
        for mode in combine_modes(L):
            x = _rt_exact_only(cm, "combine", mode, mem, L)       # v1.5.3: this layer's board row (exact_only)
            if x is not None:
                tot += x * gw
                continue
            f = rf.get(mode) or rf.get(mode.removesuffix("_act")) or rf["s16"]
            tot += (float(f["cyc_per_group"]) + float(f["cyc_per_row"]) * L.ho * nimg
                    + (float(f["cyc_per_word"]) + float(f["cyc_per_word_co128"]) * L.cout / 128.0) * gw
                    + ind[0] * gw + ind[1])
        return tot
    n0 = cm.est_mark()                  # F4
    if not cm.has_runtime():
        cm.est_proxy()                  # the profiler's scalar combine row for every mode
        return cm.est_charge(n0, cm.combine(gw * ((L.cout + 3) // 4), mem))
    tot = 0.0
    for mode in combine_modes(L):
        cpw = cm.rt_cpw("combine", mode, mem, _rt_shape(L), gw * ((L.cout + 3) // 4))
        if cpw is None and mode == "u8sat_act":
            cpw = cm.rt_cpw("combine", "u8sat", mem, _rt_shape(L), gw * ((L.cout + 3) // 4))
        if cpw is None:
            del cm._est_marks[n0:]
            cm.est_proxy()
            return cm.est_charge(n0, cm.combine(gw * ((L.cout + 3) // 4), mem))
        tot += cpw * gw
    return cm.est_charge(n0, tot)


def chain_cycles(cm: CostModel, s: StepInfo, nimg: int, mem: str) -> float:
    """Extra CPU cost of feeding this conv from the previous GPU conv with gfx_conv_combine_into (gpu_chained)
    instead of the previous combine + this pack: (combine_into - combine u8sat) per accumulator word of this conv's
    input, measured for a depthwise next layer (dw_s1 / dw_s2); a regular conv next layer has no row and is charged
    like its own pack [inferred upper bound]. 0 without a runtime section (the old model: chained pack free)."""
    L = s.conv
    words = L.h * L.w * ((L.cin + 3) // 4) * nimg
    if not cm.has_runtime():
        return 0.0
    if L.kind == 1 and L.mult in (0, 1) and L.cin % 4 == 0:     # the word path the dw_s* rows measured
        v = "dw_s1" if L.stride == 1 else "dw_s2"
        shp = (L.h, L.w, L.cin, L.cin, 1)                     # the producer's row: its output is this input
        n0 = cm.est_mark()
        a = cm.rt_cpw("combine_into", v, mem, shp, words)
        b = cm.rt_cpw("combine", "u8sat", mem, shp, words)
        if a is not None and b is not None:          # F4: a difference of two rows: error on both terms
            return cm.est_charge(n0, max(a - b, 0.0) * words, (a + b) * words)
        del cm._est_marks[n0:]
    return pack_cycles(cm, s, nimg, mem)


def pack_cycles(cm: CostModel, s: StepInfo, nimg: int, mem: str) -> float:
    """CPU pack of nimg images into zero-point padded planes (runtime gfx_conv_pack), reading from `mem`. With the
    cost table's runtime section: the measured cycles per input word (4 int8) of the pack path the runtime takes
    (broadcast: conv or cin 1; dw_words: depthwise, mult 1, cin % 4 == 0). Otherwise, or for the general depthwise
    byte path (not profiled), the old estimate: the word path costs like the xor80 row per byte, the byte paths
    like the plain-C LUT row per written byte [inferred]."""
    L = s.conv
    n6p = cm.n6("pack") if getattr(cm, "unit_key", None) is None else None
    if n6p:                             # (N6): the in-situ Helium pack law by path (n6_pack_geo); the scalar
        pg = n6_pack_geo(L)             # byte path (pack mode 2) and engine-packed inputs keep the rows below
        f = n6p.get(pg[0]) if pg else None
        if f is not None:
            _, rows, px, vs = pg
            return nimg * (float(f.get("per_row", 0.0)) * rows + float(f.get("per_px", 0.0)) * px
                           + float(f["per_vstep"]) * vs)
    n0 = cm.est_mark()                  # F4: estimated lookups below are charged at the return
    n_in = L.h * L.w * L.cin * nimg
    path = "broadcast" if (L.kind == 0 or L.cin == 1) else (
        "dw_words" if L.mult in (0, 1) and L.cin % 4 == 0 else None)
    # profiling: the pack measured at this step's geometry (NHWC input in the step memory), batch 1
    key = dict(h=L.h, w=L.w, c=L.cin, cout=L.cout, stride=L.stride, k=L.k, pad_t=L.pad_t, pad_l=L.pad_l)
    if L.kw != L.k:                     # profiling rows are square layers (no kw): a kh x kw step never matches
        key["kw"] = L.kw                # one exactly (nearest / same-layer row, charged as an estimate)
    mr6 = cm.rs_cycles("pack", path or "dw_bytes", mem, key, L.h * L.w * L.cin / 4)
    if mr6 is not None and mr6[1] == "measured":
        return mr6[0] * nimg
    old_exact = any((r["h"], r["w"], r["c"], r["cout"], r["stride"]) == _rt_shape(L)
                    for e in (cm.table.get("runtime") or {}).get("entries", [])
                    if e["op"] == "pack" and e["variant"] == path and e["memory"] == mem for r in e.get("rows", []))
    if mr6 is not None and not old_exact:           # nearest profiling geometry of this path (cin > 1 broadcast rows)
        return cm.est_charge(n0, mr6[0] * nimg)
    del cm._est_marks[n0:]              # the profiling nearest row is not used: an old exact row is
    if path:
        cpw = cm.rt_cpw("pack", path, mem, _rt_shape(L), n_in / 4)
        if cpw is not None:
            return cm.est_charge(n0, cpw * n_in / 4 * _pack_src_factor(cm, path, mem, key, L.h * L.w * L.cin / 4))
    cm.est_proxy()                      # [inferred] another loop's row
    if L.kind == 1 and L.mult == 1 and L.cin % 4 == 0:
        return cm.est_charge(n0, cm.cpu_elementwise("xor80", "plain_c", n_in, mem))
    return cm.est_charge(n0, cm.cpu_elementwise("lut", "plain_c", n_in * (4 if L.kind == 0 else max(L.mult, 1)), mem))


def _pack_src_factor(cm: CostModel, path: str, mem: str, key: dict, words: float) -> float:
    """Source-memory correction of the old runtime pack rows. The PR profiler (profiler/common/prof_rt.c)
    read the NHWC input from the CPU memory (cpu->a, the board's first CPU memory) for every plane memory, and the
    table files those rows under the plane memory, so they price a pack whose input sits elsewhere (Apollo4 gpu@ssram:
    NHWC in SSRAM) at the TCM rate. Factor = profiling cycles per word with the source in `mem` / in the first CPU memory, at
    the profiling geometry nearest this step that both memories have (runtime_shapes rows measured with the source in each);
    1 when `mem` is that CPU memory or profiling lacks the pair. Apollo4 CIFAR-10 CNN ms12: plain gpu dw s3 / s7 -11 % ->
    -1 % / +3 %, s5 -7 % -> -1 %, s9 -5 % -> 0 %."""
    src0 = cm.cfg["cpu_mems"][0]
    if mem == src0:
        return 1.0
    ents = [e for e in (cm.table.get("runtime_shapes") or {}).get("entries", [])
            if e["op"] == "pack" and e["variant"] == path and not e.get("mismatch")]
    fields = ("h", "w", "c", "cout", "stride", "k", "pad_t", "pad_l")
    rows = {m: {tuple(r.get(f) for f in fields): r for e in ents if e.get("src_memory") == m
                for r in e.get("rows", []) if r.get("cycles")} for m in (mem, src0)}
    pairs = [(rows[mem][t], rows[src0][t]) for t in rows[mem] if t in rows[src0]]
    if not pairs:
        return 1.0
    ra, rb = min(pairs, key=lambda p: abs(math.log(max(p[0]["words"], 1) / max(words, 1)))
                 + 0.5 * abs(math.log(max(p[0]["cout"], 1) / max(key.get("cout", p[0]["cout"]), 1))))
    return float(ra["cycles"]) / float(rb["cycles"])


def conv_bands(cm: CostModel, G: dict) -> tuple[list[int], list[int]]:
    """Row bands of the accumulator clear and of each tap's MAC (gfx_layers conv_init records stacks taller than the
    engine's max_h in bands): one band each when they fit (the list as before)."""
    from .lower import engine_limits, row_bands
    mh = engine_limits(cm.desc)[1] if cm.desc is not None else 1 << 30
    return row_bands(2 * G["G"] * G["AH"], mh), row_bands(G["AH"], mh)


def list_serial_gpu_cycles(cm: CostModel, mem: str, n_lists: int) -> float:
    """Engine-time equivalent (GPU cycles) of n_lists lists' CPU overhead in a two-list overlapped schedule
    (gpu_batched, gpu_rows). list_cpu (gfx_cl_submit's launch + D-cache clean before the engine starts,
    gfx_cl_wait's flush + clean/invalidate after it stops) cannot overlap its own list's engine work, but
    timeline.batched_halves overlaps every CPU second of a half with that half's list. Adding it to the engine time
    as well makes each half max(G/2 + l, h) = l + max(G/2, h - l), the serial schedule; h still holds l, so CPU-busy
    time and CPU energy are unchanged, and p_gpu_busy is derived per engine second (p_idle + e_inc / gpu_s), so the
    engine energy stays p_idle x time + e_inc. RA8P1 ms12 board check: CIFAR-10 CNN 6x6 gpu_rows -17 % -> -5 %,
    all 28 gpu_rows step measurements (RA8P1 + Apollo4) mean |err| 9.1 % -> 4.4 %."""
    return n_lists * cm.list_cpu(mem) * cm.f_gpu / cm.f_cpu


def nband_parts(cm: CostModel, s: StepInfo, n: int, mem: str) -> dict | None:
    """gpu_nband with n row bands (lower.conv_n_bands) at placement `mem`, in cycles: per band its pack /
    combine (CPU) and list (engine) costed as the layer on that row window (same_layer_row prices a band like its
    layer); the schedule of the generated code (emit): pack band 0 (pre, before the wake), submit list 0;
    for k >= 1: pack band k || list k-1, wait, submit list k, combine band k-1 || list k; wait, combine band n-1
    (post, after the gate). seg[k] = (engine cycles of list k + its serial list overhead (list_serial_gpu_cycles per
    list), CPU cycles overlapped with it = pack k+1 + combine k-1 + list_cpu). n = 2 is gpu_rows' pair of
    bands with each list's own CPU share (gpu_rows itself keeps the batched_halves split). each band's CPU
    share also carries CostModel.band_cycles (cost table step_costs.band_cycles_per_cout; RA8P1 96 MHz stride-2
    depthwise). None when the layer has no n bands."""
    from dataclasses import replace as _rp
    from .lower import conv_n_bands
    bl = conv_n_bands(s.conv, n)
    if not bl:
        return None
    ss = [_rp(s, conv=L_) for L_, _, _ in bl]
    P = [pack_cycles(cm, x, 1, mem) for x in ss]
    Cb = [combine_cycles(cm, x, 1, mem) for x in ss]
    Gb = [conv_gpu_cycles(cm, x, 1, mem) for x in ss]
    lc = cm.list_cpu(mem) + cm.band_cycles(s)          # + the table's per-band CPU term (0 without it)
    lg = list_serial_gpu_cycles(cm, mem, 1)
    ma = [cm.n6_maint_adj(4 * x.conv.geom(1)["plane_words"], 4 * x.conv.geom(1)["acc_words"]) for x in ss]
    sb = [cm.n6_submit_bytes(conv_list_bytes(cm, x, mem, 1)) if cm.n6("list") else 0.0 for x in ss]   # N6
    ls = cm.n6_band_serial(mem, [(4 * x.conv.geom(1)["plane_words"], 4 * x.conv.geom(1)["acc_words"],
                                  conv_list_bytes(cm, x, mem, 1)) for x in ss]) if cm.n6("list") else None
    lgk = ls if ls is not None else [lg] * n          # N6 per-list serial gap
    seg = [(Gb[k] + lgk[k], (P[k + 1] if k + 1 < n else 0.0) + (Cb[k - 1] if k > 0 else 0.0) + lc + sb[k] + ma[k])
           for k in range(n)]
    return {"bands": ss, "P": P, "C": Cb, "G": Gb, "seg": seg, "pre": P[0], "post": Cb[-1]}


def nband_wall_s(cm: CostModel, pr: dict) -> float:
    """Wall seconds of a gpu_nband step as timeline.batched_segments runs it: pre + post + sum_k max(engine_k, CPU_k)
    (the step dispatch overhead, the same for every n, left out)."""
    fc, fg = cm.f_cpu, cm.f_gpu
    return (pr["pre"] + pr["post"]) / fc + sum(max(g_ / fg, c_ / fc) for g_, c_ in pr["seg"])


def nband_choose(cm: CostModel, s: StepInfo, mem: str) -> tuple[int | None, str]:
    """Band count of a step's gpu_nband -> (n or None, note). Forced (s.nband_force, GFXC_NBANDS=n): the
    largest feasible count <= n. Otherwise the n in NBAND_MIN..NBAND_MAX with the shortest step (nband_wall_s at the
    engine placement `mem`, base tables), offered only when it is shorter than two bands under the same model;
    ties -> fewer bands. The cost model's estimate bookkeeping (F4) is left as it was."""
    from .lower import NBAND_MAX, NBAND_MIN, conv_n_bands
    keep = (dict(cm._est_by_mem), list(cm._est_marks), cm._est_mem)
    try:
        cm._est_mem = mem
        if s.nband_force:
            n = next((k for k in range(s.nband_force, 1, -1) if conv_n_bands(s.conv, k)), None)
            return n, f"gpu_nband: {n} bands (forced {s.nband_force})"
        walls = {}
        for n in range(2, NBAND_MAX + 1):
            pr = nband_parts(cm, s, n, mem)
            if pr is not None:
                walls[n] = nband_wall_s(cm, pr)
        cand = {n: w for n, w in walls.items() if n >= NBAND_MIN}
        tab = ", ".join(f"{n}: {w * 1e3:.3f}" for n, w in walls.items())
        if not cand:
            return None, f"gpu_nband not offered: no {NBAND_MIN}..{NBAND_MAX} row bands"
        beat = [k for k in cand if 2 not in walls or cand[k] < walls[2] * (1 - 1e-9)]
        s.nband_lo = min(beat) if beat else None        # the fewest bands that beat two
        cap = getattr(s, "nband_cap", None)
        if cap:                                         # (pipeline._n6_band_fit): at most cap bands
            cand = {k: w for k, w in cand.items() if k <= cap}
            if not cand:
                return None, f"gpu_nband not offered: no {NBAND_MIN}..{cap} row bands (band fit cap)"
        n = min(cand, key=lambda k: (cand[k], k))
        if 2 in walls and cand[n] >= walls[2] * (1 - 1e-9):
            return None, f"gpu_nband not offered: no band count beats two bands (step ms by bands {tab})"
        if cap:
            return n, (f"gpu_nband: {n} bands, shortest step with at most {cap} (ms by bands {tab}; band fit "
                       ")")
        return n, f"gpu_nband: {n} bands, shortest step (ms by bands {tab})"
    finally:
        cm._est_by_mem, cm._est_marks[:], cm._est_mem = keep[0], keep[1], keep[2]


def conv_gpu_cycles(cm: CostModel, s: StepInfo, nimg: int, gm: str) -> float:
    """Engine cycles of one runtime conv list (gfx_conv_init: accumulator fill + one MAC blit of wo x AH per tap).
    With the cost table's runtime_fit.conv_blit section (RA8P1): the fill from its fit (launch included) and
    each blit from the grid of measured conv-ordered lists (taps in the generated (g, neg, ky, kx) order) at the
    blit's width x height and stride class, bilinear between grid points; a blit outside the grid scales the nearest
    edge value by pixels. Small blits run cheaper per pixel than the isolated-op rows (the accumulator stays in the
    engine's caches across the taps of a group) and narrow tall blits dearer; the op rows over-predicted the CIFAR-10 CNN 6x6
    lists by 61 % and under-predicted KWS 5x25 by 21 %. Otherwise launch + fill row + taps x MAC row."""
    L = s.conv
    G = L.geom(nimg)
    fb, mb = conv_bands(cm, G)
    if cm.n6("mac_op") and getattr(cm, "unit_key", None) is None:
        # (N6): accumulator fills from the fill row; each tap's MAC blit (wo x band rows, a new source view per
        # op) from the lk2 burst law in engine cycles (n6_mac_cycles), -> CPU cycles at this clock point
        fill = sum(cm.gpu_op("fill", G["AW"] * n, gm) for n in fb)
        return fill + cm.n6_eng(n6_mac_cycles(cm, L, G, nimg, mb))
    cb = (cm.table.get("runtime_fit") or {}).get("conv_blit")
    if cb and gm in cb.get("memories", [gm]):
        f = cb["fill"]
        rows = sum(fb)                                   # banded fills: the per-row / per-pixel terms add up
        fill = float(f["fixed"]) + (float(f["cyc_per_px"]) * G["AW"] + float(f["cyc_per_row"])) * rows
        grid = conv_grid(cm, cb)
        fl = L.kw != L.k             # rectangular kernels price sub-grid blits at the grid edge
        if fl:
            gk = grid["s1" if L.stride == 1 else "s2"]
            w0 = min(int(x) for x in gk)
            h0 = min(int(y) for y in gk[str(w0)])
            why = (f"engine MAC blits {L.wo} x {min(mb)} px below the measured conv_blit grid ({w0} x {h0}): "
                   "priced at the grid edge [estimate]")
            if (L.wo < w0 or min(mb) < h0) and why not in s.notes:
                s.notes.append(why)
        wl = fl and cb.get("wide_rect") == "linear"     # v1.5.3: table-gated (apollo4p_96m)
        return fill + len(L.taps) * sum(conv_blit_cycles(cb, L.wo, n, L.stride, grid, fl, wl) for n in mb)
    return (cm.launch(gm) + sum(cm.gpu_op("fill", G["AW"] * n, gm) for n in fb)
            + len(L.taps) * sum(cm.gpu_op("mac", L.wo * n, gm) for n in mb))


def n6_adj_into(cm: CostModel, c: dict, src_bytes: float, dst_bytes: float, whole: bool) -> None:
    """add CostModel.n6_maint_adj to a list cost dict: to its CPU part, or for a measured whole-step row (profiling,
    whose engine part holds the whole-cache maintenance) to its engine part, never below 0."""
    a = cm.n6_maint_adj(src_bytes, dst_bytes)
    if a:
        k = "gpu" if whole else "cpu"
        c[k] = max(0.0, c[k] + (a * cm.f_gpu / cm.f_cpu if whole else a))


def n6_pts(pts, x: float) -> float:
    """Piecewise-linear interpolation in a measured [[x, y], ...] list (clamped at both ends): the N6 D-cache
    maintenance rows, whose write-back cost steps up near the 32 KB cache size instead of growing linearly."""
    if x <= pts[0][0]:
        return float(pts[0][1])
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x <= x1:
            return float(y0) + (float(y1) - float(y0)) * (x - x0) / (x1 - x0)
    return float(pts[-1][1])


@lru_cache(maxsize=65536)
def n6_bursts(off: int, pitch: int, nbytes: int, rows: int, burst: int) -> int:
    """32-byte bursts one RGBA view of `rows` rows of nbytes each touches, its first row starting `off` bytes past a
    burst boundary and each further row `pitch` bytes on (only off and pitch modulo the burst matter)."""
    return sum((((off + r * pitch) % burst) + nbytes + burst - 1) // burst for r in range(rows))


def n6_mac_cycles(cm: CostModel, L, G: dict, nimg: int, mb: list) -> float:
    """(N6 GPU2D): engine cycles of every MAC blit of one runtime conv list (gfx_layers conv_init: per tap and
    accumulator row band, dst = accumulator rows of (g, neg), src = plane_view(src, phase, kx / s, ky / s + r0)).
    Per op: fixed + per_row x band rows + per_src_burst x source 32-byte bursts + per_acc_burst x accumulator bursts
    (n6_model.mac_op, fitted on the lk2 rows: 4 list orders x 7 shapes x source / accumulator pitches; the source pitch
    alignment is the whole of the old cin-1 'class term'). Buffer bases are taken as burst aligned: the
    planes and accumulators lead their arena blocks in the generated plans (assumption, not enforced by the emitter)."""
    mo = cm.n6("mac_op")
    bu = int(mo["burst"])
    s, nph, PH, PW, AW, AH = int(L.stride), int(G["nph"]), int(G["PH"]), int(G["PW"]), int(G["AW"]), int(G["AH"])
    rows_img = nimg * PH
    nb = 4 * int(L.wo)
    bands, r0 = [], 0
    for n in mb:
        bands.append((r0, int(n)))
        r0 += int(n)
    fx, fr, fs, fa = (float(mo[k]) for k in ("fixed", "per_row", "per_src_burst", "per_acc_burst"))
    tot = 0.0
    for t in L.taps:
        g_, src, ky, kx, neg = (int(v) for v in t[:5])
        ph = (ky % s) * s + kx % s
        for r0, n in bands:
            so = (((src * nph + ph) * rows_img + ky // s + r0) * PW + kx // s) * 4
            do = ((g_ * 2 + neg) * AH + r0) * AW * 4
            tot += fx + fr * n + fs * n6_bursts(so % bu, (4 * PW) % bu, nb, n, bu) \
                + fa * n6_bursts(do % bu, (4 * AW) % bu, nb, n, bu)
    return tot


def conv_grid(cm: CostModel, cb: dict) -> dict:
    """The conv_blit grid of the accumulator placement the plan's code uses: grid = planes and accumulators
    in different 512 KB SRAM blocks (the generated accumulator arena pinned in its own block), grid_same_block = one
    block (lists up to x1.10 slower; the shared-arena layout)."""
    if not cm.acc_split and "grid_same_block" in cb:
        return cb["grid_same_block"]
    return cb["grid"]


def acc_split_supported(cm: CostModel) -> bool:
    """The board pins conv accumulators behind an SRAM slave port of their own (descriptor memory.<gpu mem>.
    slave_regions) and the cost table prices both placements (runtime_fit.conv_blit.grid_same_block)."""
    cb = (cm.table.get("runtime_fit") or {}).get("conv_blit") or {}
    gm = cm.cfg.get("gpu_mem")
    return ("grid_same_block" in cb and cm.desc is not None
            and bool(cm.desc.value(f"memory.{gm}.slave_regions", None)))


def conv_blit_cycles(cb: dict, w: int, h: int, stride: int, grid: dict | None = None, edge_floor: bool = False,
                     wide_linear: bool = False) -> float:
    """Engine cycles of one MAC blit of w x h in a conv list from the runtime_fit.conv_blit grid (stride class 1 or 2+;
    grid: the placement's grid, conv_grid; default the split grid). edge_floor (rectangular kernels only, so
    square layers keep their v1.4.3 costs): a blit narrower / shorter than the grid costs the grid edge value instead
    of that value scaled down by pixels (a blit's fixed cost does not shrink with its area: RA8P1 1 x 1 28 cycles,
    2 x 1 29; Apollo4 has no w 1 point, 2 x 1 120).
    wide_linear (v1.5.3, rectangular kernels on tables with runtime_fit.conv_blit.wide_rect: linear): a blit wider
    than the grid costs the widest column's value plus the extra width times that column's last per-pixel slope (the
    grid's two widest columns at the blit's height) instead of the whole value scaled by pixels, which also scaled the
    blit's fixed cost. Apollo4 board lists of 1 x 64 / 1 x 128 blits (HAR conv1d, FIR 1 x 31): the pixel
    scaling over-predicted submit + wait by 19-45 %, the linear rule by +1.4..+6.2 %.
    With cb["wide_area_fold"] (v1.5.3, RA8P1 96 MHz) a rectangular
    kernel's blit wider than the grid costs the grid blit of the same area, (w / f) x (h f) with f = ceil(w / max w),
    instead of the max-w edge scaled by pixels: the per-blit cost follows the blit's area (accumulator view), with a
    step above ~64 px (grid: 16 x 4 120, 32 x 2 122 cycles; 48 x 2 343, 32 x 3 343, 24 x 4 343), so a 128 x 1 blit
    scaled from 48 x 1 (100 cycles, below the step) was priced at 266 cycles and measured 473-494 (follow-up).
    The two rules are gated by different table keys (wide_rect on apollo4p_96m, wide_area_fold on ra8p1_96m); a
    table with both would take wide_linear first."""
    key = "s1" if stride == 1 else "s2"
    grid = (grid or cb["grid"])[key]                        # {w: {h: cycles}}
    W = sorted(int(x) for x in grid)

    def bracket(vals, x):
        lo = max([v for v in vals if v <= x] or [vals[0]])
        hi = min([v for v in vals if v >= x] or [vals[-1]])
        return lo, hi

    w0, w1 = bracket(W, w)
    H = sorted(set(int(y) for y in grid[str(w0)]) & set(int(y) for y in grid[str(w1)]))
    h0, h1 = bracket(H, h)
    v = lambda a, b: float(grid[str(a)][str(b)])
    tw = 0.0 if w1 == w0 else (min(max(w, w0), w1) - w0) / (w1 - w0)
    th = 0.0 if h1 == h0 else (min(max(h, h0), h1) - h0) / (h1 - h0)
    c = ((1 - tw) * (1 - th) * v(w0, h0) + (1 - tw) * th * v(w0, h1) + tw * (1 - th) * v(w1, h0)
         + tw * th * v(w1, h1))
    wc, hc = min(max(w, W[0]), W[-1]), min(max(h, H[0]), H[-1])
    if wide_linear and w > W[-1] and len(W) > 1:
        wa, wb = W[-2], W[-1]
        Hab = sorted(set(int(y) for y in grid[str(wa)]) & set(int(y) for y in grid[str(wb)]))
        ha, hb = bracket(Hab, h)
        t2 = 0.0 if hb == ha else (min(max(h, ha), hb) - ha) / (hb - ha)
        at = lambda x: (1 - t2) * v(x, ha) + t2 * v(x, hb)
        c = at(wb) + (w - wb) * (at(wb) - at(wa)) / (wb - wa)
        hc = min(max(h, Hab[0]), Hab[-1])
        return c * max(h, hc) / hc
    if edge_floor:
        if w > W[-1] and cb.get("wide_area_fold"):   # v1.5.3 (table-gated): wider than the grid -> the grid
            f = -(-w // W[-1])                          # blit of the same area, (w / f) x (h f)
            if h * f <= max(int(y) for y in grid[str(W[-1])]):
                return conv_blit_cycles(cb, w / f, h * f, stride, {key: grid}, True)
        return c * (max(w, wc) * max(h, hc)) / (wc * hc)
    return c * (w * h) / (wc * hc)


def conv_gpu_px(s: StepInfo, nimg: int) -> tuple[float, float]:
    """Pixels the engine writes for one list of the runtime conv (gfx_conv_init): (fill px, MAC px)."""
    L = s.conv
    G = L.geom(nimg)
    return float(G["AW"] * 2 * G["G"] * G["AH"]), float(len(L.taps) * L.wo * G["AH"])


def const_items(g) -> dict:
    """{op name: constant bytes} of the weight-carrying ops (CONV_2D, DEPTHWISE_CONV_2D, FULLY_CONNECTED): weights +
    12 B per output channel (bias, multiplier, shift) - what the generated tables hold per op."""
    key = id(g)
    c = _CONST_CACHE.get(key)
    if c is None or c[0] is not g:
        out = {}
        for op in g.ops:
            if op.type in ("CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED") and len(op.inputs) > 1:
                w = g.t(op.inputs[1])
                d = getattr(w, "data", None)
                out[op.name] = (int(d.nbytes) if d is not None else int(w.size)) + 12 * int(g.t(op.outputs[0]).shape[-1])
        c = _CONST_CACHE[key] = (g, out)
    return c[1]


_CONST_CACHE: dict = {}


def place_constants(cm: "CostModel", g, iram_budget: int) -> dict:
    """Constant placement: {op name: 'iram' | 'psram'} (ops not listed stay in flash). Only when the
    model's constants exceed the cache (const_stream): internal RAM first, largest ops first while they fit
    `iram_budget` (every byte saves the same, and the fewer external bytes, the likelier they fit the cache);
    if the rest still exceeds the cache, it goes to PSRAM when PSRAM streams cheaper than flash, else stays in flash.
    When the flash remainder fits the effective cache (const_miss_frac 0), placed ops whose bytes keep it there go back
    to flash, largest first: a cached flash byte costs nothing per frame, an internal-RAM byte iram_cycles_per_byte.
    Init copies PSRAM constants once (gfxc_const_init); internal-RAM ones are initialised data (startup copy)."""
    cs = (cm.table.get("runtime_fit") or {}).get("const_stream")
    cp = (cm.table.get("runtime_fit") or {}).get("const_place")
    items = const_items(g)
    if cp and cp.get("model") == "rate":
        return place_constants_rate(cm, g, iram_budget if isinstance(iram_budget, dict) else {})
    cache = float(cp.get("cache_eff_bytes") or cs["cache_bytes"]) if cs and cp else 0.0   # effective capacity
    if not cs or not cp or sum(items.values()) <= cache:
        return {}
    place, used = {}, 0
    for name, b in sorted(items.items(), key=lambda kv: (-kv[1], kv[0])):
        if used + b <= iram_budget:
            place[name] = "iram"
            used += b
    ext = sum(b for n, b in items.items() if n not in place)
    if ext <= cache and float(cp.get("iram_cycles_per_byte", 0.0)) > 0:
        # the flash remainder fits the effective cache, so it costs nothing per frame (const_miss_frac 0), while an
        # internal-RAM constant costs iram_cycles_per_byte: give back to flash, largest first, every placed op whose
        # bytes keep the remainder within the cache (v1.6.0 pre-gate, a larger budget had placed all of
        # mlperf_tiny_ad_autoencoder's constants, +53,760 B at 0.1122 cycles/B, +16.8 us per frame)
        for name, b in sorted(((n, items[n]) for n in place), key=lambda kv: (-kv[1], kv[0])):
            if ext + b <= cache:
                del place[name]
                ext += b
    if ext > cache and float(cp.get("psram_cycles_per_byte", 1e9)) < float(cs["cycles_per_byte"]):
        for n in items:
            place.setdefault(n, "psram")
    return place


def place_constants_rate(cm: "CostModel", g, budgets: dict) -> dict:
    """RA8P1 constant placement (runtime_fit.const_place model 'rate'): every weight byte a CPU kernel reads
    costs the measured cycles per byte of the memory it sits in (code MRAM in the profiled rows). Memories cheaper than
    the rows' memory are filled cheapest first, ops largest first while they fit that memory's budget (bytes left
    after the arenas, pipeline.const_budgets); everything else stays in MRAM. -> {op name: memory}. Ops that run only
    on the engine also move (their CPU variant may be chosen by any plan; the planner re-plans with the placement)."""
    cp = cm.table["runtime_fit"]["const_place"]
    r = {k: float(v) for k, v in cp["cycles_per_byte"].items()}
    base = r[cp["rows_w_mem"]]
    min_save = float(cp.get("min_saving_cycles_per_byte", 0.0))
    mems = sorted((m for m in budgets if m in r and base - r[m] > min_save), key=lambda m: r[m])
    place, left = {}, {m: int(budgets[m]) for m in mems}
    for name, b in sorted(const_items(g).items(), key=lambda kv: (-kv[1], kv[0])):
        for m in mems:
            if b <= left[m]:
                place[name] = m
                left[m] -= b
                break
    return place


def weight_bytes(s: StepInfo, g) -> int:
    """Bytes of the step's weight tensor (read from MRAM by the CPU kernel); 0 for steps without weights."""
    if s.kind not in ("conv", "dw", "fc") or len(s.op.inputs) < 2:
        return 0
    t = g.t(s.op.inputs[1])
    d = getattr(t, "data", None)
    return int(d.nbytes) if d is not None else int(t.size)


def conv_list_bytes(cm: CostModel, s: StepInfo, gm: str, nimg: int = 1) -> float:
    """Command-list bytes of one recorded conv list (gfx_conv_init: one fill over all accumulators, then one MAC per
    tap; runtime/nema/gfx_nema.c rebinds the destination, a full MAC, only when the accumulator plane (group, sign)
    changes from the previous tap, else a lean MAC). Bytes per op from the cost table's record_bytes (fill 96, MAC full 144, lean 80). 0 when the table has no record_bytes."""
    full, lean, fill = (cm.record_bytes(v, gm) for v in ("mac_rgba", "mac_rgba_lean", "fill_rgba"))
    if full is None:
        return 0.0
    lean = full if lean is None else lean
    fb, mb = conv_bands(cm, s.conv.geom(nimg))   # images per list (row bands)
    if len(mb) > 1:                       # banded MACs: every band re-binds its destination (full MACs)
        return len(fb) * (fill or 0.0) + len(s.conv.taps) * len(mb) * full
    n_full, prev = 0, None
    for t in s.conv.taps:
        d = (int(t[0]), int(t[4]))
        n_full += d != prev
        prev = d
    return len(fb) * (fill or 0.0) + n_full * full + (len(s.conv.taps) - n_full) * lean


def record_bytes_per_op(cm: CostModel, gm: str) -> dict:
    """Command-list bytes per recorded op class (alloc.host_list_bytes keys) from the cost table's record_bytes;
    'other' ops use the copy row. Missing rows -> 0. A negative per-op increment (the N6 profiler's lut_l8: -16 B, a
    two-op list recorded shorter than one op + its first-op bytes; not physical) is replaced by the row's first-op
    bytes, so the host heap check (uint32 bytes per op) never wraps; rows with a non-negative value are unchanged."""
    def rb(v):
        b = cm.record_bytes(v, gm) or 0.0
        if b < 0:
            row = next((p for p in cm.table["gpu"]["primitives"] if p["variant"] == v and p["memory"] == gm), None)
            sc = sorted(row["size_classes"], key=lambda r: r["px"]) if row else []
            b = float(sc[0].get("record_first_bytes") or 0.0) if sc else 0.0
        return b
    full = rb("mac_rgba")
    return {"fill": rb("fill_rgba"), "mac_full": full, "mac_lean": rb("mac_rgba_lean") or full, "lut": rb("lut_l8"),
            "other": rb("copy_rgba")}


def _impl_kinds(cm: CostModel, impl: str) -> tuple:
    """Cost-table primitive kinds an implementation's engine ops are costed with: each op's own row, or for an op
    without one (sat-sub) the board's estimate sequence (BOARDS satsub_est)."""
    out = []
    for k in GPU_IMPL_OPS[impl]:
        try:
            if cm.cfg.get(f"{k}_seq"):
                raise KeyError(k)
            cm._prim(k, cm.cfg["gpu_mem"])
            out.append(k)
        except KeyError:
            out += list(cm.cfg.get(f"{k}_est", ()))
    return tuple(dict.fromkeys(out))


def absdiff_costs(cm: CostModel, s: StepInfo, g, batch: int, m: str) -> tuple[dict, dict]:
    """gpu_absdiff in memory m: CPU pre = xor 0x80 of both int8 inputs into offset-byte scratch (xor80 row), one list
    of gfx_absdiff_rec over the RGBA view of the B stacked tensors (2 sat-subs + add), each engine op costed by its
    row or, while the sat-sub has no row, by the backend's op sequence (satsub_est) [estimate]. Work bytes: the
    scratch views (emit.plan_buffers). -> (per-memory cost dict, engine pixels written by class)."""
    from .lower import rgba_view
    nb = g.t(s.out).size * batch
    w, h = rgba_view(nb)
    px = float(w * h)
    signed = g.t(s.ins[0]).dtype == "int8"
    gpu, nops, rb = cm.launch(m), 0, 0.0
    for k in GPU_IMPL_OPS["absdiff"]:
        try:
            if cm.cfg.get(f"{k}_seq"):                   # costed as the runtime's pass sequence
                raise KeyError(k)
            seq = (k,) if cm._prim(k, m) else ()
        except KeyError:
            seq = cm.cfg.get(f"{k}_est", ())
        for kk in seq:
            gpu += cm.gpu_op(kk, px, m)
            rb += cm.record_bytes(cm.cfg["prims"][kk], m) or 0.0
            nops += 1
    sl = cm.step_list("absdiff", m, w=w, h=h)               # profiling: this view's list measured
    if sl is not None:
        gpu, rb = cm.list_cycles(sl, m), float(sl["record_first_bytes"]) or rb
    # the runtime gfx_xor80_cpu (out of place) where the table has its row; the plain_c row is the profiler's
    # in-place loop (half the memory traffic: 0.5 vs 0.76 cycles/byte at 96 MHz)
    xr = cm.rt_fit("xor80_rt_cycles_per_byte") if m == cm.cfg["gpu_mem"] else None
    pre = (0.0 if not signed else float(xr) * 2 * nb if xr is not None
           else cm.cpu_elementwise("xor80", "plain_c", 2 * nb, m))
    work = (4 if signed else 2) * aligned(nb)                      # u0, u1 (int8 only), n, t
    c = {"gpu": gpu, "pre": pre, "cpu": cm.list_cpu(m, whole=sl is not None), "record": cm.record_cpu(nops, m),
         "static_bytes": int(rb), "list_bytes": rb, "work_bytes": work, "whole_list": sl is not None}
    return c, {"add_rgba": px * nops}


def lut_unpack_cycles(cm: CostModel, n: float) -> float:
    """CPU cycles of gfx_ppa_lut_unpack over n bytes (runtime_fit.lut_unpack_points, piecewise linear in
    the bytes, extended with the last segment); without the row the xor80 byte loop as proxy [estimate]."""
    pts = cm.rt_fit("lut_unpack_points")
    if not pts:
        return cm.cpu_elementwise("xor80", "plain_c", n, cm.cfg["gpu_mem"])
    xs, ys = zip(*sorted((float(a), float(b)) for a, b in pts))
    if n >= xs[-1]:
        return ys[-1] + (ys[-1] - ys[-2]) / (xs[-1] - xs[-2]) * (n - xs[-1])
    if n <= xs[0]:
        return ys[0] * n / xs[0]
    return float(np.interp(n, xs, ys))


def inlut_costs(cm: CostModel, s: StepInfo, batch: int, m: str) -> tuple[float, int, float, dict]:
    """Extra engine work of gpu_inlut (gfx_conv_init_inlut) in memory m: (GPU cycles, ops, list bytes, px by energy
    class). Per image: stride 1 one LUT L8 -> RGBA (lut_l8_to_rgba row) over the input rows the taps read; stride s
    s*s exact s:1 decimations (resample_ps2_l8 row, point sampling) and s*s LUTs of the phase images."""
    from .lower import inlut_ops
    dec, lut = inlut_ops(s.conv, batch)
    gpu = sum(cm.gpu_op("decim_l8", p, m) for p in dec) + sum(cm.gpu_op("lut_rgba", p, m) for p in lut)
    rb = len(dec) * (cm.record_bytes(cm.cfg["prims"]["decim_l8"], m) or 0.0) + \
        len(lut) * (cm.record_bytes(cm.cfg["prims"]["lut_rgba"], m) or 0.0)
    return gpu, len(dec) + len(lut), rb, {"lut_l8": float(sum(lut)), "copy_rgba": float(sum(dec))}


# (gfxc.codegen.preproc): the cost-table row of each blit (board, op, bytes per pixel, filter) -> (prims key,
# measured-shape test). A row is "measured" for the blit when it times this very operation (copy; point / bilinear
# resample at 2:1); other ratios and formats use the nearest row per output pixel [estimate] (D/AVE point decimation:
# the copy row x 1.78, nearest 2:1 48,995 vs copy 27,507 cycles at 128x128)
BLIT_ROWS = {("apollo4p", "copy", 1, 0): "copy_l8", ("apollo4p", "copy", 4, 0): "copy",
             ("apollo4p", "point", 1, 0): "decim_l8", ("apollo4p", "point", 4, 0): "copy",
             ("apollo4p", "bilinear", 1, 1): "bl2_l8", ("apollo4p", "bilinear", 4, 1): "bl2_rgba",
             ("apollo4p", "copy", 3, 0): "copy", ("apollo4p", "point", 3, 0): "copy", ("apollo4p", "bilinear", 3, 1): "bl2_rgba",
             ("apollo4p", "cvt31", 3, 0): "cconv565", ("apollo4p", "cvt23", 2, 0): "cconv565",
             ("ra8p1", "copy", 4, 0): "copy", ("ra8p1", "point", 4, 0): "copy", ("ra8p1", "bilinear", 4, 1): "bl2_rgba",
             ("ra8p1", "copy", 1, 0): "copy_a8", ("ra8p1", "point", 1, 0): "ps2_a8", ("ra8p1", "bilinear", 1, 1): "bl2_a8",
             ("ra8p1", "cvt24", 2, 0): "cvt565",              # D/AVE RGB565 -> ARGB8888 (conv_rgb565_argb row)
             ("esp32p4", "copy", 3, 0): "copy", ("esp32p4", "copy", 4, 0): "copy_argb",
             ("esp32p4", "bilinear", 3, 1): "srm05", ("esp32p4", "bilinear", 4, 1): "srm05",
             # STM32N6 GPU2D (NEMA core, rows under the Apollo4 names; no RGB24)
             ("stm32n6", "copy", 1, 0): "copy_l8", ("stm32n6", "copy", 4, 0): "copy",
             ("stm32n6", "point", 1, 0): "decim_l8", ("stm32n6", "point", 4, 0): "copy",
             ("stm32n6", "bilinear", 1, 1): "bl2_l8", ("stm32n6", "bilinear", 4, 1): "bl2_rgba",
             # STM32N6 DMA2D unit (key <board>@<unit>, blit_key): M2M ARGB8888 copy (row, the
             # runtime-path ARGB copy / crop rows agree with it within 0.93-1.03 at 32x32..128x128); RGB888 copy / crop
             # and RGB565 -> RGB888 PFC with the output red / blue swap from the runtime-path rows (
             # dc run: gfx_d2d_copy / gfx_d2d_copy_rb ops in a runtime list; the RGB888
             # copy row ran 1.2-1.3x and the ARGB8888 PFC proxy 1.2-1.35x over them at 40x48..64x64)
             ("stm32n6@dma2d", "copy", 4, 0): "copy_argb", ("stm32n6@dma2d", "copy", 3, 0): "copy_rgb888_rt",
             ("stm32n6@dma2d", "cvt23", 2, 0): "cvt565",
             # DMA2D PAD (gpu_pad blits, kinds pad_fill / pad_copy): runtime-path rows of the dc run
             # (ARGB8888 fill and copy; RGB888 copy). No RGB888 R2M fill row: the RGB888 copy row
             # stands in for it [estimate] (on ARGB8888 the run's fill and copy rows agree within 0-3 % at every
             # size class, 1x1..128x128 incl. 1x256 / 256x1 lines: the engine moves the same output bytes)
             ("stm32n6@dma2d", "pad_fill", 4, 0): "fill_rt_argb", ("stm32n6@dma2d", "pad_copy", 4, 0): "copy_rt_argb",
             ("stm32n6@dma2d", "pad_fill", 3, 0): "copy_rgb888_rt", ("stm32n6@dma2d", "pad_copy", 3, 0): "copy_rgb888_rt"}
BLIT_MEAS = {("stm32n6@dma2d", "copy", 3, 0),    # measured rows the generic rule below does not see (RGB888 copy,
             ("stm32n6@dma2d", "cvt23", 2, 0),   # RGB565 -> RGB888: runtime-path rows)
             ("stm32n6@dma2d", "pad_fill", 4, 0), ("stm32n6@dma2d", "pad_copy", 4, 0),   # pad: the very ops
             ("stm32n6@dma2d", "pad_copy", 3, 0)}
BLIT_EST_ERR = 0.5          # assumed relative error of an estimated blit (unprofiled ratio / format) for the margin
BLIT_SCALE = {("ra8p1", "point", 4, 0): (48995 / 27507, "nearest / copy at 128x128")}


#'s measured int64-sum MEAN loop (Apollo4 Plus, EK-RA8P1, 120x160x1 uint8) lives on as the
# mean_plainc / plain_c_gfxc_i64 rows of apollo4p_96m / ra8p1_96m; mean_cycles costs MEAN (merge)
# board-measured whole lists of one blit (submit + wait as generated code runs them, median CPU cycles), keyed
# (cost table, op kind, bytes per pixel, filter, source view w, h, destination w, h); used instead of the row model
BLIT_MEASURED = {
    # EK-RA8P1 96 MHz, buffers in SRAM, gfx_cl_submit + gfx_cl_wait_wfi, median of 9
    ("ra8p1_96m.yaml", "point", 4, 0, 240, 240, 96, 96): 43259, ("ra8p1_96m.yaml", "point", 1, 0, 240, 240, 96, 96): 22466,
    ("ra8p1_96m.yaml", "bilinear", 4, 1, 240, 240, 96, 96): 87641,
    ("ra8p1_96m.yaml", "bilinear", 1, 1, 240, 240, 96, 96): 52922,
    ("ra8p1_96m.yaml", "point", 4, 0, 120, 120, 96, 96): 25597, ("ra8p1_96m.yaml", "point", 1, 0, 120, 120, 96, 96): 20226,
    ("ra8p1_96m.yaml", "bilinear", 4, 1, 120, 120, 96, 96): 56203,
    ("ra8p1_96m.yaml", "bilinear", 1, 1, 120, 120, 96, 96): 48056,
    ("ra8p1_96m.yaml", "bilinear", 4, 1, 192, 192, 96, 96): 78333,
    ("ra8p1_96m.yaml", "copy", 4, 0, 180, 240, 180, 240): 74906, ("ra8p1_96m.yaml", "copy", 4, 0, 30, 120, 30, 120): 15755,
    ("ra8p1_96m.yaml", "copy", 4, 0, 240, 240, 240, 240): 110093,
    ("ra8p1_96m.yaml", "cvt24", 2, 0, 96, 96, 96, 96): 21602,           # RGB565 -> ARGB8888
    ("ra8p1_96m.yaml", "cvt24", 2, 0, 320, 240, 320, 240): 114530,
    ("ra8p1_96m.yaml", "copy", 1, 0, 720, 240, 720, 240): 203786, ("ra8p1_96m.yaml", "copy", 1, 0, 120, 120, 120, 120): 26263,
    # Apollo4 Plus NEMA 96 MHz, SSRAM, list recorded once, submit + wait, median of 9
    ("apollo4p_96m.yaml", "copy", 1, 0, 720, 240, 720, 240): 173818, ("apollo4p_96m.yaml", "copy", 4, 0, 180, 240, 180, 240): 44458,
    ("apollo4p_96m.yaml", "copy", 1, 0, 120, 120, 120, 120): 15197, ("apollo4p_96m.yaml", "copy", 3, 0, 240, 240, 240, 240): 87141,
    ("apollo4p_96m.yaml", "point", 1, 0, 240, 240, 96, 96): 10136, ("apollo4p_96m.yaml", "point", 4, 0, 240, 240, 96, 96): 10246,
    ("apollo4p_96m.yaml", "point", 3, 0, 240, 240, 96, 96): 14594, ("apollo4p_96m.yaml", "point", 1, 0, 120, 120, 96, 96): 10028,
    ("apollo4p_96m.yaml", "bilinear", 1, 1, 240, 240, 96, 96): 37641,
    ("apollo4p_96m.yaml", "bilinear", 4, 1, 240, 240, 96, 96): 37638,
    ("apollo4p_96m.yaml", "bilinear", 3, 1, 240, 240, 96, 96): 37747,
    ("apollo4p_96m.yaml", "bilinear", 1, 1, 120, 120, 96, 96): 37639,
    ("apollo4p_96m.yaml", "cvt31", 3, 0, 96, 96, 96, 96): 9974,
}


def blit_measured(cm: CostModel, s: StepInfo, batch: int) -> float | None:
    """Whole-list CPU cycles of the step's blits from BLIT_MEASURED (one blit per sample, batch 1), else None."""
    if batch != 1 or len(s.blit.blits) != 1:
        return None
    b = s.blit.blits[0]
    kind = "copy" if b.op == "copy" else "bilinear" if b.filter else "point"
    if b.dfmt and b.dfmt != b.fmt:
        kind = f"cvt{b.fmt}{b.dfmt}"
    return BLIT_MEASURED.get((getattr(cm, "table_name", ""), kind, b.fmt, b.filter, b.s.w, b.s.h, b.d.w, b.d.h))


def blit_key(cm: CostModel) -> str:
    """BLIT_ROWS board key: the board, or <board>@<unit> for a secondary engine unit's cost model."""
    u = getattr(cm, "unit_key", None)
    return cm.board if u is None else f"{cm.board}@{u}"


def blit_rows(cm: CostModel, s: StepInfo) -> list[tuple[str, float, bool, float]]:
    """(prims key, output px, measured, scale) per recorded blit of one sample (s.blit)."""
    out = []
    bk = blit_key(cm)
    for b in s.blit.blits:
        kind = "copy" if b.op == "copy" else "fill" if b.op == "fill" else "bilinear" if b.filter else "point"
        if b.dfmt and b.dfmt != b.fmt:                     # converting copy (gpu_convert): its own key
            kind = f"cvt{b.fmt}{b.dfmt}"
        if s.blit.variant == "gpu_pad":                    # DMA2D pad: its own rows (pad_fill / pad_copy)
            kind = f"pad_{kind}"
        key = BLIT_ROWS.get((bk, kind, b.fmt, b.filter))
        if key is None:
            raise KeyError(f"no cost row for a {kind} blit of {b.fmt}-byte pixels on {bk}")
        two = b.s is not None and (b.s.w, b.s.h) == (2 * b.d.w, 2 * b.d.h)   # (fill: no source)
        meas = (kind == "copy" and b.fmt != 3) or (kind == "point" and b.fmt == 1 and two and cm.board == "apollo4p") \
            or (kind == "bilinear" and two and b.fmt != 3) \
            or (kind == "cvt24" and cm.board == "ra8p1") \
            or (bk, kind, b.fmt, b.filter) in BLIT_MEAS          # the profiled conv_rgb565_argb op itself
        # RGB24 / other conversions: proxy rows [estimate]
        sc = BLIT_SCALE.get((bk, kind, b.fmt, b.filter), (1.0, ""))[0]
        px = float(b.d.w * b.d.h)
        if cm.board == "esp32p4" and kind == "bilinear":   # SRM time follows the input pixels at every scale (
            px = b.s.w * b.s.h / 4.0                       # 240x240 at 0.25..0.5 = 296,975..297,929 cycles): the srm05
            meas = b.fmt == 3                              # row (keyed by 0.5 output px) at in px / 4; ARGB [estimate]
        out.append((key, px, bool(meas), sc))
    return out


def rgbx_cycles(cm: CostModel, key: str, px: int, m: str) -> tuple[float, str]:
    """CPU cycles of gfx_rgb_to_rgbx_cpu / gfx_rgbx_to_rgb_cpu over px pixels -> (cycles, source): the board's
    fit of the loop (runtime_fit.<key>: fixed + per px) when profiled, else the measured gfx_bgra_to_rgb_cpu byte loop
    (the same per-pixel 3 <-> 4 byte move; the word loops are faster, so it over-counts) [estimate, proxy], else the
    xor80 byte-loop row per byte [estimate, proxy]. Estimates are charged to the margin (est_charge)."""
    rf = cm.table.get("runtime_fit") or {}
    f = rf.get(key)
    if f:
        return float(f["fixed_cycles"]) + float(f["cycles_per_px"]) * px, "measured"
    nf = (cm.n6("rgbx") or {}).get(key)      # the N6 fit lives in n6_model (a runtime_fit section would
    if nf:                                    # switch the N6 CPU nearest-row rule, CostModel kernel-taps term)
        return float(nf["fixed_cycles"]) + float(nf["cycles_per_px"]) * px, "measured"
    n0 = cm.est_mark()
    cm.est_proxy()
    bg = rf.get("bgra_rgb_cpu")
    if bg:
        return cm.est_charge(n0, float(bg["fixed_cycles"]) + float(bg["cycles_per_px"]) * px), "proxy bgra_rgb_cpu"
    return cm.est_charge(n0, cm.cpu_elementwise("xor80", "plain_c", 3.0 * px, m)), "proxy xor80"


def pad_line_cycles(cm: CostModel, s: StepInfo, m: str) -> float:
    """(DMA2D gpu_pad): the per-line cycles one sample's pad blits take beyond what their rows' size classes (read
    by output px, mostly square shapes) contain: line_cycles x max(0, h - h_ref(px)) per blit (h_ref = the lines of
    the class shapes _interp_op reads, _interp_lines), for the narrow left / right border strips (h lines of a few
    pixels). line_cycles = the row's per-line term (fit fixed + line*h + px). Checked offline on the run's
    off-square points (line_check.py, ARGB fill / copy and RGB888 copy at 96 / 600 MHz: measured / model 0.82-1.05
    on every point incl. 1x256 / 4x64 / 64x4 / 256x1; read by px alone 1.6-6x under on the narrow ones). 0 for every
    other blit plan."""
    if s.blit is None or s.blit.variant != "gpu_pad":
        return 0.0
    out = 0.0
    for (k, px, _, sc), b in zip(blit_rows(cm, s), s.blit.blits):
        lc = float(cm._prim(k, m).get("line_cycles") or 0.0)
        out += sc * lc * max(0.0, b.d.h - _interp_lines(cm._prim(k, m), px))
    return out


def blit_costs(cm: CostModel, s: StepInfo, g, batch: int, m: str) -> tuple[dict, dict, bool]:
    """gpu_copy / gpu_resize: one list of the step's blits for every sample; -> (per-memory cost, px by
    energy class, all rows measured)."""
    rows = blit_rows(cm, s)
    gpu = cm.launch(m) + batch * sum(sc * cm.gpu_op(k, px, m) for k, px, _, sc in rows)
    if s.blit.variant == "gpu_pad":           # DMA2D pad: narrow border strips pay their lines
        gpu += batch * pad_line_cycles(cm, s, m)
    whole = blit_measured(cm, s, batch) if m == cm.cfg["gpu_mem"] else None
    if whole is not None:                    # the board-measured list (submit + wait): engine part = whole - list CPU
        gpu = max(0.0, whole - cm.list_cpu(m))
        rows = [(k, px, True, sc) for k, px, _, sc in rows]
    lb = batch * sum(cm.record_bytes(cm.cfg["prims"][k], m) or 0.0 for k, *_ in rows)
    c = {"gpu": gpu, "cpu": cm.list_cpu(m), "record": cm.record_cpu(batch * len(rows), m), "static_bytes": int(lb),
         "list_bytes": lb, "whole_list": False}
    if s.blit.variant == "gpu_pad":          # the fills / copy cover each output sample once (the runtime's range
        sb_ = sum(b.s.h * b.s.stride for b in s.blit.blits if b.s is not None)   # set merges their spans), one source
        db_ = s.blit.blits[0].d.bh * s.blit.blits[0].d.stride
    else:
        sb_ = sum(b.s.h * b.s.stride for b in s.blit.blits)
        db_ = sum(b.d.h * b.d.stride for b in s.blit.blits)
    c["cpu"] += cm.n6_maint_adj(batch * sb_, batch * db_)                                   # ranged maintenance
    if cm.n6("d2d_list") and getattr(cm, "unit_key", None) == "dma2d":
        # (N6 DMA2D): gfx_d2d_cl_wait cleans + invalidates the destinations' hull (list_cpu: the submit's
        # whole-cache clean and the wait's fixed part)
        c["cpu"] += cm.n6_d2d_hull(batch * db_)
    if s.blit.post == "bgra_rgb":            # CPU drop-alpha after the list (gfx_bgra_to_rgb_cpu), 3 bytes / px
        d = s.blit.blits[0].d                # out; the scratch is work
        bg = (cm.table.get("runtime_fit") or {}).get("bgra_rgb_cpu")
        if bg:                               # the measured runtime loop, fixed + per px
            c["post"] = float(bg["fixed_cycles"]) + float(bg["cycles_per_px"]) * batch * d.w * d.h
        else:                                # the xor80 byte-loop row as proxy [estimate]
            n0 = cm.est_mark()
            cm.est_proxy()
            c["post"] = cm.est_charge(n0, cm.cpu_elementwise("xor80", "plain_c", 3.0 * batch * d.w * d.h, m))
        c["work_bytes"] = aligned(batch * d.bh * d.stride)
    if s.blit.pre == "rgb_rgbx":             # CPU expand before / drop after the list, scratch on both sides
        sv, d = s.blit.blits[0].s, s.blit.blits[0].d
        c["pre"], s1 = rgbx_cycles(cm, "rgbx_expand_cpu", batch * sv.w * sv.h, m)
        c["post"], s2 = rgbx_cycles(cm, "rgbx_drop_cpu", batch * d.w * d.h, m)
        c["src"] = {"rgbx_expand": s1, "rgbx_drop": s2}
        c["work_bytes"] = aligned(batch * sv.bh * sv.stride) + aligned(batch * d.bh * d.stride)
    if cm.cfg.get("engine_split"):
        c["engine"] = batch * sum(sc * cm.gpu_op_engine(k, px, m) for k, px, _, sc in rows)
    cls = "resample_bl2_rgba" if any(b.filter for b in s.blit.blits) else "copy_rgba"
    return c, {cls: float(batch * sum(px for _, px, _, _ in rows))}, all(r[2] for r in rows)


def pool_costs(cm: CostModel, s: StepInfo, g, batch: int, m: str) -> tuple[dict, dict]:
    """gpu_pool in memory m (engine memory only): CPU pre gfx_c4_from_nhwc over the input words and post
    gfx_c4_to_nhwc over the output words, both costed with the measured runtime pack word path (pack dw_words: the same
    NHWC word -> group-plane word loop with the u8 XOR) [proxy: the conversions have no profiled row of their own];
    one 2:1 bilinear resample RGBA (resample_bl2_rgba row, per destination pixel) per chunk of stacked group planes;
    work bytes = the two plane buffers (emit.plan_buffers). -> (cost dict, engine px by energy class)."""
    from .lower import pool_geometry
    geo = pool_geometry(s, g, batch)
    if geo.get("c3"):
        return pool3_costs(cm, s, geo, m)
    H, W, C, G, rows = geo["H"], geo["W"], geo["C"], geo["G"], geo["rows"]
    w_in, w_out = G * rows * W, G * (rows // 2) * geo["wo"]
    shp = (H, W, C, C, 2)

    src = {}

    def conv_cycles(fn, key, words):
        var = "word" if C % 4 == 0 else "byte"           # gfx_c4_* word path (aligned arena buffers)
        n0 = cm.est_mark()                               # F4
        mr6 = cm.rs_cycles(fn, var, m, key, words)
        if mr6 is not None:                              # profiling rows (runtime_shapes)
            src[fn] = mr6[1]
            return cm.est_charge(n0, mr6[0])
        src[fn] = "proxy"
        cpw = cm.rt_cpw("pack", "dw_words", m, shp, words) if cm.has_runtime() else None
        del cm._est_marks[n0:]
        cm.est_proxy()                                   # another loop's row
        if cpw is None:
            return cm.est_charge(n0, cm.cpu_elementwise("xor80", "plain_c", 4 * words, m))
        return cm.est_charge(n0, cpw * words)

    pf = (cm.table.get("runtime_fit") or {}).get("pool_step")
    sl = cm.step_list("pool", m, rows=rows, w=W, c=C)
    if pf and sl is None:                                # RA8P1: whole gpu_pool steps of the MNIST CNN board run
        # step = fixed CPU part (submit, list start, WFI wait, whole-D-cache maintenance) + conversion words x rate
        # (NHWC -> planes before, planes -> NHWC after) + engine wall cycles per output pixel; fitted to the
        # two MNIST CNN pool steps, so it is a calibration, not a per-part profile
        k = float(pf["cycles_per_word"])
        rb = len(geo["chunks"]) * (cm.record_bytes(cm.cfg["prims"]["bl2_rgba"], m) or 0.0)
        work = aligned(4 * w_in) + aligned(4 * G * (rows // 2) * geo["ostride"])
        c = {"gpu": float(pf["gpu_cycles_per_px"]) * w_out, "pre": k * w_in, "post": k * w_out,
             "cpu": float(pf["fixed_cpu_cycles"]), "record": cm.record_cpu(len(geo["chunks"]), m),
             "static_bytes": int(rb), "list_bytes": rb, "work_bytes": work,
             "src": {"c4_from": "calibrated", "c4_to": "calibrated", "list": "calibrated"}, "whole_list": False}
        return c, {"resample_bl2_rgba": float(w_out)}
    if sl is not None:                                   # profiling: this step's list measured (launch included)
        gpu, src["list"] = cm.list_cycles(sl, m), "measured"
        rb = float(sl["record_first_bytes"]) or len(geo["chunks"]) * (cm.record_bytes(cm.cfg["prims"]["bl2_rgba"], m) or 0.0)
    else:
        gpu = cm.launch(m) + sum(cm.gpu_op("bl2_rgba", ng * (rows // 2) * geo["wo"], m) for _, ng in geo["chunks"])
        rb = len(geo["chunks"]) * (cm.record_bytes(cm.cfg["prims"]["bl2_rgba"], m) or 0.0)
    work = aligned(4 * w_in) + aligned(4 * G * (rows // 2) * geo["ostride"])
    c = {"gpu": gpu, "pre": conv_cycles("c4_from", dict(h=rows, w=W, c=C, pstride=W), w_in),
         "post": conv_cycles("c4_to", dict(h=rows // 2, w=geo["wo"], c=C, pstride=geo["ostride"]), w_out),
         "cpu": cm.list_cpu(m, whole=sl is not None), "record": cm.record_cpu(len(geo["chunks"]), m),
         "static_bytes": int(rb),
         "list_bytes": rb, "work_bytes": work, "src": src, "whole_list": sl is not None}
    n6_adj_into(cm, c, 4 * w_in, 4 * w_out, sl is not None)
    return c, {"resample_bl2_rgba": float(w_out)}


def maxpool_costs(cm: CostModel, s: StepInfo, g, batch: int, m: str) -> tuple[dict, dict]:
    """gpu_maxpool in memory m (engine memory only): CPU pre gfx_mpool_pack over the phase-plane words and post
    gfx_mpool_unpack over the output words, both costed with the measured runtime pack word path (pack dw_words, the
    NHWC word -> plane word loop with the u8 XOR, as gpu_pool) [proxy]; one list of maxpool_schedule steps, each a
    sat-sub costed as the board's runtime pass sequence (satsub_seq / satsub_est rows: NEMA fill, copy, add, add; D/AVE
    copy, add, copy) plus an add row, per destination pixel of the step's view; work bytes = planes + t + scratch."""
    from .lower import gpu_maxpool_geometry, maxpool_schedule
    geo, _ = gpu_maxpool_geometry(s.op, g, batch, s.mp_lim)
    sched = maxpool_schedule(geo)
    w_in = geo["nphy"] * geo["nphx"] * geo["NB"] * geo["Hp"] * geo["Wp"]
    w_out = geo["NB"] * geo["ho"] * geo["wo"]
    C = geo["c"]
    shp = (geo["h"], geo["w"], C, C, geo["sh"])

    def conv_cycles(words, op=None, var=None):
        n0 = cm.est_mark()
        if op is not None and cm.has_runtime():          # the profiled gfx_mpool_pack / _unpack rows
            cpw = cm.rt_cpw(op, var, m, shp, words)      # (same shape: measured; else nearest, error charged)
            if cpw is not None:
                return cm.est_charge(n0, cpw * words)
        cpw = cm.rt_cpw("pack", "dw_words", m, shp, words) if cm.has_runtime() else None
        del cm._est_marks[n0:]
        cm.est_proxy()                                   # another loop's row
        if cpw is None:
            return cm.est_charge(n0, cm.cpu_elementwise("xor80", "plain_c", 4 * words, m))
        return cm.est_charge(n0, cpw * words)
    ops_ = []                                            # the runtime's engine passes of one step (as absdiff_costs)
    for k in GPU_IMPL_OPS["maxpool"]:
        try:
            if cm.cfg.get(f"{k}_seq"):                   # sat-sub costed as the runtime's pass sequence
                raise KeyError(k)
            ops_ += [k] if cm._prim(k, m) else []
        except KeyError:
            ops_ += list(cm.cfg.get(f"{k}_est", ()))
    gpu, nops, rb, px_all = cm.launch(m), 0, 0.0, 0.0
    for _, _, mv, _ in sched:
        px = float(mv[3] * mv[4])
        for kk in ops_:
            gpu += cm.gpu_op(kk, px, m)
            rb += cm.record_bytes(cm.cfg["prims"][kk], m) or 0.0
            nops += 1
            px_all += px
    ml = (cm.table.get("runtime_fit") or {}).get("mpool_list") if m == cm.cfg["gpu_mem"] else None
    if ml:                                   # whole lists measured (submit + wait) on narrow / tall
        # views: list_fixed + per in-place max step from the measured w x h grid; the per-op rows (square blits)
        # under-predicted the MiniResNetV2 s3 list 1.8x (Apollo) / 1.24x (RA8P1)
        # list_fixed is a fitted intercept (negative where the grid's 1-vs-8-op rows over-count small lists): never
        # below the measured list launch
        gpu = max(float(ml["list_fixed_cycles"]) + sum(conv_blit_cycles(ml, mv[3], mv[4], 1) for _, _, mv, _ in sched),
                  cm.launch(m))
        gpu *= float(ml.get("same_block_factor", 1.0))   # RA8P1: arena planes + t + scratch behind one SRAM port
    t_bytes = 4 * geo["Wp"] * geo["blk"] * geo["Hp"]
    C4 = C % 4 == 0
    pv = "word" if C4 else "byte"
    uv = ("word" if geo["lo"] == 0 and geo["hi"] == 255 else "clamp") if C4 else "byte"
    c = {"gpu": gpu, "pre": conv_cycles(w_in, "mpool_pack", pv), "post": conv_cycles(w_out, "mpool_unpack", uv),
         "cpu": cm.list_cpu(m, whole=bool(ml)),
         "record": cm.record_cpu(nops, m), "static_bytes": int(rb), "list_bytes": rb,
         "work_bytes": aligned(4 * w_in) + 2 * aligned(t_bytes), "whole_list": False}
    n6_adj_into(cm, c, 4 * w_in, 4 * w_in + 4 * w_out, bool(ml))
    return c, {"add_rgba": px_all}


def pool3_costs(cm: CostModel, s: StepInfo, geo: dict, m: str) -> tuple[dict, dict]:
    """gpu_pool on the ESP32-P4 PPA (avgpool.srm_box2*, RGB888 3-channel planes): one SRM 0.5 per chunk (srm05 row,
    per destination pixel) + one list launch; CPU gfx_c3_from_nhwc / gfx_c3_to_nhwc over the plane bytes costed with
    the profiled xor80 byte loop (the same NHWC byte loop with the u8 XOR) [proxy: the conversions have no row of
    their own]; work bytes = the two plane buffers (emit.plan_buffers)."""
    rows, W, wo, G = geo["rows"], geo["W"], geo["wo"], geo["G"]
    b_in, b_out = 3 * G * rows * W, 3 * G * (rows // 2) * wo
    gpu = cm.launch(m) + sum(cm.gpu_op("srm05", ng * (rows // 2) * wo, m) for _, ng in geo["chunks"])
    k3 = cm.rt_fit("c3_pack_cycles_per_byte")        # board fit (ESP32-P4 ranking, MNIST CNN pool steps) when present
    eng = sum(cm.gpu_op_engine("srm05", ng * (rows // 2) * wo, m) for _, ng in geo["chunks"])
    if k3 is None:                                   # F4: xor80 byte loop as proxy
        n0 = cm.est_mark()
        cm.est_proxy()
        cm.est_charge(n0, 0.0, cm.cpu_elementwise("xor80", "plain_c", b_in + b_out, m))
    c = {"gpu": gpu, "engine": eng,
         "pre": k3 * b_in if k3 is not None else cm.cpu_elementwise("xor80", "plain_c", b_in, m),
         "post": k3 * b_out if k3 is not None else cm.cpu_elementwise("xor80", "plain_c", b_out, m),
         "cpu": cm.submit_cpu(m) + float(cm.rt_fit("ppa_step_fixed_cycles") or 0.0),
         "record": cm.record_cpu(len(geo["chunks"]), m), "static_bytes": 0, "list_bytes": 0.0,
         "work_bytes": aligned(b_in) + aligned(b_out),
         "src": {"c3_from": "board fit" if k3 is not None else "proxy", "c3_to": "board fit" if k3 is not None else "proxy"}}
    return c, {"srm05_rgb888": float(b_out // 3)}


LERP_CHUNK = 128                     # gfx_layers.h GFX_LERP_CHUNK: ops per run-time recorded list


def lerp_sync_calls(L) -> int:
    """esp_cache_msync calls of one gfx_lerp_run of lerp plan L (gfxc.codegen.lerp.sync_calls), cached on the plan"""
    n = getattr(L, "_sync_calls", None)
    if n is None:
        from .lerp import sync_calls
        n = sync_calls(L, LERP_CHUNK)[0]
        L._sync_calls = n
    return n


LERP_ROW_KEY = ("n_passes", "n_acc", "px_per_pass", "plane_bytes", "acc_bytes", "ho", "wo", "co")


def lerp_measured_row(cm: CostModel, L) -> dict | None:
    """the board-measured gpu_lerp row of this lerp program (cost table runtime_fit.lerp_rows, matched on
    every LERP_ROW_KEY field), or None. The rows are exact_only (as the RA8P1 / Apollo4 Plus runtime rows of): they price their own layer only, so every other layer keeps the runtime_fit terms and their margin.
    Cycles at the table clock per run of the step: phases (gfx_lerp_phases), combine (gfx_lerp_combine), run (the whole
    gfx_lerp_run less the streamed-constant cycles the model adds as cold_cpu), sleep (CPU cycles in WFI during it)."""
    rows = cm.rt_fit("lerp_rows") or []
    k = tuple(int(getattr(L, f)) for f in LERP_ROW_KEY)
    for r in rows:
        if r.get("exact_only") and tuple(int(r["key"][f]) for f in LERP_ROW_KEY) == k:
            return r
    return None


def lerp_costs(cm: CostModel, s: StepInfo, m: str) -> tuple[dict, dict, bool]:
    """gpu_lerp (ESP32-P4 option B, gfxc.codegen.lerp): ceil(passes / LERP_CHUNK) lists, each a launch plus its ops
    (one copy per chain start, one blend per further tap, ho x ceil(wo/3) px each); the blend op has no profiled list
    row until the lerp_rgb888 row exists, so the copy row stands in [estimate: PX blend slope 6.0 = copy];
    CPU pre = phase planes (xor80 byte loop over the plane bytes, proxy), post = combine (two plain-C add element ops
    per output element, proxy). Work bytes = planes + accumulators (emit.plan_buffers). -> (cost, px, measured)."""
    L = s.lerp
    n_lists = -(-L.n_passes // LERP_CHUNK)
    px = L.px_per_pass
    d6 = cm.n6("d2d_lerp") if getattr(cm, "unit_key", None) == "dma2d" else None
    if d6:   # (N6 DMA2D, polled, lists re-recorded every frame): all CPU-busy time
        # run per pass (record + program + poll, RTRUN fit: fixed + per op row + per op px) + per list (clean +
        # wait); combine per output + per output row (RTRUN fit); phase build per plane row + plane byte (C3 in situ,
        # in sample: the RTRUN phases read their input from AXISRAM1, the runtime's from the CPU arena)
        c = {"gpu": 0.0, "record": 0.0, "static_bytes": 0, "list_bytes": 0.0,
             "pre": float(d6["phase_per_row"]) * len(L.planes) * L.qh + float(d6["phase_per_byte"]) * L.plane_bytes,
             "cpu": (L.n_passes * (float(d6["run_pass"]) + float(d6["run_pass_per_row"]) * L.ho
                                   + float(d6["run_pass_per_px"]) * px) + float(d6["run_list"]) * n_lists
                     # each list's clean by address of its ranges (whole planes + accumulators: an upper bound)
                     + n_lists * cm.n6_maint_adj(L.plane_bytes, L.acc_bytes)),
             "post": max(0.0, float(d6["combine_fixed"]) + float(d6["combine_per_out"]) * L.ho * L.wo * L.co
                         + float(d6["combine_per_row"]) * L.ho * L.co),
             "work_bytes": aligned(L.plane_bytes) + aligned(L.acc_bytes),
             "src": {"phases": "n6 in situ", "combine": "n6 rt rows", "run": "n6 rt rows", "blend": "n6 rt rows"}}
        dd, rg = cm.n6("d2d_lerp_direct"), cm.n6("ranged")
        if dd and rg:   #: passes programmed from the tables (gfx_d2d_lerp_direct): per pass the register
            # writes + poll (no recording), one ranged clean of planes + accumulators before, one clean + invalidate of
            # the accumulators after the step (whole cache above the ranged limits)
            pb, ab = float(L.plane_bytes), float(L.acc_bytes)
            pre = (n6_pts(cm.n6("d2d_list")["launch_pts"], 0) if pb + ab > float(rg["clean_max"]) else
                   float(rg["pre_fixed"]) + float(rg["src_per_byte"]) * pb + float(rg["dst_per_byte"]) * ab)
            post = (float(cm.n6("d2d_list")["wait_whole"]) if ab > float(rg["clinv_max"]) else
                    float(rg["post_fixed"]) + float(rg["post_per_byte"]) * ab)
            c["cpu"] = (L.n_passes * (float(dd["run_pass"]) + float(dd["run_pass_per_row"]) * L.ho
                                      + float(dd["run_pass_per_px"]) * px) + float(dd["run_fixed"]) + pre + post)
            c["src"]["run"] = "n6 direct"
        return c, {cm.cfg["prims"]["copy"]: float(px * L.n_passes)}, True
    lerp_row = "lerp" if "lerp" in cm.cfg["prims"] and cm.gpu_ok(("lerp",), m) is None else "copy"
    gpu = n_lists * cm.launch(m) + L.n_acc * cm.gpu_op("copy", px, m) + (L.n_passes - L.n_acc) * cm.gpu_op(lerp_row, px, m)
    n_out = L.ho * L.wo * L.co
    ph, cmb = cm.rt_fit("lerp_phases_cycles_per_byte"), cm.rt_fit("lerp_combine_cycles_per_out")
    rp, rx, rl = (cm.rt_fit(k) for k in ("lerp_run_cycles_per_pass", "lerp_run_cycles_per_px", "lerp_run_cycles_per_list"))
    fit = None not in (ph, cmb, rp, rx, rl)
    if fit:
        # board fit of the whole gfx_lerp_run (per-frame recording, register setup, engine, cache sync; the engine is
        # polled, so CPU and engine time add up): ranking run 2 P lines
        gpu = rp * L.n_passes + rx * px * L.n_passes + rl * n_lists
        rs = cm.rt_fit("lerp_run_cycles_per_sync")   # esp_cache_msync calls of the run (lists whose blocks
        if rs:                                       # do not coalesce pay one ~1300-cycle call per pass)
            gpu += rs * lerp_sync_calls(L)
    # CPU-asleep part under IRQ / WFI waits: the board fit of the WFI time in gfx_lerp_run when present, else
    # the op rows' engine split less the per-op wake
    ep, ex, el = (cm.rt_fit(k) for k in ("lerp_sleep_cycles_per_pass", "lerp_sleep_cycles_per_px",
                                         "lerp_sleep_cycles_per_list"))
    if fit and None not in (ep, ex, el):
        eng = ep * L.n_passes + ex * px * L.n_passes + el * n_lists \
            + float(cm.rt_fit("lerp_sleep_cycles_per_sync") or 0.0) * lerp_sync_calls(L)
    else:
        eng = L.n_acc * cm.gpu_op_engine("copy", px, m) + (L.n_passes - L.n_acc) * cm.gpu_op_engine(lerp_row, px, m)
    n_out = L.ho * L.wo * L.co
    row = lerp_measured_row(cm, L) if fit else None
    if row is not None:                              # the layer's own board measurement (exact_only)
        c = {"gpu": float(row["run_cycles"]), "engine": min(float(row["sleep_cycles"]), float(row["run_cycles"])),
             "pre": float(row["phases_cycles"]), "post": float(row["combine_cycles"]),
             "cpu": float(cm.rt_fit("ppa_step_fixed_cycles") or 0.0), "record": 0.0, "static_bytes": 0,
             "list_bytes": 0.0, "work_bytes": aligned(L.plane_bytes) + aligned(L.acc_bytes),
             "src": {"phases": "measured row", "combine": "measured row", "run": "measured row",
                     "blend": "measured" if lerp_row == "lerp" else "copy-row proxy"}}
        if lerp_row == "lerp":
            return c, {cm.cfg["prims"]["copy"]: float(px * L.n_acc),
                       cm.cfg["prims"]["lerp"]: float(px * (L.n_passes - L.n_acc))}, True
        return c, {cm.cfg["prims"]["copy"]: float(px * L.n_passes)}, False
    if not fit:                                      # F4: phases / combine on other loops' rows (proxy)
        n0 = cm.est_mark()
        cm.est_proxy()
        cm.est_charge(n0, 0.0, cm.cpu_elementwise("xor80", "plain_c", L.plane_bytes, m)
                      + cm.cpu_elementwise("add", "plain_c", 2 * n_out, m))
    c = {"gpu": gpu, "engine": min(eng, gpu),
         "pre": ph * L.plane_bytes if fit else cm.cpu_elementwise("xor80", "plain_c", L.plane_bytes, m),
         "post": cmb * n_out if fit else cm.cpu_elementwise("add", "plain_c", 2 * n_out, m),
         "cpu": float(cm.rt_fit("ppa_step_fixed_cycles") or 0.0) if fit else n_lists * cm.submit_cpu(m),
         "record": 0.0 if fit else cm.record_cpu(L.n_passes, m), "static_bytes": 0, "list_bytes": 0.0,
         "work_bytes": aligned(L.plane_bytes) + aligned(L.acc_bytes),
         "src": {"phases": "board fit" if fit else "proxy", "combine": "board fit" if fit else "proxy",
                 "run": "board fit" if fit else "list rows",
                 "blend": "measured" if lerp_row == "lerp" else "copy-row proxy"}}
    if lerp_row == "lerp":           # chain-start copies and blends are separate energy classes
        return c, {cm.cfg["prims"]["copy"]: float(px * L.n_acc),
                   cm.cfg["prims"]["lerp"]: float(px * (L.n_passes - L.n_acc))}, True
    return c, {cm.cfg["prims"]["copy"]: float(px * L.n_passes)}, False


# rows of the generated STRIDED_SLICE / RESIZE_NEAREST_NEIGHBOR loops (emit._slice_body, the
# resize_nn emitter), measured by generated profilers; exact views first, else the row's fit over copy_features
COPY_ROWS = {"slice": "slice_plainc", "slice_s": "slice_s_plainc", "resize_nn": "resize_nn_plainc"}
COPY_IMPL = "plain_c_gfxc"


def copy_features(s: StepInfo, g) -> tuple[str, tuple, dict]:
    """(row key, exact view, features per sample) of a CPU slice / nearest-resize step, mirroring the generated code:
    slice with stride 1 innermost -> runs (memcpy calls), bytes, and the bytes of runs whose source and destination
    differ in word alignment (memcpy falls back to bytes; ESP32-P4 5.2 vs 0.84 cycles/B); strided -> output bytes; nearest
    resize -> gathered pixels and bytes (rows whose source row differs from the previous one) and duplicated-row
    bytes (rows copied from the previous output row, or memcpy'd whole under the identity column map)."""
    x, y = g.t(s.ins[0]), g.t(s.out)
    a = s.op.attrs
    if s.kind == "slice":
        r = len(x.shape)
        begin, size, stride = list(a["begin"]), list(a["size"]), list(a["stride"])
        view = tuple(int(d) for d in x.shape[1:]) + tuple(begin[1:]) + tuple(size[1:]) + tuple(stride[1:])
        if stride[-1] != 1:
            return "slice_s", view, {"bytes": float(y.size)}
        k0 = r - 1
        while k0 > 1 and begin[k0] == 0 and size[k0] == x.shape[k0] and stride[k0] == 1 and stride[k0 - 1] == 1:
            k0 -= 1
        n_run = size[k0] * int(np.prod(x.shape[k0 + 1:], dtype=np.int64))
        xs = [int(np.prod(x.shape[k + 1:], dtype=np.int64)) for k in range(r)]
        src = np.array([sum(begin[k] * xs[k] for k in range(1, r))], np.int64)
        for k in range(1, k0):                       # run starts in the input, loop order as the generated code
            src = (src[:, None] + np.arange(size[k], dtype=np.int64)[None, :] * stride[k] * xs[k]).reshape(-1)
        dst = np.arange(len(src), dtype=np.int64) * n_run
        mis = float(np.count_nonzero((src - dst) % 4)) * n_run if n_run >= 16 else 0.0   # word-misaligned runs
        # (small constant-size runs are inlined byte moves: no alignment effect)
        return "slice", view, {"runs": float(len(src)), "bytes": float(y.size) - mis, "mis_bytes": mis}
    from ..ops.image import _nn_index
    _, H, W, C = x.shape
    _, ho, wo, _ = y.shape
    al, hp = bool(a.get("align_corners", False)), bool(a.get("half_pixel_centers", False))
    iy, ix = _nn_index(ho, H, al, hp), _nn_index(wo, W, al, hp)
    new_rows = 1 + sum(1 for i in range(1, ho) if int(iy[i]) != int(iy[i - 1]))
    ident = wo == W and all(int(v) == i for i, v in enumerate(ix))
    view = (int(H), int(W), int(C), int(ho), int(wo), int(al), int(hp))
    gpx = 0.0 if ident else float(new_rows * wo)
    return "resize_nn", view, {"px": gpx, "bytes": gpx * C,
                               "dup_bytes": float((ho - new_rows) * wo * C + (new_rows * wo * C if ident else 0))}


def copy_loop_cycles(cm, s: StepInfo, g, mem: str) -> tuple[float, bool] | None:
    """(cycles per sample, measured exactly) of a CPU slice / nearest-resize step from its COPY_ROWS row in `mem`,
    or None where the board has no such row (the memcpy-rate proxy applies)."""
    key, view, f = copy_features(s, g)
    e = cm.elt_row(COPY_ROWS[key], COPY_IMPL, mem)
    if e is None:
        return None
    for z in e.get("sizes", []):
        if z.get("ok", True) and tuple(z.get("view") or ()) == view:
            return float(z["cycles"]), True
    fit = e["fit"]
    return max(fit.get("fixed_cycles", 0.0) + sum(fit.get(f"cycles_per_{k}", 0.0) * v for k, v in f.items()), 0.0), False


def cpu_kernel_macs(cm, s: StepInfo, g) -> tuple[str, dict, float]:
    """_macs of the kernel the step's CPU variant calls: a depthwise step with one input channel and multiplier > 1
    (StepInfo.cpu_conv1) runs arm_convolve_wrapper_s8 and is costed with the conv rows of its geometry (same
    shape and MACs: ci 1, co = multiplier; no profile row of that conv shape = the conv rows' fallback, an estimate);
    every other step (and the plain-C baseline model, CPU_CONV1 False) as _macs."""
    kind, shape, macs = _macs(s, g)
    if kind == "dwconv2d" and getattr(s, "cpu_conv1", False) and getattr(cm, "CPU_CONV1", True):
        kind = "pwconv2d" if shape["k"] * shape.get("kw", shape["k"]) == 1 else "conv2d"
    return kind, shape, macs


def _cpu_cycles(cm, s, g, batch, mem):
    n_out = g.t(s.out).size * batch
    if s.kind in ("conv", "dw", "fc", "avgpool", "maxpool"):
        kind, shape, macs = cpu_kernel_macs(cm, s, g)
        cap = cm.cfg.get("cpu_scratch_bytes")
        if cap and kind in ("pwconv2d", "fc") and shape.get("stride", 1) == 1:
            from .espnn import chunks, pixel_block
            pix = 1 if kind == "fc" else shape["h"] * shape["w"]
            pb = pixel_block(shape["ci"], shape["co"], pix, cap)
            ch = chunks(shape["ci"], shape["co"], pb, cap) if pb else []
            if not ch:
                raise CompileError(f"{s.op.name}: ESP-NN 1x1 kernel needs more than the {cap} B CPU scratch even "
                                   f"for one output channel ({pix} output pixels)")
            if len(ch) > 1 or pb < pix:      # the kernel layer runs it as chunks: charge the sum of the chunks
                note = (f"cpu: ESP-NN scratch > {cap} B, run as {len(ch)} output-channel chunks of "
                        f"{ch[0][1]}{' staged per pixel' if pb > 1 else ''}"
                        f"{f' in blocks of {pb} of {pix} pixels' if pb < pix else ''} (gfx_espnn.c)")
                if note not in s.notes:
                    s.notes.append(note)
                stage = cm.cpu_elementwise("copy", "memcpy", pix * shape["co"], mem) if pb > 1 and len(ch) > 1 else 0.0
                return (sum(cm.cpu_kernel(kind, dict(shape, co=n), macs * n / shape["co"], mem) for _, n in ch)
                        + stage) * batch
        if kind == "conv2d" and cm.cfg.get("cpu_impl") == "esp_nn" and cm.cpu_row(kind, shape, mem, macs) is None:
            from .emit import _cpu_desc
            from .espnn import generic_route
            gr = cm.generic_conv_cycles(shape, macs, mem) if generic_route(_cpu_desc(s, g)) else None
            if gr is not None:                 # ESP-NN's generic kernel, from its own measured rows
                cm.extrapolated = True
                r_ = gr[1]["shape"]
                note = (f"cpu cost: ESP-NN generic kernel (unpadded, window < 16; no scratch), no row of this shape: "
                        f"{gr[1]['cycles'] / gr[1]['macs']:.2f} cycles/MAC of the {r_['h']}x{r_['w']}x{r_['ci']} -> "
                        f"{r_['co']} {gr[1]['memory']} row [estimate]")
                if note not in s.notes:
                    s.notes.append(note)
                return gr[0] * batch
        return cm.cpu_kernel(kind, shape, macs, mem) * batch
    if s.kind in ("add", "mul") and plain_elementwise(s, g):
        row, exact = plain_elt_row(cm, s, g, mem)  # generated plain-C loop, measured rows
        if row is not None:
            if not exact:
                cm.extrapolated = True
            return cm.cpu_elementwise(*row, n_out, mem)
    if s.kind in ("mul", "softmax"):              # softmax not profiled: the CMSIS MUL rate as a proxy
        return cm.cpu_elementwise("mul", "cmsis", n_out, mem)
    if s.kind == "add":
        return cm.cpu_elementwise("add", "cmsis", n_out, mem)
    if s.kind == "table":
        return cm.cpu_elementwise("lut", "plain_c", n_out, mem)
    if s.kind == "pad" and "paddings" in s.op.attrs:  # the runtime gfx_pad_cpu measured (survey image PE rows)
        from .lower import pad_view
        h_, w_, c_, pt, pb, pl, pr, c0, c1 = pad_view(g.t(s.ins[0]).shape, s.op.attrs["paddings"])
        px = (h_ + pt + pb) * (w_ + pl + pr) * batch
        op_ = "pad_c" if (c0 or c1) else "pad"
        ex = cm.elt_exact(op_, "gfx_rt", mem, (h_, w_, c_, pt, pb, pl, pr, c0, c1))
        if ex is not None:                                 # measured at exactly this pad (PSRAM profile)
            return ex * batch
        if (c0 or c1) and cm.has_elementwise("pad_c", "gfx_rt", mem):      # channel pad: 3 calls per output pixel
            return cm.cpu_elementwise("pad_c", "gfx_rt", px, mem)
        if not (c0 or c1) and cm.has_elementwise("pad", "gfx_rt", mem):   # spatial pad: row memcpy / memset
            return cm.cpu_elementwise("pad", "gfx_rt", n_out, mem)
    if s.kind in ("slice", "resize_nn"):            # the generated copy loops' own rows (copy_loop_cycles)
        cyc = copy_loop_cycles(cm, s, g, mem)
        if cyc is not None:
            if not cyc[1]:
                cm.extrapolated = True
            return cyc[0] * batch
    if s.kind in ("pad", "resize_nn", "concat", "slice"):   # byte moves: the measured memcpy rate over the output
        return cm.cpu_elementwise("copy", "memcpy", n_out, mem)                       # bytes
    if s.kind == "mirror_pad":                    # [estimate]: like transpose (runs or byte gather)
        cm.extrapolated = True
        if tuple(s.op.attrs["paddings"][-1]) == (0, 0):
            return cm.cpu_elementwise("copy", "memcpy", n_out, mem)
        return cm.cpu_elementwise("lut", "plain_c", n_out, mem)
    if s.kind == "transpose":                     # [estimate]: innermost run kept -> memcpy rate; byte gather ->
        cm.extrapolated = True                    # the plain-C LUT loop rate (one load, index, store per byte)
        if int(s.op.attrs["perm"][-1]) == len(g.t(s.out).shape) - 1:
            return cm.cpu_elementwise("copy", "memcpy", n_out, mem)
        return cm.cpu_elementwise("lut", "plain_c", n_out, mem)
    if s.kind == "tconv":                         # [estimate]: conv2d kernel fallback at the scatter MACs
        w, x = g.t(s.op.inputs[1]).shape, g.t(s.ins[0]).shape
        macs = float(x[1] * x[2] * x[3] * w[0] * w[1] * w[2])
        shape = dict(h=int(x[1]), w=int(x[2]), ci=int(x[3]), co=int(w[0]), k=int(w[1]), kw=int(w[2]), stride=1)
        cyc = cm.cpu_kernel("conv2d", shape, macs, mem) * batch
        cm.extrapolated = True
        return cyc
    if s.kind in ("minmax", "prelu"):             # [estimate]: generated broadcast loops (emit
        cm.extrapolated = True                    # _plain_elementwise_body): the measured plain-C ADD loop row
        if cm.has_elementwise(*PLAIN_ELT_ROW, mem):
            return cm.cpu_elementwise(*PLAIN_ELT_ROW, n_out, mem)
        return cm.cpu_elementwise("add" if s.kind == "minmax" else "mul", "cmsis", n_out, mem)
    if s.kind == "reduce_max":                    # [estimate]: one compare per input element, like mean
        cm.extrapolated = True
        return cm.cpu_elementwise("add", "cmsis", g.t(s.ins[0]).size * batch, mem)
    if s.kind == "gather":                        # [estimate]: block copies
        cm.extrapolated = True
        return cm.cpu_elementwise("copy", "memcpy", n_out, mem)
    if s.kind == "div":                           # [estimate]: float divides, 4 x the CMSIS MUL rate
        cm.extrapolated = True
        return 4 * cm.cpu_elementwise("mul", "cmsis", n_out, mem)
    if s.kind == "mean":                          # the generated loop's own rows (mean_cycles)
        cyc, exact, _ = mean_cycles(cm, s, g, mem)
        if not exact:
            cm.extrapolated = True
        return cyc * batch
    if s.kind in ("quantize", "dequantize"):      # per-element float math, not profiled: the CMSIS MUL rate as a proxy
        return cm.cpu_elementwise("mul", "cmsis", n_out, mem)
    if s.kind in CPU_PROXY:                        # image / signal kernels: own runtime row, else the
        n = g.t(s.out).size // (3 if s.kind == "rgb565" else 1) * batch      # nearest plain-C row [estimate];
        own = cpu_own_row(cm, s, g, mem)                                      # rgb565: per pixel, not per byte
        if own is not None:
            return cm.cpu_elementwise(own, "gfx_rt", n, mem)
        op, impl, _ = CPU_PROXY[s.kind]
        return cm.cpu_elementwise(op, impl, n, mem) * (5 if s.kind == "biquad" else 1)
    return 0.0                                     # reshape (memmove; small)


def _cpu_class(s: StepInfo, g, cc: dict | None = None, conv1: bool = True) -> str | None:
    """Measured CPU power class of a CPU step. the image kernels and the generated plain-C ADD have their own
    classes where the measured profile has them (RA8P1 ecal v5: img_cconv, img_resize_c<C>, img_absdiff,
    plain_add_u8); otherwise CPU_CLASS by kind (None: the board busy-loop power)."""
    if cc:
        own = {"cconv": "img_cconv", "absdiff": "img_absdiff",
               "avgpool": "cpu_avgpool", "maxpool": "cpu_maxpool"}.get(s.kind)     # pools: ESP32-P4
        if s.kind == "resize_bl":
            own = f"img_resize_c{int(g.t(s.ins[0]).shape[-1])}"
        elif s.kind in ("add", "mul") and plain_elementwise(s, g):
            own = "plain_add_u8"
        if own in cc:
            return own
    kind = s.kind
    if kind == "dw" and conv1 and getattr(s, "cpu_conv1", False):
        kind = "conv"                 # runs as a conv (cpu_kernel_macs); conv1 False: plain-C baseline model
    if kind == "conv" and int(np.prod(g.t(s.op.inputs[1]).shape[1:3])) == 1:
        kind = "pw"
    if kind == "conv" and cc and GENERIC_CLASS in cc:
        # (ESP32-P4, fitted on the power capture): a conv that ESP-NN runs on its scalar generic
        # kernel (espnn.generic_route: unpadded, window < 16) draws its own class, well below the PIE conv class.
        # Only profiles with the key (esp32p4_measured.yaml) have it; other boards keep cmsis_conv.
        from .emit import _cpu_desc
        from .espnn import generic_route
        if generic_route(_cpu_desc(s, g)):
            return GENERIC_CLASS
    return CPU_CLASS.get(kind)


def conv1_choice(cm: CostModel, s: StepInfo, g, batch: int) -> None:
    """a depthwise step the lowering marked cpu_conv1_ok (one input channel, multiplier > 1, CMSIS-NN board)
    runs its CPU variant as arm_convolve_wrapper_s8 (StepInfo.cpu_conv1) when the conv kernel costs less than the
    depthwise-multiplier kernel in every CPU memory of the board (cost rows: the conv rows of its geometry, else
    their fallback, an estimate). Both calls give the same bytes, so this is a speed choice only. STM32N6 CIFAR-10 CNN step 0:
    measured 13.21 vs 16.18 ms at 96 MHz; on the Cortex-M4 (Apollo4) the measured 1-input-channel conv rows
    predict the conv slower than the measured depthwise row there, so it stays a depthwise call. The plain-C baseline
    model (CPU_CONV1 False) leaves the choice alone."""
    if not getattr(s, "cpu_conv1_ok", False) or not getattr(cm, "CPU_CONV1", True):
        return
    ext, res = getattr(cm, "extrapolated", False), {}
    try:
        for m in cm.cfg["cpu_mems"]:
            c = []
            for f in (False, True):
                s.cpu_conv1 = f
                cm.extrapolated = False
                try:
                    c.append((_cpu_cycles(cm, s, g, batch, m), cm.extrapolated))
                except KeyError:
                    c.append(None)
            if None not in c:
                res[m] = c
    finally:
        cm.extrapolated = ext
    s.cpu_conv1 = bool(res) and all(c[1][0] < c[0][0] for c in res.values())
    s.notes[:] = [n for n in s.notes if not n.startswith("cpu: depthwise cin 1 x ")]
    if s.cpu_conv1:                          # (a step that stays a depthwise call keeps its notes as before)
        f = cm.f_cpu / 1e3
        s.notes.append(f"cpu: depthwise cin 1 x {int(g.t(s.out).shape[-1])} runs as arm_convolve_wrapper_s8 (OHWI "
                       f"weights), conv vs depthwise call: " + ", ".join(
                           f"{m} {c[1][0] / f:.3f}{' est' if c[1][1] else ''} vs "
                           f"{c[0][0] / f:.3f}{' est' if c[0][1] else ''} ms" for m, c in res.items()))


def variant_costs(cm: CostModel, s: StepInfo, g, batch: int) -> None:
    """Costs of every variant of the step (_variant_costs); the variants of a secondary engine unit (L1) are costed
    on the unit's own step (StepInfo.units) with the unit's cost model (CostModel.unit), then copied to their
    <name>@<unit> entries. first the CPU call of a cin 1 x multiplier depthwise step (conv1_choice)."""
    conv1_choice(cm, s, g, batch)
    if not any(v.unit for v in s.variants):
        return _variant_costs(cm, s, g, batch)
    uvs = [v for v in s.variants if v.unit]
    s.variants = [v for v in s.variants if not v.unit]
    _variant_costs(cm, s, g, batch)
    for u, us in s.units.items():
        saved = us.variants
        us.variants = [v for v in saved if v.engine != "cpu"]
        n0 = len(us.notes)
        _variant_costs(cm.unit(u), us, g, batch)
        costed = {v.name: v for v in us.variants}
        us.variants = [v for v in saved if v.engine == "cpu"] + us.variants
        s.notes += [f"[{u}] {n}" for n in us.notes[n0:] if f"[{u}] {n}" not in s.notes]
        for v in [v for v in uvs if v.unit == u]:
            b = split_unit(v.name)[0]
            if b in costed:
                v.cost, v.measured = costed[b].cost, costed[b].measured
                s.variants.append(v)
            else:
                s.notes.append(f"{v.name}: dropped with its unit variant (no placement on engine unit {u})")


def _variant_costs(cm: CostModel, s: StepInfo, g, batch: int) -> None:
    """v.cost[memory] = {cpu, gpu, pre, post (cycles), *_s (seconds), static_bytes, list_bytes, p_access} for every
    placement the variant can take; variants with no possible placement are removed (note on
    the step). Also v.cost["p_gpu_busy"] / ["p_cpu_active"] (variant-level powers).

energy terms, with the micro-run refinements where the profiles have them:
    - per-step overhead added to every variant's CPU time: a fixed dispatch remainder (board_model.step_dispatch_s,
      from MNIST CNN) plus, for CPU kernels that carry weights, the MRAM cold start of the measured fit
      (cpu.cold_start: fixed + cycles per weight byte); without the fit the flat board_model.step_overhead_s;
    - GPU power: powered-idle power over the GPU time plus the energy above idle of what the list does. Conv lists:
      per MAC blit the measured in-list energy at its plane size (gpu_conv_list, CostModel.gpu_list_op_energy) and
      the accumulator fill per pixel (copy_rgba), over the idle power of that capture; without gpu_conv_list (and for
      LUT lists) the per-pixel energies (mac_rgba / copy_rgba / lut_l8 e_px_j) with the fixed and list-launch cycles
      at idle power, p_gpu_busy(variant) = p_gpu_idle + E / t_gpu;
    - CMSIS pointwise CPU power by layer shape (cpu_pw_a2, CostModel.pw_power), else the cmsis_pw class;
    - memory access: the classes measured with their buffers in SSRAM (GPU busy, pack, combine, copies) already
      contain the access power (p_access 0); CMSIS kernels measured in TCM get the measured SSRAM increment of the
      conv kernel (p_mem_active_ssram_cmsis_conv) when placed in SSRAM;
    - command lists: the recorded list bytes are static bytes in the engine memory (capacity, SSRAM groups);
    - buffers (live-range allocation, emit.plan_buffers): GPU input planes are static (borders written once at
      init), accumulators are work bytes (resident only while the step runs); tensors are the planner's live edges."""
    fc, fg = cm.f_cpu, cm.f_gpu
    gm = cm.cfg["gpu_mem"]
    n_out = g.t(s.out).size * batch
    disp_s, cold = cm.step_overheads()
    ovh = disp_s * fc
    ovh_list = cm.list_step_dispatch()
    ovh_list = None if ovh_list is None else ovh_list * fc
    wb = weight_bytes(s, g)
    ks = cm.const_stream_cpb(g)
    cc = cm.measured.get("board_model", {}).get("cpu_class", {})
    acc_cmsis = cm.bm("p_mem_active_ssram_cmsis_conv")
    p_idle = cm.bm("p_gpu_idle")
    p_idle_list = cm.gpu_list_idle()
    for v in list(s.variants):
        per = {}
        cm._est_by_mem, cm._est_marks[:] = {}, []      # F4: estimated-stage error per placement memory
        bn, sv = base_variant(v.name), step_for(s, v.name)     # <v>_g1 twins cost on s.conv_g1
        px = None
        e_scale = 1.0                        # energy above idle per px: LUT activation factor
        lut_model = None                     # data-aware LUT terms (producer adjustments)
        ops = None                           # conv lists: lists, taps per list, px per tap, fill px per list
        if v.impl == "none":                  # silu_fused: the step emits no code (no dispatch, no
            v.cost = {"mem": {m: {k: 0.0 for k in ("cpu", "gpu", "pre", "post", "kernel_cpu", "cold_cpu",   # buffer);
                                                  "cpu_s", "gpu_s", "pre_s", "post_s", "p_access")}  # any memory,
                              for m in dict.fromkeys(cm.cfg["cpu_mems"] + [gm])}}            # the MILP co-places it
            continue
        if v.impl == "cpu":
            if s.kind in CPU_PROXY:
                own = [m for m in cm.cfg["cpu_mems"] if cpu_own_row(cm, s, g, m)]
                op_, impl_, what = CPU_PROXY[s.kind]
                if len(own) == len(cm.cfg["cpu_mems"]):
                    s.notes.append(f"cpu cost: measured runtime row {cpu_own_row(cm, s, g, own[0])}/gfx_rt")
                else:
                    s.notes.append(f"cpu cost: no profiled row for this kernel"
                                   + (f" in {', '.join(m for m in cm.cfg['cpu_mems'] if m not in own)}" if own else "")
                                   + f"; {op_}/{impl_} row as proxy ({what}) [estimate]")
            elif s.kind in CPU_EST:
                s.notes.append(f"cpu cost: no profiled row for this kernel; {CPU_EST[s.kind][2]} [estimate, "
                               "cost-model margin applies]")
            elif plain_elementwise(s, g):
                rows = [plain_elt_row(cm, s, g, m) for m in cm.cfg["cpu_mems"]]
                if all(r is not None for r, _ in rows):
                    r, exact = rows[0]
                    s.notes.append(f"cpu cost: generated plain-C loop, measured row {r[0]}/{r[1]}"
                                   + ("" if exact else f" as proxy for {s.op.type} / broadcast [estimate]"))
                else:
                    s.notes.append("cpu cost: generated plain-C loop costed with the CMSIS-NN row [estimate]")
            elif s.kind == "mean":
                s.notes.append("cpu cost: " + mean_cycles(cm, s, g, cm.cfg["cpu_mems"][0])[2])
            if v.name == PLAINC_VARIANT:     # exact measured rows only (no row = no placement there)
                rows = plainc_rows(cm, s, g)
                per = {m: {"cpu": float(r["cycles"]) * batch, "est": False} for m, r in rows.items()}
                s.notes.append(f"{PLAINC_VARIANT} cost: measured generated plain-C loop row ({PLAINC_IMPL}) in "
                               f"{', '.join(rows) or 'no memory'}")
            for m in (cm.cfg["cpu_mems"] if v.name != PLAINC_VARIANT else ()):
                try:
                    cm.extrapolated = False
                    per[m] = {"cpu": _cpu_cycles(cm, s, g, batch, m), "est": cm.extrapolated}
                    if cm.extrapolated and s.kind in ("conv", "dw", "fc", "avgpool", "maxpool"):
                        # F4: the kernel kind's own leave-one-out error over the extrapolated kernel cycles
                        cm._est_by_mem[m] = cm.kernel_kind_err(cpu_kernel_macs(cm, s, g)[0]) * per[m]["cpu"]
                    elif cm.extrapolated:
                        cm._est_by_mem[m] = table_margin(cm)[0] * per[m]["cpu"]
                except KeyError as e:
                    s.notes.append(f"cpu@{m}: {e}")
            est = [m for m, c in per.items() if c.get("est")]
            if est and s.kind not in CPU_EST and s.kind != "mean" and not plain_elementwise(s, g):   # own notes
                s.notes.append(f"cpu cost: no measured kernel row of this shape in {', '.join(est)}; extrapolated "
                               f"from other shapes [estimate; plans gaining on it must clear the cost-model margin, "
                               f"]")
        else:
            kinds = {"conv": ("mac", "fill"), "lut": ("lut",), "pad": ("fill_l8", "copy_l8"), "lerp": ("copy",),
                     "blit": tuple(dict.fromkeys(r[0] for r in blit_rows(cm, s))) if v.impl == "blit" else (),
                     "absdiff": _impl_kinds(cm, "absdiff"),
                     "maxpool": _impl_kinds(cm, "maxpool"),
                     "pool": ("srm05",) if v.recipe.startswith("avgpool.srm_box2") else ("bl2_rgba",)}[v.impl]
            if bn == "gpu_inlut":
                kinds = kinds + ("lut_rgba",) + (("decim_l8",) if sv.conv.stride > 1 else ())
            if bn == "gpu_nband" and s.nband is None:   # one band count per step (base tables, engine memory)
                mm = next((m for m in dict.fromkeys([gm] + cm.cfg["cpu_mems"]) if not cm.gpu_ok(kinds, m)), None)
                s.nband, why = nband_choose(cm, s, mm) if mm is not None else (None, "gpu_nband: no engine memory")
                if why not in s.notes:
                    s.notes.append(why)
            if bn == "gpu_nband" and s.nband is None:
                s.variants.remove(v)
                continue
            for m in dict.fromkeys(cm.cfg["cpu_mems"] + [gm]):
                cm._est_mem = m
                why = cm.gpu_ok(kinds, m)
                if why:
                    continue
                if v.impl in ("absdiff", "pool", "maxpool", "lerp", "blit") or bn == "gpu_inlut" or \
                        (v.impl == "lut" and s.lut_unpack):   # engine memory only (the emitter
                    if m != gm:                                              # records the views there)
                        continue
                if v.impl == "absdiff":
                    per[m], px = absdiff_costs(cm, s, g, batch, m)
                    continue
                if v.impl == "maxpool":
                    per[m], px = maxpool_costs(cm, s, g, batch, m)
                    n_ = (("gpu_maxpool: engine list from the measured per-step grid (runtime_fit.mpool_list, "
                           "); pack / unpack from the profiled gfx_mpool_pack / gfx_mpool_unpack rows")
                          if (cm.table.get("runtime_fit") or {}).get("mpool_list") else
                          ("gpu_maxpool: engine sat-sub / add from the measured pass rows; pack / unpack costed with "
                           "the runtime pack dw_words row as proxy [estimate] (no profiled row of gfx_mpool_pack / "
                           "gfx_mpool_unpack)"))
                    if n_ not in s.notes:
                        s.notes.append(n_)
                    continue
                if v.impl == "blit":                 # crop / resize blits (gfxc.codegen.preproc)
                    per[m], px, meas = blit_costs(cm, s, g, batch, m)
                    src_ = per[m].get("src") or {}
                    if s.blit.pre and src_:          # where the CPU expand / drop costs come from
                        n_ = (f"{v.name}: CPU RGB888 -> RGBX expand ({src_['rgbx_expand']}) before the list, RGBX -> "
                              f"RGB888 drop ({src_['rgbx_drop']}) after it"
                              + ("" if all(v_ == "measured" for v_ in src_.values()) else " [estimate]"))
                        if n_ not in s.notes:
                            s.notes.append(n_)
                    if not meas:
                        v.measured = False           # margin: BLIT_EST_ERR of the estimated engine time (CPU-clock
                        est = batch * sum(sc * cm.gpu_op(k, n_, m) for k, n_, ok, sc in blit_rows(cm, s) if not ok)
                        cm._est_by_mem[m] = cm._est_by_mem.get(m, 0.0) + \
                            BLIT_EST_ERR * est * cm.f_cpu / cm.f_gpu   # cycles, F4 units; added to the
                                                                       # CPU stages' estimates (rgbx_cycles)
                        why = (f"{v.name}: no profiled row of this blit shape / ratio on {cm.board}; costed per output "
                               "pixel with the nearest row [estimate]")
                        if why not in s.notes:
                            s.notes.append(why)
                    continue
                if v.impl == "lerp":
                    per[m], px, v.measured = lerp_costs(cm, s, m)
                    if not any("gpu_lerp:" in n for n in s.notes):
                        s.notes.append(f"gpu_lerp: {s.lerp.n_passes} blend passes in {s.lerp.n_acc} chains, "
                                       f"{len(s.lerp.planes)} phase planes; phases / combine costed with "
                                       + ("the board fit (runtime_fit,..)" if per[m]["src"]["phases"] == "board fit"
                                          else "the N6 runtime-path laws (n6_model.d2d_lerp: run / combine"
                                          "rows, phases C3 in situ; all CPU-busy)"
                                          if per[m]["src"]["phases"] == "n6 in situ" else "proxy CPU rows")
                                       + ("" if v.measured else "; blend op costed with the copy row [estimate]"))
                    continue
                if v.impl == "pool":
                    per[m], px = pool_costs(cm, s, g, batch, m)
                    src = per[m]["src"]
                    if not any("gpu_pool: conversions" in n for n in s.notes):
                        if "c3_from" in src and src["c3_from"] == "board fit":
                            s.notes.append("gpu_pool: conversions NHWC <-> RGB888 planes costed with the board fit "
                                           "(runtime_fit c3_pack_cycles_per_byte, MNIST CNN ranking)")
                        elif "c3_from" in src:
                            s.notes.append("gpu_pool: conversions NHWC <-> RGB888 planes costed with the xor80 byte "
                                           "loop row as proxy [estimate]")
                        elif src.get("c4_from") == "calibrated":
                            s.notes.append("gpu_pool: conversions and list calibrated as a whole step on the MNIST CNN board "
                                           "run (runtime_fit.pool_step); per-part rows c4_from_nhwc / "
                                           "c4_to_nhwc still to be profiled")
                        elif "proxy" in (src.get("c4_from"), src.get("c4_to")):
                            s.notes.append("gpu_pool: conversions NHWC <-> group planes costed with the runtime pack "
                                           "dw_words row as proxy [estimate]; profiler rows needed: PR "
                                           "c4_from_nhwc / c4_to_nhwc")
                        else:
                            s.notes.append(f"gpu_pool: conversions c4_from {src['c4_from']}, c4_to {src['c4_to']}, "
                                           f"list {src.get('list', 'per-op rows')} (profiling runtime_shapes / step_lists)")
                    continue
                if v.impl == "lut":                  # gpu_lut and gpu_silu (one LUT pass over s.lut_in)
                    from .simexec import l8_shape
                    x_ = g.t(s.lut_in or s.ins[0])
                    lw, lh = l8_shape(int(x_.size) * batch, x_.shape[-1] * (x_.shape[-2] if len(x_.shape) >= 3 else 1))
                    sl = cm.step_list("lut", m, w=lw, h=lh)          # profiling: this view's list measured
                    lb = (sl and float(sl["record_first_bytes"])) or cm.record_bytes(cm.cfg["prims"]["lut"], m) or 0.0
                    # the LUT op scaled from the profile's random indices to activations (palette reuse);
                    # with the LUT input data, the palette-cache model of the board (lut_data_factor)
                    ka = cm.lut_activation_factor()
                    e_rel = cm.lut_activation_energy_factor() / ka if ka else 1.0
                    kd = cm.lut_data_factor(s.lut_ref)
                    if kd is not None:
                        ka = kd
                    op = float(sl.get("op_cycles") or 0.0) if sl else cm.gpu_op("lut", n_out, m)
                    gpu = cm.list_cycles(sl, m) - (1.0 - ka) * op if sl else cm.launch(m) + ka * op
                    if not sl:                       # (RA8P1): the list's CLUT upload, outside the op row
                        gpu += float(cm.rt_fit("lut_clut_upload_gpu_cycles") or 0.0)
                    per[m] = {"gpu": gpu, "cpu": cm.list_cpu(m, whole=bool(sl)), "record": cm.record_cpu(1, m),
                              "static_bytes": 256 * 4 + int(lb), "list_bytes": lb, "whole_list": bool(sl)}
                    n6_adj_into(cm, per[m], lw * lh + 1024, (2.0 if s.lut_unpack else 1.0) * lw * lh, bool(sl))
                    if cm.cfg.get("engine_split"):
                        per[m]["engine"] = min(gpu, ka * cm.gpu_op_engine("lut", n_out, m))
                    if s.lut_unpack:                 # (ESP32-P4): RGB565 scratch, CPU unpack after the list
                        per[m]["post"] = lut_unpack_cycles(cm, n_out)
                        per[m]["cpu"] += float(cm.rt_fit("lut_clut_reload_cpu_cycles") or 0.0)
                        per[m]["work_bytes"] = aligned(s.lut_unpack * lw * lh)
                    d6 = cm.n6("d2d_lut") if getattr(cm, "unit_key", None) == "dma2d" else None
                    if d6:   # (N6 DMA2D CLUT step, polled): list CPU (submit's whole-cache clean + the wait's
                        # clean + invalidate of the RGB565 hull) + the CLUT op (one lw x lh op, RTCOST
                        # RT_LUT_L8_RGB565 fixed + line + px), all CPU-busy; CPU RGB565 unpack per element after
                        per[m]["gpu"] = 0.0
                        per[m]["cpu"] = (cm.list_cpu(m) + cm.n6_d2d_hull(2.0 * lw * lh) + float(d6["op_fixed"])
                                         + cm.n6_maint_adj(lw * lh + 1024, 2.0 * lw * lh)
                                         + float(d6["op_per_line"]) * lh + float(d6["op_per_px"]) * lw * lh)
                        per[m]["post"] = float(d6["unpack_fixed"]) + float(d6["unpack_per_px"]) * n_out
                        note = (f"{v.name}: N6 DMA2D CLUT step as CPU time: list clean + hull maintenance + polled "
                                f"op, CPU unpack per element (n6_model.d2d_lut, runtime-path rows)")
                        if note not in s.notes:
                            s.notes.append(note)
                    px = {"lut_l8": float(n_out)}
                    e_scale = ka * e_rel
                    if kd is not None and m == gm:
                        # the same model on the data each inexact producer variant makes (pipeline: s.lut_producers)
                        ku = {(j, u): cm.lut_data_factor(d) for (j, u), d in s.lut_producers.items()}
                        lut_model = {"k": ka, "op_cycles": op, "e_rel": e_rel,
                                    "producers": {key: k for key, k in ku.items() if k is not None}}
                        note = (f"{v.name}: palette-cache model on the calibration LUT input (lut_palette_cache, "
                                f"): op x {ka:.3f}" + "".join(f"; after s{j} {u}: x {k:.3f}"
                                                                     for (j, u), k in sorted(ku.items()) if k is not None))
                        if note not in s.notes:
                            s.notes.append(note)
                    continue
                if v.impl == "pad":                # one list: fill the B stacked outputs, one copy per sample
                    from .lower import gpu_pad_geometry, l8_strips
                    (h, w, c, pt, pb, pl, pr, _, _), _ = gpu_pad_geometry(s.op, g)
                    ow, oh = (w + pl + pr) * c, h + pt + pb
                    fills = [sw * oh * batch for _, sw in l8_strips(ow)]       # emitted ops (emit_plan gpu_pad)
                    copies = [sw * h for _, sw in l8_strips(w * c)] * batch
                    lb = len(fills) * (cm.record_bytes(cm.cfg["prims"]["fill_l8"], m) or 0.0) + \
                        len(copies) * (cm.record_bytes(cm.cfg["prims"]["copy_l8"], m) or 0.0)
                    sl = cm.step_list("pad", m, h=h, w=w, c=c, pt=pt, pb=pb, pl=pl, pr=pr) if batch == 1 else None
                    if sl is not None:                 # profiling: this pad's list measured (batch 1)
                        lb = float(sl["record_first_bytes"]) or lb
                    per[m] = {"gpu": cm.list_cycles(sl, m) if sl is not None else
                              cm.launch(m) + sum(cm.gpu_op("fill_l8", px_, m) for px_ in fills)
                              + sum(cm.gpu_op("copy_l8", px_, m) for px_ in copies),
                              "cpu": cm.list_cpu(m, whole=sl is not None),
                              "record": cm.record_cpu(len(fills) + len(copies), m),
                              "static_bytes": int(lb), "list_bytes": lb, "whole_list": sl is not None}
                    n_in = h * w * c
                    n6_adj_into(cm, per[m], batch * n_in, n_out, sl is not None)
                    px = {"lut_l8": float(n_out + batch * n_in)}
                    continue
                G = sv.conv.geom(batch)
                if cm.has_runtime():
                    md = combine_modes(sv.conv)
                    note = ("gamma 1 " if is_g1(v.name) else "") + "combine modes: " + \
                        ", ".join(f"{k} x{md.count(k)}" for k in dict.fromkeys(md))
                    if note not in s.notes:
                        s.notes.append(note)
                    miss = [k for k in dict.fromkeys(md) if cm.rt_cpw("combine", k, m, _rt_shape(sv.conv), 1) is None]
                    if is_g1(v.name) and miss and m == gm:   # a mode without a profiled row -> estimate
                        v.measured = False
                        why = f"{v.name}: no profiled combine row for {', '.join(miss)} in {m}; estimated cost"
                        if why not in s.notes:
                            s.notes.append(why)
                c = {"record": cm.record_cpu(len(sv.conv.taps) + 1, m)}
                lb = conv_list_bytes(cm, sv, m, batch // 2 if bn == "gpu_batched" else batch)
                if bn == "gpu_batched":
                    h = batch // 2
                    c["gpu"] = 2 * conv_gpu_cycles(cm, sv, h, m)
                    c["pre"] = pack_cycles(cm, sv, h, m)
                    c["post"] = combine_cycles(cm, sv, h, m)
                    c["cpu"] = c["pre"] + c["post"] + 2 * cm.list_cpu(m)
                    c["cpu"] += 2 * cm.n6_maint_adj(4 * sv.conv.geom(h)["plane_words"], 4 * sv.conv.geom(h)["acc_words"])
                    c["gpu"] += list_serial_gpu_cycles(cm, m, 2)
                    fpx, mpx = conv_gpu_px(sv, h)
                    px = {"copy_rgba": 2 * fpx, "mac_rgba": 2 * mpx}
                    ops = dict(lists=2, taps=len(sv.conv.taps), tap_px=float(sv.conv.wo * sv.conv.geom(h)["AH"]),
                               fill_px=fpx)
                    lb *= 2
                elif bn == "gpu_rows":           # two row bands, the gpu_batched schedule at batch 1
                    from dataclasses import replace as _rp
                    from .lower import conv_row_bands
                    sa, sb = (_rp(sv, conv=L_) for L_ in conv_row_bands(sv.conv)[:2])   # sv.conv: g1 twin's tables
                    c["gpu"] = conv_gpu_cycles(cm, sa, 1, m) + conv_gpu_cycles(cm, sb, 1, m)
                    c["pre"] = pack_cycles(cm, sa, 1, m)         # band A, before the wake
                    c["post"] = combine_cycles(cm, sb, 1, m)     # band B, after the last wait
                    c["cpu"] = pack_cycles(cm, sb, 1, m) + combine_cycles(cm, sa, 1, m) + 2 * cm.list_cpu(m)
                    c["cpu"] += sum(cm.n6_maint_adj(4 * x.conv.geom(1)["plane_words"], 4 * x.conv.geom(1)["acc_words"])
                                    for x in (sa, sb))
                    ls = cm.n6_band_serial(m, [(4 * x.conv.geom(1)["plane_words"], 4 * x.conv.geom(1)["acc_words"],
                                                conv_list_bytes(cm, x, m, 1)) for x in (sa, sb)]) \
                        if cm.n6("list") else None
                    c["gpu"] += sum(ls) if ls is not None else list_serial_gpu_cycles(cm, m, 2)
                    c["record"] *= 2
                    fa, ma = conv_gpu_px(sa, 1)
                    fb, mb = conv_gpu_px(sb, 1)
                    px = {"copy_rgba": fa + fb, "mac_rgba": ma + mb}
                    ops = dict(lists=2, taps=len(sv.conv.taps), fill_px=(fa + fb) / 2,
                               tap_px=float(sv.conv.wo * (sa.conv.geom(1)["AH"] + sb.conv.geom(1)["AH"]) / 2))
                    lb = conv_list_bytes(cm, sa, m, 1) + conv_list_bytes(cm, sb, m, 1)
                elif bn == "gpu_nband":          # n row bands, list k || combine k-1 + pack k+1
                    pr = nband_parts(cm, sv, s.nband, m)              # sv.conv: g1 twin's tables
                    c["gpu"] = sum(x[0] for x in pr["seg"])           # = bands + list_serial_gpu_cycles(cm, m, n)
                    c["cpu"] = sum(x[1] for x in pr["seg"])
                    c["pre"], c["post"], c["seg"] = pr["pre"], pr["post"], pr["seg"]
                    c["record"] *= s.nband
                    fx = [conv_gpu_px(x, 1) for x in pr["bands"]]
                    px = {"copy_rgba": sum(f_ for f_, _ in fx), "mac_rgba": sum(q_ for _, q_ in fx)}
                    ops = dict(lists=s.nband, taps=len(sv.conv.taps), fill_px=px["copy_rgba"] / s.nband,
                               tap_px=float(sv.conv.wo * sum(x.conv.geom(1)["AH"] for x in pr["bands"]) / s.nband))
                    lb = sum(conv_list_bytes(cm, x, m, 1) for x in pr["bands"])
                else:
                    c["gpu"] = conv_gpu_cycles(cm, sv, batch, m)
                    c["pre"] = (chain_cycles(cm, sv, batch, m) if bn == "gpu_chained"
                                else pack_cycles(cm, sv, batch, m))
                    c["post"] = combine_cycles(cm, sv, batch, m)
                    c["cpu"] = cm.list_cpu(m)
                    msrc, mdst = 4 * G["plane_words"], 4 * G["acc_words"]
                    fpx, mpx = conv_gpu_px(sv, batch)
                    px = {"copy_rgba": fpx, "mac_rgba": mpx}
                    ops = dict(lists=1, taps=len(sv.conv.taps), tap_px=float(sv.conv.wo * G["AH"]), fill_px=fpx)
                    if bn == "gpu_inlut":       # the pack moves to the engine: decimations + LUTs in the list
                        from .lower import inlut_tmp_bytes
                        ig, iops, irb, ipx = inlut_costs(cm, sv, batch, m)
                        c["gpu"] += ig
                        c["pre"] = 0.0
                        c["record"] += cm.record_cpu(iops, m)
                        lb += irb
                        ops["inlut_px"] = ipx
                        msrc, mdst = g.t(s.ins[0]).size * batch + 1024, mdst + msrc   # input + palette; planes too
                        c["inlut_tmp"] = inlut_tmp_bytes(sv.conv, batch)
                    c["cpu"] += cm.n6_maint_adj(msrc, mdst)
                if bn != "gpu_nband" and cm.n6("list"):   # N6: nema_cl_submit's per-byte part of the MAC lists
                    c["cpu"] += cm.n6_submit_bytes(lb)     # (gpu_nband: per band in nband_parts)
                c["list_bytes"] = lb
                # resident all frame: input planes (zero-point borders written once at init) + command lists; the
                # accumulators only while the step runs (cleared by the list's first op; emit.plan_buffers)
                Gh = sv.conv.geom(batch // 2) if bn == "gpu_batched" else G
                nh = 2 if bn == "gpu_batched" else 1
                c["static_bytes"] = nh * aligned(4 * Gh["plane_words"]) + int(lb)   # one buffer per half,
                c["work_bytes"] = nh * aligned(4 * Gh["acc_words"])                 # each ALIGN-ed (alloc.py)
                if bn in ("gpu_rows", "gpu_nband"):   # one plane / accumulator buffer per band (emit.plan_buffers)
                    from .lower import conv_n_bands
                    gb = [L_.geom(1) for L_ in (s.conv_rows[:2] if bn == "gpu_rows" else
                                                [x[0] for x in conv_n_bands(s.conv, s.nband)])]
                    c["static_bytes"] = sum(aligned(4 * x["plane_words"]) for x in gb) + int(lb)
                    c["work_bytes"] = sum(aligned(4 * x["acc_words"]) for x in gb)
                if bn == "gpu_inlut":           # + the input-LUT palette (persistent), the phase scratch (step)
                    c["static_bytes"] += 256 * 4
                    tmp = c.pop("inlut_tmp", 0)
                    c["work_bytes"] += aligned(tmp) if tmp else 0
                per[m] = c
        if not per:
            s.notes.append(f"{v.name}: no memory placement possible on {cm.board}, variant dropped")
            s.variants.remove(v)
            continue
        # (Apollo4 key cpu.cold_start.weight_bytes_cap): the profiling cold-start extra was fitted on layers whose
        # weights fit the 64 KB MRAM cache; the kernel row of a layer with more weight bytes (cache_bytes) already
        # streams them from MRAM, so its extra is charged as over_cache_bytes (in-model FC: HAR 5632x128 +8.3 % ->
        # +0.1 %, gaze 1080x64 +6.1 % -> ~0 %). Without the key: unchanged.
        wcap = ((cm.table.get("cpu") or {}).get("cold_start") or {}).get("weight_bytes_cap")
        wb_c = (float(wcap["over_cache_bytes"]) if wcap and s.kind in wcap.get("kinds", [s.kind])
                and wb > float(wcap["cache_bytes"]) else wb)
        cold_c = cold[0] + cold[1] * wb_c if cold is not None and v.impl == "cpu" and wb and cm.cold_applies(g) else 0.0
        if v.impl == "cpu" and wb:           # constants read every frame at their placement's rate
            kcb = cm.const_step_cpb(g, s.op.name)
            if kcb:
                if v.name == PLAINC_VARIANT:
                    row_ = next(iter(plainc_rows(cm, s, g).values()), None)
                else:
                    kind_, shp_, mac_ = cpu_kernel_macs(cm, s, g)
                    row_ = cm.cpu_row(kind_, shp_, next(iter(per), cm.cfg["cpu_mems"][0]), mac_) if per else None
                if not (row_ and row_.get("w_mem") == "flash"):     # rows measured from flash include the stream
                    d_ = kcb * (wb + 12 * int(g.t(s.out).shape[-1]))
                    pcb_ = float(((cm.table.get("runtime_fit") or {}).get("const_place") or {})
                                 .get("psram_cycles_per_byte") or 0.0)
                    if (row_ and row_.get("cycles_w_psram") is not None and pcb_ > 0 and
                            (getattr(cm, "const_place", None) or {}).get(s.op.name, "flash") == "psram"):
                        # the row's own cold PSRAM-weight time. Up to the cache size it equals the
                        # rate model (3.7-3.9 cycles/B at 360 MHz); 147 KB of weights over the 128 KB L2 cache are
                        # refetched on every output pixel (+7.1..11.3 cycles/B, the board steps' +1.06 / +1.70 M)
                        d_ = max(d_, (kcb / pcb_) * (float(row_["cycles_w_psram"]) - float(row_["cycles"]))
                                 + kcb * 12 * int(g.t(s.out).shape[-1]))
                    if d_ < 0:                   # RA8P1 saving: small kernels' rows were profiled with the
                        cpl_ = ((cm.table.get("runtime_fit") or {}).get("const_place") or {})   # weights cached
                        fr_ = float(cpl_.get("max_saving_frac", 0.45))      # (warm): cap at the largest
                        d_ = max(d_, -fr_ * min(c_["cpu"] for c_ in per.values()))  # measured saving
                        big_ = cpl_.get("big_saving")    # placed weights of >= min_bytes save a
                        if big_ and wb + 12 * int(g.t(s.out).shape[-1]) >= int(big_["min_bytes"]):   # fraction of
                            d_ = -float(big_["frac"]) * min(c_["cpu"] for c_ in per.values())  # the kernel instead
                    cold_c += d_
        x_, xn_ = cm.step_extra(s, g, bn, v.impl)   # table step_costs (0 without the section)
        if x_:
            cold_c += x_
            if xn_ not in s.notes:
                s.notes.append(xn_)
        if ks:                               # the external set streams (const_stream_cpb): flash-resident tables
            if v.impl == "lerp" and s.lerp is not None:
                cold_c += ks * float(cm.rt_fit("lerp_table_bytes_per_pass") or 0.0) * s.lerp.n_passes
            if v.impl in ("lerp", "pool"):   # runtime code + tables evicted by the streamed constants (CIFAR-10 CNN step 0):
                cb_ = cm.rt_fit("ppa_step_cold_bytes")      # bytes refetched from flash at the streaming rate
                cold_c += ks * float(cb_) if cb_ is not None else float(cm.rt_fit("ppa_step_cold_cycles") or 0.0)
        if v.impl != "cpu" and cm.cfg.get("engine_split") and engine_wait(cm) == "irq":
            # with IRQ / WFI waits the CPU sleeps only while the engine runs; the rest of the step's engine
            # term (per-op register setup, op chaining at each EOF, cache maintenance, per-frame list recording) is
            # CPU work. Same wall time (CPU part + engine part), honest CPU-busy time.
            for c in per.values():
                e_ = c.get("engine")
                if e_ is not None and c.get("gpu", 0.0) > e_:
                    c["cpu"] = c.get("cpu", 0.0) + c["gpu"] - e_
                    c["gpu"] = e_
            if not any("engine wait irq" in n for n in s.notes):
                s.notes.append("engine wait irq: only the engine part of the PPA term is CPU-free; register "
                               "setup, op chaining, cache maintenance and list recording count as CPU work")
        if v.impl != "cpu" and cm.cfg.get("polled"):
            # (STM32N6 DMA2D unit): gfx_cl_submit runs the list op by op, polling each to TCIF, so the whole
            # engine term is CPU-busy time (no CPU-free engine window for cpu_free / energy / overlap)
            for c in per.values():
                c["cpu"] = c.get("cpu", 0.0) + c.get("gpu", 0.0) * fc / fg
                c["gpu"] = 0.0
            if not any("polled engine unit" in n for n in s.notes):
                s.notes.append("polled engine unit: the DMA2D list runs inside gfx_cl_submit (each op polled), "
                               "so its engine time is CPU-busy time")
        for c in per.values():
            c.pop("engine", None)
            c["kernel_cpu"] = c.get("cpu", 0.0)
            c["cold_cpu"] = cold_c
            # a measured whole-step list row already contains submit + wait, so the step adds only the
            # list-step dispatch remainder fitted on the board marks, not the CPU-plan step_dispatch_s
            o = ovh_list if c.pop("whole_list", False) and ovh_list is not None else ovh
            c["cpu"] = c.get("cpu", 0.0) + o + cold_c
            for k in ("cpu", "gpu", "pre", "post"):
                c[k + "_s"] = c.get(k, 0.0) / (fg if k == "gpu" else fc)
            seg = c.pop("seg", None)
            if seg:                         # per-list shares (Variant.segments); the CPU core beyond the
                xs = (c["cpu"] - sum(x[1] for x in seg)) / len(seg)   # bands' own work (dispatch, cold) split evenly
                tg = sum(x[0] for x in seg)
                c["segments"] = tuple((x[0] / tg if tg > 0 else 1.0 / len(seg),
                                       (x[1] + xs) / c["cpu"] if c["cpu"] > 0 else 1.0 / len(seg)) for x in seg)
        for m_, c in per.items():                  # F4: CPU seconds of cost-model error (estimated parts)
            c["est_err_s"] = float(cm._est_by_mem.get(m_, 0.0)) / fc
        cm._est_by_mem, cm._est_marks[:] = {}, []
        v.cost = {"mem": per}
        first = next(iter(per.values()))
        if v.impl != "cpu":
            pc = cm.measured.get("board_model", {}).get("p_gpu_busy", {}).get("per_class", {}).get(
                ECLASS.get(cm.board, {}).get(GPU_CLASS[v.impl], GPU_CLASS[v.impl]))
            if pc:
                v.cost["p_gpu_busy"] = float(pc["p_w"])
            e_main = cm.gpu_px_energy(GPU_CLASS[v.impl])           # the variant's own class (by name)
            if e_main is None and not pc and v.impl == "lut" and cm.measured:   # D/AVE A8 LUT, no class
                n_ = (f"{v.name}: no measured engine energy class for the LUT on this board; the board's p_gpu_busy "
                      f"(measured on another op class) x engine time [estimate]")
                if n_ not in s.notes:
                    s.notes.append(n_)
            e_tap = cm.gpu_list_op_energy(ops["tap_px"]) if ops else None
            if e_tap is not None and first["gpu_s"] > 0 and (p_idle_list or p_idle) is not None:
                e_inc = ops["lists"] * (ops["taps"] * e_tap + ops["fill_px"] * (cm.gpu_px_energy("copy_rgba") or 0.0))
                # gpu_inlut: LUT px at the L8 LUT class energy, decimation px at the copy class [proxy: no class]
                e_inc += sum(n * (cm.gpu_px_energy(k) or 0.0) for k, n in ops.get("inlut_px", {}).items())
                v.cost["p_gpu_busy"] = (p_idle_list if p_idle_list is not None else p_idle) + e_inc / first["gpu_s"]
                v.cost["gpu_px"] = px
                v.cost["gpu_e_inc"] = e_inc
            elif px and p_idle is not None and e_main is not None and first["gpu_s"] > 0:
                e_px = {k: (cm.gpu_px_energy(k) if cm.gpu_px_energy(k) is not None else e_main) for k in px}
                e_inc = e_scale * sum(e_px[k] * n for k, n in px.items())
                v.cost["p_gpu_busy"] = p_idle + e_inc / first["gpu_s"]
                v.cost["gpu_px"] = px
                lm = lut_model
                if lm and gm in per:          # engine time / power when an inexact producer variant ran
                    adj = []
                    for (j, u), ku in sorted(lm["producers"].items()):
                        d_s = (ku - lm["k"]) * lm["op_cycles"] / fg
                        t_u = per[gm]["gpu_s"] + d_s
                        if abs(d_s) < 1e-9 or t_u <= 0:
                            continue
                        e_u = e_inc * (ku / lm["k"]) if lm["k"] else e_inc
                        adj.append((int(j), str(u), float(d_s), float(p_idle + e_u / t_u)))
                    v.cost["producer_adj"] = tuple(adj)
            for c in per.values():
                c["p_access"] = 0.0          # GPU busy, pack and combine were measured with their buffers in SSRAM
        if cc and v.impl == "cpu":
            cls = _cpu_class(s, g, cc, conv1=getattr(cm, "CPU_CONV1", True))
            if cls in cc:
                v.cost["p_cpu_active"] = float(cc[cls]["p_w_ssram_off"])
                v.cost["p_cpu_class"] = cls
                pw = cm.pw_power(_macs(s, g)[1]) if cls == "cmsis_pw" and v.name != PLAINC_VARIANT else None
                if pw is not None:
                    v.cost["p_cpu_active"], v.cost["p_cpu_src"] = pw
                if v.name == PLAINC_VARIANT:  # no measured class of the generated loop: its step kind's CMSIS class
                    v.cost["p_cpu_src"] = f"{cls} (CMSIS-NN class of the step kind as proxy) [estimate]"
                if acc_cmsis is not None:
                    for m, c in per.items():
                        if m == gm:
                            c["p_access"] = acc_cmsis
                if cm.cfg.get("cpu_mem_rows") and getattr(cm, "cpu_arena_psram", False) and "psram" in per:
                    # (ESP32-P4): the CPU arena is real PSRAM: the class's measured PSRAM access increment
                    per["psram"]["p_access"] = max(0.0, float(cc[cls].get("p_access_psram") or 0.0))
        elif cc and cm.cfg.get("polled") and "d2d_poll" in cc:
            # (STM32N6 DMA2D unit): the CPU programs and polls every DMA2D op (the engine time is
            # CPU time), at the measured DMA2D-path class; pre / post loops at the Helium pack / combine classes
            ka = d2d_core_class(v, cc)       #: DMA2D blends (lerp) at their own class where measured
            pa = float(cc[ka]["p_w_ssram_off"])
            pp, pq = (float(cc[k]["p_w_ssram_off"]) if k in cc else pa for k in ("pack", "combine"))
            t = first["pre_s"] + first["cpu_s"] + first["post_s"]
            v.cost["p_cpu_active"] = (pp * first["pre_s"] + pa * first["cpu_s"] + pq * first["post_s"]) / t if t > 0 \
                else pa
            v.cost["p_cpu_class"] = f"pack+{ka}+combine"
        elif cc and v.impl in PRE_POST_CLASS and all(k in cc for k in PRE_POST_CLASS[v.impl]):
            # (ESP32-P4): CPU pre / post loops of an engine step at their measured classes, the core (register
            # setup, op chaining, cache maintenance, dispatch) at the busy-loop power; one time-weighted value
            pp, pq = (float(cc[k]["p_w_ssram_off"]) for k in PRE_POST_CLASS[v.impl])
            pa = float(cm.bm("p_cpu_active"))
            t = first["pre_s"] + first["cpu_s"] + first["post_s"]
            v.cost["p_cpu_active"] = (pp * first["pre_s"] + pa * first["cpu_s"] + pq * first["post_s"]) / t if t > 0 \
                else pa
            v.cost["p_cpu_class"] = "+".join(PRE_POST_CLASS[v.impl])
        elif cc and v.impl == "conv" and "pack" in cc and "combine" in cc:
            pp, pc = float(cc["pack"]["p_w_ssram_off"]), float(cc["combine"]["p_w_ssram_off"])
            t = first["pre_s"] + first["post_s"]
            v.cost["p_cpu_active"] = (pp * first["pre_s"] + pc * first["post_s"]) / t if t > 0 else pc
            v.cost["p_cpu_class"] = "pack+combine"
        elif cc and v.impl in ("pool", "maxpool") and "pack" in cc:   # NHWC <-> plane word loops: pack class [est.]
            v.cost["p_cpu_active"] = float(cc["pack"]["p_w_ssram_off"])
            v.cost["p_cpu_class"] = "pack"
        psram_traffic_access(cm, s, v, per, g)
        n6_power_unc(cm, v, per, cc)


D2D_CORE_CLASS = {"lerp": "d2d_lerp", "lut": "d2d_clut", "blit": "d2d_copy", "pad": "d2d_copy"}


def d2d_core_class(v, cc: dict) -> str | None:
    """STM32N6 DMA2D unit: the measured class of a variant's polled core by DMA2D op kind (: d2d_lerp =
    M2M_BLEND passes, d2d_clut = L8 CLUT PFC, d2d_copy = M2M / PFC copies) where the profile has it, else d2d_poll
    (the CLUT / PFC path); None without either."""
    k = D2D_CORE_CLASS.get(v.impl)
    if k and k in cc:
        return k
    return "d2d_poll" if "d2d_poll" in cc else None


def n6_power_unc(cm: CostModel, v, per: dict, cc: dict) -> None:
    """(STM32N6): per placement c["e_unc_J"] = energy spread (J) of the variant's parts priced with a proxy
    power class, between the low and high bounds of the energy profile's board_model.class_bounds (had no class
    for them; §3-§5):
      - CPU work at the board busy-loop power (CPU kernels without a measured class; an engine step's CPU core and
        pre / post loops without one): spin .. spin + cpu_d_hi_w (the largest measured CPU class delta);
      - GPU2D lists without a measured class (all but the MAC list): powered idle .. idle + gpu_busy_d_hi_w;
      - the DMA2D unit's polled core (priced at the measured DMA2D-path class d2d_poll): d2d_poll .. spin + cpu_d_hi_w;
        its CPU pre / post loops (lerp phase build, LUT unpack, combine: priced with the Helium pack / combine classes
        of the GPU2D conv path as proxies): spin .. spin + cpu_d_hi_w.
    Nothing without class_bounds (every other board)."""
    cb = cm.measured.get("board_model", {}).get("class_bounds") if cm.measured else None
    if not cb or v.impl == "none":
        return
    spin = float(cm.bm("p_cpu_active"))
    dc, dg = float(cb["cpu_d_hi_w"]), float(cb["gpu_busy_d_hi_w"])
    cls = v.cost.get("p_cpu_class")
    if cls and "proxy" in str(v.cost.get("p_cpu_src", "")):
        cls = None                    # a generated loop priced with its step kind's CMSIS-NN class as a proxy
    #: a class measured only as a range (cpu_class.<c>.d_p_bounds_w = [lo, hi] over the spin, e.g. the
    # polled DMA2D blend inferred from the WFI-side capture) carries its own spread; profiles without it: as before
    spread = lambda k: (lambda b: None if b is None else float(b[1]) - float(b[0]))(   # noqa: E731
        (cc or {}).get(k, {}).get("d_p_bounds_w"))
    for c in per.values():
        pre, core, post = c.get("pre_s", 0.0), c.get("cpu_s", 0.0), c.get("post_s", 0.0)
        if v.impl == "cpu":
            sc = spread(cls) if cls else None
            u = (pre + core + post) * sc if sc is not None else (0.0 if cls else (pre + core + post) * dc)
        elif cm.cfg.get("polled"):
            ka = d2d_core_class(v, cc) if cc else None
            pa = float(cc[ka]["p_w_ssram_off"]) if ka else spin
            sc = spread(ka) if ka else None
            u = (core * sc if sc is not None else core * max(0.0, spin + dc - pa)) + (pre + post) * dc
            # pre / post: proxy classes (pack / combine)
        else:
            if cls == "pack+combine":       #: pack / combine carry their class spread where given
                u = core * dc + pre * (spread("pack") or 0.0) + post * (spread("combine") or 0.0)
            else:
                u = (core + pre + post) * dc
            if "p_gpu_busy" not in v.cost:
                u += c.get("gpu_s", 0.0) * dg
            else:                           # a measured GPU2D class given as a range (profile per_class d_p_bounds_w)
                k = ECLASS.get(cm.board, {}).get(GPU_CLASS.get(v.impl, ""), GPU_CLASS.get(v.impl, ""))
                b = cm.measured.get("board_model", {}).get("p_gpu_busy", {}).get("per_class", {}).get(k, {}).get(
                    "d_p_bounds_w")
                if b:
                    u += c.get("gpu_s", 0.0) * (float(b[1]) - float(b[0]))
        c["e_unc_J"] = u


def psram_traffic_access(cm: CostModel, s, v, per: dict, g=None) -> None:
    """(ESP32-P4, energy profile board_model.psram_traffic): energy of a CPU step's traffic through the real
    PSRAM, charged as access power on top of its class power (energy only; the time rows already hold the stalls):
      - activations in the PSRAM CPU arena (cpu_arena_psram, the step placed at memory psram): the in-image PSRAM copy
        power p_w for the PSRAM part of its time, 1 - t(l2mem row) / t(psram row);
      - constants placed in PSRAM (const_place), re-read every frame: const_j_per_byte x the op's constant bytes
        (const_items) per frame, spread over the step's time at each placement. Fitted on the 90 MHz plan windows,
        leave-one-model-out in the profile's note.
    Profiles without psram_traffic (every other board and clock) are unchanged."""
    pt = (cm.measured.get("board_model", {}) or {}).get("psram_traffic") if cm.measured else None
    if not pt or v.impl != "cpu" or not per:
        return
    p_cpu = float(v.cost.get("p_cpu_active") or cm.bm("p_cpu_active") or 0.0)
    dp = max(0.0, float(pt["p_w"]) - p_cpu)
    if dp and getattr(cm, "cpu_arena_psram", False) and "psram" in per and "l2mem" in per:
        tp, tl = float(per["psram"].get("cpu_s") or 0.0), float(per["l2mem"].get("cpu_s") or 0.0)
        if tp > 0:
            per["psram"]["p_access"] = float(per["psram"].get("p_access") or 0.0) + max(0.0, 1.0 - tl / tp) * dp
    jb = float(pt.get("const_j_per_byte") or 0.0)
    if jb and g is not None and (getattr(cm, "const_place", None) or {}).get(s.op.name) == "psram":
        e = jb * const_items(g).get(s.op.name, 0)
        for c in per.values():
            t = float(c.get("cpu_s") or 0.0)
            if t > 0:
                c["p_access"] = float(c.get("p_access") or 0.0) + e / t


# ---------------------------------------------------------------- board model + problem
def _val(d: dict, key: str):
    e = d.get(key)
    v = e.get("value") if isinstance(e, dict) else e
    return None if v is None else float(v)



def sstby_enabled() -> bool:
    """Software Standby between frames offered to the planner (RA8P1): on by default; GFXC_SSTBY=0
    turns it off (plans then sleep in CPU Deep Sleep at most; the runtime cap is GFX_DAVE_LP)."""
    return os.environ.get("GFXC_SSTBY", "1").strip().lower() not in ("0", "off", "no", "false")

def n6_sleep_enabled() -> bool:
    """option D: the STM32N6 energy objectives plan for the sleep runtime (GFX_N6_SLEEP=1 images: engine waits
    and the time between frames in Sleep) where the energy profile has board_model.sleep_runtime; on by default,
    GFXC_N6_SLEEP=0 keeps the polled runtime for every objective (the behaviour before)."""
    return os.environ.get("GFXC_N6_SLEEP", "1").strip().lower() not in ("0", "off", "no", "false")


def sleep_model(cm: CostModel) -> "CostModel | None":
    """option D (STM32N6): the cost model of the sleep runtime the energy / edp images run
    (runtime/include/gfx_n6_sleep.h): the measured profile with board_model.sleep_runtime laid over it (p_cpu_wait /
    p_cpu_sleep = the WFI floor, GPU2D list classes measured with the CPU in WFI, the DMA2D core classes at the floor),
    engine waits by interrupt (CPU-free), the WFI wake per sleeping wait, the frame-relative cost-model margin and the
    floor spread (board_model). Times are the polled model's (the same cost table). None when the profile has no
    sleep_runtime section (every board but the N6 at 96 MHz) or GFXC_N6_SLEEP=0."""
    sr = ((cm.measured or {}).get("board_model") or {}).get("sleep_runtime")
    if not sr or not n6_sleep_enabled():
        return None
    import copy
    me = copy.deepcopy(cm.measured)
    bm = me["board_model"]
    for k in ("p_cpu_wait", "p_cpu_sleep", "p_gpu_busy"):
        bm[k] = sr[k]
    bm["cpu_class"] = {**bm.get("cpu_class", {}), **sr.get("cpu_class", {})}
    if "class_bounds" in sr:
        bm["class_bounds"] = sr["class_bounds"]
    if sr.get("idle_states"):           # the low-clock idle between frames, once its switch is measured (relay)
        bm["low_power"] = {"idle_states": sr["idle_states"]}
    s = copy.copy(cm)
    s.measured = me
    s.notes = []
    s.engine_wait_override = "irq"
    s.__dict__["_unit_models"] = {}
    s.__dict__["sleep_runtime"] = sr
    return s


def clone_steps(steps: list) -> list:
    """Copies of the lowered steps whose variant costs can be filled again (variant_costs) without touching the
    originals: the step, its variant list and variants, its notes and its secondary-unit steps are new objects; the
    lowering data (op, tables, conv / lerp plans) is shared."""
    import copy

    def one(s):
        c = copy.copy(s)
        c.variants = [copy.copy(v) for v in s.variants]
        c.notes = list(s.notes)
        c.units = {u: one(us) for u, us in (s.units or {}).items()}
        return c
    return [one(s) for s in steps]


def same_costing(a: list, b: list) -> list[str]:
    """Steps whose lowering choices made while costing (band count, CMSIS conv1 call) differ between two costings of
    the same steps (sleep_model re-costs with other powers only; any difference here would make its plans other
    code than the emitted steps): [] when none."""
    return [x.op.name for x, y in zip(a, b) if (x.nband, x.cpu_conv1_ok, getattr(x, "cpu_conv1", None),
                                                [v.name for v in x.variants]) != (y.nband, y.cpu_conv1_ok,
                                                getattr(y, "cpu_conv1", None), [v.name for v in y.variants])]


def board_model(cm: CostModel) -> BoardModel:
    base, me = cm.energy["board_model"], cm.measured.get("board_model", {})
    notes, b = cm.notes, cm.board
    pick = {}
    # measured SSRAM-off CPU states (the plan pays SSRAM through p_mem_* only when it powers SSRAM)
    alias = {"p_cpu_active": "p_cpu_active_ssram_off", "p_cpu_wait": "p_cpu_wait_ssram_off",
             "p_cpu_sleep": "p_cpu_sleep_ssram_off"}
    for k in ("p_cpu_active", "p_cpu_wait", "p_cpu_sleep", "p_gpu_busy", "p_gpu_idle", "p_gpu_idle_cg_cpu_ds",
              "gpu_wake_cost", "gpu_gate_cost", "gpu_wake_s", "gpu_gate_s"):
        v, key = _val(me, alias.get(k, k)), alias.get(k, k)
        if v is None and key != k:              # boards without separately powered SSRAM name the plain key
            v, key = _val(me, k), k
        src = f"{b}_measured.yaml:{key}"
        if v is None:
            v, src = _val(base, k), f"{b}.yaml:{k}"
        if v is None and k in ASSUME.get(b, {}):
            v, why = ASSUME[b][k]
            src = f"assumption: {why}"
        if v is None and k == "p_gpu_idle_cg_cpu_ds":
            continue
        if v is None:
            raise KeyError(f"energy profile {b}: {k} missing and no assumption")
        pick[k] = v
        if not src.startswith(f"{b}_measured"):
            notes.append(f"{k} = {v:.4g} ({src})")
    poll = _val(me, "p_cpu_wait_poll")
    if poll is not None and engine_wait(cm) == "poll":
        # (ESP32-P4): a polled wait draws the measured busy-poll power (gfx_cl_wait), not the WFI floor
        notes.append(f"p_cpu_wait = {poll * 1e3:.2f} mW (engine.wait poll: CPU busy-polling the engine, "
                     f"p_cpu_wait_poll; WFI {pick['p_cpu_wait'] * 1e3:.2f} mW)")
        pick["p_cpu_wait"] = poll
    n6_set = {}
    w6 = cm.n6("power")
    if w6:      # (N6): a GPU2D re-enable is the RCC clock enable + nema_init (no power domain); the gate
        pick["gpu_wake_s"] = float(w6["wake_cycles"]) / cm.f_cpu      # an RCC write
        pick["gpu_gate_s"] = float(w6["gate_cycles"]) / cm.f_cpu
        notes.append(f"gpu_wake_s = {pick['gpu_wake_s'] * 1e6:.1f} us (gfx_power_on incl. nema_init), gpu_gate_s = "
                     f"{pick['gpu_gate_s'] * 1e6:.2f} us (n6_model.power)")
        if "d2d_wake_s" in w6:   #: per engine set; the DMA2D on / gate is an RCC write (~1 / 0.2 us)
            g_w, g_g = pick["gpu_wake_s"], pick["gpu_gate_s"]
            d_w, d_g = float(w6["d2d_wake_s"]), float(w6["d2d_gate_s"])
            n6_set = {"G": (g_w, g_g), "D": (d_w, d_g), "GD": (g_w + d_w, g_g + d_g)}
            # the measured idle of each engine set (energy.engine_idle_mw); the profile's p_gpu_idle
            # (both clocks) where the descriptor has no value
            n6_set = {k: (w, g_, cm.n6_engine_idle_w({"G": ["gpu2d"], "D": ["dma2d"], "GD": ["gpu2d", "dma2d"]}[k])
                          or pick["p_gpu_idle"])
                      for k, (w, g_) in n6_set.items()}
            pick["gpu_wake_s"], pick["gpu_gate_s"] = n6_set["GD"][:2]
            notes.append("engine sets (wake us / gate us / idle mW): " + ", ".join(
                f"{k} {v[0] * 1e6:.1f} / {v[1] * 1e6:.2f} / {v[2] * 1e3:.3f}" for k, v in n6_set.items()))
    mem_active, mem_access, mem_retain = {}, {}, {}
    gm = cm.cfg["gpu_mem"]
    ma, mr = me.get("p_mem_active", {}), me.get("p_mem_retain", {})
    idle_busy, idle_int = None, {}
    if ma:                                         # SSRAM terms (Apollo)
        mem_active[gm] = float(ma["ssram_1mb_powered_cpu_active"]["value"])
        mem_access[gm] = float(ma["ssram"]["value"])
        mem_retain[gm] = float(mr["ssram_1mb"]["value"])
        lo = me.get("p_mem_active_ssram_lower_cpu_busy")
        if lo is not None:                         # (profiling): same state with the CPU running the CIFAR-10 CNN kernels
            mem_active[gm] = float(lo["value"])
            notes.append(f"p_mem_active[{gm}] = lower 1 MB powered idle, CPU running A2 kernels, GPU off "
                         f"({mem_active[gm]*1e3:.3f} mW, MR4 busy-loop value "
                         f"{float(ma['ssram_1mb_powered_cpu_active']['value'])*1e3:.3f} mW)")
        else:
            notes.append(f"p_mem_active[{gm}] = 1 MB powered idle, CPU active ({mem_active[gm]*1e3:.3f} mW; WFI "
                         f"value {float(ma['ssram_1mb_powered_cpu_wfi']['value'])*1e3:.3f} mW not separable)")
    elif base.get("p_mem_active"):
        k = {"apollo4p": "ssram_1mb"}.get(b)
        if k:
            mem_active[gm] = _val(base["p_mem_active"], k) or 0.0
            mem_retain[gm] = _val(base.get("p_mem_retain", {}), k) or 0.0
    gi = me.get("p_gpu_idle_cpu_busy")
    if gi is not None and gi.get("ssram_off_value") is not None:
        # (profiling): GPU powered idle while the CPU runs, SSRAM off; the SSRAM-on surplus is the memory x GPU-idle
        # interaction, charged only when the plan powers the engine memory (= gpu_idle_value - value of the lower
        # SSRAM key, the same captures)
        idle_busy = float(gi["ssram_off_value"])
        idle_int[gm] = float(gi["value"]) - idle_busy
        # in-situ surplus of the GE powered idle between engine steps over the micro-benchmark (board fit)
        situ = _val(base, "p_gpu_idle_cpu_busy_in_situ")
        if situ:
            idle_busy += situ
        notes.append(f"GPU powered idle with the CPU running {idle_busy*1e3:.3f} mW"
                     + (f" (profiling {(idle_busy - situ)*1e3:.3f} + in situ {situ*1e3:.3f})" if situ else "")
                     + f" (+{idle_int[gm]*1e3:.3f} mW while {gm} is powered; MR4); with the CPU in WFI "
                     f"p_gpu_idle {pick['p_gpu_idle']*1e3:.3f} mW")
    if me.get("cpu_class") and cm.cfg.get("energy") == "measured":      # (ESP32-P4)
        notes.append("per-variant p_cpu_active: measured classes (cpu_class) " + ", ".join(sorted(me["cpu_class"]))
                     + "; engine steps weight their pre / post loop classes with the busy-loop core")
    elif me.get("cpu_class"):
        notes.append("per-variant p_cpu_active: measured kernel classes (cpu_class) for conv/pw/dw/fc and GPU "
                     "pack+combine; memory copies by direction (memcpy_<from>_<to>); pooling/elementwise/LUT/softmax "
                     "steps use the board busy-loop value (no class measured)")
    conv = {"acc->nhwc": Conversion(), "acc->planes": Conversion(), "acc_b->nhwc": Conversion()}
    for u in (cm.cfg.get("units") or {}):          # L1: a secondary unit's own accumulator layouts (lower.unit_layout)
        conv.update({f"acc@{u}->nhwc": Conversion(), f"acc@{u}->planes@{u}": Conversion(),
                     f"acc_b@{u}->nhwc": Conversion()})
    mems = list(dict.fromkeys(cm.cfg["cpu_mems"] + [gm]))
    for a in mems:
        for c in mems:
            if a != c:
                # a measured copy from a to c over sizes (direction row, src_memory), e.g. ESP32-P4 PSRAM
                # <-> L2MEM whose rate changes beyond the 128 KB cache: the planner interpolates its points
                dr = cm.elt_row("copy", "memcpy", c, src=a) if cm.row_mem(a) != cm.row_mem(c) else None
                if dr is not None and dr.get("interp"):
                    pts = cm.elt_points(dr)
                    per = (pts[-1][1] - pts[0][1]) / max(pts[-1][0] - pts[0][0], 1.0)
                    # the direction-row copy draws its measured copy class power too (same
                    # class key as the row-based path below: memcpy_l2_ps / memcpy_ps_l2 when the arena is in PSRAM)
                    cls = me.get("cpu_class", {}).get(_copy_class(cm, a, c), {})
                    pc = float(cls["p_w_ssram_off"]) if "p_w_ssram_off" in cls else None
                    conv[f"mem:{a}->{c}"] = Conversion(max(pts[0][1] - per * pts[0][0], 0.0) / cm.f_cpu,
                                                       per / cm.f_cpu,
                                                       curve=tuple((n, y / cm.f_cpu) for n, y in pts),
                                                       p_cpu=pc, p_access=0.0 if pc is not None else None)
                    nt = (f"copy {a}->{c}: measured memcpy {cm.row_mem(a)} -> {cm.row_mem(c)} over {len(pts)} sizes "
                          f"({pts[0][1] / max(pts[0][0], 1):.2f}..{pts[-1][1] / pts[-1][0]:.2f} cycles/B, "
                          f"{dr.get('cache_state', '')} state)")
                    if nt not in notes:
                        notes.append(nt)
                    continue
                fix = cm.cpu_elementwise("copy", "memcpy", 0, c)
                per = cm.cpu_elementwise("copy", "memcpy", 1, c) - fix
                cls = me.get("cpu_class", {}).get(_copy_class(cm, a, c), {})    #, SSRAM-off value
                pc = float(cls["p_w_ssram_off"]) if "p_w_ssram_off" in cls else None
                # the copy's speed depends on both memories; the table's memcpy row has both buffers in c
                # (Apollo4 TCM -> SSRAM costed at the SSRAM -> SSRAM rate: +67 %, silu_fused 0.061 vs 0.038 ms;
                # SSRAM -> TCM at the TCM rate: -41 %). The measured copy class times one direction-correct memcpy
                # per call (energy captures: Apollo4 bytes_per_call; RA8P1.c CPY = 32768 B)
                t_call = cls.get("t_call_s")
                if t_call is None and cls.get("members"):
                    ts = [float(v["t_call_s"]) for v in cls["members"].values() if v.get("t_call_s")]
                    t_call = sum(ts) / len(ts) if ts else None
                nb = cls.get("bytes_per_call") or (32768 if cls.get("members") else None)
                if t_call and nb:
                    per_m = max(float(t_call) * cm.f_cpu - fix, 0.0) / float(nb)
                    notes.append(f"copy {a}->{c}: {per_m:.3f} cycles/B from the measured memcpy_{a}_{c} class "
                                 f"(row {c}->{c}: {per:.3f})")
                    per = per_m
                # the measured copy class ran on the real memories, so its power contains their access
                conv[f"mem:{a}->{c}"] = Conversion(fix / cm.f_cpu, per / cm.f_cpu, p_cpu=pc,
                                                   p_access=0.0 if pc is not None else None)
                if pc is not None:
                    notes.append(f"copy {a}->{c}: p_cpu {pc * 1e3:.3f} mW incl. memory access (cpu_class "
                                 f"{_copy_class(cm, a, c)})")
    # SSRAM groups: the engine memory is two separately powered 1 MB groups on Apollo4; the second one is
    # paid only when the plan's resident bytes (buffers + command lists) exceed the first
    cap, gbytes, g_act, g_ret, res = {}, {}, {}, {}, {}
    # capacity of every placeable memory (descriptor memory.<m>: linker region length, bytes the firmware holds there)
    for mm in mems:
        c = cm.desc.value(f"memory.{mm}.capacity_bytes") if cm.desc is not None else None
        if c is not None:
            cap[mm], res[mm] = int(c), int(cm.desc.value(f"memory.{mm}.reserved_bytes", 0))
            notes.append(f"{mm}: capacity {cap[mm]} B, reserved {res[mm]} B (descriptor memory.{mm})")
        else:
            notes.append(f"{mm}: no capacity in the descriptor (unlimited)")
    grp = (cm.energy.get("mem_groups") or {}).get(gm)
    if grp:
        gc = int(grp["capacity_bytes"]["value"])
        if gm in cap and cap[gm] != gc:
            raise ValueError(f"{cm.board}: {gm} capacity {cap[gm]} (descriptor) != {gc} (energy mem_groups)")
        cap[gm] = gc
        gbytes[gm] = int(grp["group_bytes"]["value"])
        g_act[gm] = float(grp["p_active_group"]["value"])
        g_ret[gm] = float(grp["p_retain_group"]["value"])
        notes.append(f"{gm}: {cap[gm] // gbytes[gm]} groups of {gbytes[gm]} B; each group beyond the first "
                     f"{g_act[gm] * 1e3:.3f} mW active, {g_ret[gm] * 1e6:.1f} uW retained")
    mgate = _mem_gate(cm, conv, res, notes)
    ovh, cold = cm.step_overheads()
    if cold is not None:
        notes.append(f"per-step dispatch {ovh * 1e6:.1f} us added to every variant's CPU time, plus the MRAM cold start "
                     f"{cold[0]:.0f} + {cold[1]:.3f} x weight bytes cycles for CPU kernels with weights (cpu.cold_start)")
    elif ovh:
        notes.append(f"per-step dispatch overhead {ovh * 1e6:.1f} us added to every variant's CPU time")
    if cm.gpu_list_op_energy(36.0) is not None:
        notes.append("GPU conv lists: energy per MAC blit above idle by plane size (gpu_conv_list) over "
                     "p_gpu_idle_v4; LUT lists per pixel")
    if cm.pw_power({"h": 0, "w": 0, "ci": 1, "co": 0}) is not None:
        notes.append("CMSIS pointwise power by shape (cpu_pw_a2): measured shapes, else log2(ci) "
                     "interpolation held at the measured ends")
    gate_lv = ()
    gg = me.get("gpu_gate") or {}
    if gg.get("levels"):                      # several gate depths (RA8P1): planner picks one per gap
        from ..plan.model import GateLevel
        gate_lv = tuple(GateLevel(int(k), float(v["planner"]["wake_s"]), float(v["planner"]["gate_s"]),
                                  float(v["planner"]["wake_cost"]), float(v["planner"]["gate_cost"]),
                                  float(v["planner"]["p_gated"])) for k, v in sorted(gg["levels"].items(),
                                                                                    key=lambda kv: int(kv[0])))
        notes.append("GPU gate levels " + ", ".join(f"{L.level}: pair {(L.wake_s + L.gate_s) * 1e3:.3f} ms, gated +"
                                                    f"{L.p_gated * 1e3:.3f} mW" for L in gate_lv) +
                     " (level per gated interval, gfxc.plan.gating; base = deepest)")
    wait_lv, idle_st, wait_awake = (), (), 0.0
    lp = me.get("low_power") or {}
    if lp:                                    # runtime low-power states (RA8P1): planner picks per step / gap
        from ..plan.model import IdleState, WaitLevel
        aw = lp.get("cpu_awake_per_wait") or {}     # busy-only CPU-awake seconds per sleeping wait
        aw_lv = {int(k): float(v) for k, v in (aw.get("levels") or {}).items()}
        wait_lv = tuple(WaitLevel(int(w["level"]), float(w["dp"]), float(w["t_wake"]), float(w["e_wake"]),
                                  aw_lv.get(int(w["level"]), 0.0))
                        for w in lp.get("wait_levels", []))
        wait_awake = float(aw.get("base_s", 0.0))
        idle_st = tuple(IdleState(int(d["state"]), str(d["name"]), float(d["p"]), float(d["t_s"]), float(d["e_s"]),
                                  bool(d.get("gpu_off", False)), float(d.get("t_margin_s", 0.0)),
                                  float(d.get("lead_s", 0.0)))
                        for d in lp.get("idle_states", []) if d["name"] != "sstby" or sstby_enabled())
        notes.append("low-power states: list waits " + ", ".join(
            f"level {w.level} {w.dp * 1e3:+.2f} mW, wake {w.t_wake * 1e6:.1f} us / {w.e_wake * 1e6:.2f} uJ"
            for w in wait_lv) + "; between frames " + (", ".join(
                f"{d.name} {d.p * 1e3:.2f} mW, transition {d.t_s * 1e6:.0f} us / {d.e_s * 1e6:.2f} uJ"
                for d in idle_st) or "Sleep only") + " (per GPU step / per gap, gfxc.plan.lowpower)")
    sr = getattr(cm, "sleep_runtime", None)
    sleep_kw = {}
    if sr:                                    # (STM32N6 sleep runtime, sleep_model)
        sleep_kw = {"margin_frame_relative": bool(sr.get("margin_frame_relative")),
                    "p_sleep_unc": float(sr.get("p_sleep_unc_w") or 0.0)}
        notes.append(f"sleep runtime (GFX_N6_SLEEP=1 images): engine waits and frame gaps in Sleep at "
                     f"{pick['p_cpu_sleep'] * 1e3:.3f} mW (LPEN {sr.get('lpen')}, +-{sleep_kw['p_sleep_unc'] * 1e3:.2f}"
                     f" mW), WFI wake {float(sr.get('wait_awake_cycles') or 0):.0f} CPU cycles per wait not charged "
                     f"(< 0.1 us); cost-model margin "
                     f"priced above the floor at a frame period")
    return BoardModel(p_cpu_active=pick["p_cpu_active"], p_cpu_sleep=pick["p_cpu_sleep"], gate_levels=gate_lv,
                      wait_levels=wait_lv, idle_states=idle_st, wait_awake_s=wait_awake,
                      p_gpu_busy=pick["p_gpu_busy"], p_gpu_idle=pick["p_gpu_idle"],
                      gpu_wake_cost=pick["gpu_wake_cost"], gpu_gate_cost=pick["gpu_gate_cost"],
                      p_cpu_wait=pick.get("p_cpu_wait"), gpu_wake_s=pick["gpu_wake_s"], gpu_gate_s=pick["gpu_gate_s"],
                      p_gpu_idle_cg_cpu_ds=pick.get("p_gpu_idle_cg_cpu_ds"), p_mem_active=mem_active,
                      p_mem_access=mem_access, p_mem_retain=mem_retain, conversions=conv, f_cpu_hz=cm.f_cpu,
                      f_gpu_hz=cm.f_gpu, mem_capacity=cap, mem_group_bytes=gbytes, p_mem_group_active=g_act,
                      p_mem_group_retain=g_ret, mem_reserved=res, mem_align=ALIGN,
                      p_gpu_idle_cpu_busy=idle_busy, p_mem_gpu_idle_cpu_busy=idle_int,
                      engine_wait=engine_wait(cm), mem_gate=mgate, engine_set=n6_set, **sleep_kw)


def _mem_gate(cm: CostModel, conv: dict, res: dict, notes: list) -> dict:
    """per-step power gating of the engine memory (energy profile mem_gate, Apollo4 SSRAM): MemGate per
    memory, with the restore rate / power of the named conversion and the engine heap moved to heap_memory (default
    heap from the descriptor's engine_heap_bytes; fixed heap bytes = NemaGFX pool + ring buffer x margin + slack +
    alignment, gfxc.codegen.alloc.nema_vmem). Env GFXC_MEM_GATE=0: none."""
    from ..plan.model import MemGate
    from . import alloc as A
    if os.environ.get("GFXC_MEM_GATE", "1").strip().lower() in ("0", "off", "false", "no", ""):
        return {}
    out = {}
    for mm, d in (cm.energy.get("mem_gate") or {}).items():
        v = lambda k, dflt=None: (d.get(k) or {}).get("value", dflt) if isinstance(d.get(k), dict) else d.get(k, dflt)
        rc = conv.get(v("restore_like")) if v("restore_like") else None
        dflt = int(cm.desc.value(f"memory.{mm}.engine_heap_bytes", 0) or 0) if cm.desc is not None else 0
        fixed = int(math.ceil((A.TSI_POOL + A.tsi_block(A.NEMA_RING)) * A.NEMA_HEAP_MARGIN)) + A.NEMA_HEAP_SLACK + \
            A.NEMA_VMEM_ALIGN - 1
        # measured restore rate / power when given, else the named conversion's
        rate = v("restore_s_per_byte")
        rate = float(rate) if rate is not None else (float(rc.cpu_s_per_byte) if rc is not None else 0.0)
        pres = v("p_restore")
        pres = float(pres) if pres is not None else (rc.p_cpu if rc is not None else None)
        pup = v("p_up_restore")
        g = MemGate(t_on_s=float(v("t_on_s")), t_off_s=float(v("t_off_s")), e_cycle_J=float(v("e_cycle_J")),
                    e_cycle_group_J=float(v("e_cycle_group_J", 0.0)), p_wfi_delta=float(v("p_wfi_delta", 0.0)),
                    restore_s_per_byte=rate, p_restore=pres,
                    restore_fixed_bytes=int(v("restore_fixed_bytes", 0)), heap_memory=v("heap_memory"),
                    heap_default_bytes=dflt if v("heap_memory") else 0,
                    heap_fixed_bytes=fixed if v("heap_memory") else 0,
                    t_up_maint_s=float(v("t_up_maint_s", 0.0)), t_down_maint_s=float(v("t_down_maint_s", 0.0)),
                    t_up_restore_s=float(v("t_up_restore_s", 0.0)),
                    p_up_restore=float(pup) if pup is not None else None)
        out[mm] = g
        src = "measured" if v("restore_s_per_byte") is not None else v("restore_like")
        notes.append(f"{mm} per-step power: up {g.t_on_s * 1e6:.2f} us + down {g.t_off_s * 1e6:.2f} us, "
                     f"cache maintenance {g.t_up_maint_s * 1e6:.2f} + {g.t_down_maint_s * 1e6:.2f} us, "
                     f"{g.e_cycle_J * 1e9:.1f} nJ per cycle (+{g.e_cycle_group_J * 1e9:.1f} nJ per further group), "
                     f"WFI {g.p_wfi_delta * 1e3:+.3f} mW; restore {g.restore_s_per_byte * cm.f_cpu:.3f} cycles/B "
                     f"({src}), {g.up_fixed_s * 1e6:.1f} us per power-up of an engine plan; engine heap in "
                     f"{g.heap_memory} ({g.heap_fixed_bytes} B fixed + lists)")
    return out


def _copy_class(cm: CostModel, a: str, c: str) -> str:
    """cpu_class key of a memory copy a -> c: memcpy_<a>_<c>; ESP32-P4 names its classes by the real memory
    (l2 / ps): the planner's psram memory is the CPU arena, internal RAM unless the compile moved it to PSRAM
    (cpu_arena_psram), like its CPU rows (cpu_mem_rows)."""
    real = (cm.cfg.get("copy_class_mem") or {})
    if not real:
        return f"memcpy_{a}_{c}"
    ps = getattr(cm, "cpu_arena_psram", False)
    nm = lambda x: "ps" if x == "psram" and ps else real.get(x, x)
    return f"memcpy_{nm(a)}_{nm(c)}"


def engine_wait(cm: CostModel) -> str:
    """How the CPU waits for the engine: board descriptor engine.wait (irq | poll), overridden by
    cm.engine_wait_override (CLI --engine-wait); irq when the descriptor does not say."""
    ov = getattr(cm, "engine_wait_override", None)
    if ov:
        return ov
    v = cm.desc.value("engine.wait") if cm.desc is not None and hasattr(cm.desc, "value") else None
    return str(v) if v else "irq"


def _list_heap(lb, nl: int) -> int:
    """graphics-heap bytes of a variant's command lists (lb recorded bytes over nl lists) in a gated plan's
    TCM heap, as nema_vmem sizes it (chunked lists x NEMA_HEAP_MARGIN); 0 without lists."""
    from . import alloc as A
    if not lb:
        return 0
    return int(math.ceil(nl * A.nema_list_heap(float(lb) / nl) * A.NEMA_HEAP_MARGIN))


def build_problem(cm: CostModel, steps: list[StepInfo], g, batch: int, frame_period_s: float | None) -> Problem:
    """Planner problem. I/O placement: every graph input arrives in the first CPU memory (input_memory, one for all
    inputs; the planner charges the copy into a source step placed elsewhere), outputs stay where their producers
    put them (output_memory None; run() copies each graph output to the caller). Bytes are tensor bytes (float32
    graph inputs / outputs count 4 per element)."""
    from .emit import nbytes
    idx = {s.out: s.index for s in steps}
    edges = []
    for s in steps:
        for n in s.ins:
            if n in idx:
                edges.append((idx[n], s.index, nbytes(g, n) * batch))
    gm = cm.cfg["gpu_mem"]
    # a secondary engine unit's op pool is a static array in the CPU memory GFX_CPU_MEM maps to (DMA2D on the STM32N6:
    # DTCM), sized by the board build to the plan's recorded ops: each unit variant holds its ops' share there all
    # frame (Variant.static_elsewhere; the uncounted 256-op pool overflowed DTCM)
    pool_mem = next((mm for mm in cm.cfg["cpu_mems"] if mm != gm), None)
    psteps = []
    for s in steps:
        vs = []
        for v in s.variants:
            per = v.cost["mem"]
            first = next(iter(per.values()))
            from .emit import UNIT_RUNTIME, n_lists, pool_bytes, unit_step_ops
            se = ()
            if v.unit is not None and pool_mem is not None:
                su, bv0 = unit_step(s, v.name)
                n_u = unit_step_ops(su, bv0, g, batch)
                # every recording step has >= 1 op, so the per-step charges bound the image's pool (pool_bytes,
                # >= 1 op); silu_fused records nothing and emits no unit code
                pb = pool_bytes(n_u, UNIT_RUNTIME[su.unit_engine]["pool_op_bytes"]) \
                    if n_u and su.unit_engine in UNIT_RUNTIME else 0
                se = ((pool_mem, pb),) if pb else ()
            nl = n_lists(*unit_step(s, v.name)) if v.impl not in ("cpu", "none") else 1
            bv, uu = split_unit(v.name)            # L1: a unit variant's twins / value twins stay in its unit
            mc = tuple((m, MemCost(c["cpu_s"], c["gpu_s"], c["pre_s"], c["post_s"], int(c.get("static_bytes", 0)),
                                   c.get("p_access"), int(c.get("work_bytes", 0)), bool(c.get("est", False)),
                                   float(c.get("est_err_s", 0.0)), c.get("segments"),
                                   int(round(c.get("list_bytes", 0) or 0)), _list_heap(c.get("list_bytes"), nl),
                                   float(c.get("e_unc_J", 0.0))))
                       for m, c in per.items())
            vs.append(Variant(name=v.name, engine=v.engine, cpu_busy_s=first["cpu_s"], gpu_busy_s=first["gpu_s"],
                              layout_in=v.layout_in, layout_out=v.layout_out, memory=next(iter(per)), exact=v.exact,
                              err_est=v.err_est, static_bytes=int(first.get("static_bytes", 0)),
                              work_bytes=int(first.get("work_bytes", 0)),
                              cpu_pre_s=first["pre_s"], cpu_post_s=first["post_s"],
                              p_gpu_busy=v.cost.get("p_gpu_busy"), p_cpu_active=v.cost.get("p_cpu_active"),
                              p_access=first.get("p_access"),
                              extra_memories=((gm if v.unit is None else cm.unit(v.unit).cfg["gpu_mem"]),)
                              if v.impl not in ("cpu", "none") else (), mem_costs=mc,
                              refines=unit_variant(base_variant(bv), uu) if is_g1(bv) else None,
                              estimated=bool(first.get("est", False)),
                              est_err_s=float(first.get("est_err_s", 0.0)),
                              # gpu_rows / gpu_nband: the bands run gpu's engine operations per pixel (
                              #)
                              values_of=(unit_variant("gpu" + G1 if is_g1(bv) else "gpu", uu)
                                         if base_variant(bv) in ("gpu_rows", "gpu_nband") else None),
                              segments=tuple(first.get("segments") or ()),
                              producer_adj=tuple(v.cost.get("producer_adj", ())),
                              list_bytes=int(round(first.get("list_bytes", 0) or 0)),
                              list_heap_bytes=_list_heap(first.get("list_bytes"), nl),
                              e_unc_J=float(first.get("e_unc_J", 0.0)), static_elsewhere=se))
        nb = sum(nbytes(g, n) for n in s.ins) * batch
        psteps.append(Step(f"s{s.index}_{s.op.type.lower()}", tuple(vs), nb, nbytes(g, s.out) * batch))
    chain = sorted((j, i) for j, i, _ in edges) == [(i - 1, i) for i in range(1, len(steps))]
    # chain form (edges None) sizes edge i-1 -> i by the consumer's in_bytes (all its inputs): keep the explicit
    # edges when a step also reads a graph input (e.g. MUL(x, LOGISTIC(x)) on the model input), else the planner
    # counts that input twice (residency over-count vs the emitted buffers)
    if chain and any(nb != psteps[i].in_bytes for _, i, nb in edges):
        chain = False
    # graph inputs (capacity): each held in the input memory from step 0 to its last reader (emit: point 0 .. last read)
    gin = tuple((nbytes(g, n) * batch, tuple(s.index for s in steps if n in s.ins)) for n in g.inputs)
    # follow-up: run() copies an input that is not also an output straight into its readers' memory when they
    # all sit in one other memory (emit.direct_inputs): the planner then charges no run_io copy for it (io_direct)
    io_direct = tuple(n not in g.outputs for n, (b, r) in zip(g.inputs, gin) if r)
    gin = tuple((b, r) for b, r in gin if r)
    bm = cpu_scratch_reserved(cm, board_model(cm), steps, g)
    in_mem = input_memory(cm, bm, sum(aligned(b) for b, _ in gin))
    io = run_io(cm, bm, sum(nbytes(g, n) for n in g.inputs) * batch, sum(nbytes(g, n) for n in g.outputs) * batch,
                in_mem)
    return Problem(tuple(psteps), bm, frame_period_s, input_layout="nhwc",
                   input_memory=in_mem, output_layout="nhwc",
                   output_memory=None, edges=None if chain else tuple(edges), graph_inputs=gin,
                   min_gain=min_gain(cm), margin=margin_mode(cm), io_direct=io_direct, **io).validate()


IO_MEM_ALIASES = ("sram",)   # --io-mem sram: the board's fastest on-chip data RAM (cpu_mems[0], the default)


def io_memory(cm: CostModel) -> str:
    """memory of the caller's input / output buffers that run(in, out) copies from / to: cm.io_mem (compile
    io_mem, CLI --io-mem, env GFXC_IO_MEM), default the board's fastest on-chip data RAM (cpu_mems[0])."""
    m = getattr(cm, "io_mem", None) or os.environ.get("GFXC_IO_MEM") or None
    return cm.cfg["cpu_mems"][0] if m in (None, "", *IO_MEM_ALIASES) else m


def io_copy(cm: CostModel, bm: BoardModel, src: str, dst: str, nbytes: int) -> tuple[float, float]:
    """(seconds, CPU watts) of one memcpy of nbytes from src to dst as run() makes it: the table's direction row
    (memcpy into dst from src_memory src), else the board's measured copy conversion mem:src->dst, else for src == dst
    the memory's memcpy row; power = the measured copy class (cpu_class memcpy_<src>_<dst>) where the profile has it,
    else p_cpu_active."""
    if nbytes <= 0:
        return 0.0, bm.p_cpu_active
    cls = (cm.measured.get("board_model", {}).get("cpu_class", {}) or {}).get(_copy_class(cm, src, dst), {})
    p = float(cls["p_w_ssram_off"]) if "p_w_ssram_off" in cls else bm.p_cpu_active
    if src != dst and cm.elt_row("copy", "memcpy", dst, src=src) is not None:
        return cm.cpu_elementwise("copy", "memcpy", nbytes, dst, src=src) / cm.f_cpu, p
    cv = bm.conversions.get(f"mem:{src}->{dst}") if src != dst else None
    if cv is not None:
        return cv.seconds(nbytes), (cv.p_cpu if cv.p_cpu is not None else p)
    if src == dst and cm.elt_row("copy", "memcpy", dst) is not None:
        return cm.cpu_elementwise("copy", "memcpy", nbytes, dst) / cm.f_cpu, p
    raise CompileError(f"run_io: no memcpy cost from {src} to {dst} on {cm.board} (--io-mem {src}: the cost table "
                       f"has no such row)")


def run_io(cm: CostModel, bm: BoardModel, in_bytes: int, out_bytes: int, in_mem: str) -> dict:
    """run_io: the copies run(in, out) makes every frame (emit: memcpy of the caller's input into input_memory
    before step 0, memcpy of the result into the caller's buffer after the last step), as Problem io_* terms. The
    output is priced from input_memory (the result's home is plan-dependent; outputs are small next to inputs except
    for detection heads, which stay in the same internal RAM)."""
    io = io_memory(cm)
    # a read-only caller memory (flash: constant inputs) holds no output: the result goes to the default RAM
    out = io if io in cm.cfg["cpu_mems"] + [cm.cfg["gpu_mem"]] else cm.cfg["cpu_mems"][0]
    t_in, p_in = io_copy(cm, bm, io, in_mem, in_bytes)
    t_out, p_out = io_copy(cm, bm, in_mem, out, out_bytes)
    nt = (f"run_io: input copy {in_bytes} B {io} -> {in_mem} {t_in * 1e3:.4f} ms, output copy {out_bytes} B {in_mem} "
          f"-> {out} {t_out * 1e3:.4f} ms (charged every frame)")
    if nt not in cm.notes:
        cm.notes.append(nt)
    return {"io_in_s": t_in, "io_in_e": t_in * p_in, "io_out_s": t_out, "io_out_e": t_out * p_out}


MIN_GAIN_FALLBACK = 0.02     # margin when the cost table has no leave-one-out record of its fallback


def table_margin(cm: CostModel) -> tuple[float, str]:
    """The cost model's error on CPU kernel shapes without a measured row: the table's leave-one-out record of its
    fallback (cpu.kernel_fallback, per op kind the chosen method's mean |ln(pred / meas)| over n rows),
    averaged over all rows; else MIN_GAIN_FALLBACK. -> (fraction, source)."""
    fb = (cm.table.get("cpu") or {}).get("kernel_fallback") or {}
    num = den = 0.0
    for op, e in fb.items():
        if not isinstance(e, dict) or "loo_mean_abs_log_err" not in e:
            continue
        m = e.get("method", "mac")          # the window-feature variant's own record (<method>_window)
        m = f"{m}_window" if fallback_window(cm.table, op) and m in ("fit", "ratio") else m
        err = e["loo_mean_abs_log_err"].get(m)
        n = float(e.get("n", 0))
        if err is not None and n > 0:
            num += float(err) * n
            den += n
    if den:
        return num / den, (f"mean leave-one-out error of the CPU kernel fallback in "
                           f"{getattr(cm, 'table_name', 'the cost table')} ({int(den)} rows)")
    return MIN_GAIN_FALLBACK, "default (the cost table has no leave-one-out record)"


MARGIN_MODES = ("kind", "table")


def margin_mode(cm: CostModel) -> str:
    """Problem.margin (F4): "fixed" when a minimum gain is given (cm.min_gain_override / GFXC_MIN_GAIN, a
    percentage), else env GFXC_MARGIN: "kind" (default: each estimated part's own kind error, CPU kernels and engine
    stages, propagated to the plan) or "table" (one table-mean fraction, CPU kernels only)."""
    import os
    ov = getattr(cm, "min_gain_override", None)
    if ov is None:
        ov = os.environ.get("GFXC_MIN_GAIN") or None
    if ov is not None and str(ov) != "auto":
        return "fixed"
    mode = os.environ.get("GFXC_MARGIN", "kind")
    if mode not in MARGIN_MODES:
        raise ValueError(f"GFXC_MARGIN must be one of {MARGIN_MODES}, not {mode!r}")
    return mode


def min_gain(cm: CostModel) -> float:
    """Problem.min_gain: cm.min_gain_override (CLI --min-gain, env GFXC_MIN_GAIN: a percentage, or 'auto'), else
    table_margin(cm)."""
    import os
    ov = getattr(cm, "min_gain_override", None)
    if ov is None:
        ov = os.environ.get("GFXC_MIN_GAIN") or None
    if ov is not None and str(ov) != "auto":
        return float(ov) / 100.0
    return table_margin(cm)[0]


def cpu_scratch_bytes(cm: CostModel, steps: list[StepInfo], g) -> int:
    """Bytes of the CMSIS-NN scratch buffer the generated code links for this model on this board (gfxc_steps.h
    GFXC_CPU_SCRATCH for the board core's CMSIS-NN build; the largest build when the core is unknown)."""
    from . import cmsis_scratch as S
    arch = S.board_arch(cm.desc.value("cpu.core") if cm.desc is not None else None)
    return max(S.model_scratch(steps, g, a)[0] for a in ((arch,) if arch else S.ARCHS))


def cpu_scratch_reserved(cm: CostModel, bm: BoardModel, steps: list[StepInfo], g) -> BoardModel:
    """reserved bytes + the model's CMSIS-NN scratch in the CPU memory GFX_CPU_MEM maps to (the first CPU
    memory that is not the engine memory): runtime/src/gfx_cpu_nn.c gfx_scratch, sized by gfxc_steps.h.
    The descriptors' reserved_bytes exclude it."""
    import dataclasses
    m = next(mm for mm in cm.cfg["cpu_mems"] if mm != cm.cfg["gpu_mem"])
    if m not in bm.mem_capacity:
        return bm
    res = dict(bm.mem_reserved)
    res[m] = res.get(m, 0) + cpu_scratch_bytes(cm, steps, g)
    if cm.cfg.get("cpu_mem_rows") and cm.cfg.get("cpu_scratch_bytes"):
        # esp32p4: the ESP-NN layer's static scratch (runtime/espnn/gfx_espnn.c) is internal RAM next to the
        # engine arena; the descriptor's reserved bytes exclude it (arenas planned without it did not fit)
        gm = cm.cfg["gpu_mem"]
        res[gm] = res.get(gm, 0) + cm.cfg["cpu_scratch_bytes"]
    return dataclasses.replace(bm, mem_reserved=res)


def input_memory(cm: CostModel, bm: BoardModel, in_bytes: int) -> str:
    """Memory the graph inputs arrive in: the first CPU memory (fastest, e.g. TCM) that can hold them next to its
    reserved bytes; the planner then charges copies to steps placed elsewhere. mcunet_person_det's 245,760 B float
    input does not fit the RA8P1's 128 KB DTCM, so there it arrives in SRAM."""
    for m in cm.cfg["cpu_mems"]:
        if m not in bm.mem_capacity or in_bytes + bm.mem_reserved.get(m, 0) <= bm.mem_capacity[m]:
            return m
    return cm.cfg["cpu_mems"][0]                   # nothing holds them: the planner reports the capacity violation
