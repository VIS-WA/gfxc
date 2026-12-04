"""C emitter (plain C, all variants + whole-model plans, no firmware switching).

Output directory:
  gfxc_model.h            plan API (gfxc_plan_t: init = record lists at boot, run = one frame of GFXC_BATCH inputs;
                          several graph inputs / outputs are packed per sample, GFXC_IN<k>_OFF / GFXC_OUT<k>_OFF)
  gfxc_tables.[ch]        shared constants: CPU weights/requant (CMSIS-NN layout), LUT byte tables, and for every
                          GPU-capable step its engine-native coefficient table (gfx_tap_t), bias and gmul (gfx_conv_t)
  gfxc_steps.[ch]         every step's CPU variant (CMSIS-NN / table kernels)
  plan_<name>.c           one translation unit per plan: buffers placed per the plan's memories, boot-time list
                          recording, per-frame replay, GPU power on / gate per step, WFI waits
  gfxc_plans.c            table of all plans (host test driver); board images link one plan TU only
  host/main.c, board/<b>/ host test driver; board entry points + Makefiles for cross builds

Symbol prefix (apply_prefix): every global symbol and model macro of one compiled model carries the model's prefix
(<p>_plan_energy, <p>_s3_w, <P>_BATCH, ...), so several models link into one firmware. gfxc_model.h also maps the
generic names (gfxc_plan_energy, GFXC_BATCH, ...) to them for code that uses one model; define GFXC_NO_ALIASES
before including two models' headers in one file. The plan ABI (gfxc_plan_t, gfxc_buf_t, gfxc_mem_config,
gfxc_step_mark) is shared by all models.
"""
from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass

import numpy as np

from ..ir import NP_DTYPE, Graph
from . import alloc as A
from .lower import CCONV_WEIGHTS, N_INPUT_KINDS, TWO_INPUT_KINDS, CompileError, ConvLowering, StepInfo, base_variant, is_g1, pad_view, rgba_view
from .simexec import l8_shape

MEM_ATTR = {"gpu": "GFX_GPU_MEM", "cpu": "GFX_CPU_MEM"}
CONV_ACC_RE = re.compile(r"g\d+_acc\d*")      # conv accumulator buffers (plan_buffers), accumulator arena


def cname(s: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in s)


# ---------------------------------------------------------------- per-model symbol prefix
# model-specific global symbols and macros (everything else named gfxc_ / GFXC_ is the shared plan ABI or a file name)
_SYM_RE = re.compile(r"\bgfxc_(?=s\d+_|plan_(?!t\b)|plans\b(?!\.)|nplans\b|arena_(?:gpu|cpu|acc)\b|const_(?:init|got|bytes|want)\b)")
_MACRO_RE = re.compile(r"\bGFXC_(?=(?:BOARD|RULE|BATCH|IN_BYTES|OUT_BYTES|N_INS|N_OUTS|IN\d+_OFF|IN\d+_BYTES|"
                       r"OUT\d+_OFF|OUT\d+_BYTES|NSTEPS|MAX_LISTS|ARENA_GPU|ARENA_CPU|ARENA_ACC|ACC_ADDR|ACC_PINNED|MODEL_H|TABLES_H|"
                       r"STEPS_H|CONST_N|"
                       r"ENGINE_HEAP_\w+|CL_OP_BYTES|PPA_POOL_OPS)\b)")
_PREFIX_OK = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


def default_prefix(model_name: str) -> str:
    """C identifier prefix from a model name: 'mlperf_tiny_kws_dscnn.tflite' -> 'mlperf_tiny_kws_dscnn'."""
    n = re.sub(r"\.tflite\Z", "", str(model_name).rsplit("/", 1)[-1], flags=re.I)
    n = re.sub(r"[^A-Za-z0-9]+", "_", n).strip("_").lower() or "model"
    return f"m_{n}" if n[0].isdigit() else n


def check_prefix(prefix: str) -> str:
    """The prefix if usable, else ValueError: a C identifier, not the runtime's gfx_ namespace."""
    if not _PREFIX_OK.match(prefix or ""):
        raise ValueError(f"symbol prefix {prefix!r} is not a C identifier (letters, digits, _; not starting with a "
                         "digit)")
    if prefix.lower() == "gfx" or prefix.lower().startswith("gfx_"):
        raise ValueError(f"symbol prefix {prefix!r} collides with the runtime's gfx_ names")
    return prefix


def apply_prefix(files: dict[str, str], prefix: str) -> dict[str, str]:
    """Rename one model's global symbols to <prefix>_... and its macros to <PREFIX>_... in every generated C file, and
    append the generic-name aliases to gfxc_model.h. prefix 'gfxc' leaves the files as they are."""
    check_prefix(prefix)
    if prefix == "gfxc":
        return files
    P = prefix.upper()
    h0 = files["gfxc_model.h"]
    macros = sorted({m for m in re.findall(r"#define (GFXC_\w+)", h0) if _MACRO_RE.match(m)} - {"GFXC_MODEL_H"})
    syms = sorted(set(re.findall(r"\b(gfxc_plan_(?!t\b)\w+|gfxc_n?plans|gfxc_arena_(?:gpu|cpu|acc))\b", h0)))
    out = {}
    for k, t in files.items():
        if k.endswith((".c", ".h")):
            t = _MACRO_RE.sub(f"{P}_", _SYM_RE.sub(f"{prefix}_", t))
        out[k] = t
    alias = ["", f"// generic names -> this model's ({prefix}) for code that uses one model. To use several models in",
             "// one file, define GFXC_NO_ALIASES before including their headers and use the prefixed names.",
             "#ifndef GFXC_NO_ALIASES", "#ifdef GFXC_ALIASED_MODEL",
             '#error "two gfxc models\' headers in one file: define GFXC_NO_ALIASES and use the prefixed names"',
             "#endif", f'#define GFXC_ALIASED_MODEL "{prefix}"']
    alias += [f"#define {m} {P}_{m[5:]}" for m in macros]
    alias += [f"#define {s_} {prefix}_{s_[5:]}" for s_ in syms]
    alias += ["#endif"]
    h = out["gfxc_model.h"].rstrip("\n")
    assert h.endswith("#endif")
    out["gfxc_model.h"] = h[:-len("#endif")] + "\n".join(alias) + "\n#endif\n"
    return out


def nbytes(g: Graph, n: str) -> int:
    """Bytes of one sample of tensor n (float32 graph inputs/outputs are 4 bytes per element)."""
    t = g.t(n)
    return t.size * np.dtype(NP_DTYPE[t.dtype]).itemsize


def io_layout(g: Graph, names: list[str]) -> list[tuple[str, int, int]]:
    """Packed I/O of the plan API: per sample, the tensors back to back in graph order -> [(name, offset, bytes)]."""
    out, off = [], 0
    for n in names:
        out.append((n, off, nbytes(g, n)))
        off += nbytes(g, n)
    return out


def f32_literal(v: float) -> str:
    """Exact C float literal (hex) of v rounded to float32."""
    return float(np.float32(v)).hex() + "f"


# value range of the C integer types the generated tables use (M27: a constant outside its field's range would
# be silently truncated by the C compiler, so the emitter refuses it)
CRANGE = {"int8_t": (-128, 127), "uint8_t": (0, 255), "int16_t": (-32768, 32767), "uint16_t": (0, 65535),
          "int32_t": (-(1 << 31), (1 << 31) - 1), "uint32_t": (0, (1 << 32) - 1)}


def check_range(ctype: str, vals, what: str) -> None:
    """Raise CompileError when an integer constant does not fit its C type (CRANGE; other types are not checked)."""
    if ctype not in CRANGE:
        return
    v = np.asarray(vals).reshape(-1)
    if v.size == 0:
        return
    lo, hi = CRANGE[ctype]
    mn, mx = int(v.min()), int(v.max())
    if mn < lo or mx > hi:
        from .lower import CompileError
        raise CompileError(f"{what}: constant {mn if mn < lo else mx} outside {ctype} [{lo}, {hi}]")


def check_fields(struct: str, fields: dict) -> None:
    """fields: name -> (ctype, value) of one generated struct initializer (check_range on each)."""
    for k, (t, v) in fields.items():
        check_range(t, v, f"{struct}.{k}")


def carr(ctype: str, name: str, vals, per: int = 16, static: bool = False, attr: str = "", const: bool = True) -> str:
    v = np.asarray(vals).reshape(-1)
    if v.dtype.kind in "iub":
        check_range(ctype, v, name)
    suf = "u" if ctype.startswith("uint32") else ""
    items = [f"{int(x)}{suf}" for x in v.tolist()] or ["0"]
    rows = [", ".join(items[i:i + per]) for i in range(0, len(items), per)]
    st = "static " if static else ""
    cq = "const " if const else ""
    return f"{st}{cq}{ctype} {name}[{len(items)}]{(' ' + attr) if attr else ''} = {{\n  " + ",\n  ".join(rows) + "\n};"


# placement label -> gfx_const_alloc memory (1: first choice, falls back to 2; 2: only 2): ESP32-P4 internal RAM /
# PSRAM, RA8P1 DTCM / SRAM (runtime/dave gfx_const_alloc)
CONST_WANT = {"iram": 1, "psram": 2, "dtcm": 1, "sram": 2}

CONST_PLACE_C = """// constant placement: a placed op's tables (weights, bias, requant) live in flash (<name>_src)
// and are reached through pointers. gfxc_const_init() (called first by every plan's init) first lets the runtime take
// its own heap buffers (gfx_reserve: the PPA descriptor pool), then copies each placed op, largest first, into the
// memory the compiler chose: memory 1 (ESP32-P4 internal RAM, RA8P1 DTCM) if the allocation succeeds, else memory 2
// (PSRAM / SRAM), else the op stays in flash (never an error). gfxc_const_got[] / gfxc_const_bytes[] report what init
// got (0 flash, 1 memory 1, 2 memory 2).
#ifdef GFX_HAS_CONST_ALLOC           // the backend's hooks (gfx_hal.h)
#define GFXC_RESERVE_() gfx_reserve()
#define GFXC_ALLOC_(n, mem) gfx_const_alloc(n, mem)
#else                                // backends without them (host emulation): plain heap, no reserve; file-local,
#include <stdlib.h>                  // so several models link into one program
#define GFXC_RESERVE_() 0
#define GFXC_ALLOC_(n, mem) malloc(n)
#endif"""


@dataclass
class PlanSpec:
    name: str
    choices: list[str]                 # variant name per step
    rows: list[dict]                   # planner rows: gpu on/gated, wake_before, gate_after
    between_on: bool
    metrics: dict
    objectives: list[str]
    copies: list = None                # planner copies (before_step, from_step, from, to, bytes)
    powered: list = None               # memories_powered / memories_retained (plan_to_dict)
    retained: list = None
    planner_mem: dict = None           # alloc.planner_peaks: the planner's resident bytes per step and memory
    gate_levels: dict = None           # plan_to_dict gate_levels (boards with several gate depths): start / between
    idle_state: int = 0                # plan_to_dict idle_state: CPU state between frames (boards with low-power states)
    wake_lead_s: float = 0.0           # the frame timer must fire this early (Software Standby wake + margin), else 0
    mem_gate: dict = None              # plan_to_dict mem_gate: {memory: {on per phase, groups, ...}} (gated plan)
    wait: str = "poll"                 #"wfi" = costed for the STM32N6 sleep runtime (GFX_N6_SLEEP=1 build)


# ================================================================ secondary engine units (L1,)
# A unit's variant <b>@<u> in a plan runs the code of base variant b, generated from the unit's own step
# (StepInfo.units[u]) exactly as for a board whose primary engine is that unit, with its tables named unit_sym(i, u)
# and the runtime calls renamed to the unit's second backend (rename_symbols of the engine's runtime: gfx_lut ->
# gfx_d2d_lut, ...), so both backends link into one image (runtime/include/gfx_d2d.h). Plan-level code (init, the
# shared engine power state L1: every wake / gate powers all engines the plan uses, list pools) adds the unit's
# counterparts only when a plan uses the unit: one-engine boards never reach this code.
# Per engine: rename prefix, API header, the runtime's symbol list, the op-pool macro and its default (the plan
# refuses to build when its unit lists need more), the host twin (sources, flag, defer hook) and the board sources.
# pool_op_bytes: bytes of one pool op on the board (static array in the CPU memory GFX_CPU_MEM, aligned 32): the board
# build sizes the pool to the plan's ops (gfxc_model.h GFXC_<TAG>_POOL_OPS_<plan>, the Makefile's -D<max_ops macro>)
# and the planner / image-fit checks count it in that memory (cost.build_problem static_elsewhere,
# pipeline.unit_pool_bytes). DMA2D: runtime/dma2d/gfx_dma2d.c d2d_op_t, 13 words + a CLUT pointer (its static assert).
UNIT_RUNTIME = {
    "dma2d": dict(prefix="gfx_d2d_", header="gfx_d2d.h", symbols="dma2d/rename_symbols.txt", tag="DMA2D",
                  max_ops=("GFX_D2D_MAX_OPS", 256), pool_op_bytes=56,
                  host_src=("dma2d/gfx_host_d2d.c", "dma2d/gfx_layers_d2d.c"),
                  host_flags=("-DGFX_D2D_HOST",), host_defer="gfx_d2d_host_set_defer",
                  host_stats="gfx_d2d_host_stats", host_reset="gfx_d2d_host_reset_stats", board_src=("dma2d/gfx_dma2d.c", "dma2d/gfx_layers_d2d.c")),
}


def unit_sym(index: int, unit: str) -> str:
    """Table / symbol prefix of step `index` as lowered for secondary unit `unit` (the primary's is gfxc_s<i>)."""
    return f"gfxc_s{index}_{cname(unit)}"


def lerp_list(unit: str | None) -> str:
    """The run-time recorded list every gpu_lerp step of one engine shares (newest list of that engine's pool)."""
    return "lerp_cl" if unit is None else f"lerp_cl_{cname(unit)}"


_RENAME: dict = {}


def unit_rename(text: str, engine: str) -> str:
    """The runtime calls of `text` under the unit's names: \b(gfx_<name>)\b -> <prefix><name> for every name of the
    engine runtime's symbol list (runtime/dma2d/rename_symbols.txt); everything else (gfx_buf, GFX_* macros, buffer
    and table names) is left as it is."""
    if engine not in _RENAME:
        from .. import paths
        names = (paths.runtime_dir() / UNIT_RUNTIME[engine]["symbols"]).read_text().split()
        assert names and all(n.startswith("gfx_") for n in names), engine
        _RENAME[engine] = re.compile(r"\b(" + "|".join(sorted(set(names), key=len, reverse=True)) + r")\b")
    pre = UNIT_RUNTIME[engine]["prefix"]
    return _RENAME[engine].sub(lambda m: pre + m.group(1)[4:], text)


def choice_unit(c: str) -> tuple[str, str | None]:
    """(base variant, unit whose code the choice runs): silu_fused@<u> emits nothing (an elision, whatever engine the
    consuming gpu_silu runs on), so it uses no unit."""
    from .lower import split_unit
    b, u = split_unit(c)
    return (b, None) if b == "silu_fused" else (b, u)


def plan_units(steps: list[StepInfo], choices: list[str]) -> dict[str, str]:
    """{unit: engine} of the secondary engine units a plan's choices use (insertion order = first use)."""
    out = {}
    for s, c in zip(steps, choices):
        u = choice_unit(c)[1]
        if u is not None and u not in out:
            us = s.units.get(u)
            if us is None:
                raise CompileError(f"step {s.index}: choice {c} names engine unit {u}, which the step has no lowering for")
            out[u] = us.unit_engine
    return out


# ================================================================ tables
def _kw_init(L) -> str:
    """gfx_conv_t .kw initializer of a rectangular kernel; '' for a square one (runtime kw 0 = k), so square
    layers keep their v1.4.3 text."""
    return f", .kw = {L.kw}" if L.kw != L.k else ""


def _cpu_desc(s: StepInfo, g: Graph) -> dict:
    op = s.op
    a = op.attrs
    x, y = g.t(s.ins[0]), g.t(s.out)
    w = g.t(op.inputs[1]).data
    if s.kind == "fc":
        co, d = w.shape
        rows = x.size // d          # an FC on [1, R, D] (ST arc-fault) is R rows = a 1x1 conv over R pixels;
        return dict(h=rows, w=1, cin=d, cout=co, k=1, stride=1, pad_t=0, pad_l=0, ho=rows, wo=1, mult=1,   # was 1 row
                    w8=w.reshape(co, d), co=co)
    from ..ops.ml import out_and_pad
    from .lower import _pair
    kh, kw = w.shape[1], w.shape[2]
    sh, sw = _pair(a.get("stride", 1))
    dh, dw = _pair(a.get("dilation", 1))
    _, H, W, cin = x.shape
    _, ho, wo, co = y.shape
    pad = a.get("padding", "SAME")
    mult = int(a.get("depth_multiplier", co // cin)) if s.kind == "dw" else 1
    return dict(h=H, w=W, cin=cin, cout=co, k=kh, kw=kw, stride=sh, sw=sw, dh=dh, dw=dw,
                pad_t=out_and_pad(H, kh, sh, dh, pad)[1], pad_l=out_and_pad(W, kw, sw, dw, pad)[1], ho=ho, wo=wo,
                mult=mult, w8=w, co=co, square=kh == kw and sh == sw)


def cpu_call_desc(s: StepInfo, g: Graph) -> dict:
    """The descriptor of the CMSIS-NN call the step's CPU variant makes: _cpu_desc, except a depthwise step with one
    input channel and multiplier > 1 (StepInfo.cpu_conv1) as the 1-input-channel conv it is: cout = cin * mult
    output channels, mult 1, weights 1HWC [1, kh, kw, M] -> OHWI [M, kh, kw, 1] (arm_convolve_wrapper_s8)."""
    d = _cpu_desc(s, g)
    if not getattr(s, "cpu_conv1", False):
        return d
    w = np.asarray(d["w8"])
    return dict(d, mult=1, w8=np.ascontiguousarray(np.transpose(w, (3, 1, 2, 0))))


def cpu_plain_conv(s: StepInfo, g: Graph) -> bool:
    """CONV_2D / DEPTHWISE_CONV_2D / FULLY_CONNECTED steps whose CPU variant is a generated plain-C loop instead of
    CMSIS-NN: CMSIS-NN's s8 kernels need int8 activations, symmetric int8 weights and (as gfxc calls them)
    no dilation. uint8 models (TFLite's asymmetric uint8 weights) and dilated convolutions used to be emitted as s8
    calls (wrong bytes) or rejected with a ValueError."""
    if s.kind not in ("conv", "dw", "fc"):
        return False
    from .lower import _pair
    op = s.op
    wt = g.t(op.inputs[1])
    wzp = np.asarray(wt.quant.zero_point if wt.quant is not None else 0)
    return (g.t(s.ins[0]).dtype != "int8" or g.t(s.out).dtype != "int8" or wt.dtype != "int8" or bool(np.any(wzp != 0))
            or _pair(op.attrs.get("dilation", 1)) != (1, 1))


def cpu_plain_elementwise(s: StepInfo, g: Graph) -> bool:
    """ADD / SUB / MUL CPU steps as a generated plain-C loop instead of arm_elementwise_{add,mul}_s8: uint8
    tensors (read as int8 by CMSIS-NN), SUB (no CMSIS-NN kernel; TFLite subtracts the second rescaled term) and
    broadcast operands (CMSIS-NN needs equal shapes)."""
    if s.kind not in ("add", "mul") or s.op.type not in ("ADD", "SUB", "MUL") or s.op.attrs.get("rule"):
        return False
    ts = [g.t(n) for n in s.op.inputs[:2]] + [g.t(s.out)]           # a constant operand also takes the loop
    return s.op.type == "SUB" or any(t.dtype != "int8" for t in ts) or any(t.shape != ts[2].shape for t in ts[:2]) \
        or any(t.is_const for t in ts[:2])


def _engine_tables(s: StepInfo, p: str, g1_steps: set | None, c: list, h: list) -> None:
    """The engine artifacts of step s (lerp plan, LUT bytes, conv taps / bias / gmul and their row-band views) as
    tables named <p>_...: p = gfxc_s<i> for the primary engine, unit_sym(i, u) for a secondary unit's step (L1)."""
    if s.lerp is not None:                       # ESP32-P4 option B (gfxc.codegen.lerp)
        Lp = s.lerp
        assert int(np.abs(Lp.g).max(initial=0)) < 2 ** 31 and int(np.abs(Lp.c).max(initial=0)) < 2 ** 31
        cfirst = [ch[2] for ch in Lp.chains]
        clen = [ch[3] for ch in Lp.chains]
        c.append(f"// GPU lerp variant: {Lp.n_passes} blend passes, {Lp.n_acc} chains, {len(Lp.planes)} phase planes")
        c += [carr("uint16_t", f"{p}_lpc", [q[0] for q in Lp.planes], static=True),
              carr("uint8_t", f"{p}_lpq", [q[1] for q in Lp.planes], static=True),
              carr("uint8_t", f"{p}_lpr", [q[2] for q in Lp.planes], static=True),
              carr("uint16_t", f"{p}_lpp", Lp.p_plane, 32, static=True),
              carr("uint8_t", f"{p}_lpm", Lp.p_m, 32, static=True),
              carr("uint8_t", f"{p}_lpmr", Lp.p_mr, 32, static=True),
              carr("uint8_t", f"{p}_lpa", Lp.p_alpha, 32, static=True),
              carr("uint32_t", f"{p}_lcf", cfirst, static=True), carr("uint16_t", f"{p}_lcl", clen, static=True),
              carr("int16_t", f"{p}_lacc", Lp.acc_of.reshape(-1), static=True),
              carr("int32_t", f"{p}_lg", Lp.g, static=True), carr("int32_t", f"{p}_lc", Lp.c, static=True),
              f"const gfx_lerp_t {p}_lerp = {{ .h = {Lp.n_in[0]}, .w = {Lp.n_in[1]}, .cin = {Lp.n_in[2]}, "
              f".ho = {Lp.ho}, .wo = {Lp.wo}, .co = {Lp.co}, .pw = {Lp.pw}, .qh = {Lp.qh}, .qw = {Lp.qw}, "
              f".n_planes = {len(Lp.planes)}, .n_chains = {Lp.n_acc}, .sy = {Lp.sy}, .sx = {Lp.sx}, "
              f".pt = {Lp.pt}, .pl = {Lp.pl}, .xorv = {Lp.off}, .pad_u = {Lp.pad_u}, .sh = {Lp.sh}, "
              f".act_min = {Lp.act_min}, .act_max = {Lp.act_max}, .n_passes = {Lp.n_passes}u, "
              f".pl_c = {p}_lpc, .pl_q = {p}_lpq, .pl_r = {p}_lpr, .p_plane = {p}_lpp, .p_m = {p}_lpm, "
              f".p_mr = {p}_lpmr, .p_alpha = {p}_lpa, .ch_first = {p}_lcf, .ch_len = {p}_lcl, "
              f".acc_of = {p}_lacc, .g = {p}_lg, .c = {p}_lc }};"]
        h.append(f"extern const gfx_lerp_t {p}_lerp;")
    if s.table is not None:
        c.append(carr("uint8_t", f"{p}_lut", s.table, 32))
        h.append(f"extern const uint8_t {p}_lut[256];")
    for L, sfx in ((s.conv, ""), (s.conv_g1, "_g1")):
        if L is None or (sfx and g1_steps is not None and s.index not in g1_steps):
            continue
        t = L.taps
        q = p + sfx
        c.append(f"// GPU variant{' (gamma 1 twin)' if sfx else ''} ({'depthwise' if L.kind else 'conv'}): "
                 f"{len(t)} MAC blits, gamma {float(L.gamma.min()):.4g}..{float(L.gamma.max()):.4g}")
        if len(t):
            check_fields(f"{q}_taps", {"g": ("uint16_t", t[:, 0]), "src": ("uint16_t", t[:, 1]),
                                       "ky": ("uint8_t", t[:, 2]), "kx": ("uint8_t", t[:, 3]),
                                       "neg": ("uint8_t", t[:, 4])})
        u8, u16, i16 = "uint8_t", "uint16_t", "int16_t"
        check_fields(f"{p}_conv{sfx}", {"kind": (u8, L.kind), "k": (u8, L.k), "stride": (u8, L.stride),
                                        "pad_t": (u8, L.pad_t), "pad_l": (u8, L.pad_l), "mult": (u8, L.mult),
                                        "h": (u16, L.h), "w": (u16, L.w), "cin": (u16, L.cin), "ho": (u16, L.ho),
                                        "wo": (u16, L.wo), "cout": (u16, L.cout), "zp_in": (i16, L.zp_in),
                                        "zp_out": (i16, L.zp_out), "act_min": (i16, L.act_min),
                                        "act_max": (i16, L.act_max), "shift": (u8, L.shift),
                                        "ntap": ("uint32_t", len(t)), **({"kw": (u8, L.kw)} if L.kw != L.k else {})})
        # the scalar combine evaluates bias + 2^(shift-1) + gmul * (P - N), |P - N| <= 255, in int32
        span = int(np.abs(L.bias).max(initial=0)) + 255 * int(np.abs(L.gmul).max(initial=0)) + (1 << L.shift)
        check_range("int32_t", span, f"{p}_conv{sfx} combine bias + gmul * (P - N)")
        c.append(f"static const gfx_tap_t {q}_taps[{max(len(t), 1)}] = {{")
        c += [f"  {{{r[0]}, {r[1]}, {r[2]}, {r[3]}, {r[4]}, 0, 0x{int(r[5]) & 0xffffffff:08x}u}}," for r in t] or ["  {0}"]
        c.append("};")
        c += [carr("int32_t", f"{q}_gb", L.bias, static=True), carr("int32_t", f"{q}_gm", L.gmul, static=True)]
        c.append(f"const gfx_conv_t {p}_conv{sfx} = {{ .kind = {L.kind}, .k = {L.k}, .stride = {L.stride}, "
                 f".pad_t = {L.pad_t}, .pad_l = {L.pad_l}, .mult = {L.mult}, .h = {L.h}, .w = {L.w}, "
                 f".cin = {L.cin}, .ho = {L.ho}, .wo = {L.wo}, .cout = {L.cout}, .zp_in = {L.zp_in}, "
                 f".zp_out = {L.zp_out}, .act_min = {L.act_min}, .act_max = {L.act_max}, .shift = {L.shift}, "
                 f".bias = {q}_gb, .gmul = {q}_gm, .ntap = {len(t)}, .taps = {q}_taps, .in_lut = NULL{_kw_init(L)} }};")
        h.append(f"extern const gfx_conv_t {p}_conv{sfx};")
        if s.conv_rows is not None:                  # gpu_rows: the layer on two row windows, same tables
            from .lower import conv_row_bands
            for k, Lb in enumerate(conv_row_bands(L)[:2]):
                c.append(f"const gfx_conv_t {p}_conv{sfx}_r{k} = {{ .kind = {Lb.kind}, .k = {Lb.k}, .stride = {Lb.stride}, "
                         f".pad_t = {Lb.pad_t}, .pad_l = {Lb.pad_l}, .mult = {Lb.mult}, .h = {Lb.h}, .w = {Lb.w}, "
                         f".cin = {Lb.cin}, .ho = {Lb.ho}, .wo = {Lb.wo}, .cout = {Lb.cout}, .zp_in = {Lb.zp_in}, "
                         f".zp_out = {Lb.zp_out}, .act_min = {Lb.act_min}, .act_max = {Lb.act_max}, "
                         f".shift = {Lb.shift}, .bias = {q}_gb, .gmul = {q}_gm, .ntap = {len(t)}, .taps = {q}_taps, "
                         f".in_lut = NULL{_kw_init(Lb)} }};   // row band {k}")
                h.append(f"extern const gfx_conv_t {p}_conv{sfx}_r{k};")
        if s.nband:                                  # gpu_nband: the layer on n row windows, same tables
            from .lower import conv_n_bands
            for k, (Lb, r0i, r0o) in enumerate(conv_n_bands(L, s.nband)):
                c.append(f"const gfx_conv_t {p}_conv{sfx}_b{k} = {{ .kind = {Lb.kind}, .k = {Lb.k}, .stride = {Lb.stride}, "
                         f".pad_t = {Lb.pad_t}, .pad_l = {Lb.pad_l}, .mult = {Lb.mult}, .h = {Lb.h}, .w = {Lb.w}, "
                         f".cin = {Lb.cin}, .ho = {Lb.ho}, .wo = {Lb.wo}, .cout = {Lb.cout}, .zp_in = {Lb.zp_in}, "
                         f".zp_out = {Lb.zp_out}, .act_min = {Lb.act_min}, .act_max = {Lb.act_max}, "
                         f".shift = {Lb.shift}, .bias = {q}_gb, .gmul = {q}_gm, .ntap = {len(t)}, .taps = {q}_taps, "
                         f".in_lut = NULL{_kw_init(Lb)} }};   // row band {k} of {s.nband}: input rows {r0i}.., output rows {r0o}..")
                h.append(f"extern const gfx_conv_t {p}_conv{sfx}_b{k};")


# ---------------------------------------------------------------- RAM-only images (STM32N6, /)
FLEX_SECTION = ".flexconst"         # the board program's second load region (gfxc_n6.ld FLX, the FLEXRAM part of AXISRAM1)
_CSIZE = {"int8_t": 1, "uint8_t": 1, "int16_t": 2, "uint16_t": 2, "int32_t": 4, "uint32_t": 4, "float": 4,
          "gfx_tap_t": 12}
_ARR_RE = re.compile(r"^(?:static )?const (\w+) (\w+)\[(\d+)\]", re.M)


def table_bytes(c_text: str) -> int:
    """Bytes of the constant arrays a generated gfxc_tables.c defines (element size x count; descriptor structs and
    alignment padding not counted): the image-fit estimate of the RAM-only boards."""
    return sum(_CSIZE.get(t, 16) * int(n) for t, _, n in _ARR_RE.findall(c_text))


# ---------------------------------------------------------------- per-plan image tables
_DEF_ARR_RE = re.compile(r"(?:static )?(?:const )?(\w+) (\w+)\[(\d+)\]")
_GEN_SYM_RE = re.compile(r"\bgfxc_\w+")          # generated symbols before apply_prefix renames them
_COMMENT_RE = re.compile(r"/\*.*?\*/|//[^\n]*", re.S)
_ATTR_RE = re.compile(r"__attribute__\s*\(\(.*?\)\)")


def _def_name(line: str) -> str | None:
    """Name a column-0 definition line defines: an array / variable (the identifier before '[' or '=') or a function
    (the identifier before its parameter list); None for anything else."""
    h = _ATTR_RE.sub("", line)
    eq, par = h.find("="), h.find("(")
    if par >= 0 and (eq < 0 or par < eq):        # function definition / prototype
        m = re.search(r"(\w+)\s*$", h[:par])
        return m.group(1) if m else None
    h = (h[:eq] if eq >= 0 else h.split(";")[0]).strip()
    m = re.search(r"(\w+)\s*\[[^\]]*\]", h) or re.search(r"(\w+)\s*$", h)
    return m.group(1) if m else None


def _c_defs(text: str, sym: re.Pattern = _GEN_SYM_RE) -> dict[str, tuple[int, set]]:
    """Top-level definitions of a generated C file: {name: (initialised constant array bytes, referenced symbols)}.
    The generator writes every top-level definition from column 0 and closes multi-line ones with a column-0 '}'
    (carr, functions); comments, preprocessor lines and declarations define nothing. Unknown element types count 0 B
    (a lower bound)."""
    out: dict[str, tuple[int, set]] = {}
    lines = _COMMENT_RE.sub("", text).split("\n")
    i, n = 0, len(lines)
    while i < n:
        ln = lines[i]
        if not ln or ln[0] in " \t#}" or ln.startswith("extern "):
            i += 1
            continue
        j = i
        if not ln.rstrip().endswith(";"):       # multi-line: up to the column-0 closing brace
            j = i + 1
            while j < n and not lines[j].startswith("}"):
                j += 1
        name = _def_name(ln)
        if name:
            m = _DEF_ARR_RE.match(ln)
            init = "=" in ln and "const " in ln.split("=", 1)[0]   # initialised constant (loaded), not .bss
            nb = _CSIZE.get(m.group(1), 0) * int(m.group(3)) if m and m.group(2) == name and init else 0
            refs = set(sym.findall("\n".join(lines[i:j + 1]))) - {name}
            nb0, r0 = out.get(name, (0, set()))
            out[name] = (max(nb0, nb), r0 | refs)
        i = j + 1
    return out


def plan_table_bytes(files: dict[str, str], plan_file: str, cache: dict | None = None,
                     sym: re.Pattern = _GEN_SYM_RE) -> int:
    """bytes of the gfxc_tables.c arrays one plan's board image links. A board image links one plan TU (and
    the linker drops unreferenced tables, -fdata-sections + --gc-sections): the definitions reachable from plan_file
    through gfxc_steps.c and gfxc_tables.c (step functions, descriptors, gfxc_const_init), element size x length.
    Descriptor structs, pointers and padding are not counted, so this is a lower bound of the linked table bytes
    (checked against 433 board link maps, tools/nv_mapcal.py). files: generated sources before apply_prefix."""
    if cache is not None and "defs" in cache:
        defs, tab = cache["defs"], cache["tab"]
    else:
        tab = _c_defs(files.get("gfxc_tables.c", ""), sym)
        defs = dict(_c_defs(files.get("gfxc_steps.c", ""), sym))
        defs.update(tab)
        if cache is not None:
            cache.update(defs=defs, tab=tab)
    seen: set = set()
    todo = set(sym.findall(_COMMENT_RE.sub("", files[plan_file])))
    while todo:
        x = todo.pop()
        if x in seen or x not in defs:
            continue
        seen.add(x)
        todo |= defs[x][1] - seen
    return sum(tab[x][0] for x in seen if x in tab)


def ram_image_layout(c: list, movable: list, ri: dict) -> dict:
    """Place the tables of a RAM-only image (STM32N6 development boot): the board program loads code and
    constants into a ROM window (AXISRAM2) of ri["rom_bytes"], of which ri["code_bytes"] is set aside for code and
    the runtime, and a second load region (FLEXRAM) of ri["flex_bytes"] that also holds the caller's run(in, out)
    buffers (ri["in_bytes"], ri["out_bytes"], each IO-aligned). When the tables and the board harness's embedded input
    fit the window, nothing moves (the image is the one-region layout). Otherwise the input moves to the second region
    and the largest CPU weight tables (movable: (bytes, index in c, ctype, name, values, per); CPU-only, no engine
    reads them) follow, largest first, until the window holds the rest. c is edited in place. Returns {flex: bool,
    rom_tables, flex_tables, misfit: why or None}."""
    rom_free = int(ri["rom_bytes"]) - int(ri["code_bytes"])
    total = table_bytes("\n".join(c))
    out = {"flex": False, "rom_tables": total, "flex_tables": 0, "misfit": None}
    if total + int(ri["in_bytes"]) <= rom_free:
        return out
    flex_free = int(ri["flex_bytes"]) - int(ri["io_bytes"])
    out["flex"] = True
    for nb, i, t, n, v, per in sorted(movable, key=lambda a: (-a[0], a[1])):
        if out["rom_tables"] <= rom_free:
            break
        if out["flex_tables"] + nb > flex_free:
            continue
        c[i] = carr(t, n, v, per, attr="GFXC_FLEX")
        out["rom_tables"] -= nb
        out["flex_tables"] += nb
    if out["rom_tables"] > rom_free:
        out["misfit"] = (f"tables {total} B do not fit the RAM-only image: {out['rom_tables']} B left in the "
                         f"{ri['rom_bytes']} B load window ({ri['code_bytes']} B set aside for code) after "
                         f"{out['flex_tables']} B of CPU weight tables moved to {ri['flex_mem']} ({flex_free} B free "
                         f"next to the caller's buffers {ri['io_bytes']} B)")
    return out


def emit_tables(steps: list[StepInfo], g: Graph, g1_steps: set | None = None, reserve: bool = False,
                plainc: set | None = None, units: dict | None = None, ram_image: dict | None = None) -> tuple[str, str]:
    """g1_steps: indices of steps whose gamma = 1 tables (gfxc_s<i>_conv_g1) some emitted plan uses; None =
    every step that has them. reserve: some plan uses the engine, so gfxc_const_init lets the runtime take its heap
    buffers first. plainc: indices of steps whose generated plain-C loop variant (cpu_plainc) some
    emitted plan uses (their weight / bias / requant tables are declared for gfxc_steps.c); None = every step that
    offers it. units (L1): {(step index, unit): base variant names some emitted plan runs on that unit}: the unit
    step's own engine tables (unit_sym names) after the step's; None / empty = none (one-engine boards).
    ram_image (STM32N6): the RAM-only image's load regions (ram_image_layout); the layout found is written
    back into the dict (key "layout"). None = every other board (output unchanged)."""
    pcs = plainc_steps(steps, plainc)
    h = ["// gfxc_tables.h - generated by gfxc.codegen; do not edit", "#ifndef GFXC_TABLES_H", "#define GFXC_TABLES_H",
         '#include "gfx_layers.h"']
    c = ['// gfxc_tables.c - generated by gfxc.codegen; do not edit', '#include <string.h>', '#include "gfxc_tables.h"']
    placed: list[tuple] = []            # (bytes, step, want 1|2, [(ctype, name, n)], has_cd)
    movable: list[tuple] = []           # CPU weight / bias / requant tables (ram_image_layout)
    for s in steps:
        p = f"gfxc_s{s.index}"
        op, a = s.op, s.op.attrs
        c.append(f"\n// ---- step {s.index} {op.type} {op.name}")
        if s.kind in ("conv", "dw", "fc"):
            d = cpu_call_desc(s, g)
            co = d["co"]
            b = (np.zeros(co, np.int64) if len(op.inputs) < 3 or not op.inputs[2]
                 else g.t(op.inputs[2]).data.astype(np.int64))
            m0 = np.broadcast_to(np.asarray(a["m0"], np.int64), (co,))
            shf = np.broadcast_to(np.asarray(a["shift"], np.int64), (co,))
            plain = cpu_plain_conv(s, g)
            wct = "uint8_t" if g.t(op.inputs[1]).dtype == "uint8" else "int8_t"
            wt = wct if plain else "int8_t"
            arrs = ((wt, "w", d["w8"], 32), ("int32_t", "b", b, 16), ("int32_t", "m0", m0, 8),
                    ("int32_t", "sh", shf, 16))
            place = getattr(s, "const_mem", "flash")
            s.cpu_desc = None if d.get("square", True) and not plain else d
            if place in CONST_WANT:          # flash source + pointer, moved by gfxc_const_init
                parts = []
                for t, n, v, per in arrs:
                    c += [carr(t, f"{p}_{n}_src", v, per, static=True),
                          f"const {t} *{p}_{n} = {p}_{n}_src;"]
                    parts.append((t, n, max(1, np.asarray(v).size)))
                nbytes = sum(_align16(k * _csize(t)) for t, _, k in parts)
                placed.append((nbytes, s.index, CONST_WANT[place], parts, s.cpu_desc is None))
                if s.cpu_desc is not None or s.index in pcs:
                    h += [f"extern const {wt} *{p}_w;", f"extern const int32_t *{p}_b, *{p}_m0, *{p}_sh;"]
            else:
                for t, n, v, per in arrs:
                    movable.append((max(1, np.asarray(v).size) * _CSIZE[t], len(c), t, f"{p}_{n}", v, per))
                    c.append(carr(t, f"{p}_{n}", v, per))
                if s.cpu_desc is not None or s.index in pcs:
                    h += [f"extern const {wt} {p}_w[];", f"extern const int32_t {p}_b[], {p}_m0[], {p}_sh[];"]
            if s.cpu_desc is None:
                u16, i16 = "uint16_t", "int16_t"
                check_fields(f"{p}_cd", {**{k: (u16, d[k]) for k in ("h", "w", "cin", "cout", "k", "stride", "pad_t",
                                                                      "pad_l", "ho", "wo", "mult")},
                                         **{k: (i16, a[k]) for k in ("in_zp", "out_zp", "act_min", "act_max")}})
                cdq = "" if place in CONST_WANT else "const "
                src = "_src" if place in CONST_WANT else ""
                c.append(f"{cdq}gfx_cpu_conv_t {p}_cd = {{ .h = {d['h']}, .w = {d['w']}, .cin = {d['cin']}, "
                         f".cout = {d['cout']}, .k = {d['k']}, .stride = {d['stride']}, .pad_t = {d['pad_t']}, "
                         f".pad_l = {d['pad_l']}, .ho = {d['ho']}, .wo = {d['wo']}, .mult = {d['mult']}, "
                         f".zp_in = {a['in_zp']}, .zp_out = {a['out_zp']}, .act_min = {a['act_min']}, "
                         f".act_max = {a['act_max']}, .w8 = {p}_w{src}, .bias = {p}_b{src}, .m0 = {p}_m0{src}, "
                         f".sh = {p}_sh{src} }};")
                h.append(f"extern {cdq}gfx_cpu_conv_t {p}_cd;")
        if s.kind == "resize_bl" and a.get("kernel") == "float":     # LiteRT uint8 float kernel
            from ..ops.image import resize_float_axis
            x, y = g.t(s.ins[0]), g.t(s.out)
            _, H, W, C = x.shape
            _, ho, wo, _ = y.shape
            al, hp = bool(a.get("align_corners", False)), bool(a.get("half_pixel_centers", False))
            fl = lambda v: [float(np.float32(t)).hex() + "f" for t in np.asarray(v, np.float32)]
            for ax, (n_out, insz) in (("y", (ho, H)), ("x", (wo, W))):
                lo, hi, fr = resize_float_axis(n_out, insz, al, hp)
                one = (np.float32(1) - fr).astype(np.float32)
                c += [carr("uint16_t", f"{p}_{ax}0", lo, static=True), carr("uint16_t", f"{p}_{ax}1", hi, static=True),
                      f"static const float {p}_d{ax}[{n_out}] = {{{', '.join(fl(fr))}}};",
                      f"static const float {p}_w{ax}[{n_out}] = {{{', '.join(fl(one))}}};"]
            c += [f"void {p}_resize_f(const uint8_t *in, uint8_t *out, int B)",
                  "{   // reference_ops::ResizeBilinear<uint8_t>: every product and sum rounded to float32 in the C++",
                  "    // order; volatile temporaries keep the compiler from fusing them (FMA) on the boards",
                  f"    for (int b = 0; b < B; b++) for (int oy = 0; oy < {ho}; oy++) for (int ox = 0; ox < {wo}; ox++)",
                  f"        for (int c = 0; c < {C}; c++) {{",
                  f"            const uint8_t *q = in + (size_t)b * {H * W * C};",
                  f"            int y0 = {p}_y0[oy], y1 = {p}_y1[oy], x0 = {p}_x0[ox], x1 = {p}_x1[ox];",
                  f"            float wy = {p}_wy[oy], dy = {p}_dy[oy], wx = {p}_wx[ox], dx = {p}_dx[ox];",
                  f"            volatile float a0 = (float)q[(y0 * {W} + x0) * {C} + c] * wy, b0 = a0 * wx;",
                  f"            volatile float a1 = (float)q[(y1 * {W} + x0) * {C} + c] * dy, b1 = a1 * wx;",
                  f"            volatile float a2 = (float)q[(y0 * {W} + x1) * {C} + c] * wy, b2 = a2 * dx;",
                  f"            volatile float a3 = (float)q[(y1 * {W} + x1) * {C} + c] * dy, b3 = a3 * dx;",
                  "            volatile float s = b0 + b1; s = s + b2; s = s + b3;",
                  f"            float v = s + 0.5f; out[(((size_t)b * {ho} + oy) * {wo} + ox) * {C} + c] = (uint8_t)v;",
                  "        }",
                  "}"]
            h.append(f"void {p}_resize_f(const uint8_t *in, uint8_t *out, int B);")
        elif s.kind == "resize_bl":
            from ..ops.image import _interp10, _scale10
            x, y = g.t(s.ins[0]), g.t(s.out)
            _, H, W, C = x.shape
            _, ho, wo, _ = y.shape
            al, hp = bool(a.get("align_corners", False)), bool(a.get("half_pixel_centers", False))
            sy, y0, y1 = _interp10(ho, _scale10(H, ho, al), hp, H)        # the reference's own index / weight code
            sx, x0, x1 = _interp10(wo, _scale10(W, wo, al), hp, W)
            fy, fx = sy - 1024 * y0, sx - 1024 * x0
            assert max(H, W) < 1 << 16 and np.abs(np.concatenate([fy, fx])).max() < 1 << 15
            c += [carr("uint16_t", f"{p}_y0", y0, static=True), carr("uint16_t", f"{p}_y1", y1, static=True),
                  carr("uint16_t", f"{p}_x0", x0, static=True), carr("uint16_t", f"{p}_x1", x1, static=True),
                  carr("int16_t", f"{p}_fy", fy, static=True), carr("int16_t", f"{p}_fx", fx, static=True),
                  f"const gfx_resize_bl_t {p}_rs = {{ .h = {H}, .w = {W}, .c = {C}, .ho = {ho}, .wo = {wo}, "
                  f".is_signed = {int(x.dtype == 'int8')}, .y0 = {p}_y0, .y1 = {p}_y1, .x0 = {p}_x0, .x1 = {p}_x1, "
                  f".fy = {p}_fy, .fx = {p}_fx }};"]
            h.append(f"extern const gfx_resize_bl_t {p}_rs;")
        if s.kind == "biquad":
            x, y = g.t(s.ins[0]), g.t(s.out)
            from ..quant import DTYPE_RANGE
            b0, b1, b2 = (int(v) for v in a["b"])
            a1, a2 = (int(v) for v in a["a"])
            lo, hi = DTYPE_RANGE[y.dtype]
            zi, zo = (x.quant.zp if x.quant else 0), (y.quant.zp if y.quant else 0)
            c.append(f"const gfx_biquad_t {p}_bq = {{ .b0 = {b0}, .b1 = {b1}, .b2 = {b2}, .a1 = {a1}, .a2 = {a2}, "
                     f".shift = {int(a.get('shift', 14))}, .is_signed = {int(x.dtype == 'int8')}, .w = {x.shape[2]}, "
                     f".c = {x.shape[3]}, .zi = {zi}, .zo = {zo}, .lo = {lo}, .hi = {hi} }};")
            h.append(f"extern const gfx_biquad_t {p}_bq;")
        _engine_tables(s, p, g1_steps, c, h)
        for u in sorted(k[1] for k in (units or {}) if k[0] == s.index):   # L1: engine units' own tables
            c.append(f"// [{u}] secondary engine unit tables (L1)")
            _engine_tables(s.units[u], unit_sym(s.index, u),
                           {s.index} if any(is_g1(b) for b in units[(s.index, u)]) else set(), c, h)
    if ram_image is not None:           # RAM-only image (STM32N6): second load region for CPU tables
        lay = ram_image["layout"] = ram_image_layout(c, movable, ram_image)
        if lay["flex"]:
            c[3:3] = [f"// RAM-only image: tables marked GFXC_FLEX ({lay['flex_tables']} B) load into the board "
                      f"program's second region ({ram_image['flex_mem']}, section {FLEX_SECTION}); "
                      f"{lay['rom_tables']} B of tables stay in the {ram_image['rom_bytes']} B window",
                      "#if defined(__arm__)",
                      f'#define GFXC_FLEX __attribute__((section("{FLEX_SECTION}")))',
                      "#else", "#define GFXC_FLEX", "#endif"]
            h.append(f"#define GFXC_FLEX_INPUT 1   // the board harness input loads into {ram_image['flex_mem']}")
    c += const_init_c(placed, reserve)
    h += ["void gfxc_const_init(void);      // place the constants (once); every plan's init calls it",
          "extern uint8_t gfxc_const_got[];      // per placed op: 0 flash, 1 internal RAM / DTCM, 2 PSRAM / SRAM",
          "extern uint32_t gfxc_const_bytes[3];  // bytes init put in flash / memory 1 / memory 2",
          "extern const uint32_t gfxc_const_want[3];   // bytes the compiler placed in flash / memory 1 / memory 2",
          f"#define GFXC_CONST_N {len(placed)}", "#endif"]
    return "\n".join(h) + "\n", "\n".join(c) + "\n"


# ================================================================ plain-C CPU kernels
# The gfxc reference's integer arithmetic (gfxc.quant srdhm / rdbpot / mbqm / mbqm_single, int64 like the numpy
# reference) for the steps CMSIS-NN cannot run: uint8 tensors, asymmetric weights, dilation, SUB, broadcast.
PLAIN_C_HELPERS = [
    "static inline int64_t gfxc_srdhm(int64_t a, int64_t b)       // gfxc.quant.srdhm",
    "{ return (a == INT32_MIN && b == INT32_MIN) ? INT32_MAX : (a * b + ((int64_t)1 << 30)) >> 31; }",
    "static inline int64_t gfxc_rdbpot(int64_t x, int e)          // gfxc.quant.rdbpot, round half away from zero",
    "{ return (x + (((int64_t)1 << e) >> 1) - (x < 0 && e > 0)) >> e; }",
    "static inline int64_t gfxc_mbqm(int64_t x, int32_t m, int32_t sh)   // MultiplyByQuantizedMultiplier",
    "{ if (sh > 0) x = (int64_t)(int32_t)(uint32_t)((uint64_t)x << (sh < 32 ? sh : 32));   // int32 wrap (TFLite)",
    "  return gfxc_rdbpot(gfxc_srdhm(x, m), sh < 0 ? -sh : 0); }",
    "static inline int64_t gfxc_mbqm_single(int64_t x, int32_t m, int32_t sh)   // TFLITE_SINGLE_ROUNDING form",
    "{ int ts = 31 - sh; return (x * m + ((int64_t)1 << (ts - 1))) >> ts; }",
    # gfxc_mbqm for an int32 x and sh in [-31, 32], as CMSIS-NN arm_nn_requantize computes it: one 32x32->64
    # multiply and gemmlowp's RoundingDivideByPOT (round half away from zero = gfxc_rdbpot, without the int64 add).
    # The generated ADD / SUB / MUL / MEAN loops use it where _rq32_bound proves every value fits int32 (bit-exact)
    "static inline int32_t gfxc_mbqm32(int32_t x, int32_t m, int32_t sh)   // == gfxc_mbqm(x, m, sh)",
    "{ if (sh > 0) x = sh < 32 ? (int32_t)((uint32_t)x << sh) : 0;   // int32 wrap (TFLite)",
    "  int32_t r = (x == INT32_MIN && m == INT32_MIN) ? INT32_MAX : (int32_t)(((int64_t)x * m + ((int64_t)1 << 30)) >> 31);",
    "  if (sh >= 0) return r;",
    "  uint32_t mask = ((uint32_t)1 << -sh) - 1u; int32_t rem = (int32_t)((uint32_t)r & mask);",
    "  return (r >> -sh) + (rem > (int32_t)(mask >> 1) + (r < 0)); }",
]
I32_MAX = 2 ** 31 - 1


def _rq32_bound(xmax: int, m: int, sh: int) -> int | None:
    """an upper bound on |gfxc_mbqm32(x, m, sh)| over |x| <= xmax, or None where the int32 helper does not
    apply (x or m outside int32, sh outside [-31, 32]); the caller keeps the int64 gfxc_mbqm form then."""
    if xmax > I32_MAX or not -2 ** 31 <= m <= I32_MAX or not -31 <= sh <= 32:
        return None
    xb = min(xmax << sh, 2 ** 31) if sh > 0 else xmax          # the int32 wrap keeps |x| <= 2^31
    return ((xb * abs(m) + 2 ** 30) >> 31 >> max(-sh, 0)) + 1


def _qrange(t) -> tuple[int, int]:
    """(min, max) of a quantised tensor's values: the constant's own data, else its dtype's range."""
    if t.is_const and t.data is not None and t.data.size:
        return int(t.data.min()), int(t.data.max())
    return (0, 255) if t.dtype == "uint8" else (-128, 127)


def _dev(t, zp: int) -> int:
    """max |a - zp| over the tensor's values"""
    lo, hi = _qrange(t)
    return max(abs(lo - int(zp)), abs(hi - int(zp)))


def _ctype(dtype: str) -> str:
    return {"int8": "int8_t", "uint8": "uint8_t"}[dtype]


def _plain_conv_body(s: StepInfo, g: Graph, p: str) -> list[str]:
    """CONV_2D / DEPTHWISE_CONV_2D / FULLY_CONNECTED as the reference computes it (ml.conv2d_acc / ref_dwconv / ref_fc):
    int64 sum of (x - in_zp) * (w - w_zp) over the in-bounds taps, + bias, requantised per output channel."""
    a = s.op.attrs
    d = cpu_call_desc(s, g)                 # a cpu_conv1 step's tables hold the conv (OHWI) weights
    x, y = g.t(s.ins[0]), g.t(s.out)
    xt, yt, wt = _ctype(x.dtype), _ctype(y.dtype), _ctype(g.t(s.op.inputs[1]).dtype)
    rq = "gfxc_mbqm_single" if a.get("rounding", "double") == "single" else "gfxc_mbqm"
    izp, wzp = int(a["in_zp"]), int(a.get("w_zp", 0))
    co = d["co"]
    head = [f"const {wt} *w = {p}_w;",
            "for (int b = 0; b < B; b++) {",
            f"    const {xt} *xb = (const {xt} *)x + (size_t)b * {x.size}; {yt} *yb = ({yt} *)y + (size_t)b * {y.size};"]
    tail = [f"        acc = {rq}(acc + {p}_b[o], {p}_m0[o], {p}_sh[o]) + ({a['out_zp']});",
            f"        yb[i * {co} + o] = ({yt})(acc < {a['act_min']} ? {a['act_min']} : acc > {a['act_max']} ? "
            f"{a['act_max']} : acc);",
            "    }", "}", "return GFX_OK;"]
    if s.kind == "fc":
        dd = d["cin"]
        rows = x.size // dd
        return head + [f"    for (int i = 0; i < {rows}; i++) for (int o = 0; o < {co}; o++) {{",
                       "        int64_t acc = 0;",
                       f"        for (int k = 0; k < {dd}; k++) acc += (int64_t)(xb[i * {dd} + k] - ({izp})) * "
                       f"(w[o * {dd} + k] - ({wzp}));"] + tail
    kh, kw, cin = d["k"], d["kw"], d["cin"]
    if s.kind == "dw" and not getattr(s, "cpu_conv1", False):
        inner = (f"acc += (int64_t)(xb[(iy * {d['w']} + ix) * {cin} + o / {d['mult']}] - ({izp})) * "
                 f"(w[(ky * {kw} + kx) * {co} + o] - ({wzp}));")
    else:
        inner = (f"for (int ci = 0; ci < {cin}; ci++) acc += (int64_t)(xb[(iy * {d['w']} + ix) * {cin} + ci] - ({izp})) "
                 f"* (w[((o * {kh} + ky) * {kw} + kx) * {cin} + ci] - ({wzp}));")
    return head + [
        f"    for (int oy = 0; oy < {d['ho']}; oy++) for (int ox = 0; ox < {d['wo']}; ox++) for (int o = 0; o < {co}; o++) {{",
        f"        int i = oy * {d['wo']} + ox; int64_t acc = 0;",
        f"        for (int ky = 0; ky < {kh}; ky++) {{ int iy = oy * {d['stride']} - {d['pad_t']} + ky * {d['dh']}; "
        f"if (iy < 0 || iy >= {d['h']}) continue;",
        f"            for (int kx = 0; kx < {kw}; kx++) {{ int ix = ox * {d['sw']} - {d['pad_l']} + kx * {d['dw']}; "
        f"if (ix < 0 || ix >= {d['w']}) continue;",
        f"                {inner} }} }}"] + tail


def _plain_elementwise_body(s: StepInfo, g: Graph) -> list[str]:
    """ADD / SUB (ml.ref_add), MUL (ml.ref_mul), MINIMUM / MAXIMUM (ml.ref_minmax) and PRELU (ml.ref_prelu, alpha a
    constant second operand) with numpy broadcasting over the sample's dimensions."""
    a = s.op.attrs
    t1, t2, y = g.t(s.op.inputs[0]), g.t(s.op.inputs[1]), g.t(s.out)
    r = len(y.shape)
    if len(t1.shape) > r or len(t2.shape) > r or r > 6:
        raise CompileError(f"{s.op.name}: {s.op.type} operand ranks {t1.shape} {t2.shape} -> {y.shape} not supported")

    def strides(t):                                   # element strides of t broadcast to y's shape (0: broadcast)
        shp = (1,) * (r - len(t.shape)) + tuple(t.shape)
        st, acc = [0] * r, 1
        for k in range(r - 1, -1, -1):
            if shp[k] not in (1, y.shape[k]):
                raise CompileError(f"{s.op.name}: {s.op.type} cannot broadcast {t.shape} to {y.shape}")
            st[k] = acc if shp[k] != 1 or y.shape[k] == 1 else 0
            acc *= shp[k]
        return st
    s1, s2 = strides(t1), strides(t2)
    dims = list(y.shape[1:])                         # dimension 0 is the sample (graph shapes say N = 1)
    s1, s2 = s1[1:], s2[1:]
    x1t, x2t, yt = _ctype(t1.dtype), _ctype(t2.dtype), _ctype(y.dtype)
    loops = "".join(f"for (int i{k} = 0; i{k} < {n}; i{k}++) " for k, n in enumerate(dims))
    off = lambda st: " + ".join([f"i{k} * {v}" for k, v in enumerate(st) if v] or ["0"])
    zo = abs(int(a.get("out_zp", 0)))
    if s.op.type == "MUL":
        b = _rq32_bound(_dev(t1, a["z1"]) * _dev(t2, a["z2"]), int(a["m"]), int(a["sh"]))
        if b is not None and b + zo <= I32_MAX:            # int32 requantisation (bit-exact, see helper)
            val = (f"int32_t v = gfxc_mbqm32((a1 - ({a['z1']})) * (a2 - ({a['z2']})), {a['m']}, {a['sh']}) + "
                   f"({a['out_zp']});")
        else:
            val = (f"int64_t v = gfxc_mbqm((int64_t)(a1 - ({a['z1']})) * (a2 - ({a['z2']})), {a['m']}, {a['sh']}) + "
                   f"({a['out_zp']});")
    elif s.op.type in ("MINIMUM", "MAXIMUM"):          # raw bytes, no rescale (equal quantisation)
        val = f"int64_t v = a1 {'<' if s.op.type == 'MINIMUM' else '>'} a2 ? a1 : a2;"
    elif s.op.type == "DIV":                           # fused DEQUANTIZE -> DIV -> QUANTIZE (ml.ref_div)
        lo_f, hi_f = {"NONE": (None, None), "RELU": (0.0, None), "RELU6": (0.0, 6.0),
                      "RELU_N1_TO_1": (-1.0, 1.0)}[a.get("activation", "NONE")]
        clamp = ("" if lo_f is None else f" if (r < {f32_literal(lo_f)}) r = {f32_literal(lo_f)};") + \
                ("" if hi_f is None else f" if (r > {f32_literal(hi_f)}) r = {f32_literal(hi_f)};")
        val = (f"volatile float fa = (float)({float(t1.quant.s).hex()} * (double)(a1 - ({t1.quant.zp}))); "
               f"volatile float fb = (float)({float(t2.quant.s).hex()} * (double)(a2 - ({t2.quant.zp}))); "
               f"volatile float r = fa / fb;{clamp} volatile float q = r / {f32_literal(y.quant.s)}; "
               f"int64_t v = gfxc_qround(q, {y.quant.zp}, {a['act_min']});")
    elif s.op.type == "PRELU":                         # reference_ops::BroadcastPrelu4DSlow
        val = (f"int32_t d = a1 - ({a['in_zp']}); int64_t v = (d >= 0 ? gfxc_mbqm(d, {a['m1']}, {a['sh1']}) : "
               f"gfxc_mbqm((int64_t)d * (a2 - ({a['alpha_zp']})), {a['m2']}, {a['sh2']})) + ({a['out_zp']});")
    else:
        sign = "-" if s.op.type == "SUB" else "+"
        ls = int(a["left_shift"])
        d1, d2 = _dev(t1, a["z1"]) << ls, _dev(t2, a["z2"]) << ls
        b1, b2 = _rq32_bound(d1, int(a["m1"]), int(a["sh1"])), _rq32_bound(d2, int(a["m2"]), int(a["sh2"]))
        bo = None if None in (b1, b2) or b1 + b2 > I32_MAX else _rq32_bound(b1 + b2, int(a["mo"]), int(a["sho"]))
    if s.op.type in ("ADD", "SUB") and bo is not None and bo + zo <= I32_MAX:     # int32 requantisation
        val = (f"int32_t v1 = (a1 - ({a['z1']})) * {1 << ls}, v2 = (a2 - ({a['z2']})) * {1 << ls}; "
               f"int32_t v = gfxc_mbqm32(gfxc_mbqm32(v1, {a['m1']}, {a['sh1']}) {sign} gfxc_mbqm32(v2, {a['m2']}, "
               f"{a['sh2']}), {a['mo']}, {a['sho']}) + ({a['out_zp']});")
    elif s.op.type in ("ADD", "SUB"):
        val = (f"int64_t v1 = (int64_t)(a1 - ({a['z1']})) * ((int64_t)1 << {a['left_shift']}), "
               f"v2 = (int64_t)(a2 - ({a['z2']})) * ((int64_t)1 << {a['left_shift']}); "
               f"int64_t v = gfxc_mbqm(gfxc_mbqm(v1, {a['m1']}, {a['sh1']}) {sign} gfxc_mbqm(v2, {a['m2']}, {a['sh2']}), "
               f"{a['mo']}, {a['sho']}) + ({a['out_zp']});")
    # a constant operand (e.g. YOLOv8 anchors in SUB, RNNoise 1 - z) is a static array read by every sample;
    # the activations arrive as x (and x2) in op order
    head, src = [], iter(("x", "x2"))
    ptr = []
    for k, t in ((1, t1), (2, t2)):
        ct = _ctype(t.dtype)
        if t.is_const:
            head.append(carr(ct, f"c{k}", t.data.reshape(-1), static=True))
            ptr.append(f"const {ct} *p{k} = c{k};")
        else:
            ptr.append(f"const {ct} *p{k} = (const {ct} *){next(src)} + (size_t)b * {t.size};")
    return head + ["for (int b = 0; b < B; b++) {",
            f"    {ptr[0]} {ptr[1]}",
            f"    {yt} *yb = ({yt} *)y + (size_t)b * {y.size}; int n = 0;",
            f"    {loops}{{",
            f"        int32_t a1 = p1[{off(s1)}], a2 = p2[{off(s2)}];",
            f"        {val}",
            f"        yb[n++] = ({yt})(v < {a['act_min']} ? {a['act_min']} : v > {a['act_max']} ? {a['act_max']} : v);",
            "    }", "}", "return GFX_OK;"]

# AffineQuantize of a float32 value as ml.ref_div: std::round (half away from zero, exact: floor + fraction
# test) + zero point; a non-finite value gives lo (the reference's choice where TFLite's cast is undefined)
QROUND_C = [
    "static int64_t gfxc_qround(float q, int32_t zp, int32_t lo)   // ml.round_away_f32 + zp",
    "{",
    "    if (!(q == q) || q > 3.0e38f || q < -3.0e38f) return lo;",
    "    if (q > 4096.0f) q = 4096.0f; else if (q < -4096.0f) q = -4096.0f;",
    "    float aq = q < 0.0f ? -q : q;",
    "    int32_t f = (int32_t)aq;                                  // floor for aq >= 0",
    "    volatile float fr = aq - (float)f;                        // exact below 2^23",
    "    int32_t r = f + (fr >= 0.5f ? 1 : 0);",
    "    return (int64_t)(q < 0.0f ? -r : r) + zp;",
    "}"]


def _align16(n: int) -> int:
    return (n + 15) & ~15


def _csize(ctype: str) -> int:
    """bytes per element of a placed table (int8_t / uint8_t weights, int32_t bias and requant)"""
    return 1 if ctype in ("int8_t", "uint8_t") else 4


def const_init_c(placed: list[tuple], reserve: bool) -> list[str]:
    """gfxc_const_init and its placement table: ops largest first, as the compiler placed them."""
    placed = sorted(placed, key=lambda e: (e[2], -e[0], e[1]))        # internal RAM wants first, largest first
    total = sum(e[0] for e in placed)
    want = [0, sum(e[0] for e in placed if e[2] == 1), sum(e[0] for e in placed if e[2] == 2)]
    c = ["\n// ---- constant placement"]
    if not placed:
        return c + ["uint8_t gfxc_const_got[1];", "uint32_t gfxc_const_bytes[3];",
                    "const uint32_t gfxc_const_want[3];",
                    "void gfxc_const_init(void) { }"]
    c.append(CONST_PLACE_C)
    c.append(f"const uint32_t gfxc_const_want[3] = {{0, {want[1]}u, {want[2]}u}};   // flash part: not tracked")
    c += [f"uint8_t gfxc_const_got[{len(placed)}];", "uint32_t gfxc_const_bytes[3];",
          "void gfxc_const_init(void)", "{", "    static int done;", "    if (done) return;", "    done = 1;"]
    if reserve:
        c.append("    (void)GFXC_RESERVE_();                    // the runtime's own heap buffers first")
    c.append("    uint8_t *p;")
    for k, (nb, si, w, parts, has_cd) in enumerate(placed):
        pre = f"gfxc_s{si}"
        tries = ["GFXC_ALLOC_({nb}u, 1)", "GFXC_ALLOC_({nb}u, 2)"] if w == 1 else ["GFXC_ALLOC_({nb}u, 2)"]
        c.append(f"    // step {si}: {nb} B, wanted memory {w}")
        c.append(f"    p = (uint8_t *){tries[0].format(nb=nb)};" + (f" gfxc_const_got[{k}] = 1;" if w == 1 else
                                                                   f" gfxc_const_got[{k}] = 2;"))
        if len(tries) > 1:
            c.append(f"    if (!p) {{ p = (uint8_t *){tries[1].format(nb=nb)}; gfxc_const_got[{k}] = 2; }}")
        c.append(f"    if (!p) {{ gfxc_const_got[{k}] = 0; gfxc_const_bytes[0] += {nb}u; }}")
        c.append("    else {")
        c.append(f"        gfxc_const_bytes[gfxc_const_got[{k}]] += {nb}u;")
        off = 0
        for t, n, cnt in parts:
            sz = cnt * _csize(t)
            c.append(f"        memcpy(p + {off}, {pre}_{n}_src, {sz}); {pre}_{n} = (const {t} *)(p + {off});")
            off += _align16(sz)
        if has_cd:
            c.append(f"        {pre}_cd.w8 = {pre}_w; {pre}_cd.bias = {pre}_b; {pre}_cd.m0 = {pre}_m0; "
                     f"{pre}_cd.sh = {pre}_sh;")
        c.append("    }")
    c.append("}")
    assert total == sum(e[0] for e in placed)
    return c


def _strides(shape) -> list[int]:
    st, acc = [0] * len(shape), 1
    for k in range(len(shape) - 1, -1, -1):
        st[k] = acc
        acc *= int(shape[k])
    return st


def _slice_body(s: StepInfo, g: Graph) -> list[str]:
    """STRIDED_SLICE (ml.ref_strided_slice): nested loops over the output's non-batch axes, memcpy of the innermost
    run when its stride is 1."""
    a = s.op.attrs
    x, y = g.t(s.ins[0]), g.t(s.out)
    r = len(x.shape)
    xs, begin, size, stride = _strides(x.shape), a["begin"], a["size"], a["stride"]
    if r < 2 or len(begin) != r:
        raise CompileError(f"{s.op.name}: STRIDED_SLICE needs rank >= 2 and per-axis begin / size / stride")
    base = sum(begin[k] * xs[k] for k in range(1, r))
    run = stride[-1] == 1
    # one memcpy per contiguous run, not per innermost axis: trailing axes the slice keeps whole
    # (begin 0, full size, stride 1) join the run of the axis before them (a crop of an NHWC frame copies whole
    # cropped rows, wo * C bytes, instead of C bytes per pixel)
    k0 = r - 1
    while run and k0 > 1 and begin[k0] == 0 and size[k0] == x.shape[k0] and stride[k0] == 1 and stride[k0 - 1] == 1:
        k0 -= 1
    n_run = size[k0] * int(np.prod(x.shape[k0 + 1:], dtype=np.int64)) if run else 1
    loops = "".join(f"for (int i{k} = 0; i{k} < {size[k]}; i{k}++) " for k in range(1, k0 if run else r))
    off = " + ".join([str(base)] + [f"i{k} * {stride[k] * xs[k]}" for k in range(1, k0 if run else r)])
    copy = (f"memcpy(yb + n, xb + {off}, {n_run}); n += {n_run};" if run else f"yb[n++] = xb[{off}];")
    return ["for (int b = 0; b < B; b++) {",
            f"    const int8_t *xb = x + (size_t)b * {x.size}; int8_t *yb = y + (size_t)b * {y.size}; int n = 0;",
            f"    {loops}{{ {copy} }}", "}", "return GFX_OK;"]


def _transpose_body(s: StepInfo, g: Graph) -> list[str]:
    """TRANSPOSE (ml.ref_transpose): nested loops over the output's non-batch axes reading the input at the permuted
    strides; memcpy of the innermost run when the last axis stays last."""
    perm = [int(p) for p in s.op.attrs["perm"]]
    x, y = g.t(s.ins[0]), g.t(s.out)
    r = len(x.shape)
    if r < 2 or perm[0] != 0 or sorted(perm) != list(range(r)):
        raise CompileError(f"{s.op.name}: TRANSPOSE needs rank >= 2 and a permutation keeping the batch axis")
    xs = _strides(x.shape)
    ist = [xs[perm[k]] for k in range(r)]
    run = perm[-1] == r - 1
    ax = range(1, r - 1 if run else r)
    loops = "".join(f"for (int i{k} = 0; i{k} < {y.shape[k]}; i{k}++) " for k in ax)
    off = " + ".join(["0"] + [f"i{k} * {ist[k]}" for k in ax])
    copy = (f"memcpy(yb + n, xb + {off}, {y.shape[-1]}); n += {y.shape[-1]};" if run else f"yb[n++] = xb[{off}];")
    return ["for (int b = 0; b < B; b++) {",
            f"    const int8_t *xb = x + (size_t)b * {x.size}; int8_t *yb = y + (size_t)b * {y.size}; int n = 0;",
            f"    {loops}{{ {copy} }}", "}", "return GFX_OK;"]


def _tconv_body(s: StepInfo, g: Graph) -> list[str]:
    """TRANSPOSE_CONV (ml.ref_tconv) in gather form: per output pixel and channel, the taps whose input row / column
    (o + pad - k) / stride is a whole in-bounds index; int64 sum of (x - in_zp) * w (the same integer sum as the
    reference's scatter), + bias, gfxc_mbqm per channel (attrs.rounding), + out_zp, clamp. Weights, bias and requant
    arrays are static constants of the function."""
    from ..ops.ml import tconv_pads, _pair
    a = s.op.attrs
    x, y = g.t(s.ins[0]), g.t(s.out)
    w = g.t(s.op.inputs[1])
    bn = s.op.inputs[2] if len(s.op.inputs) > 2 else ""
    co, kh, kw, ci = (int(v) for v in w.shape)
    _, H, W, _ = (int(v) for v in x.shape)
    _, ho, wo, _ = (int(v) for v in y.shape)
    sh, sw = _pair(a.get("stride", 1))
    pt, pl = tconv_pads(s.op, g)
    rq = "gfxc_mbqm_single" if a.get("rounding", "double") == "single" else "gfxc_mbqm"
    bias = np.asarray(g.t(bn).data, np.int64).reshape(-1) if bn else np.zeros(co, np.int64)
    return [carr("int8_t", "w", w.data.reshape(-1), static=True),
            carr("int32_t", "bias", bias, static=True),
            carr("int32_t", "m0", np.asarray(a["m0"]).reshape(-1), static=True),
            carr("int32_t", "sh", np.asarray(a["shift"]).reshape(-1), static=True),
            "for (int b = 0; b < B; b++) {",
            f"    const int8_t *xb = x + (size_t)b * {x.size}; int8_t *yb = y + (size_t)b * {y.size};",
            f"    for (int oy = 0; oy < {ho}; oy++) for (int ox = 0; ox < {wo}; ox++) for (int o = 0; o < {co}; o++) {{",
            "        int64_t acc = 0;",
            f"        for (int ky = 0; ky < {kh}; ky++) {{ int ty = oy + {pt} - ky; if (ty < 0 || ty % {sh}) continue; "
            f"int iy = ty / {sh}; if (iy >= {H}) continue;",
            f"            for (int kx = 0; kx < {kw}; kx++) {{ int tx = ox + {pl} - kx; if (tx < 0 || tx % {sw}) continue; "
            f"int ix = tx / {sw}; if (ix >= {W}) continue;",
            f"                const int8_t *xp = xb + (iy * {W} + ix) * {ci}; const int8_t *wp = w + ((o * {kh} + ky) * {kw} + kx) * {ci};",
            f"                for (int c = 0; c < {ci}; c++) acc += (int32_t)(xp[c] - ({a['in_zp']})) * wp[c]; }} }}",
            f"        acc = {rq}(acc + bias[o], m0[o], sh[o]) + ({a['out_zp']});",
            f"        yb[(oy * {wo} + ox) * {co} + o] = (int8_t)(acc < {a['act_min']} ? {a['act_min']} : "
            f"acc > {a['act_max']} ? {a['act_max']} : acc);",
            "    }", "}", "return GFX_OK;"]


def _mirror_pad_body(s: StepInfo, g: Graph) -> list[str]:
    """MIRROR_PAD (ml.ref_mirror_pad): per padded axis a static table of source indices (ml.mirror_index), nested
    loops over the output's non-batch axes, one byte per element; unpadded innermost axis copied as a run."""
    from ..ops.ml import mirror_index
    a = s.op.attrs
    x, y = g.t(s.ins[0]), g.t(s.out)
    r = len(x.shape)
    xs = _strides(x.shape)
    head, terms = [], []
    run = tuple(a["paddings"][-1]) == (0, 0)
    ax = range(1, r - 1 if run else r)
    for k in ax:
        p0, p1 = a["paddings"][k]
        if p0 or p1:
            head.append(carr("uint16_t", f"m{k}", mirror_index(int(x.shape[k]), p0, p1, a["mode"]), static=True))
            terms.append(f"m{k}[i{k}] * {xs[k]}")
        else:
            terms.append(f"i{k} * {xs[k]}")
    loops = "".join(f"for (int i{k} = 0; i{k} < {y.shape[k]}; i{k}++) " for k in ax)
    off = " + ".join(["0"] + terms)
    copy = (f"memcpy(yb + n, xb + {off}, {y.shape[-1]}); n += {y.shape[-1]};" if run else f"yb[n++] = xb[{off}];")
    return head + ["for (int b = 0; b < B; b++) {",
                   f"    const int8_t *xb = x + (size_t)b * {x.size}; int8_t *yb = y + (size_t)b * {y.size}; int n = 0;",
                   f"    {loops}{{ {copy} }}", "}", "return GFX_OK;"]


def _reduce_max_body(s: StepInfo, g: Graph) -> list[str]:
    """REDUCE_MAX (ml.ref_reduce_max): per output element the maximum raw byte over the reduced axes."""
    a = s.op.attrs
    x, y = g.t(s.ins[0]), g.t(s.out)
    r = len(x.shape)
    xs = _strides(x.shape)
    keep = [k for k in range(1, r) if k not in a["axes"]]
    red = list(a["axes"])
    xt, yt = _ctype(x.dtype), _ctype(y.dtype)
    ol = "".join(f"for (int i{k} = 0; i{k} < {x.shape[k]}; i{k}++) " for k in keep)
    rl = "".join(f"for (int i{k} = 0; i{k} < {x.shape[k]}; i{k}++) " for k in red)
    off = " + ".join(["0"] + [f"i{k} * {xs[k]}" for k in range(1, r)])
    return ["for (int b = 0; b < B; b++) {",
            f"    const {xt} *xb = (const {xt} *)x + (size_t)b * {x.size}; {yt} *yb = ({yt} *)y + (size_t)b * {y.size};"
            " int n = 0;",
            f"    {ol}{{",
            f"        int32_t m = {a['act_min']};",
            f"        {rl}{{ int32_t v = xb[{off}]; if (v > m) m = v; }}",
            f"        yb[n++] = ({yt})m;",
            "    }", "}", "return GFX_OK;"]


def _gather_body(s: StepInfo, g: Graph) -> list[str]:
    """GATHER (ml.ref_gather): the gathered axis reads through a static index table; memcpy of the contiguous
    block below that axis."""
    a = s.op.attrs
    x, y = g.t(s.ins[0]), g.t(s.out)
    ax = int(a["axis"])
    xs = _strides(x.shape)
    inner = int(xs[ax])
    head = [carr("int32_t", "gi", np.asarray(a["indices"], np.int64), static=True)]
    loops = "".join(f"for (int i{k} = 0; i{k} < {y.shape[k]}; i{k}++) " for k in range(1, ax + 1))
    off = " + ".join(["0"] + [f"i{k} * {xs[k]}" for k in range(1, ax)] + [f"gi[i{ax}] * {inner}"])
    return head + ["for (int b = 0; b < B; b++) {",
                   f"    const int8_t *xb = x + (size_t)b * {x.size}; int8_t *yb = y + (size_t)b * {y.size}; int n = 0;",
                   f"    {loops}{{ memcpy(yb + n, xb + {off}, {inner}); n += {inner}; }}", "}", "return GFX_OK;"]


def _mean_body(s: StepInfo, g: Graph) -> list[str]:
    """MEAN / SUM (ml.ref_mean): per output element, the sum over the reduced axes - in_zp * count, requantised
    (gfxc_mbqm32 where _rq32_bound proves int32 exact, else int64 gfxc_mbqm; SUM with rounding 'single':
    gfxc_mbqm_single), + out_zp, clamp."""
    a = s.op.attrs
    x, y = g.t(s.ins[0]), g.t(s.out)
    r = len(x.shape)
    xs = _strides(x.shape)
    keep = [k for k in range(1, r) if k not in a["axes"]]
    red = list(a["axes"])
    xt, yt = _ctype(x.dtype), _ctype(y.dtype)
    lo, hi = a["act_min"], a["act_max"]
    ol = "".join(f"for (int i{k} = 0; i{k} < {x.shape[k]}; i{k}++) " for k in keep)
    rl = "".join(f"for (int i{k} = 0; i{k} < {x.shape[k]}; i{k}++) " for k in red)
    off = " + ".join(["0"] + [f"i{k} * {xs[k]}" for k in range(1, r)])
    cnt, izp = int(a["count"]), int(a["in_zp"])
    lo_, hi_ = _qrange(x)
    bnd = _rq32_bound(cnt * max(abs(lo_ - izp), abs(hi_ - izp)), int(a["m"]), int(a["sh"]))
    if a.get("rounding") == "single":
        # SUM in the LiteRT flavour (TFLITE_SINGLE_ROUNDING); gfxc_mbqm32 is the double-rounding form, so the
        # int64 single-rounding helper stays (merge of's int32 path with's SUM)
        acc_t, rq = "int64_t", (f"int64_t v = gfxc_mbqm_single(acc - ({a['in_zp']}) * (int64_t){a['count']}, "
                                f"{a['m']}, {a['sh']}) + ({a['out_zp']});")
    elif bnd is not None and cnt * max(abs(lo_), abs(hi_)) <= I32_MAX and abs(izp * cnt) <= I32_MAX \
            and bnd + abs(int(a["out_zp"])) <= I32_MAX:    # int32 sum and requantisation (bit-exact)
        acc_t, rq = "int32_t", (f"int32_t v = gfxc_mbqm32(acc - ({izp * cnt}), {a['m']}, {a['sh']}) + "
                                f"({a['out_zp']});")
    else:
        acc_t, rq = "int64_t", (f"int64_t v = gfxc_mbqm(acc - ({a['in_zp']}) * (int64_t){a['count']}, {a['m']}, "
                                f"{a['sh']}) + ({a['out_zp']});")
    return ["for (int b = 0; b < B; b++) {",
            f"    const {xt} *xb = (const {xt} *)x + (size_t)b * {x.size}; {yt} *yb = ({yt} *)y + (size_t)b * {y.size};"
            " int n = 0;",
            f"    {ol}{{",
            f"        {acc_t} acc = 0;",
            f"        {rl}acc += xb[{off}];",
            f"        {rq}",
            f"        yb[n++] = ({yt})(v < {lo} ? {lo} : v > {hi} ? {hi} : v);",
            "    }", "}", "return GFX_OK;"]


# ================================================================ CPU step variants
def plainc_steps(steps: list[StepInfo], plainc: set | None) -> set:
    """Indices of the steps that get a generated plain-C loop variant function gfxc_s<i>_cpu_plainc: the
    given set (steps some emitted plan runs as cpu_plainc) restricted to steps offering it; None = all offering it."""
    have = {s.index for s in steps if any(v.name == "cpu_plainc" for v in s.variants)}
    return have if plainc is None else have & set(plainc)


def emit_steps(steps: list[StepInfo], g: Graph, plainc: set | None = None) -> tuple[str, str]:
    """CPU variant function of every step (gfxc_s<i>_cpu: CMSIS-NN / runtime tables / generated loops), plus, for
    the steps of plainc (see plainc_steps), the generated plain-C loop variant gfxc_s<i>_cpu_plainc."""
    pcs = plainc_steps(steps, plainc)
    h = ["// gfxc_steps.h - generated by gfxc.codegen; do not edit", "#ifndef GFXC_STEPS_H", "#define GFXC_STEPS_H",
         '#include "gfx_layers.h"',
         "// GPU conv -> next GPU conv uses the runtime's gfx_conv_combine_into (gfx_layers.h)"]
    from .cmsis_scratch import header_lines
    h += header_lines(steps, g)
    c = ["// gfxc_steps.c - generated by gfxc.codegen; do not edit. CPU variants of every step (CMSIS-NN / tables).",
         "#include <string.h>", '#include "gfxc_steps.h"', '#include "gfxc_tables.h"', '#include "arm_nnfunctions.h"',
         ]
    if pcs or any(cpu_plain_conv(s, g) or cpu_plain_elementwise(s, g) or s.kind in ("mean", "prelu", "tconv") for s in steps):
        c += PLAIN_C_HELPERS
    if any(s.kind == "div" for s in steps):
        c += QROUND_C
    for s in steps:
        op, a = s.op, s.op.attrs
        p = f"gfxc_s{s.index}"
        x, y = g.t(s.ins[0]), g.t(s.out)
        n = y.size
        two = s.kind in TWO_INPUT_KINDS and len(s.ins) == 2          # one input when an operand is constant
        sig = (f"int {p}_cpu(const int8_t *x, const int8_t *x2, int8_t *y, int B)" if two
               else f"int {p}_cpu(const int8_t *x, int8_t *y, int B)")
        if s.kind in N_INPUT_KINDS:
            xs_ = ", ".join(f"const int8_t *x{k + 1 if k else ''}" for k in range(len(s.ins)))
            sig = f"int {p}_cpu({xs_}, int8_t *y, int B)"
        h.append(sig + ";")
        body = []
        d = getattr(s, "cpu_desc", None)
        if cpu_plain_conv(s, g):                            # uint8 / asymmetric weights / dilation
            body += _plain_conv_body(s, g, p)
        elif cpu_plain_elementwise(s, g):                   # uint8 / SUB / broadcast ADD, SUB, MUL
            body += _plain_elementwise_body(s, g)
        elif s.kind in ("conv", "dw") and d is not None:      # non-square kernel/stride: CMSIS-NN called directly
            dw = s.kind == "dw" and not s.cpu_conv1           # cin 1 x mult as a conv (cpu_call_desc)
            pr, fn = ("cmsis_nn_dw_conv_params", "arm_depthwise_conv_wrapper_s8") if dw else \
                ("cmsis_nn_conv_params", "arm_convolve_wrapper_s8")
            body += [f"{pr} p = {{0}};",
                     f"p.input_offset = {-a['in_zp']}; p.output_offset = {a['out_zp']};",
                     f"p.stride.h = {d['stride']}; p.stride.w = {d['sw']}; p.padding.h = {d['pad_t']}; "
                     f"p.padding.w = {d['pad_l']}; p.dilation.h = p.dilation.w = 1;",
                     f"p.activation.min = {a['act_min']}; p.activation.max = {a['act_max']};"]
            if dw:
                body.append(f"p.ch_mult = {d['mult']};")
            body += [f"cmsis_nn_per_channel_quant_params q = {{(int32_t *){p}_m0, (int32_t *){p}_sh}};",
                     f"cmsis_nn_dims id = {{1, {d['h']}, {d['w']}, {d['cin']}}}, "
                     f"fd = {{{1 if dw else d['cout']}, {d['k']}, {d['kw']}, {d['cout'] if dw else d['cin']}}}, "
                     f"bd = {{1, 1, 1, {d['cout']}}}, od = {{1, {d['ho']}, {d['wo']}, {d['cout']}}};",
                     "cmsis_nn_context ctx = {gfx_scratch, gfx_scratch_bytes};",
                     f"if ({fn}_get_buffer_size(&p, &id, &fd, &od) > gfx_scratch_bytes) return GFX_ENOMEM;",
                     "for (int b = 0; b < B; b++)",
                     f"    if ({fn}(&ctx, &p, &q, &id, x + (size_t)b * {x.size}, &fd, {p}_w, &bd, {p}_b, &od, "
                     f"y + (size_t)b * {n}) != ARM_CMSIS_NN_SUCCESS) return GFX_EINVAL;",
                     "return GFX_OK;"]
        elif s.kind in ("conv", "fc") or s.cpu_conv1:        # cin 1 x mult depthwise as a conv
            body.append(f"return gfx_cpu_conv(&{p}_cd, x, y, B);")
        elif s.kind == "dw":
            body.append(f"return gfx_cpu_dwconv(&{p}_cd, x, y, B);")
        elif s.kind in ("avgpool", "maxpool") and (x.dtype == "uint8" or a.get("rounding") == "half_up"):
            # plain-C pool: half_up = the plain-C reference avgpool (CMSIS-NN rounds half away from zero), and
            # every uint8 pool (CMSIS-NN arm_avgpool_s8 / arm_max_pool_s8 read the bytes as int8:). uint8 sums
            # are >= 0, so floor((s + k/2) / k) is also TFLite's round half away from zero (ref_avgpool).
            from .lower import _pads, _pair
            fh, fw = _pair(a["filter"])
            sh, sw = _pair(a.get("stride", a["filter"]))
            _, H, W, C = x.shape
            _, ho, wo, _ = y.shape
            pad = a.get("padding", "VALID")
            pt, pl = _pads(H, ho, fh, sh, pad), _pads(W, wo, fw, sw, pad)
            ct = "uint8_t" if x.dtype == "uint8" else "int8_t"
            mx = s.kind == "maxpool"
            acc = "if (!k || v > s) s = v; k++;" if mx else "s += v; k++;"
            res = ("int32_t q = s;" if mx else
                   "int32_t t = s + k / 2, q = t >= 0 ? t / k : -((-t + k - 1) / k);   // floor((s + k/2) / k)")
            body += [f"for (int b = 0; b < B; b++) {{",
                     f"    const {ct} *xb = (const {ct} *)x + (size_t)b * {x.size}; "
                     f"{ct} *yb = ({ct} *)y + (size_t)b * {n};",
                     f"    for (int oy = 0; oy < {ho}; oy++) for (int ox = 0; ox < {wo}; ox++) for (int c = 0; c < {C}; c++) {{",
                     "        int32_t s = 0, k = 0;",
                     f"        for (int ky = 0; ky < {fh}; ky++) {{ int iy = oy * {sh} - {pt} + ky; if (iy < 0 || iy >= {H}) continue;",
                     f"            for (int kx = 0; kx < {fw}; kx++) {{ int ix = ox * {sw} - {pl} + kx; if (ix < 0 || ix >= {W}) continue;",
                     f"                int32_t v = xb[(iy * {W} + ix) * {C} + c]; {acc} }} }}",
                     f"        {res}",
                     f"        yb[(oy * {wo} + ox) * {C} + c] = ({ct})(q < {a['act_min']} ? {a['act_min']} : "
                     f"q > {a['act_max']} ? {a['act_max']} : q);",
                     "    }", "}", "return GFX_OK;"]
        elif s.kind in ("avgpool", "maxpool"):
            from .lower import _pads, _pair
            fh, fw = _pair(a["filter"])
            sh, sw = _pair(a.get("stride", a["filter"]))
            _, H, W, C = x.shape
            _, ho, wo, _ = y.shape
            pad = a.get("padding", "VALID")
            fn = "arm_avgpool_s8" if s.kind == "avgpool" else "arm_max_pool_s8"
            body += ["cmsis_nn_context ctx = {gfx_scratch, gfx_scratch_bytes};"]
            if s.kind == "avgpool":
                body.append(f"if (arm_avgpool_s8_get_buffer_size({wo}, {C}) > gfx_scratch_bytes) return GFX_ENOMEM;")
            body += ["cmsis_nn_pool_params pp;",
                     f"pp.stride.h = {sh}; pp.stride.w = {sw}; pp.padding.h = {_pads(H, ho, fh, sh, pad)}; "
                     f"pp.padding.w = {_pads(W, wo, fw, sw, pad)};",
                     f"pp.activation.min = {a['act_min']}; pp.activation.max = {a['act_max']};",
                     f"cmsis_nn_dims id = {{1, {H}, {W}, {C}}}, fd = {{1, {fh}, {fw}, 1}}, od = {{1, {ho}, {wo}, {C}}};",
                     "for (int b = 0; b < B; b++)",
                     f"    if ({fn}(&ctx, &pp, &id, x + (size_t)b * {x.size}, &fd, &od, y + (size_t)b * {n}) "
                     "!= ARM_CMSIS_NN_SUCCESS) return GFX_EINVAL;",
                     "return GFX_OK;"]
        elif s.kind == "mul":
            if g.t(s.ins[0]).shape != y.shape or len(s.ins) != 2 or g.t(s.ins[1]).shape != y.shape:
                raise ValueError(f"{op.name}: CPU MUL needs two activations of the output shape (no broadcast)")
            body.append(f"return arm_elementwise_mul_s8(x, x2, {-a['z1']}, {-a['z2']}, y, {a['out_zp']}, {a['m']}, "
                        f"{a['sh']}, {a['act_min']}, {a['act_max']}, {n} * B) == ARM_CMSIS_NN_SUCCESS ? GFX_OK : GFX_EINVAL;")
        elif s.kind == "add":
            if len(s.ins) != 2 or g.t(s.ins[0]).shape != y.shape or g.t(s.ins[1]).shape != y.shape:
                raise ValueError(f"{op.name}: CPU ADD needs two activations of the output shape (no broadcast)")
            body.append(f"return arm_elementwise_add_s8(x, x2, {-a['z1']}, {a['m1']}, {a['sh1']}, {-a['z2']}, "
                        f"{a['m2']}, {a['sh2']}, {a['left_shift']}, y, {a['out_zp']}, {a['mo']}, {a['sho']}, "
                        f"{a['act_min']}, {a['act_max']}, {n} * B) == ARM_CMSIS_NN_SUCCESS ? GFX_OK : GFX_EINVAL;")
        elif s.kind == "concat":                      # 8-bit copy: per sample, per outer index, each input's block
            ax = int(a["axis"])
            if not 1 <= ax < len(y.shape):
                raise ValueError(f"{op.name}: CPU CONCATENATION needs a non-batch axis")
            outer = int(np.prod(y.shape[1:ax], dtype=np.int64))
            names = [nm for nm in op.inputs if nm]
            inner = [int(np.prod(g.t(nm).shape[ax:], dtype=np.int64)) for nm in names]
            row = sum(inner)
            for k, nm in enumerate(names):            # a constant input (e.g. a fixed grid embedding) is a
                if g.t(nm).is_const:                  # static array, the same block for every sample
                    body.append(carr(_ctype(g.t(nm).dtype), f"c{k}", g.t(nm).data.reshape(-1), static=True))
            body += ["for (int b = 0; b < B; b++)", f"    for (int o = 0; o < {outer}; o++) {{",
                     f"        int8_t *d = y + ((size_t)b * {outer} + o) * {row};"]
            off, act = 0, 0
            for k, (nm, nk) in enumerate(zip(names, inner)):
                if g.t(nm).is_const:
                    body.append(f"        memcpy(d + {off}, (const int8_t *)c{k} + (size_t)o * {nk}, {nk});")
                else:
                    xn = f"x{act + 1 if act else ''}"
                    act += 1
                    body.append(f"        memcpy(d + {off}, {xn} + ((size_t)b * {outer} + o) * {nk}, {nk});")
                off += nk
            body += ["    }", "return GFX_OK;"]
        elif s.kind == "slice":                       # 8-bit strided copy (begin / size / stride per axis)
            body += _slice_body(s, g)
        elif s.kind == "mean":                        # sum over the reduced axes, requantise (ml.ref_mean)
            body += _mean_body(s, g)
        elif s.kind == "transpose":                   # 8-bit permuted copy (ml.ref_transpose)
            body += _transpose_body(s, g)
        elif s.kind in ("minmax", "prelu", "div"):    # broadcast loop (ml.ref_minmax / ref_prelu /
            body += _plain_elementwise_body(s, g)     # ref_div)
        elif s.kind == "reduce_max":                  # max over the reduced axes (ml.ref_reduce_max)
            body += _reduce_max_body(s, g)
        elif s.kind == "gather":                      # constant-index copy (ml.ref_gather)
            body += _gather_body(s, g)
        elif s.kind == "mirror_pad":                  # index-table copy (ml.ref_mirror_pad)
            body += _mirror_pad_body(s, g)
        elif s.kind == "tconv":                       # transposed conv, gather-form plain-C loop
            body += _tconv_body(s, g)
        elif s.kind == "table":
            body += [f"gfx_lut_cpu((uint8_t *)y, (const uint8_t *)x, {n} * B, {p}_lut);", "return GFX_OK;"]
        elif s.kind == "softmax":
            row = y.shape[-1]
            if x.dtype == "uint8":                    # arm_softmax_s8 read uint8 bytes as int8
                body += [f"arm_softmax_u8((const uint8_t *)x, {n // row} * B, {row}, {a['in_mult']}, {a['in_lshift']}, "
                         f"{a['diff_min']}, (uint8_t *)y);", "return GFX_OK;"]
            else:
                body += [f"arm_softmax_s8(x, {n // row} * B, {row}, {a['in_mult']}, {a['in_lshift']}, {a['diff_min']}, "
                         "y);", "return GFX_OK;"]
        elif s.kind == "reshape":
            body += [f"if (y != x) memmove(y, x, (size_t){n} * B);", "return GFX_OK;"]
        elif s.kind == "pad":
            pads = a["paddings"]
            if tuple(int(v) for v in pads[0]) != (0, 0):
                raise ValueError(f"{op.name}: PAD on the batch axis")
            val = int(a.get("value", y.quant.zp if y.quant is not None else 0))
            h_, w_, c_, pt, pb, pl, pr, c0, c1 = pad_view(x.shape, pads)
            body += [f"gfx_pad_cpu((uint8_t *)y, (const uint8_t *)x, B, {h_}, {w_}, {c_}, {pt}, {pb}, {pl}, {pr}, "
                     f"{c0}, {c1}, {val & 0xFF}u);", "return GFX_OK;"]
        elif s.kind == "quantize":                    # float32 -> 8 bit, AffineQuantize as gfxc ref_quantize
            lo, hi = (-128, 127) if y.dtype == "int8" else (0, 255)
            ct = "int8_t" if y.dtype == "int8" else "uint8_t"
            body += ["const float *xf = (const float *)x;",
                     f"{ct} *yq = ({ct} *)y;",
                     f"for (int i = 0; i < {n} * B; i++) {{",
                     f"    float q = xf[i] / {f32_literal(y.quant.s)};          // float32 divide (ref: x / scale)",
                     "    float a = (q < 0.0f ? -q : q) + 0.5f;",
                     "    float f = a < 8388608.0f ? (float)(int32_t)a : a;     // floor(|q| + 0.5), exact for a >= 0",
                     "    float r = q < 0.0f ? -f : f;",
                     "    // ref: int64 cast then clip; NaN, inf and |r| >= 2^63 cast to INT64_MIN on the host (-> lo)",
                     "    int32_t v = (r == r && (r < 0.0f ? -r : r) < 9223372036854775808.0f)",
                     f"        ? (int32_t)(r > 4096.0f ? 4096.0f : r < -4096.0f ? -4096.0f : r) + ({y.quant.zp}) : {lo};",
                     f"    yq[i] = ({ct})(v < {lo} ? {lo} : v > {hi} ? {hi} : v);",
                     "}", "return GFX_OK;"]
        elif s.kind == "dequantize":                  # 8 bit -> float32: float(double(scale) * (q - zp))
            ct = "int8_t" if x.dtype == "int8" else "uint8_t"
            body += [f"const {ct} *xq = (const {ct} *)x;", "float *yf = (float *)y;",
                     f"for (int i = 0; i < {n} * B; i++) yf[i] = (float)({float(x.quant.s).hex()} * "
                     f"(double)((int32_t)xq[i] - ({x.quant.zp})));", "return GFX_OK;"]
        elif s.kind == "cconv":                       # RGB888 -> 1 channel, rule weights (lower.CCONV_WEIGHTS)
            wr, wg, wb, sh_ = CCONV_WEIGHTS[a.get("rule", "bt601_q8")]
            body += [f"gfx_cconv_cpu((uint8_t *)y, (const uint8_t *)x, {n} * B, {wr}, {wg}, {wb}, {sh_});",
                     "return GFX_OK;"]
        elif s.kind == "resize_bl" and a.get("kernel") == "float":
            body += [f"{p}_resize_f((const uint8_t *)x, (uint8_t *)y, B);", "return GFX_OK;"]
        elif s.kind == "resize_bl":
            body += [f"gfx_resize_bilinear_cpu(&{p}_rs, (const uint8_t *)x, (uint8_t *)y, B);", "return GFX_OK;"]
        elif s.kind == "absdiff":
            x2 = g.t(s.ins[1])
            if len(s.ins) != 2 or x.shape != y.shape or x2.shape != y.shape:
                raise ValueError(f"{op.name}: CPU ABSDIFF needs two activations of the output shape (no broadcast)")
            body += [f"gfx_absdiff_cpu((uint8_t *)y, (const uint8_t *)x, (const uint8_t *)x2, {n} * B, "
                     f"{int(x.dtype == 'int8')});", "return GFX_OK;"]
        elif s.kind == "biquad":
            body += [f"gfx_biquad_cpu(&{p}_bq, (const uint8_t *)x, (uint8_t *)y, {x.shape[1]} * B);", "return GFX_OK;"]
        elif s.kind == "rgb565":
            body += [f"gfx_rgb565_unpack_cpu((uint8_t *)y, (const uint16_t *)(const void *)x, {x.size} * B);",
                     "return GFX_OK;"]
        elif s.kind == "resize_nn":
            from ..ops.image import _nn_index
            if len(x.shape) != 4:
                raise ValueError(f"{op.name}: RESIZE_NEAREST_NEIGHBOR needs NHWC")
            _, H, W, C = x.shape
            _, ho, wo, _ = y.shape
            al, hp = bool(a.get("align_corners", False)), bool(a.get("half_pixel_centers", False))
            # an output row whose source row repeats the previous one is a copy of that output row;
            # a row with the identity column map one memcpy; else a byte copy (C = 1) or a constant-size memcpy (the
            # compiler inlines it; an explicit byte loop was turned back into a library call, 1.7x slower on the
            # ESP32-P4) per pixel through a byte-offset column table
            iy_, ix_ = _nn_index(ho, H, al, hp), _nn_index(wo, W, al, hp)
            ident = wo == W and all(int(v) == i for i, v in enumerate(ix_))
            body += [carr("uint16_t", "iy", iy_, static=True)]
            if not ident:
                body += [carr("uint32_t", "ixc", [int(v) * C for v in ix_], static=True)]
            body += ["for (int b = 0; b < B; b++)",
                     f"    for (int oy = 0; oy < {ho}; oy++) {{",
                     f"        int8_t *d = y + ((size_t)b * {ho} + oy) * {wo * C};",
                     f"        if (oy && iy[oy] == iy[oy - 1]) {{ memcpy(d, d - {wo * C}, {wo * C}); continue; }}",
                     f"        const int8_t *sr = x + ((size_t)b * {H} + iy[oy]) * {W * C};"]
            body += ([f"        memcpy(d, sr, {wo * C});"] if ident else
                     [f"        for (int ox = 0; ox < {wo}; ox++)"
                      + (f" d[ox] = sr[ixc[ox]];" if C == 1 else f" memcpy(d + ox * {C}, sr + ixc[ox], {C});")])
            body += ["    }", "return GFX_OK;"]
        else:
            raise ValueError(f"{op.name}: no CPU emitter for step kind {s.kind}")
        c.append(f"\n// step {s.index} {op.type} {op.name}: {list(x.shape)} -> {list(y.shape)}")
        c.append(sig + "\n{\n" + "\n".join("    " + l for l in body) + "\n}")
        if s.index in pcs:                                  # the generated loop as a second CPU variant
            sig_pc = sig.replace(f"{p}_cpu(", f"{p}_cpu_plainc(", 1)
            h.append(sig_pc + ";")
            c.append(f"// step {s.index}: generated plain-C loop variant (cpu_plainc; the reference arithmetic, "
                     f"bit-identical to the CMSIS-NN variant)")
            c.append(sig_pc + "\n{\n" + "\n".join("    " + l for l in _plain_conv_body(s, g, p)) + "\n}")
    h.append("#endif")
    return "\n".join(h) + "\n", "\n".join(c) + "\n"




# ================================================================ plans
SKIP = "silu_fused"                    # a step choice that emits no code and no output tensor


def step_reads(s: StepInfo, ch: str, gone: set) -> list[str]:
    """Activation tensors the chosen variant has in its placement memory (copied in when they live elsewhere, as the
    planner charges one copy per edge): none for gpu_chained (planes written by the producer); every input that
    exists otherwise, so gpu_silu skips the sigmoid when silu_fused elided it (if the LOGISTIC ran, the sigmoid is
    copied like the planner charges, though the LUT reads only x: a dominated choice the planner does not make).
    silu_fused reads nothing itself but keeps its input edge: the planner charges the copy of x into its placement
    there (the MUL then finds x in place), so the code copies at the same point."""
    if ch == "gpu_chained":
        return []
    return [n for n in s.ins if n not in gone]


def elided(steps: list[StepInfo], plan: "PlanSpec") -> set[str]:
    """Output tensors the plan never materialises: those of silu_fused steps."""
    return {s.out for s, ch in zip(steps, plan.choices) if ch == SKIP}


def _bases(plan) -> list[str]:
    """Variant names without the gamma = 1 suffix: a <v>_g1 twin has the code shape of <v>, only its
    gfx_conv_t (gfxc_s<i>_conv_g1) differs."""
    return [base_variant(c) for c in plan.choices]


def placement(steps: list[StepInfo], g: Graph, plan: PlanSpec, input_memory: str):
    """-> (mem_of tensor, list of (step, tensor, from_mem, to_mem) copies). The plan places each step (rows[i].memory); its output tensor lives there and every input that lives elsewhere is copied in first. The copies are
    checked against the planner's own list (plan_to_dict copies), so code and accounting cannot diverge.
    Every graph input arrives in input_memory (the planner's single model-input memory); graph outputs stay where
    their producer placed them (output_memory None) and run() copies each one out to the caller's buffer."""
    mem_of = {n: input_memory for n in g.inputs}
    copies = []
    gone = elided(steps, plan)
    have = {(n, input_memory) for n in g.inputs}
    for s, row in zip(steps, plan.rows):
        m = row["memory"]
        for n in step_reads(s, row["variant"], gone):
            if (n, m) not in have:
                copies.append((s.index, n, mem_of[n], m))
                have.add((n, m))
        mem_of[s.out] = m
        have.add((s.out, m))
    if plan.copies is not None:
        prod = {s.out: f"s{s.index}_{s.op.type.lower()}" for s in steps}
        # the planner models model-input copies only into source steps (no producer edge; plan_to_dict): a step that
        # reads a graph input next to a produced tensor gets its input copy uncharged, so it is left out of the check
        src = {s.index for s in steps if not any(n in prod for n in s.ins)}
        mine = {(prod.get(n), a, b) for i, n, a, b in copies if n in prod or i in src}
        # the planner charges one copy per consumer edge; a tensor read by two steps in one memory is copied once
        # a copy of an elided tensor (silu_fused output into another memory) is charged by the planner but has nothing
        # to move: the code skips it (a dominated plan choice: co-placing the pair costs nothing)
        skip = {f"s{s.index}_{s.op.type.lower()}" for s, ch in zip(steps, plan.choices) if ch == SKIP}
        theirs = {(c["from_step"], c["from"], c["to"]) for c in plan.copies
                  if c["before_step"] != "to_output" and c["from_step"] not in skip}
        assert mine == theirs, f"plan {plan.name}: copies {sorted(map(str, mine))} != planner {sorted(map(str, theirs))}"
    return mem_of, copies


def direct_inputs(steps: list[StepInfo], g: Graph, plan: PlanSpec, input_memory: str, copies: list) -> dict:
    """{graph input: memory} for the inputs run() copies from the caller's buffer straight into the one memory
    their readers use. The planner's model input arrives in input_memory and every reader placed elsewhere copies it
    in (placement); when no step reads the input in input_memory and there is exactly one such copy, that buffer is
    only a stop on the way (ESP32-P4 pd/vww cpu_only: caller -> L2MEM -> PSRAM, two 230400 B copies): the caller's
    bytes go to the copy's destination at the input copy and the copy is left out. Not for gated plans (the
    destination memory may be off at the frame start) or an input that is also a graph output."""
    if getattr(plan, "mem_gate", None):
        return {}
    gone = elided(steps, plan)
    read_in = {n for s, row in zip(steps, plan.rows) if row["memory"] == input_memory    # as placement() reads
               for n in step_reads(s, row["variant"], gone)}
    out = {}
    for n in g.inputs:
        cs = [(i, a, b) for i, n2, a, b in copies if n2 == n]
        if len(cs) == 1 and cs[0][1] == input_memory and n not in read_in and n not in g.outputs:
            out[n] = cs[0][2]
    return out


def gate_restore(s: StepInfo, ch0: str, batch: int) -> list[str]:
    """gated plan: C lines that rewrite step s's persistent engine-memory bytes after a power-up (they are lost
    at every power-down; plan_buffers lists them as persistent): the conv input planes' zero-point borders and the LUT
    palettes init() built. The planner charges exactly these bytes (Variant static_bytes - list_bytes)."""
    i, p, ch = s.index, f"gfxc_s{s.index}", base_variant(ch0)
    if ch in ("gpu", "gpu_chained"):
        return [f"    gfx_conv_repad(&g{i}_I);"]
    if ch in ("gpu_rows", "gpu_batched"):
        return [f"    gfx_conv_repad(&g{i}_I0);", f"    gfx_conv_repad(&g{i}_I1);"]
    if ch == "gpu_nband":
        return [f"    gfx_conv_repad(&g{i}_I{k});" for k in range(s.nband)]
    if ch == "gpu_inlut":
        return ["    {", "        uint8_t t[256];", "        for (int v = 0; v < 256; v++) t[v] = (uint8_t)(v ^ 0x80);",
                f"        gfx_lut_build(g{i}_ilut, t);", "    }", f"    gfx_conv_repad(&g{i}_I);"]
    if ch in ("gpu_lut", "gpu_silu"):
        if s.lut_unpack:
            raise ValueError("gated plans: RGB565 LUT palettes (ESP32-P4) are not supported")
        return [f"    gfx_lut_build(g{i}_lut, {p}_lut);"]
    return []


def gate_calls(plan: PlanSpec, steps: list[StepInfo], batch: int, uses_gpu: bool) -> dict:
    """gated plan: the code to insert at each phase boundary of run(), from plan_to_dict mem_gate (phases I,
    E_i, K_i, F; gfxc.plan.memgate). Keys: ("start",) before the input copy, ("E", i) at the start of step i (after
    the previous step's post-work), ("K", i) just before step i's core, ("F",) before the output copy, ("end",) after
    it. A power-up rewrites the persistent bytes of every engine step whose core lies in the new on-run."""
    mg = plan.mem_gate or {}
    if not mg:
        return {}
    if len(mg) != 1:
        raise ValueError("gated plans: one gateable memory supported by the code generator")
    (mem, d), = mg.items()
    on, G = list(d["on"]), int(d["groups"])
    n = len(steps)
    pos = [("start",)] + [x for i in range(n) for x in (("E", i), ("K", i))] + [("F",)]
    out: dict = {}
    for q in range(len(on)):
        prev = on[q - 1] if q else False
        if on[q] == prev:
            continue
        if not on[q]:
            out[pos[q]] = [f"    gfxc_mem_set(0);                          // {mem} off: its content is lost"]
            continue
        L = [f"    gfxc_mem_set({G});                          // {mem} on ({G} group(s)), content undefined"]
        if uses_gpu:
            L.append("    gfx_mem_restore();                        // runtime palettes in engine memory")
        q2 = q
        while q2 < len(on) and on[q2]:
            if q2 >= 2 and q2 % 2 == 0 and q2 < len(on) - 1:
                j = (q2 - 2) // 2
                L += gate_restore(steps[j], plan.choices[j], batch)
            q2 += 1
        out[pos[q]] = L
    if on[-1]:
        out[("end",)] = [f"    gfxc_mem_set(0);                          // {mem} off between frames"]
    return out


def plan_buffers(steps: list[StepInfo], g: Graph, plan: PlanSpec, batch: int, input_memory: str, gpu_memory: str,
                 mem_of: dict, copies: list, unit_of: list | None = None,
                 in_mem: dict | None = None) -> tuple[list[A.Buf], list[str]]:
    """Every buffer run() and init() use, with its lifetime in program points (alloc.py), plus the C declarations of
    the GPU instances. Mirrors emit_plan's run() exactly:
      tensor (n, m)  written at its producer step (model input: point 0; copy destination: the consuming step that
                     copies it in), read by every non-chained step that takes n as input in memory m, by copies out
                     of m, and by the output memcpy (point n+1) when n is the model output;
      planes         persistent: gfx_conv_init writes the zero-point borders once; pack (or the previous step's
                     combine_into) rewrites only interior positions every frame;
      accumulators   the step only: the list's first op clears them, the step's combine reads them after the wait;
      LUT palette    persistent (built at init, read by the list).
    unit_of (L1, emit_plan's view): secondary unit of each step (None = primary); each engine has its own lerp list.
    in_mem (direct_inputs): graph inputs written at point 0 into another memory than input_memory (copies
    then holds the run() copies, without the ones direct_inputs removed)."""
    n_steps = len(steps)
    gm = lambda m: "gpu" if m == gpu_memory else "cpu"
    nb = lambda n: nbytes(g, n) * batch
    buf = lambda n, m: f"t_{cname(n)}_{m}"
    pt = lambda s: s.index + 1
    chained_in = {s.ins[0] for s, ch in zip(steps, _bases(plan)) if ch == "gpu_chained"}
    gone = elided(steps, plan)
    first, last, kind = {}, {}, {}

    def write(key, p, k):
        if key not in first:
            first[key], kind[key] = p, k
        last[key] = max(last.get(key, p), p)

    def read(key, p):
        assert key in first and first[key] <= p, f"plan {plan.name}: {key} read at point {p} before it is written"
        last[key] = max(last[key], p)

    for n in g.inputs:
        write((n, (in_mem or {}).get(n, input_memory)), 0, "input")
    copy_at = {}
    for i, n, a, b in copies:
        copy_at.setdefault(i, []).append((n, a, b))
    for s, ch, row in zip(steps, _bases(plan), plan.rows):
        p = pt(s)
        for n, a, b in copy_at.get(s.index, []):
            read((n, a), p)
            write((n, b), p, "copy")
        for n in step_reads(s, ch, gone) if ch != SKIP else []:
            read((n, row["memory"]), p)
        if not (s.out in chained_in and s.out not in g.outputs) and s.out not in gone:
            write((s.out, mem_of[s.out]), p, "tensor")
    for o in g.outputs:
        read((o, mem_of[o]), n_steps + 1)
    slack = {}                       # a gpu_lut / gpu_silu L8 view rounds the bytes up to 8 (l8_shape)
    for s, ch in zip(steps, _bases(plan)):
        if ch in ("gpu_lut", "gpu_silu"):
            n_in = s.lut_in if ch == "gpu_silu" else s.ins[0]
            x = g.t(n_in)
            w, h = l8_shape(nb(n_in), x.shape[-1] * (x.shape[-2] if len(x.shape) >= 3 else 1))
            for key in ((n_in, gpu_memory), (s.out, gpu_memory)):
                slack[key] = max(slack.get(key, 0), w * h)
    bufs = [A.Buf(buf(n, m), gm(m), max(nb(n), slack.get((n, m), 0)), first[(n, m)], last[(n, m)], kind[(n, m)])
            for n, m in sorted(first)]
    insts = []
    for s, ch in zip(steps, _bases(plan)):
        i, p = s.index, pt(s)
        if ch in ("gpu", "gpu_chained", "gpu_inlut"):
            G = s.conv.geom(batch)
            bufs += [A.Buf(f"g{i}_planes", "gpu", 4 * G["plane_words"], -1, A.FOREVER, "planes", ctype="uint32_t"),
                     A.Buf(f"g{i}_acc", "gpu", 4 * G["acc_words"], p, p, "acc", ctype="uint32_t")]
            insts.append(f"static gfx_conv_inst_t g{i}_I;")
            if ch == "gpu_inlut":                    # engine input pack: palette (init) + phase scratch (the step)
                from .lower import inlut_tmp_bytes
                bufs.append(A.Buf(f"g{i}_ilut", "gpu", 1024, -1, A.FOREVER, "lut", ctype="gfx_lut_t"))
                tb = inlut_tmp_bytes(s.conv, batch)
                if tb:
                    bufs.append(A.Buf(f"g{i}_itmp", "gpu", tb, p, p, "acc", ctype="uint8_t"))
        elif ch == "gpu_pool":                       # group planes in / out: the step only (cost.pool_costs work bytes)
            from .lower import pool_geometry
            geo = pool_geometry(s, g, batch)
            if geo.get("c3"):                        # PPA: RGB888 3-channel planes (bytes)
                bufs += [A.Buf(f"g{i}_c3i", "gpu", 3 * geo["G"] * geo["rows"] * geo["W"], p, p, "acc", ctype="uint8_t"),
                         A.Buf(f"g{i}_c3o", "gpu", 3 * geo["G"] * (geo["rows"] // 2) * geo["wo"], p, p, "acc",
                               ctype="uint8_t")]
            else:
                bufs += [A.Buf(f"g{i}_c4i", "gpu", 4 * geo["G"] * geo["rows"] * geo["W"], p, p, "acc", ctype="uint32_t"),
                         A.Buf(f"g{i}_c4o", "gpu", 4 * geo["G"] * (geo["rows"] // 2) * geo["ostride"], p, p, "acc",
                               ctype="uint32_t")]
            insts.append(f"static gfx_cl_t *g{i}_cl;")
        elif ch == "gpu_maxpool":                    # phase planes + t / scratch, the step only (maxpool_costs)
            from .lower import gpu_maxpool_geometry
            geo, _ = gpu_maxpool_geometry(s.op, g, batch, s.mp_lim)
            tb = 4 * geo["Wp"] * geo["blk"] * geo["Hp"]
            bufs += [A.Buf(f"g{i}_mp", "gpu", 4 * geo["nphy"] * geo["nphx"] * geo["NB"] * geo["Hp"] * geo["Wp"], p, p,
                           "acc", ctype="uint32_t"),
                     A.Buf(f"g{i}_mt", "gpu", tb, p, p, "acc", ctype="uint32_t"),
                     A.Buf(f"g{i}_ms", "gpu", tb, p, p, "acc", ctype="uint32_t")]
            insts.append(f"static gfx_cl_t *g{i}_cl;")
            insts.append(f"static const gfx_mpool_t g{i}_M = {{" + ", ".join(
                f".{k} = {geo[k]}" for k in ("h", "w", "c", "ho", "wo", "kh", "kw", "sh", "sw", "pt", "pl", "nphy",
                                              "nphx", "Hp", "Wp", "G", "blk")) +
                f", .xorv = 0x{geo['xorv']:08x}u, .lo = {geo['lo']}, .hi = {geo['hi']}}};")
        elif ch == "gpu_rows":                       # one instance per row band
            for hh, Lb in enumerate(s.conv_rows[:2]):
                G = Lb.geom(1)
                bufs += [A.Buf(f"g{i}_planes{hh}", "gpu", 4 * G["plane_words"], -1, A.FOREVER, "planes",
                               ctype="uint32_t"),
                         A.Buf(f"g{i}_acc{hh}", "gpu", 4 * G["acc_words"], p, p, "acc", ctype="uint32_t")]
                insts.append(f"static gfx_conv_inst_t g{i}_I{hh};")
        elif ch == "gpu_nband":                      # one instance per row band
            from .lower import conv_n_bands
            for hh, (Lb, _, _) in enumerate(conv_n_bands(s.conv, s.nband)):
                G = Lb.geom(1)
                bufs += [A.Buf(f"g{i}_planes{hh}", "gpu", 4 * G["plane_words"], -1, A.FOREVER, "planes",
                               ctype="uint32_t"),
                         A.Buf(f"g{i}_acc{hh}", "gpu", 4 * G["acc_words"], p, p, "acc", ctype="uint32_t")]
                insts.append(f"static gfx_conv_inst_t g{i}_I{hh};")
        elif ch == "gpu_batched":
            G = s.conv.geom(batch // 2)
            for hh in (0, 1):
                bufs += [A.Buf(f"g{i}_planes{hh}", "gpu", 4 * G["plane_words"], -1, A.FOREVER, "planes",
                               ctype="uint32_t"),
                         A.Buf(f"g{i}_acc{hh}", "gpu", 4 * G["acc_words"], p, p, "acc", ctype="uint32_t")]
                insts.append(f"static gfx_conv_inst_t g{i}_I{hh};")
        elif ch == "gpu_lerp":                       # phase planes + accumulators: the step only (cost.lerp_costs)
            bufs += [A.Buf(f"g{i}_lq", "gpu", s.lerp.plane_bytes, p, p, "acc", ctype="uint8_t"),
                     A.Buf(f"g{i}_la", "gpu", s.lerp.acc_bytes, p, p, "acc", ctype="uint8_t")]
        elif ch in ("gpu_lut", "gpu_silu"):
            bufs.append(A.Buf(f"g{i}_lut", "gpu", 1024, -1, A.FOREVER, "lut", ctype="gfx_lut_t"))
            if s.lut_unpack:                         # (ESP32-P4): RGB565 engine output, the step only
                x_ = g.t(s.lut_in if ch == "gpu_silu" else s.ins[0])
                lw, lh = l8_shape(nb(s.lut_in if ch == "gpu_silu" else s.ins[0]),
                                  x_.shape[-1] * (x_.shape[-2] if len(x_.shape) >= 3 else 1))
                bufs.append(A.Buf(f"g{i}_lpx", "gpu", s.lut_unpack * lw * lh, p, p, "acc", ctype="uint8_t"))
            insts.append(f"static gfx_cl_t *g{i}_cl;")
        elif ch in ("gpu_pad", "gpu_copy", "gpu_resize", "gpu_convert"):   # lists over the step's own tensors: no extra buffers
            if ch in ("gpu_convert", "gpu_resize") and s.blit.post:   # (D/AVE RGB565_UNPACK), (D/AVE
                d_ = s.blit.blits[0].d                                # RGB888 resize): ARGB8888 scratch, the step only
                bufs.append(A.Buf(f"g{i}_cvt", "gpu", batch * d_.bh * d_.stride, p, p, "acc", ctype="uint32_t"))
            if ch == "gpu_resize" and s.blit.pre:     # RGBX source scratch (gfx_rgb_to_rgbx_cpu), the step only
                s_ = s.blit.blits[0].s
                bufs.append(A.Buf(f"g{i}_rgbx", "gpu", batch * s_.bh * s_.stride, p, p, "acc", ctype="uint32_t"))
            insts.append(f"static gfx_cl_t *g{i}_cl;")
        elif ch == "gpu_absdiff":                    # scratch for the step only (cost.absdiff_costs work bytes)
            n_ = nb(s.out)
            names = (["u0", "u1"] if g.t(s.ins[0]).dtype == "int8" else []) + ["n", "t"]
            bufs += [A.Buf(f"g{i}_{k}", "gpu", n_, p, p, "acc", ctype="uint8_t") for k in names]
            insts.append(f"static gfx_cl_t *g{i}_cl;")
    uo = unit_of or [None] * len(steps)
    for u in [None] + sorted({u for u in uo if u is not None}, key=uo.index):
        if any(c == "gpu_lerp" and u2 == u for c, u2 in zip(plan.choices, uo)):   # one run-time recorded list shared
            insts.append(f"static gfx_cl_t *{lerp_list(u)};")                      # by every lerp step (newest)
    return bufs, insts


def gpu_align(gpu_memory: str) -> int:
    """Alignment (start and size) of the buffers in the engine-visible arena: the board's limits.align_bytes when it
    is larger than alloc.ALIGN (ESP32-P4: 128 B, engine-written buffers must not share a cache line with CPU-written
    ones: gfx_ppa.c invalidates whole 128 B lines at gfx_cl_wait; M22), else ALIGN."""
    from ..board import load_board
    from .cost import BOARDS
    b = next((k for k, v in BOARDS.items() if v["gpu_mem"] == gpu_memory), None)
    a = load_board(b).value("limits.align_bytes") if b else None
    return max(A.ALIGN, int(a)) if a else A.ALIGN


def lut_align(gpu_memory: str) -> int:
    """Alignment of the LUT palettes in the engine-visible arena: the board's limits.lut_align_bytes (Apollo4 NEMA
    64 B: the engine's palette cache has 64 B lines, so a palette off that boundary splits every group of 16 entries
    over two lines), else gpu_align. The runtime backend aligns the arena itself to at least this."""
    from ..board import load_board
    from .cost import BOARDS
    b = next((k for k, v in BOARDS.items() if v["gpu_mem"] == gpu_memory), None)
    a = load_board(b).value("limits.lut_align_bytes") if b else None
    return max(gpu_align(gpu_memory), int(a)) if a else gpu_align(gpu_memory)


def band_overlap(gpu_memory: str) -> bool:
    """band schedules (gpu_rows / gpu_nband) of the board whose engine memory this is call the split
    list API (gfx_cl_prep before the previous list's wait, gfx_cl_wait_held + gfx_cl_post after the next list's
    submit), so the per-list cache maintenance overlaps the neighbouring list: BOARDS band_maint "overlap" (STM32N6;
    GFXC_N6_BAND_MAINT overrides it for A/B studies, as cost.CostModel.n6_band_mode). False on every other board."""
    from .cost import BOARDS
    b = next((k for k, v in BOARDS.items() if v["gpu_mem"] == gpu_memory), None)
    mode = BOARDS[b].get("band_maint") if b else None
    return mode is not None and (os.environ.get("GFXC_N6_BAND_MAINT") or mode) == "overlap"


def n_lists(s: StepInfo, ch: str) -> int:
    """Command lists one GPU step records: 2 for gpu_batched / gpu_rows, s.nband for gpu_nband, else 1."""
    ch = base_variant(ch)
    return s.nband if ch == "gpu_nband" else 2 if ch in ("gpu_batched", "gpu_rows") else 1


def choice_list_ops(s: StepInfo, ch0: str, g: Graph, batch: int, gpu_memory: str) -> list[int]:
    """Engine ops of each command list step s records for choice ch0 on the primary engine, as emit_plan adds them to
    plan.mem.list_ops (one entry per list); [] for CPU choices, silu_fused and gpu_lerp (one list shared by the plan's
    lerp steps, added once by emit_plan). the D/AVE list heap of a variant (gfxc.pipeline.pin_problem)."""
    ch = base_variant(ch0)
    if not ch.startswith("gpu") or ch == "gpu_lerp":
        return []
    nl = n_lists(s, ch)
    mr = _band_rows(gpu_memory)
    if ch in ("gpu_rows", "gpu_nband"):
        return [list_ops(s, ch0, g, 1, mr, band=k) for k in range(nl)]
    return [list_ops(s, ch0, g, batch // nl, mr)] * nl


def _pool_memory(gpu_memory: str) -> str | None:
    """The CPU memory GFX_CPU_MEM maps to (the first cpu_mems entry that is not the engine memory) on the board whose
    engine memory this is: where secondary unit op pools live (cost.build_problem)."""
    from .cost import BOARDS
    b = next((v for v in BOARDS.values() if v["gpu_mem"] == gpu_memory and v.get("units")), None)
    return next((m for m in b["cpu_mems"] if m != gpu_memory), None) if b else None


def _band_rows(gpu_memory: str) -> int | None:
    """Conv band rows (engine max view height) of the board whose engine memory this is (lower.engine_limits)."""
    from ..board import load_board
    from .cost import BOARDS
    from .lower import engine_limits
    b = next((k for k, v in BOARDS.items() if v["gpu_mem"] == gpu_memory), None)
    return engine_limits(load_board(b))[1] if b else None


def unit_step_ops(s: StepInfo, ch0: str, g: Graph, batch: int) -> int:
    """Ops a step on a secondary engine unit adds to that unit's op pool, as the planner charges them (cost.build_problem
    Variant.static_elsewhere): s = the unit's StepInfo, ch0 its base choice; its lists' ops, and for gpu_lerp its
    chunk of the plan's one shared lerp list (emit_plan sizes the pool by the largest chunk, so charging every lerp step
    over-counts, never under); 0 for silu_fused and CPU choices."""
    ch = base_variant(ch0)
    if not ch.startswith("gpu"):
        return 0
    if ch == "gpu_lerp":
        from .cost import LERP_CHUNK
        return min(LERP_CHUNK, s.lerp.n_passes)
    nl = n_lists(s, ch)
    return list_ops(s, ch0, g, batch // nl, None) * nl


def pool_bytes(ops: int, op_bytes: int) -> int:
    """Bytes a unit op pool of `ops` ops takes in the CPU memory: at least one op (the board build never makes a
    zero-length pool), GFX_CPU_MEM objects 32-byte aligned (board gfx_backend.h)."""
    return -(-max(1, int(ops)) * int(op_bytes) // 32) * 32


def list_ops(s: StepInfo, ch: str, g: Graph, nimg: int, max_rows: int | None = None,
             band: int | None = None) -> int:
    """Engine ops one recorded list of this GPU choice holds (gfx_layers / emit_plan; D/AVE display-list and PPA op
    pool models): conv = taps x MAC row bands + clear bands (+ the engine input pack), pool = one resample per
    chunk, absdiff = 2 sat-subs (3 passes each on D/AVE) + add, LUT = 1, pad = fills + copies."""
    from .lower import (RUNTIME_LIMITS, gpu_pad_geometry, inlut_ops, l8_strips, pool_geometry, row_bands)
    mh = max_rows or min(v[1] for k, v in RUNTIME_LIMITS.items() if k != "ppa")   # conv band rows (the board's)
    ch0, ch = ch, base_variant(ch)
    if ch in ("gpu", "gpu_chained", "gpu_batched", "gpu_inlut", "gpu_rows", "gpu_nband"):
        L = s.conv_g1 if is_g1(ch0) else s.conv
        if ch == "gpu_rows":                       # band: 0 / 1 = row band A / B of gpu_rows
            from .lower import conv_row_bands
            L = conv_row_bands(L)[band or 0]
        if ch == "gpu_nband":                      # band: k = row band k of gpu_nband
            from .lower import conv_n_bands
            L = conv_n_bands(L, s.nband)[band or 0][0]
        G = L.geom(nimg)
        n = len(L.taps) * len(row_bands(G["AH"], mh)) + len(row_bands(2 * G["G"] * G["AH"], mh))
        if ch == "gpu_inlut":
            d, lu = inlut_ops(L, nimg)
            n += len(d) + len(lu)
        return n
    if ch == "gpu_pool":
        return len(pool_geometry(s, g, nimg)["chunks"])
    if ch == "gpu_absdiff":
        return 7
    if ch == "gpu_maxpool":                           # per step a sat-sub (<= 4 passes) + add
        from .lower import gpu_maxpool_geometry, maxpool_schedule
        return 5 * len(maxpool_schedule(gpu_maxpool_geometry(s.op, g, nimg, s.mp_lim)[0]))
    if ch == "gpu_pad" and s.blit is None:            # NEMA L8 pad (the DMA2D pad is a blit plan)
        (h, w, c, pt, pb, pl, pr, _, _), _ = gpu_pad_geometry(s.op, g)
        return len(l8_strips((w + pl + pr) * c)) + nimg * len(l8_strips(w * c))
    if ch in ("gpu_copy", "gpu_resize", "gpu_convert", "gpu_pad"):  # the blits of every sample (pad)
        return nimg * len(s.blit.blits)
    return 1                                          # gpu_lut / gpu_silu


def planner_agreement(steps: list[StepInfo], g: Graph, plan: PlanSpec, batch: int, gpu_memory: str) -> list[dict]:
    """Step-by-step comparison of the emitted buffers (plan.buffers, after emit_plan) with the planner's capacity
    accounting (plan.planner_mem: usage and residency, gfxc.plan.timeline). Per step i and memory m (arena "gpu" for
    the engine memory, else "cpu"; ALIGN-ed bytes on both sides):
      emitted      bytes of the buffers live at point i+1, plus, in the engine memory, the cost model's command-list
                   bytes (the lists sit in the engine heap; the planner counts them as static bytes);
      not_counted  emitted bytes of buffers the planner holds no residency for at step i (must be 0: the planner's
                   peak bounds what the code needs);
      planner_only planner residency bytes the code does not hold at point i+1: the planner keeps a tensor in its
                   home memory until its last consumer; the code frees that buffer after its last read there (later
                   consumers read their copy) and never materialises a tensor on an edge into a gpu_chained step.
    By construction emitted - not_counted == planner - planner_only (tests/test_codegen_alloc.py).
gated plan (plan.mem_gate): the command lists sit in the list heap in plan.gate_heap's memory (TCM), not in
    the engine memory: emitted counts there the cost model's list-heap bytes (plan.mem.list_heap_model, the planner's
    Variant.list_heap_bytes, its static_elsewhere); the heap's fixed bytes are reserved bytes on both sides
    (gfxc.plan.memgate.plan_reserved), outside this comparison."""
    pm = plan.planner_mem
    use = pm["usage"]
    assert all(s.index == k for k, s in enumerate(steps))
    ins = [n for n in g.inputs if any(n in s.ins for s in steps)]          # cost.build_problem graph_inputs order
    name = lambda key: steps[key[1]].out if key[0] == "t" else ins[key[1]]
    res = [(f"t_{cname(name(key))}_{m}", m, lo, hi, b) for key, m, lo, hi, b in pm["residency"]]
    gated = bool(getattr(plan, "mem_gate", None))
    lists = 0.0 if gated else plan.mem.list_bytes_model
    heap = {}
    if gated:                                          # lists in the heap memory instead (see above)
        heap = {m: plan.mem.list_heap_model for m in (getattr(plan, "gate_heap", None) or ())}
        if not heap:
            raise ValueError(f"gated plan {plan.name}: PlanSpec.gate_heap (heap memory) not set")
    arena = lambda m: "gpu" if m == gpu_memory else "cpu"
    # secondary engine unit op pools: static arrays in the CPU memory (GFX_CPU_MEM), counted by the planner as its
    # variants' static_elsewhere there; the emitted side takes the same per-step charges (plan.unit_pool_model)
    upool = sum((getattr(plan, "unit_pool_model", None) or {}).values())
    pmem = _pool_memory(gpu_memory) if upool else None
    out = []
    for s in steps:
        i = s.index
        live = {b.name: b for b in A.live_at(plan.buffers, i + 1)}
        held = {nm for nm, m, lo, hi, b in res if lo <= i <= hi}
        for m in sorted(set(use[i]) | {r["memory"] for r in plan.rows} | set(heap)):
            ar = arena(m)
            ars = (ar, "acc") if ar == "gpu" else (ar,)          # the accumulator arena is engine memory too
            em = sum(A.aligned(b.size) for b in live.values() if b.arena in ars) + (lists if ar == "gpu" else 0.0) \
                + heap.get(m, 0.0) + (upool if m == pmem else 0.0)
            nc = sum(A.aligned(b.size) for b in live.values() if b.arena in ars and b.kind in ("tensor", "copy", "input")
                     and b.name not in held)
            po = sum(b for nm, mm, lo, hi, b in res if mm == m and lo <= i <= hi and nm not in live)
            out.append({"step": i, "memory": m, "emitted": em, "not_counted": nc, "planner_only": po,
                        "planner": use[i].get(m, 0)})
    return out


def emit_plan(steps: list[StepInfo], g: Graph, plan: PlanSpec, batch: int, input_memory: str, gpu_memory: str,
              meta: str) -> str:
    """plan_<name>.c of one plan. A plan with secondary engine unit variants (<b>@<u>, L1) is emitted from the steps
    and choices it runs: the unit's step (StepInfo.units[u]) and base name b for those steps (_unit_view), the
    unit's code renamed to its backend (UNIT_RUNTIME); the attributes emit sets (buffers, arena, lists) land on
    `plan`. Its engine memory must be the primary's (gpu_memory; pipeline.emit_c checks the cost entry)."""
    from .lower import split_unit
    if not any(split_unit(c)[1] for c in plan.choices):
        return _emit_plan(steps, g, plan, batch, input_memory, gpu_memory, meta)
    units = plan_units(steps, plan.choices)
    bad = sorted(u for u, e in units.items() if e not in UNIT_RUNTIME)
    if bad:
        raise CompileError(f"plan {plan.name}: no code generator for secondary engine unit variants of "
                           f"{', '.join(f'{u} ({units[u]})' for u in bad)} (emit.UNIT_RUNTIME)")
    if getattr(plan, "mem_gate", None):
        raise CompileError(f"gated plan {plan.name}: engine memory power per step with secondary engine "
                           "units is not supported")
    es, ep, uo = _unit_view(steps, plan)
    text = _emit_plan(es, g, ep, batch, input_memory, gpu_memory, meta, uo, units)
    for k, v in vars(ep).items():               # what emit set (buffers, arena, mem, nlists, ...)
        if k not in ("choices", "rows"):
            setattr(plan, k, v)
    return text


def _unit_view(steps: list[StepInfo], plan: PlanSpec):
    """(steps, plan, unit per step) as the emitter runs them: a unit choice <b>@<u> on step i becomes the unit's
    step s.units[u] with choice b (and planner row variant b); every other step and field is as it was."""
    import copy
    from .lower import split_unit
    es, uo, ch, rows = [], [], [], []
    for s, c, r in zip(steps, plan.choices, plan.rows):
        b, u0 = split_unit(c)
        u = choice_unit(c)[1]
        es.append(s if u0 is None else s.units[u0])
        uo.append(u)
        ch.append(b)
        rows.append(r if u0 is None else {**r, "variant": split_unit(r["variant"])[0]})
    ep = copy.copy(plan)
    ep.choices, ep.rows = ch, rows
    return es, ep, uo


def _emit_plan(steps: list[StepInfo], g: Graph, plan: PlanSpec, batch: int, input_memory: str, gpu_memory: str,
               meta: str, unit_of: list | None = None, units: dict | None = None) -> str:
    """emit_plan on the emitter's view: unit_of[i] = secondary unit step i runs on (None = primary), units = {unit:
    engine} of the plan (both None for a plan on the primary engine only)."""
    uo = unit_of or [None] * len(steps)
    units = units or {}
    # L1: a unit step's text under its backend's names; wake / gate lines (all engines, below) are kept as they are
    ren = lambda lines, u, keep=(): [l if u is None or l in keep else unit_rename(l, units[u]) for l in lines]
    sym = lambda s, u: f"gfxc_s{s.index}" if u is None else unit_sym(s.index, u)
    P = cname(plan.name)
    mem_of, copies = placement(steps, g, plan, input_memory)
    in_mem = direct_inputs(steps, g, plan, input_memory, copies)      # caller input straight to its reader
    copies = [c for c in copies if not (c[1] in in_mem and c[2] == input_memory)]
    copy_at = {}
    for i, n, a, b in copies:
        copy_at.setdefault(i, []).append((n, a, b))
    attr = lambda m: "GFX_GPU_MEM" if m == gpu_memory else "GFX_CPU_MEM"
    # GPU power follows the plan even when no step runs on the engine (a plan may keep it powered: the planner charges
    # those wakes / idle power, so the code does the same)
    uses_gpu = any(r["engine"] != "cpu" or r["gpu"] == "on" for r in plan.rows) or plan.between_on
    powered = gpu_memory in (plan.powered or [gpu_memory])
    retained = gpu_memory in (plan.retained or [gpu_memory])
    # separately powered groups of the engine memory the plan's bytes reach (Apollo4 SSRAM: 1 = lower 1 MB, 2 = both)
    groups = (1 + int((plan.metrics.get("mem_extra_groups") or {}).get(gpu_memory, 0))) if powered else 0
    buf = lambda n, m: f"t_{cname(n)}_{m}"
    L = [f"// plan_{P}.c - generated by gfxc.codegen; do not edit. Plan '{plan.name}' "
         f"(chosen for: {', '.join(plan.objectives) or '-'})", f"// {meta}",
         "// predicted: " + ", ".join(f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}"
                                      for k, v in plan.metrics.items() if not isinstance(v, (list, dict))),
         "#include <string.h>", '#include "gfxc_model.h"', '#include "gfxc_tables.h"', '#include "gfxc_steps.h"', ""]
    if any(s.lut_unpack and base_variant(c) in ("gpu_lut", "gpu_silu") for s, c in zip(steps, plan.choices)):
        L.insert(-1, '#include "gfx_ppa.h"                   // gfx_ppa_lut_build565 / gfx_ppa_lut_unpack')
    for u, e in units.items():                       # L1: the unit's renamed API
        L.insert(-1, f'#include "{UNIT_RUNTIME[e]["header"]}"                   // engine unit {u}: {e} backend '
                     f'({UNIT_RUNTIME[e]["prefix"]}*, L1)')
    # Buffers live in two arenas shared by all plans (one plan runs at a time; init re-records its lists and re-fills
    # its plane borders), so an image holding several plans needs the largest plan's memory, not the sum. Within a
    # plan, buffers with disjoint lifetimes share bytes (alloc.py: live-range allocation over run()'s program points).
    nb = lambda n: nbytes(g, n) * batch
    bufs, insts = plan_buffers(steps, g, plan, batch, input_memory, gpu_memory, mem_of, copies, in_mem=in_mem,
                               **({"unit_of": uo} if units else {}))
    if getattr(plan, "acc_split", False):            # conv accumulators in their own arena (own SRAM block)
        for b in bufs:
            if b.kind == "acc" and CONV_ACC_RE.fullmatch(b.name):
                assert not b.persistent, b.name       # step-local only: models may share the pinned region
                b.arena = "acc"
    ga, la = gpu_align(gpu_memory), lut_align(gpu_memory)
    for b in bufs:                                    # engine-visible arenas: the board's alignment (M22)
        if b.arena in ("gpu", "acc"):
            b.align = max(ga, la) if b.kind == "lut" else ga     # LUT palettes: limits.lut_align_bytes
    arena = A.assign(bufs)
    errs = A.check(bufs)
    if errs:                                          # never emit an unsafe layout
        raise AssertionError(f"plan {plan.name}: buffer allocation conflicts: {errs[:5]}")
    aname = {"gpu": "gfxc_arena_gpu", "cpu": "gfxc_arena_cpu", "acc": "gfxc_arena_acc"}
    L.append(f"// buffers: live-range allocation (gfxc.codegen.alloc); points 0 = input copy, i+1 = step i, "
             f"{len(steps) + 1} = output copy; persistent = all points incl. init")
    for b in sorted(bufs, key=lambda b: (b.arena, b.offset, b.name)):
        life = "persistent" if b.persistent else f"points {b.first}..{b.last}"
        L.append(f"static {b.ctype} *const {b.name} = ({b.ctype} *)({aname[b.arena]} + {b.offset});   "
                 f"// {b.size} B, {b.kind}, {life}")
    L += insts
    plan.nlists = sum(n_lists(s, ch) for s, ch in zip(steps, _bases(plan)) if ch.startswith("gpu") and ch != SKIP)
    L += [f"#if GFX_MAX_CL < {plan.nlists}",
          f'#error "plan {plan.name} records {plan.nlists} command lists: build the runtime with -DGFX_MAX_CL={plan.nlists} or more"',
          "#endif"]
    plan.arena = {"GFX_GPU_MEM": arena.get("gpu", 0), "GFX_CPU_MEM": arena.get("cpu", 0)}
    if arena.get("acc"):
        plan.arena["GFX_ACC_MEM"] = arena["acc"]
    plan.buffers = bufs
    plan.mem = A.report(bufs, arena)
    uops = {u: [] for u in units}                                   # L1: ops of each unit's own list pool
    upool = {u: 0 for u in units}               # the planner's charge for those pools (bytes, unit_step_ops per step)
    for s, row, ch, ch0, u in zip(steps, plan.rows, _bases(plan), plan.choices, uo):   # command-list bytes the cost model charges (static in
        v = next(v for v in s.variants if v.name == row["variant"])   # the GPU memory), and per recorded list
        lb = float(v.cost["mem"].get(row["memory"], {}).get("list_bytes", 0.0)) if getattr(v, "cost", None) else 0.0
        plan.mem.list_bytes_model += lb
        if ch.startswith("gpu") and ch != SKIP:              # the planner's list_heap_bytes of the variant
            from .cost import _list_heap
            plan.mem.list_heap_model += _list_heap(lb, n_lists(s, ch))
        if u is not None:                     # a unit's lists live in its own pool, not the primary engine's heap
            if ch.startswith("gpu") and ch != "gpu_lerp":
                uops[u] += [list_ops(s, ch0, g, batch // n_lists(s, ch), None)] * n_lists(s, ch)
            n_u = unit_step_ops(s, ch0, g, batch)
            upool[u] += pool_bytes(n_u, UNIT_RUNTIME[units[u]]["pool_op_bytes"]) if n_u else 0
            continue
        if ch.startswith("gpu") and ch != "gpu_lerp":                # gpu_lerp: one shared list, added below
            nl = n_lists(s, ch)
            plan.mem.lists += [lb / nl] * nl
            mr = _band_rows(gpu_memory)                              # the board's conv band rows
            if ch in ("gpu_rows", "gpu_nband"):                      # one list per row band
                plan.mem.list_ops += [list_ops(s, ch0, g, 1, mr, band=k) for k in range(nl)]
            else:
                plan.mem.list_ops += [list_ops(s, ch0, g, batch // nl, mr)] * nl
    if any(c == "gpu_lerp" and u is None for c, u in zip(plan.choices, uo)):
        from .cost import LERP_CHUNK
        plan.mem.lists.append(0.0)
        plan.mem.list_ops.append(min(LERP_CHUNK, max(s.lerp.n_passes for s, c, u in zip(steps, plan.choices, uo)
                                                     if c == "gpu_lerp" and u is None)))
    if units:
        from .cost import LERP_CHUNK
        for u in uops:
            lp = [s.lerp.n_passes for s, c, u2 in zip(steps, plan.choices, uo) if c == "gpu_lerp" and u2 == u]
            if lp:
                uops[u].append(min(LERP_CHUNK, max(lp)))
        plan.unit_list_ops = uops
        plan.unit_pool_model = upool
        plan.unit_engines = dict(units)
        for u, e in units.items():                   # the unit's op pool (a runtime build constant) holds them all
            mac, dflt = UNIT_RUNTIME[e]["max_ops"]
            L += [f"#if (defined({mac}) ? {mac} : {dflt}) < {sum(uops[u])}",
                  f'#error "plan {plan.name} records {sum(uops[u])} {e} ops on engine unit {u}: build its runtime with '
                  f'-D{mac}={sum(uops[u])} or more"', "#endif"]
    gidx = {"gpu": 0, "cpu": 1, "acc": 2}
    L.append("// buffer table (host checks: dead bytes are poisoned at every step mark, gfxc_step_mark)")
    L.append(f"static const gfxc_buf_t bufs[{max(len(bufs), 1)}] = {{")
    L += [f"    {{{gidx[b.arena]}, {b.offset}, {b.span}, {b.first}, {min(b.last, 1 << 30)}}},   // {b.name}"
          for b in bufs] or ["    {0}"]
    L.append("};")
    nxt = {i: steps[i + 1] for i in range(len(steps) - 1)}
    # init
    gc = gate_calls(plan, steps, batch, uses_gpu)
    if gc:
        retained = False
        L += ["#if defined(AM_PART_APOLLO4P) && !defined(VMEM_TCM)",
              f'#error "plan {plan.name} powers {gpu_memory} per step: build the image with -DVMEM_TCM '
              '(engine list heap in TCM)"', "#endif"]
    I = ["static int init(void)", "{",
         f"    // memories: powered {plan.powered}, retained between frames {plan.retained}" +
         (f"; {gpu_memory} powered per step phase (gated plan)" if gc else ""),
         f"    gfxc_mem_config({groups}, {int(retained)});      // engine memory ({gpu_memory}) groups powered / retention",
         *([] if not getattr(plan, "acc_model", False) else
           ["#if GFXC_ACC_PINNED                          // accumulators in their own SRAM block, before the",
            "    if (gfx_acc_pin(gfxc_arena_acc, GFXC_ARENA_ACC)) return GFX_ENOMEM;   // constants are placed",
            "#endif"]),
         *([] if not getattr(plan, "ppa_pool", False) else
           ["#ifdef GFX_HAS_PPA_POOL                     // descriptor pool sized to the image's recorded ops,",
            "    if (gfx_ppa_pool_ops(GFXC_PPA_POOL_OPS)) return GFX_ENOMEM;   // taken before the constants are placed",
            "#endif"]),
         "    gfxc_const_init();                        // place the constants once (no-op without placement)",
         "    int e = GFX_OK;", "    gfx_cl_t *cl = NULL;", "    (void)cl;", "    (void)e;"]
    # (STM32N6 engine units): an engine the plan never runs is never initialised, clocked or woken (the
    # GPU2D gfx_init = clock on + nema_init; idle clock power); plans without a secondary unit are unchanged
    eng = [None if base_variant(c) in ("cpu", SKIP) or base_variant(c).startswith("cpu_") else ("" if u is None else u)
           for c, u in zip(plan.choices, uo)]
    prim_used = not units or "" in eng
    if uses_gpu and prim_used:
        I += ["    if ((e = gfx_init())) return e;"]
    if uses_gpu:
        I += [unit_rename("    if ((e = gfx_init())) return e;", e_) + f"   // engine unit {u}" for u, e_ in units.items()]
    marks = []                                       # L1: (first init line, unit) per step, renamed after the loop
    for s, ch0, u in zip(steps, plan.choices, uo):
        marks.append((len(I), u))
        i, p, ch = s.index, sym(s, u), base_variant(ch0)
        cv = f"{p}_conv_g1" if is_g1(ch0) else f"{p}_conv"      # the twin's gamma 1 tables
        if ch in ("gpu", "gpu_chained"):
            I += ["    if (!(cl = gfx_cl_create())) return GFX_ENOMEM;",
                  f"    if ((e = gfx_conv_init(&g{i}_I, &{cv}, {batch}, g{i}_planes, g{i}_acc, cl, NULL, NULL))) return e;"]
        elif ch == "gpu_rows":
            for hh in (0, 1):
                I += ["    if (!(cl = gfx_cl_create())) return GFX_ENOMEM;",
                      f"    if ((e = gfx_conv_init(&g{i}_I{hh}, &{cv}_r{hh}, 1, g{i}_planes{hh}, g{i}_acc{hh}, cl, NULL, NULL))) return e;"]
        elif ch == "gpu_nband":                      # one list per row band
            for hh in range(s.nband):
                I += ["    if (!(cl = gfx_cl_create())) return GFX_ENOMEM;",
                      f"    if ((e = gfx_conv_init(&g{i}_I{hh}, &{cv}_b{hh}, 1, g{i}_planes{hh}, g{i}_acc{hh}, cl, NULL, NULL))) return e;"]
        elif ch == "gpu_batched":
            for hh in (0, 1):
                I += ["    if (!(cl = gfx_cl_create())) return GFX_ENOMEM;",
                      f"    if ((e = gfx_conv_init(&g{i}_I{hh}, &{cv}, {batch // 2}, g{i}_planes{hh}, g{i}_acc{hh}, cl, NULL, NULL))) return e;"]
        elif ch == "gpu_inlut":                      # input pack on the engine: u8 = byte ^ 0x80 broadcast (int8 in)
            from .lower import inlut_tmp_bytes
            L_ = s.conv
            tmp = f"g{i}_itmp" if inlut_tmp_bytes(L_, batch) else "NULL"
            I += ["    {",
                  "        uint8_t t[256];",
                  "        for (int v = 0; v < 256; v++) t[v] = (uint8_t)(v ^ 0x80);",
                  f"        gfx_lut_build(g{i}_ilut, t);",
                  f"        gfx_buf_t raw = gfx_buf({buf(s.ins[0], gpu_memory)}, {L_.w}, {L_.h * batch}, {L_.w}, GFX_L8, "
                  "GFX_MEM_GPU);",
                  "        if (!(cl = gfx_cl_create())) return GFX_ENOMEM;",
                  f"        if ((e = gfx_conv_init_inlut(&g{i}_I, &{cv}, {batch}, g{i}_planes, g{i}_acc, cl, &raw, "
                  f"g{i}_ilut, {tmp}))) return e;",
                  "    }"]
        elif ch == "gpu_pool":                       # stacked 4-channel group planes, 2:1 bilinear per chunk
            from .lower import pool_geometry
            geo = pool_geometry(s, g, batch)
            rows, W, wo, os_ = geo["rows"], geo["W"], geo["wo"], geo["ostride"]
            pl, nl, fm = ("c3", 3, "GFX_RGB888") if geo.get("c3") else ("c4", 4, "GFX_RGBA8888")
            I += [f"    if (!(g{i}_cl = gfx_cl_create())) return GFX_ENOMEM;",
                  f"    if ((e = gfx_cl_begin(g{i}_cl))) return e;",
                  "    {",
                  f"        gfx_buf_t si = gfx_buf(g{i}_{pl}i, {W}, {geo['G'] * rows}, {nl * W}, {fm}, GFX_MEM_GPU);",
                  f"        gfx_buf_t so = gfx_buf(g{i}_{pl}o, {os_}, {geo['G'] * (rows // 2)}, {nl * os_}, {fm}, "
                  "GFX_MEM_GPU);"]
            for g0, ng in geo["chunks"]:
                I += [f"        {{ gfx_buf_t s_ = gfx_view(&si, 0, {g0 * rows}, {W}, {ng * rows}), "
                      f"d_ = gfx_view(&so, 0, {g0 * (rows // 2)}, {wo}, {ng * (rows // 2)});",
                      f"          if ((e = gfx_avgpool2_rec(&d_, &s_))) {{ gfx_cl_end(g{i}_cl); return e; }} }}"]
            I += ["    }",
                  f"    if ((e = gfx_cl_end(g{i}_cl))) return e;"]
        elif ch == "gpu_maxpool":                    # in-place running max on the stacked phase planes
            from .lower import gpu_maxpool_geometry
            geo, _ = gpu_maxpool_geometry(s.op, g, batch, s.mp_lim)
            Wp, rows, tr = geo["Wp"], geo["nphy"] * geo["nphx"] * geo["NB"] * geo["Hp"], geo["blk"] * geo["Hp"]
            I += [f"    if (!(g{i}_cl = gfx_cl_create())) return GFX_ENOMEM;",
                  f"    if ((e = gfx_cl_begin(g{i}_cl))) return e;",
                  "    {",
                  f"        gfx_buf_t P = gfx_buf(g{i}_mp, {Wp}, {rows}, {4 * Wp}, GFX_RGBA8888, GFX_MEM_GPU), "
                  f"T = gfx_buf(g{i}_mt, {Wp}, {tr}, {4 * Wp}, GFX_RGBA8888, GFX_MEM_GPU), "
                  f"S = gfx_buf(g{i}_ms, {Wp}, {tr}, {4 * Wp}, GFX_RGBA8888, GFX_MEM_GPU);",
                  f"        if ((e = gfx_mpool_rec(&g{i}_M, {batch}, &P, &T, &S))) {{ gfx_cl_end(g{i}_cl); return e; }}",
                  "    }",
                  f"    if ((e = gfx_cl_end(g{i}_cl))) return e;"]
        elif ch in ("gpu_lut", "gpu_silu"):            # gpu_silu: the composed SiLU table over x
            n_in = s.lut_in if ch == "gpu_silu" else s.ins[0]
            x = g.t(n_in)
            w, hgt = l8_shape(nb(n_in), x.shape[-1] * (x.shape[-2] if len(x.shape) >= 3 else 1))
            # (ESP32-P4, s.lut_unpack 2): RGB565 pixels whose low byte is the table byte into g<i>_lpx
            dst = (f"gfx_buf(g{i}_lpx, {w}, {hgt}, {s.lut_unpack * w}, GFX_RGB565, GFX_MEM_GPU)" if s.lut_unpack else
                   f"gfx_buf({buf(s.out, gpu_memory)}, {w}, {hgt}, {w}, GFX_L8, GFX_MEM_GPU)")
            I += [f"    gfx_ppa_lut_build565(g{i}_lut, {p}_lut);" if s.lut_unpack else
                  f"    gfx_lut_build(g{i}_lut, {p}_lut);",
                  f"    if (!(g{i}_cl = gfx_cl_create())) return GFX_ENOMEM;",
                  f"    if ((e = gfx_cl_begin(g{i}_cl))) return e;",
                  "    {",
                  f"        gfx_buf_t s = gfx_buf({buf(n_in, gpu_memory)}, {w}, {hgt}, {w}, GFX_L8, GFX_MEM_GPU);",
                  f"        gfx_buf_t d = {dst};",
                  f"        if ((e = gfx_lut(&d, &s, g{i}_lut))) {{ gfx_cl_end(g{i}_cl); return e; }}",
                  "    }",
                  f"    if ((e = gfx_cl_end(g{i}_cl))) return e;"]
        elif ch == "gpu_pad" and s.blit is None:      # NEMA L8 pad (the DMA2D pad is a blit plan below)
            from .lower import gpu_pad_geometry, l8_strips
            (h_, w_, c_, pt, pb, pl, pr, _, _), _ = gpu_pad_geometry(s.op, g)
            yt = g.t(s.out)
            val = int(s.op.attrs.get("value", yt.quant.zp if yt.quant is not None else 0)) & 0xFF
            ow, oh, iw = (w_ + pl + pr) * c_, h_ + pt + pb, w_ * c_
            I += [f"    if (!(g{i}_cl = gfx_cl_create())) return GFX_ENOMEM;",
                  f"    if ((e = gfx_cl_begin(g{i}_cl))) return e;",
                  "    {",
                  f"        gfx_buf_t d = gfx_buf({buf(s.out, gpu_memory)}, {ow}, {oh * batch}, {ow}, GFX_L8, GFX_MEM_GPU);"]
            for o, sw in l8_strips(ow):              # column strips <= GPU_L8_MAX_W bytes (lower.gpu_pad_geometry)
                I += [f"        {{ gfx_buf_t f = gfx_view(&d, {o}, 0, {sw}, {oh * batch});",
                      f"          if ((e = gfx_fill(&f, {val}u))) {{ gfx_cl_end(g{i}_cl); return e; }} }}   // pad byte"]
            I += [f"        for (int b = 0; b < {batch}; b++) {{",
                  f"            gfx_buf_t sb = gfx_buf({buf(s.ins[0], gpu_memory)} + (size_t)b * {h_ * iw}, {iw}, {h_}, "
                  f"{iw}, GFX_L8, GFX_MEM_GPU);"]
            for o, sw in l8_strips(iw):
                I += [f"            {{ gfx_buf_t sv = gfx_view(&sb, {o}, 0, {sw}, {h_}), "
                      f"dv = gfx_view(&d, {pl * c_ + o}, b * {oh} + {pt}, {sw}, {h_});",
                      f"              if ((e = gfx_copy(&dv, &sv))) {{ gfx_cl_end(g{i}_cl); return e; }} }}"]
            I += ["        }",
                  "    }",
                  f"    if ((e = gfx_cl_end(g{i}_cl))) return e;"]
        elif ch in ("gpu_copy", "gpu_resize", "gpu_convert", "gpu_pad"):   # crop / resize blits per sample
            # (gfxc.codegen.preproc; gpu_pad here = the DMA2D pad blits)
            from .preproc import emit_init
            if s.blit.post:                           # the blits write the step's ARGB8888 scratch
                d_, s_ = s.blit.blits[0].d, s.blit.blits[0].s
                src_, sb_ = ((f"g{i}_rgbx", s_.bh * s_.stride) if s.blit.pre else    # and read the RGBX one
                             (buf(s.ins[0], gpu_memory), nbytes(g, s.ins[0])))
                I += emit_init(s.blit, i, src_, f"g{i}_cvt", batch, sb_, d_.bh * d_.stride)
            else:
                I += emit_init(s.blit, i, buf(s.ins[0], gpu_memory), buf(s.out, gpu_memory), batch,
                               nbytes(g, s.ins[0]), nbytes(g, s.out))
        elif ch == "gpu_absdiff":
            w, hgt = rgba_view(nb(s.out))
            int8_in = g.t(s.ins[0]).dtype == "int8"
            srcs = [f"g{i}_u0", f"g{i}_u1"] if int8_in else [buf(n, gpu_memory) for n in s.ins]
            mk = lambda nm, b_: f"gfx_buf_t {nm} = gfx_buf({b_}, {w}, {hgt}, {4 * w}, GFX_RGBA8888, GFX_MEM_GPU);"
            I += [f"    if (!(g{i}_cl = gfx_cl_create())) return GFX_ENOMEM;",
                  f"    if ((e = gfx_cl_begin(g{i}_cl))) return e;",
                  "    {",
                  f"        {mk('a', srcs[0])}", f"        {mk('b', srcs[1])}",
                  f"        {mk('d', buf(s.out, gpu_memory))}", f"        {mk('n', f'g{i}_n')}",
                  f"        {mk('t', f'g{i}_t')}",
                  f"        if ((e = gfx_absdiff_rec(&d, &a, &b, &n, &t))) {{ gfx_cl_end(g{i}_cl); return e; }}",
                  "    }",
                  f"    if ((e = gfx_cl_end(g{i}_cl))) return e;"]
    for k, (n0, u) in enumerate(marks):
        if u is not None:
            n1 = marks[k + 1][0] if k + 1 < len(marks) else len(I)
            I[n0:n1] = ren(I[n0:n1], u)
    for u in [None] + list(units):                   # created last: gfx_lerp_run re-records it chunk by chunk, which
        if any(c == "gpu_lerp" and u2 == u for c, u2 in zip(plan.choices, uo)):   # (one list per engine's pool)
            I += ren([f"    if (!({lerp_list(u)} = gfx_cl_create())) return GFX_ENOMEM;   // reuses its op slots only "
                      "as the newest list"], u)
    # gate depth per gate (gfxc.plan.gating; GFX_GATE_LEVEL is a no-op on backends with one depth)
    glv = plan.gate_levels or {}
    lvl = lambda L: [f"    GFX_GATE_LEVEL({int(L)});"] if L is not None else []
    # L1: one shared engine power state: every power-on / gate of the plan acts on every engine it uses
    allpw = lambda line, es=None: "\n".join(([line] if prim_used and (es is None or "" in es) else []) +
                                            [unit_rename(line, e_) for u_, e_ in units.items() if es is None or u_ in es])

    def seg_engines(i):     # engines of the on-segment that starts with step i's wake (to the next gate)
        if not units:
            return None
        es = set()
        for j in range(i, len(steps)):
            if eng[j] is not None:
                es.add(eng[j])
            if plan.rows[j]["gate_after"]:
                break
        return es
    seg_of, cur_es = {}, None
    for j, r_ in enumerate(plan.rows):
        if r_["wake_before"]:
            cur_es = seg_engines(j)
        seg_of[j] = cur_es
    if uses_gpu and not plan.between_on:
        I += lvl(glv.get("between"))
        I.append(allpw("    if ((e = gfx_gate_ok(gfx_power_gate()))) return e;   // between frames: GPU gated"))
    if gc:
        I.append(f"    gfxc_mem_set(0);                          // gated plan: {gpu_memory} off until a phase needs it")
    I += ["    return GFX_OK;", "}"]
    # run
    R = ["static int run(const int8_t *in, int8_t *out)", "{", "    int e = GFX_OK;"]
    bov = band_overlap(gpu_memory)                # split list API in band schedules (N6)
    R += gc.get(("start",), [])
    ins, outs = io_layout(g, g.inputs), io_layout(g, g.outputs)
    im = lambda n: in_mem.get(n, input_memory)     # straight into the only reader's memory
    tag = lambda n: f"   // to its reader's {in_mem[n]}" if n in in_mem else ""
    if len(ins) == 1:
        R.append(f"    memcpy({buf(g.inputs[0], im(g.inputs[0]))}, in, {nb(g.inputs[0])});{tag(g.inputs[0])}")
    else:                                         # packed per sample (gfxc_model.h GFXC_IN_*) -> one buffer per input
        R.append(f"    for (int b = 0; b < {batch}; b++) {{")
        R += [f"        memcpy((uint8_t *){buf(n, im(n))} + (size_t)b * {sz}, in + (size_t)b * {sum(z for *_, z in ins)}"
              f" + {off}, {sz});   // {n}{' -> ' + in_mem[n] + '' if n in in_mem else ''}"
              for n, off, sz in ins]
        R.append("    }")
    R.append("    GFXC_STEP_MARK(0);")
    # frame-boundary power (gfxc.plan.timeline start_state / finish): the rows only carry wake/gate actions of GPU-on
    # steps, so a plan with the GPU on between frames and a gated first (last) step gates it at the frame start
    # (powers it again after the output copy)
    edge_on = uses_gpu and plan.between_on
    if edge_on and plan.rows[0]["gpu"] == "gated":
        R += lvl(glv.get("start"))
        R.append(allpw("    if ((e = gfx_gate_ok(gfx_power_gate()))) return e;   // GPU on between frames, gated from step 0"))
    for s, ch0, row, u in zip(steps, plan.choices, plan.rows, uo):
        i, p, ch = s.index, sym(s, u), base_variant(ch0)
        v = next(v for v in s.variants if v.name == ch0)
        n0 = len(R)
        R.append(f"    // step {i} {s.op.type} {s.op.name}: {ch0}{'' if u is None else '@' + u}, GPU {row['gpu']}")
        R += gc.get(("E", i), [])
        if gc.get(("K", i)) and not (ch == "cpu" or ch.startswith("cpu_")):
            raise ValueError(f"gated plan {plan.name}: engine step {i} changes the memory power between its entry "
                             "and its core (an engine step needs its memory in both)")
        if row.get("wait_level") is not None and ch.startswith("gpu") and ch != SKIP:
            R.append(f"    GFX_WAIT_LEVEL({row['wait_level']});              // CPU state while its lists run")
        for n, a, b in copy_at.get(i, []):
            R.append(f"    memcpy({buf(n, b)}, {buf(n, a)}, {nb(n)});        // {a} -> {b}")
        xin = [buf(n, row["memory"]) for n in s.ins]
        y = buf(s.out, row["memory"])
        wake = allpw("    if ((e = gfx_power_on())) return e;", seg_of[i]) if row["wake_before"] else None
        gate = (("\n".join(lvl(row.get("gate_level"))) + "\n") if row.get("gate_level") is not None else "") + \
            allpw("    if ((e = gfx_gate_ok(gfx_power_gate()))) return e;", seg_of[i]) if row["gate_after"] else None
        wake, gate = wake or None, gate if gate is None or gate.strip() else None
        nx = nxt.get(i)
        chained_next = nx is not None and base_variant(plan.choices[nx.index]) == "gpu_chained" and uo[nx.index] == u
        if ch == "cpu" or ch.startswith("cpu_"):
            R += [l for l in (wake,) if l]
            args = ", ".join(xin) + f", {y}, {batch}"
            fn = f"{p}_cpu_plainc" if ch == "cpu_plainc" else f"{p}_cpu"      # generated loop variant
            R += gc.get(("K", i), [])
            R.append(f"    if ((e = {fn}({args}))) return e;")
            R += [l for l in (gate,) if l]
        elif ch in ("gpu", "gpu_chained", "gpu_inlut"):
            if ch == "gpu":
                R.append(f"    gfx_conv_pack(&g{i}_I, (const uint8_t *){xin[0]});")
            R += [l for l in (wake,) if l]
            R += [f"    if ((e = gfx_cl_submit(g{i}_I.cl))) return e;", f"    if ((e = gfx_cl_wait_wfi(g{i}_I.cl))) return e;"]
            R += [l for l in (gate,) if l]
            if chained_next:
                R.append(f"    gfx_conv_combine_into(&g{i}_I, NULL, &g{nx.index}_I);   // straight into the next planes")
            else:
                R.append(f"    gfx_conv_combine(&g{i}_I, {y});")
        elif ch in ("gpu_batched", "gpu_rows"):     # two lists; gpu_rows: row bands of one image
            if ch == "gpu_rows":
                LA, _, r0_in, r0_out = s.conv_rows
                xi, yo = r0_in * LA.w * LA.cin, r0_out * LA.wo * LA.cout
            else:
                xi = g.t(s.ins[0]).size * (batch // 2)
                yo = g.t(s.out).size * (batch // 2)
            R += [f"    gfx_conv_pack(&g{i}_I0, (const uint8_t *){xin[0]});"]
            R += [l for l in (wake,) if l]
            R += [f"    if ((e = gfx_cl_submit(g{i}_I0.cl))) return e;",
                  f"    gfx_conv_pack(&g{i}_I1, (const uint8_t *){xin[0]} + {xi});   // overlaps the engine"]
            if bov:                                 # maintenance overlaps the neighbouring list
                R += [f"    if ((e = gfx_cl_prep(g{i}_I1.cl))) return e;              // overlaps the engine",
                      f"    if ((e = gfx_cl_wait_held(g{i}_I0.cl))) return e;",
                      f"    if ((e = gfx_cl_submit(g{i}_I1.cl))) return e;",
                      f"    gfx_cl_post(g{i}_I0.cl);                                  // overlaps the engine"]
            else:
                R += [f"    if ((e = gfx_cl_wait_wfi(g{i}_I0.cl))) return e;",
                      f"    if ((e = gfx_cl_submit(g{i}_I1.cl))) return e;"]
            R += [f"    gfx_conv_combine(&g{i}_I0, {y});                         // overlaps the engine",
                  f"    if ((e = gfx_cl_wait_wfi(g{i}_I1.cl))) return e;"]
            R += [l for l in (gate,) if l]
            R.append(f"    gfx_conv_combine(&g{i}_I1, {y} + {yo});")
        elif ch == "gpu_nband":                     # n row bands; list k || combine k-1 + pack k+1
            from .lower import conv_n_bands
            bl = conv_n_bands(s.conv, s.nband)
            off = [(r0i * Lb.w * Lb.cin, r0o * Lb.wo * Lb.cout) for Lb, r0i, r0o in bl]
            R += [f"    gfx_conv_pack(&g{i}_I0, (const uint8_t *){xin[0]});"]
            R += [l for l in (wake,) if l]
            R += [f"    if ((e = gfx_cl_submit(g{i}_I0.cl))) return e;"]
            for k in range(1, len(bl)):
                R += [f"    gfx_conv_pack(&g{i}_I{k}, (const uint8_t *){xin[0]} + {off[k][0]});   // overlaps the engine"]
                if bov:                             # maintenance overlaps the neighbouring list
                    R += [f"    if ((e = gfx_cl_prep(g{i}_I{k}.cl))) return e;              // overlaps the engine",
                          f"    if ((e = gfx_cl_wait_held(g{i}_I{k - 1}.cl))) return e;",
                          f"    if ((e = gfx_cl_submit(g{i}_I{k}.cl))) return e;",
                          f"    gfx_cl_post(g{i}_I{k - 1}.cl);                                  // overlaps the engine"]
                else:
                    R += [f"    if ((e = gfx_cl_wait_wfi(g{i}_I{k - 1}.cl))) return e;",
                          f"    if ((e = gfx_cl_submit(g{i}_I{k}.cl))) return e;"]
                R += [f"    gfx_conv_combine(&g{i}_I{k - 1}, {y}{f' + {off[k - 1][1]}' if off[k - 1][1] else ''});"
                      "   // overlaps the engine"]
            R += [f"    if ((e = gfx_cl_wait_wfi(g{i}_I{len(bl) - 1}.cl))) return e;"]
            R += [l for l in (gate,) if l]
            R.append(f"    gfx_conv_combine(&g{i}_I{len(bl) - 1}, {y} + {off[-1][1]});")
        elif ch == "gpu_absdiff":
            if g.t(s.ins[0]).dtype == "int8":       # offset bytes u = q ^ 0x80 for the engine (as the conv pack)
                R += [f"    gfx_xor80_cpu(g{i}_u{k}, (const uint8_t *){xin[k]}, {nb(s.out)});" for k in (0, 1)]
            R += [l for l in (wake,) if l]
            R += [f"    if ((e = gfx_cl_submit(g{i}_cl))) return e;", f"    if ((e = gfx_cl_wait_wfi(g{i}_cl))) return e;"]
            R += [l for l in (gate,) if l]
        elif ch == "gpu_lerp":                       # ESP32-P4 option B: phases, lerp chains, combine
            R.append(f"    gfx_lerp_phases(&{p}_lerp, g{i}_lq, (const uint8_t *){xin[0]});")
            R += [l for l in (wake,) if l]
            R.append(f"    if ((e = gfx_lerp_run(&{p}_lerp, {lerp_list(u)}, g{i}_lq, g{i}_la))) return e;")
            R += [l for l in (gate,) if l]
            R.append(f"    gfx_lerp_combine(&{p}_lerp, g{i}_la, (uint8_t *){y});")
        elif ch == SKIP:                            # elided: gpu_silu of the MUL computes x * sigmoid(x) directly
            R.append("    // elided: the SiLU LUT of the consuming MUL step computes this step's product")
            R += [l for l in (wake, gate) if l]
        elif ch in ("gpu_lut", "gpu_pad", "gpu_silu", "gpu_copy", "gpu_resize", "gpu_convert"):
            if ch == "gpu_resize" and s.blit.pre:    # (D/AVE RGB888): RGB888 -> RGBX words, before the wake
                s_ = s.blit.blits[0].s
                R.append(f"    gfx_rgb_to_rgbx_cpu((uint8_t *)g{i}_rgbx, (const uint8_t *){xin[0]}, {batch * s_.h}, "
                         f"{s_.w}, {s_.stride});")
            R += [l for l in (wake,) if l]
            R += [f"    if ((e = gfx_cl_submit(g{i}_cl))) return e;", f"    if ((e = gfx_cl_wait_wfi(g{i}_cl))) return e;"]
            R += [l for l in (gate,) if l]
            if ch != "gpu_pad" and s.lut_unpack:     # (ESP32-P4): low bytes of the RGB565 pixels -> the tensor
                R.append(f"    gfx_ppa_lut_unpack((uint8_t *){y}, g{i}_lpx, {nb(s.out)});")
            if ch == "gpu_convert" and s.blit.post:  # (D/AVE): ARGB8888 lanes B, G, R -> RGB888 bytes R, G, B
                d_ = s.blit.blits[0].d
                R.append(f"    gfx_bgra_to_rgb_cpu((uint8_t *){y}, (const uint8_t *)g{i}_cvt, {batch * d_.h}, {d_.w}, "
                         f"{d_.stride});")
            if ch == "gpu_resize" and s.blit.post:   # (D/AVE RGB888): bytes 0..2 of every RGBX word
                d_ = s.blit.blits[0].d
                R.append(f"    gfx_rgbx_to_rgb_cpu((uint8_t *){y}, (const uint8_t *)g{i}_cvt, {batch * d_.h}, {d_.w}, "
                         f"{d_.stride});")
        elif ch == "gpu_maxpool":                    # CPU phase planes, list, CPU unpack (+ clamp)
            R.append(f"    gfx_mpool_pack(&g{i}_M, g{i}_mp, (const uint8_t *){xin[0]}, {batch});")
            R += [l for l in (wake,) if l]
            R += [f"    if ((e = gfx_cl_submit(g{i}_cl))) return e;", f"    if ((e = gfx_cl_wait_wfi(g{i}_cl))) return e;"]
            R += [l for l in (gate,) if l]
            R.append(f"    gfx_mpool_unpack(&g{i}_M, (uint8_t *){y}, g{i}_mp, {batch});")
        elif ch == "gpu_pool":
            from .lower import pool_geometry
            geo = pool_geometry(s, g, batch)
            pl = "c3" if geo.get("c3") else "c4"
            xv = f"0x{geo['xorv']:02x}u" if geo.get("c3") else f"0x{geo['xorv']:08x}u"
            R.append(f"    gfx_{pl}_from_nhwc(g{i}_{pl}i, (const uint8_t *){xin[0]}, {geo['rows']}, {geo['W']}, {geo['C']}, "
                     f"{geo['W']}, {xv});")
            R += [l for l in (wake,) if l]
            R += [f"    if ((e = gfx_cl_submit(g{i}_cl))) return e;", f"    if ((e = gfx_cl_wait_wfi(g{i}_cl))) return e;"]
            R += [l for l in (gate,) if l]
            R.append(f"    gfx_{pl}_to_nhwc((uint8_t *){y}, g{i}_{pl}o, {geo['rows'] // 2}, {geo['wo']}, {geo['C']}, "
                     f"{geo['ostride']}, {xv});")
        else:
            raise ValueError(ch)
        R[n0:] = ren(R[n0:], u, (R[n0], wake, gate))
        R.append(f"    GFXC_STEP_MARK({i + 1});")
    R += gc.get(("F",), [])
    if len(outs) == 1:
        out_n = g.outputs[0]
        R.append(f"    memcpy(out, {buf(out_n, mem_of[out_n])}, {nb(out_n)});")
    else:
        R.append(f"    for (int b = 0; b < {batch}; b++) {{")
        R += [f"        memcpy(out + (size_t)b * {sum(z for *_, z in outs)} + {off}, (const uint8_t *){buf(n, mem_of[n])}"
              f" + (size_t)b * {sz}, {sz});   // {n}" for n, off, sz in outs]
        R.append("    }")
    if edge_on and plan.rows[-1]["gpu"] == "gated":
        R.append(allpw("    if ((e = gfx_power_on())) return e;        // between frames: GPU on (planner timeline finish)"))
    R += gc.get(("end",), [])
    R += ["    return e;", "}"]
    L += [""] + I + [""] + R
    L.append(f'\nconst gfxc_plan_t gfxc_plan_{P} = {{"{plan.name}", init, run, {len(bufs)}, bufs, '
             f'{int(plan.idle_state or 0)}, GFXC_ENGINE_HEAP_{P.upper()}}};')
    return "\n".join(L) + "\n"


def _io_macros(g: Graph, names: list[str], tag: str) -> list[str]:
    L = [f"#define GFXC_N_{tag}S {len(names)}"]
    for k, (n, off, sz) in enumerate(io_layout(g, names)):
        t = g.t(n)
        q = f", scale {t.quant.s:.9g} zero point {t.quant.zp}" if t.quant is not None else ""
        L += [f"#define GFXC_{tag}{k}_OFF {off}", f"#define GFXC_{tag}{k}_BYTES {sz}   // '{n}' {t.dtype} "
              f"{list(t.shape)}{q}"]
    return L


def emit_model_h(g: Graph, plans: list[PlanSpec], board: str, rule: int, batch: int, meta: str,
                 acc_addr: int | None = None, ppa_pool_ops: int = 0, units: dict | None = None) -> str:
    """units (L1): {unit: engine} of the secondary engine units some plan uses: GFXC_UNIT_<TAG> 1 per unit, which the
    host and board builds read to link that engine's runtime (UNIT_RUNTIME); none on one-engine boards."""
    ins, outs = io_layout(g, g.inputs), io_layout(g, g.outputs)
    L = ["// gfxc_model.h - generated by gfxc.codegen; do not edit", f"// {meta}", "#ifndef GFXC_MODEL_H",
         "#define GFXC_MODEL_H", '#include "gfx_layers.h"', f'#define GFXC_BOARD "{board}"',
         f"#define GFXC_RULE {rule}", f"#define GFXC_BATCH {batch}            // inputs per frame (run call)",
         "// run(in, out) takes raw bytes: per sample all graph inputs back to back (GFXC_IN<k>_OFF, graph order), the",
         "// GFXC_BATCH samples one after the other; outputs packed the same way (GFXC_OUT<k>_OFF). Float32 tensors are",
         "// their native little-endian bytes. With one input and one output this is the plain tensor.",
         f"#define GFXC_IN_BYTES {sum(z for *_, z in ins)}       // per sample, all inputs",
         f"#define GFXC_OUT_BYTES {sum(z for *_, z in outs)}      // per sample, all outputs",
         *_io_macros(g, g.inputs, "IN"), *_io_macros(g, g.outputs, "OUT"),
         "// one buffer of a plan: arena (0 engine-visible, 1 CPU), byte offset and aligned size in it, and the program",
         "// points (0 input copy, k+1 step k, GFXC_NSTEPS+1 output copy) it is live at; first -1 = persistent",
         "#ifndef GFXC_ABI_H                 // the plan ABI, shared by every model in a firmware",
         "#define GFXC_ABI_H",
         "typedef struct { uint8_t arena; uint32_t off, size; int32_t first, last; } gfxc_buf_t;",
         "typedef struct { const char *name; int (*init)(void); int (*run)(const int8_t *in, int8_t *out);",
         "                 int nbufs; const gfxc_buf_t *bufs;",
         "                 int idle_state;                  // CPU state between frames the plan is costed with (GFX_IDLE_*)",
         "                 uint32_t engine_heap; } gfxc_plan_t;   // engine list heap the plan needs (NemaGFX VMEM bytes; 0 = none)",
         "// board hook, called first by every plan's init: power the engine-visible memory (Apollo SSRAM) only when the",
         "// plan uses it, and keep it retained between frames only when the plan retains content there",
         "void gfxc_mem_config(int gpu_mem_groups, int gpu_mem_retained);   // groups: 0 off, 1, 2 (Apollo4 SSRAM)",
         "// optional board hook: with GFXC_STEP_TRACE defined, run() calls gfxc_step_mark(k) at the start of step 0",
         "// (k = 0) and after step k-1 (its copies, pre-work, GPU power actions and post-work), k = 1..GFXC_NSTEPS",
         "#ifdef GFXC_STEP_TRACE", "void gfxc_step_mark(int k);", "#define GFXC_STEP_MARK(k) gfxc_step_mark(k)",
         "#else", "#define GFXC_STEP_MARK(k) ((void)0)", "#endif", "#endif  // GFXC_ABI_H",
         f"#define GFXC_NSTEPS {len(plans[0].choices) if plans else 0}   // steps per frame (run() marks k = 0 .. GFXC_NSTEPS)"]
    L += [f"extern const gfxc_plan_t gfxc_plan_{cname(p.name)};" for p in plans]
    # engine list heap per plan: NemaGFX graphics heap (VMEM) the plan's recorded lists need, set by the
    # capacity check (pipeline.check_arenas, gfxc.codegen.alloc.nema_vmem); 0 on engines without a list heap model.
    # The generated board Makefile links VMEM = this; the host backend refuses lists beyond it (gfx_host_set_heap).
    L += [f"#define GFXC_ENGINE_HEAP_{cname(p.name).upper()} {int(getattr(p, 'engine_heap', 0) or 0)}u" for p in plans]
    for u, e in (units or {}).items():     # secondary unit op pool per plan: the board build's -D<max_ops macro>
        rt = UNIT_RUNTIME[e]
        L.append(f"// engine unit {u} ({e}): ops each plan records into the unit's op pool; the board Makefile builds the "
                 f"runtime with -D{rt['max_ops'][0]}=<this> ({rt['pool_op_bytes']} B per op in the CPU memory)")
        L += [f"#define GFXC_{rt['tag']}_POOL_OPS_{cname(p.name).upper()} "
              f"{sum((getattr(p, 'unit_list_ops', None) or {}).get(u, []))}u" for p in plans]
    if ppa_pool_ops:       # every plan's init asks the PPA runtime for a descriptor pool of this many ops
        L += [f"#define GFXC_PPA_POOL_OPS {int(ppa_pool_ops)}   // PPA descriptor pool: ops the image's plans record "
              f"(rounded up; gfx_ppa_pool_ops, {int(ppa_pool_ops + 1) * 128} B of internal RAM)"]
    # plans that power the engine memory per step (gated): their image needs the list heap in TCM (VMEM_TCM)
    if any(getattr(p, "mem_gate", None) for p in plans):
        L += ["// board hook of gated plans: engine memory (Apollo4 SSRAM) groups powered now (0 = off, content lost)",
              "void gfxc_mem_set(int gpu_mem_groups);"]
    L += [f"#define GFXC_MEM_GATED_{cname(p.name).upper()} 1   // engine memory powered per step: build with -DVMEM_TCM"
          for p in plans if getattr(p, "mem_gate", None)]
    L += ["// wake lead per plan: a plan costed with Software Standby between frames (idle_state 2) needs",
          "// the CPU up GFXC_WAKE_LEAD_US_<plan> microseconds before its frame starts (the wake waits for the main-oscillator",
          "// restart, ~30.8 ms, plus margin). The application arms its frame timer (or a second compare) that much early,",
          "// enters gfx_idle_enter(idle_state) until that early event, then waits (GFX_IDLE_DSLP / WFI) for the frame time;",
          "// a wake started at the frame time makes every frame start late by the wake. 0 = no lead needed."]
    L += [f"#define GFXC_WAKE_LEAD_US_{cname(p.name).upper()} {int(math.ceil(float(getattr(p, 'wake_lead_s', 0.0) or 0.0) * 1e6))}u"
          for p in plans]
    ob = getattr(plans[0], "cl_op_bytes", None) if plans else None
    if ob:
        L.append(f"#define GFXC_CL_OP_BYTES {{{', '.join(str(int(round(v))) for v in ob)}}}   // list bytes per op: "
                 "fill, MAC full, MAC lean, LUT, other (cost table record_bytes)")
    ga = max([getattr(p, "arena", {}).get("GFX_GPU_MEM", 0) for p in plans] + [32])
    ca = max([getattr(p, "arena", {}).get("GFX_CPU_MEM", 0) for p in plans] + [32])
    L.append(f"#define GFXC_MAX_LISTS {max([getattr(p, 'nlists', 0) for p in plans] + [0])}   // command lists of the "
             "largest plan (runtime pool GFX_MAX_CL must be >= this)")
    L += [f"#define GFXC_ARENA_GPU {ga}         // bytes, largest plan (engine-visible memory)",
          f"#define GFXC_ARENA_CPU {ca}         // bytes, largest plan (CPU memory)",
          "extern uint8_t gfxc_arena_gpu[GFXC_ARENA_GPU], gfxc_arena_cpu[GFXC_ARENA_CPU];"]
    aa = max([getattr(p, "arena", {}).get("GFX_ACC_MEM", 0) for p in plans] + [0])
    if aa:                                           # conv accumulators in an SRAM block of their own
        assert acc_addr, "accumulator arena without a pinned address"
        L += ["// conv accumulators: the engine reads a list's planes and read-modify-writes its accumulators;",
              "// behind one SRAM slave port the list runs up to x1.10 slower, so the board build pins this",
              "// arena (arena index 2) in a slave region of its own above the image (gfx_acc_pin checks it at init;",
              "// the generated board Makefile asserts it at link time). Backends without GFX_ACC_PIN keep an array.",
              f"#define GFXC_ARENA_ACC {aa}         // bytes, largest plan (step-local accumulators only)",
              f"#define GFXC_ACC_ADDR 0x{acc_addr:08X}u   // SRAM slave region the board build pins it at",
              "#if defined(GFX_ACC_PIN) && GFX_ACC_PIN", "#define GFXC_ACC_PINNED 1",
              "#define gfxc_arena_acc ((uint8_t *)GFXC_ACC_ADDR)", "#else", "#define GFXC_ACC_PINNED 0",
              "extern uint8_t gfxc_arena_acc[GFXC_ARENA_ACC];", "#endif"]
    for u, e in (units or {}).items():             # L1: the builds link the unit's runtime (gfxc.codegen.build)
        L.append(f"#define GFXC_UNIT_{UNIT_RUNTIME[e]['tag']} 1   // plans use engine unit {u} ({e}): link its runtime "
                 f"({', '.join('runtime/' + f for f in UNIT_RUNTIME[e]['board_src'])})")
    L += ["extern const gfxc_plan_t *const gfxc_plans[];", "extern const int gfxc_nplans;"]
    sl = [p for p in plans if getattr(p, "wait", "poll") == "wfi"]
    if sl:                  # the board build compiles these plans' runtime with -DGFX_N6_SLEEP=1 (build.sleep_plans)
        L += ["// plans costed for the STM32N6 sleep runtime (engine waits and frame gaps in Sleep, WFI); their",
              "// images build the runtime with -DGFX_N6_SLEEP=1 (generated Makefile SLEEP_<plan>) and sleep between",
              "// frames with gfx_idle_enter(idle_state); the other plans keep the polled runtime"]
        L += [f"#define GFXC_N6_SLEEP_{cname(p.name).upper()} 1" for p in sl]
    L.append("#endif")
    return "\n".join(L) + "\n"


ARENA_C = """// gfxc_arena.c - generated: the two buffer arenas shared by all plans (sizes in gfxc_model.h)
#include "gfxc_model.h"
uint8_t gfxc_arena_gpu[GFXC_ARENA_GPU] GFX_GPU_MEM;
uint8_t gfxc_arena_cpu[GFXC_ARENA_CPU] GFX_CPU_MEM;
"""


ARENA_ACC_C = """#if !GFXC_ACC_PINNED                 // pinned on the board (gfxc_model.h GFXC_ACC_ADDR)
uint8_t gfxc_arena_acc[GFXC_ARENA_ACC] GFX_GPU_MEM;
#endif
"""


def arena_c(cpu_psram: bool = False, acc: bool = False) -> str:
    """cpu_psram (esp32p4): the CPU arena in PSRAM (GFX_PSRAM_MEM) because the arenas do not fit internal RAM.
    acc: the conv accumulator arena (an array only where it is not pinned)."""
    if acc:
        return arena_c(cpu_psram) + ARENA_ACC_C
    if not cpu_psram:
        return ARENA_C
    return ARENA_C.replace('#include "gfxc_model.h"\n', '#include "gfxc_model.h"\n#ifndef GFX_PSRAM_MEM            '
                           '// backends without PSRAM (host emulation)\n#define GFX_PSRAM_MEM GFX_CPU_MEM\n#endif\n'
                           ).replace("GFX_CPU_MEM;", "GFX_PSRAM_MEM;   // the arenas do not fit internal RAM")


def emit_plans_c(plans: list[PlanSpec]) -> str:
    return ("// gfxc_plans.c - generated; all plans (host driver). Board images link one plan TU instead.\n"
            '#include "gfxc_model.h"\n'
            "const gfxc_plan_t *const gfxc_plans[] = {" + ", ".join(f"&gfxc_plan_{cname(p.name)}" for p in plans) +
            "};\n" + f"const int gfxc_nplans = {len(plans)};\n")


HOST_MAIN = r"""// host/main.c - generated host test driver: run one plan on N inputs through the host emulation backend.
//   ./gfxc_host <plan> <in.bin> <out.bin> <n>     (n a multiple of GFXC_BATCH; samples back to back, each the
//   packed bytes of all graph inputs, GFXC_IN_BYTES; outputs likewise, GFXC_OUT_BYTES per sample)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "gfxc_model.h"

static int mem_powered = -1, mem_retained = -1;
void gfxc_mem_config(int p, int r) { mem_powered = p; mem_retained = r; }


// GFXC_POISON=1: at every step mark k (just before program point k+1) overwrite every arena byte that no buffer of
// the running plan is live in at that point with a varying pattern, so a buffer that the allocator lets another
// buffer reuse while it is still read (wrong lifetime) gives a wrong output instead of passing by luck.
static const gfxc_plan_t *cur_plan;
static int poison;
static unsigned long poisoned;
#ifdef GFXC_STEP_TRACE
void gfxc_step_mark(int k)
{
    static uint8_t live[2][GFXC_ARENA_GPU > GFXC_ARENA_CPU ? GFXC_ARENA_GPU : GFXC_ARENA_CPU];
    static uint32_t seed = 12345u;
    uint8_t *ar[2] = {gfxc_arena_gpu, gfxc_arena_cpu};
    const uint32_t sz[2] = {GFXC_ARENA_GPU, GFXC_ARENA_CPU};
    if (!poison || !cur_plan) return;
    int pt = k + 1;
    memset(live, 0, sizeof live);
    for (int i = 0; i < cur_plan->nbufs; i++) {
        const gfxc_buf_t *b = &cur_plan->bufs[i];
        if (b->first <= pt && pt <= b->last) memset(&live[b->arena][b->off], 1, b->size);
    }
    for (int a = 0; a < 2; a++)
        for (uint32_t j = 0; j < sz[a]; j++)
            if (!live[a][j]) { seed = seed * 1664525u + 1013904223u; ar[a][j] = (uint8_t)(seed >> 24); poisoned++; }
}
#endif

int main(int argc, char **argv)
{
    if (argc < 5) { fprintf(stderr, "usage: %s plan in.bin out.bin n\n", argv[0]); return 2; }
    const gfxc_plan_t *P = NULL;
    for (int i = 0; i < gfxc_nplans; i++) if (!strcmp(gfxc_plans[i]->name, argv[1])) P = gfxc_plans[i];
    if (!P) { fprintf(stderr, "no plan %s\n", argv[1]); return 2; }
    int n = atoi(argv[4]);
    if (n % GFXC_BATCH) { fprintf(stderr, "n %% batch != 0\n"); return 2; }
    int8_t *in = malloc((size_t)n * GFXC_IN_BYTES), *out = malloc((size_t)n * GFXC_OUT_BYTES);
    FILE *f = fopen(argv[2], "rb");
    if (!f || fread(in, GFXC_IN_BYTES, n, f) != (size_t)n) { fprintf(stderr, "read %s failed\n", argv[2]); return 2; }
    fclose(f);
    gfx_host_set_rule(GFXC_RULE);
#ifdef GFXC_CL_OP_BYTES
    {   // the board image's list heap (VMEM): recording beyond it fails at init, as on the engine
        static const uint32_t ob[5] = GFXC_CL_OP_BYTES;
        gfx_host_set_heap(P->engine_heap, ob);
    }
#endif
    poison = getenv("GFXC_POISON") && atoi(getenv("GFXC_POISON"));
    gfx_host_set_defer(getenv("GFXC_HOST_DEFER") && atoi(getenv("GFXC_HOST_DEFER")));
    cur_plan = P;
    int e = P->init();
    if (e) { fprintf(stderr, "init failed %d\n", e); return 1; }
    gfx_host_reset_stats();
    for (int i = 0; i < n; i += GFXC_BATCH)
        if ((e = P->run(in + (size_t)i * GFXC_IN_BYTES, out + (size_t)i * GFXC_OUT_BYTES))) {
            fprintf(stderr, "run failed %d at %d\n", e, i); return 1;
        }
    const gfx_host_stats_t *s = gfx_host_stats();
    printf("plan=%s frames=%d submits=%lu ops_executed=%lu power_on=%lu power_gate=%lu px_written=%lu powered=%d "
           "mem_powered=%d mem_retained=%d", P->name, n / GFXC_BATCH, s->submits, s->ops_executed, s->power_on,
           s->power_gate, s->px_written, gfx_powered(), mem_powered, mem_retained);
    printf(" poisoned=%lu heap=%lu heap_limit=%lu ncl=%d", poisoned, (unsigned long)gfx_host_heap_used(),
           (unsigned long)P->engine_heap, gfx_host_ncl());       // recorded lists: fill,mac_full,mac_lean,lut,other
    for (int i = 0; i < gfx_host_ncl(); i++) {
        const gfx_host_cl_ops_t *c = gfx_host_cl_ops(i);
        printf(" cl%d=%lu,%lu,%lu,%lu,%lu", i, c->fill, c->mac_full, c->mac_lean, c->lut, c->other);
    }
    printf("\n");
    f = fopen(argv[3], "wb");
    fwrite(out, GFXC_OUT_BYTES, n, f);
    fclose(f);
    return 0;
}
"""


HOST_GATE = """// gated plans: the engine memory (gfxc_arena_gpu) loses its content at every power-down (no retention while the
// CPU runs) and powers up with garbage: both edges overwrite the whole arena with a varying pattern, so a plan that
// reads engine memory across an off interval gives a wrong output. Bytes written while it is off (a board BusFault)
// are caught by a checksum taken at power-down and compared at power-up (mem_off_writes).
static int mem_on = -1;
static unsigned long mem_cycles, mem_off_writes;
static uint32_t mem_sum;
static uint32_t arena_sum(void)
{
    uint32_t h = 2166136261u;
    for (uint32_t j = 0; j < GFXC_ARENA_GPU; j++) h = (h ^ gfxc_arena_gpu[j]) * 16777619u;
    return h;
}
static void arena_garbage(void)
{
    static uint32_t seed = 777u;
    for (uint32_t j = 0; j < GFXC_ARENA_GPU; j++) { seed = seed * 1664525u + 1013904223u; gfxc_arena_gpu[j] = (uint8_t)(seed >> 24); }
}
void gfxc_mem_set(int g)
{
    if (g && mem_on != 1) {
        if (mem_on == 0 && arena_sum() != mem_sum) mem_off_writes++;
        arena_garbage();
        mem_cycles++;
        mem_on = 1;
    } else if (!g && mem_on != 0) {
        arena_garbage();
        mem_sum = arena_sum();
        mem_on = 0;
    }
}
"""


def host_main(acc: bool = False, gated: bool = False, units: dict | None = None) -> str:
    """host/main.c; acc: the poison check also covers the conv accumulator arena (arena index 2); gated: the
    image has a gated plan: gfxc_mem_set garbles the engine arena at every power edge (HOST_GATE). units (L1, {unit:
    engine}): each unit's host twin defers like the primary's and reports <unit>_submits / <unit>_ops."""
    t = HOST_MAIN
    for u, e in (units or {}).items():
        rt = UNIT_RUNTIME[e]
        for old, new in (
                ('#include "gfxc_model.h"\n', f'#include "{rt["header"]}"            '
                 f'// engine unit {u} ({e}): its host twin (-D{rt["host_flags"][0][2:]})\n'),
                ('    gfx_host_set_defer(getenv("GFXC_HOST_DEFER") && atoi(getenv("GFXC_HOST_DEFER")));\n',
                 f'    {rt["host_defer"]}(getenv("GFXC_HOST_DEFER") && atoi(getenv("GFXC_HOST_DEFER")));\n'),
                ("    gfx_host_reset_stats();\n", f"    {rt['host_reset']}();\n"),
                ('    printf("\\n");\n    f = fopen(argv[3], "wb");',
                 f'    printf(" {cname(u)}_submits=%lu {cname(u)}_ops=%lu", {rt["host_stats"]}()->submits, '
                 f'{rt["host_stats"]}()->ops_executed);\n')):
            assert t.count(old) == 1, old
            t = t.replace(old, old + new if not old.startswith('    printf("') else new + old)
    if gated:
        a = "void gfxc_mem_config(int p, int r) { mem_powered = p; mem_retained = r; }\n"
        t = t.replace(a, a + "\n" + HOST_GATE)
        b = '    printf(" poisoned=%lu heap=%lu'
        t = t.replace(b, '    printf(" mem_cycles=%lu mem_off_writes=%lu", mem_cycles, mem_off_writes);\n' + b)
    if not acc:
        return t
    for old, new in (
            ("static uint8_t live[2][GFXC_ARENA_GPU > GFXC_ARENA_CPU ? GFXC_ARENA_GPU : GFXC_ARENA_CPU];",
             "#define GFXC_AMAX_ (GFXC_ARENA_GPU > GFXC_ARENA_CPU ? GFXC_ARENA_GPU : GFXC_ARENA_CPU)\n"
             "    static uint8_t live[3][GFXC_AMAX_ > GFXC_ARENA_ACC ? GFXC_AMAX_ : GFXC_ARENA_ACC];"),
            ("uint8_t *ar[2] = {gfxc_arena_gpu, gfxc_arena_cpu};", "uint8_t *ar[3] = {gfxc_arena_gpu, gfxc_arena_cpu, gfxc_arena_acc};"),
            ("const uint32_t sz[2] = {GFXC_ARENA_GPU, GFXC_ARENA_CPU};",
             "const uint32_t sz[3] = {GFXC_ARENA_GPU, GFXC_ARENA_CPU, GFXC_ARENA_ACC};"),
            ("for (int a = 0; a < 2; a++)", "for (int a = 0; a < 3; a++)")):
        assert t.count(old) == 1, old
        t = t.replace(old, new)
    return t


def write_all(out_dir: str, files: dict[str, str]) -> list[str]:
    paths = []
    for rel, text in files.items():
        p = os.path.join(out_dir, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write(text)
        paths.append(p)
    return paths
