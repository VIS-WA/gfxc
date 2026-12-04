"""CMSIS-NN scratch sizing: the bytes arm_*_get_buffer_size returns for every CMSIS-NN call the
generated code makes, so the one shared scratch buffer (runtime/src/gfx_cpu_nn.c gfx_scratch, GFX_CPU_MEM) is sized
for the model instead of a fixed 8192 B, and the planner counts it in the CPU memory (reserved bytes).

The sizes mirror CMSIS-NN v6.0 (the tree both boards build: AmbiqSuite R4.3.0 third_party/CMSIS-NN and
boards/renesas_ra8p1/, identical sources):
  Source/ConvolutionFunctions/arm_convolve_get_buffer_sizes_s8.c        arm_convolve_wrapper_s8_get_buffer_size
  Source/ConvolutionFunctions/arm_depthwise_conv_get_buffer_sizes_s8.c  arm_depthwise_conv_wrapper_s8_get_buffer_size
  Source/PoolingFunctions/arm_avgpool_get_buffer_sizes_s8.c             arm_avgpool_s8_get_buffer_size
They depend on the CMSIS-NN build (Include/arm_nn_math_types.h): ARM_MATH_MVEI when __ARM_FEATURE_MVE & 1 (Helium,
Cortex-M55/M85), ARM_MATH_DSP when __ARM_FEATURE_DSP == 1 (Cortex-M4F/M7/M33), else the portable C build (host).
tests/test_cmsis_scratch.py checks the mirror against the C functions for all three builds and against the sizes the
Apollo4 profiler measured on the board.
"""
from __future__ import annotations

ARCHS = ("mve", "dsp", "none")
# board descriptor cpu.core -> CMSIS-NN build (gcc -mcpu flags of the board Makefiles; arm-none-eabi-gcc 13.2 defines
# __ARM_FEATURE_DSP 1 for -mcpu=cortex-m4 and __ARM_FEATURE_MVE 3 for -mcpu=cortex-m85)
CORE_ARCH = {"cortex-m4": "dsp", "cortex-m4f": "dsp", "cortex-m7": "dsp", "cortex-m33": "dsp", "cortex-m35p": "dsp",
             "cortex-m55": "mve", "cortex-m85": "mve", "cortex-m0": "none", "cortex-m0plus": "none",
             "cortex-m3": "none"}
CH_IN_BLOCK_MVE = 124          # Include/arm_nnsupportfunctions.h
ALIGN = 32                     # GFX_CPU_MEM alignment (runtime/*/gfx_backend.h)


def _cdiv(a: int, b: int) -> int:          # C integer division (truncates toward zero)
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b > 0) else -q


def _cmod(a: int, b: int) -> int:          # C remainder (sign of the dividend)
    return a - b * _cdiv(a, b)


def _conv_generic(cin: int, kh: int, kw: int, arch: str) -> int:
    col = cin * kh * kw
    if arch == "mve":                                     # arm_convolve_s8_get_buffer_size_mve
        return 4 * ((col + 15) // 16) * 16
    return 2 * (col + (4 - col % 4) % 4) * 2              # 2 im2col columns of int16, rhs_cols aligned to 4


def conv_wrapper(cin: int, h: int, w: int, kh: int, kw: int, sh: int, sw: int, pad_h: int, pad_w: int, wo: int,
                 arch: str) -> int:
    """arm_convolve_wrapper_s8_get_buffer_size (dilation 1, batch 1)."""
    if pad_w == 0 and pad_h == 0 and kw == 1 and kh == 1:
        return 0                                          # arm_convolve_1x1_s8(_fast)
    if h == 1 and kh == 1 and _cmod(sw * cin, 4) == 0:    # arm_convolve_1_x_n_s8
        if arch != "mve":
            return _conv_generic(cin, kh, kw, arch)
        total_pad = (wo - 1) * sw + kw - w
        asym = _cmod(total_pad, 2)
        right = max(1, _cdiv(pad_w + asym + sw - 1, sw)) if pad_w + asym != 0 else 0
        left = max(1, _cdiv(pad_w + sw - 1, sw)) if pad_w != 0 else 0
        nopad = max(wo - (right + left), 0)
        if right + nopad + left != wo:
            return _conv_generic(cin, kh, kw, arch)
        pl = pad_w * cin
        pr = right * cin if asym else pl
        nl = kw * cin
        return max(nl + pl, nl - cin + pr)
    return _conv_generic(cin, kh, kw, arch)


def dw_wrapper(cin: int, cout: int, kh: int, kw: int, pad_h: int, pad_w: int, arch: str) -> int:
    """arm_depthwise_conv_wrapper_s8_get_buffer_size (dilation 1, batch 1)."""
    if cin != cout:                                       # channel multiplier > 1: arm_depthwise_conv_s8, no buffer
        return 0
    if arch != "mve" and kw == 3 and kh == 3 and pad_h <= 1 and pad_w <= 1:
        return 0                                          # arm_depthwise_conv_3x3_s8
    if arch == "mve":
        return 4 * CH_IN_BLOCK_MVE * kw * kh
    if arch == "dsp":
        return cin * kw * kh * 2
    return 0


def avgpool(ch: int, arch: str) -> int:
    """arm_avgpool_s8_get_buffer_size."""
    return ch * 4 if arch == "dsp" else 0


def step_need(s, g, arch: str) -> int:
    """Scratch bytes the step's CPU variant asks CMSIS-NN for (the calls emit.emit_steps / gfx_cpu_nn.c make)."""
    if s.kind in ("conv", "fc", "dw"):
        from .emit import cpu_call_desc, cpu_plain_conv
        if cpu_plain_conv(s, g):                          # generated plain-C loop: no CMSIS-NN scratch
            return 0
        d = cpu_call_desc(s, g)
        kw, sw = d.get("kw", d["k"]), d.get("sw", d["stride"])
        if s.kind == "dw" and not getattr(s, "cpu_conv1", False):     # cin 1 x mult runs as a conv
            return dw_wrapper(d["cin"], d["cout"], d["k"], kw, d["pad_t"], d["pad_l"], arch)
        return conv_wrapper(d["cin"], d["h"], d["w"], d["k"], kw, d["stride"], sw, d["pad_t"], d["pad_l"], d["wo"],
                            arch)
    if (s.kind == "avgpool" and s.op.attrs.get("rounding") != "half_up"     # half_up / uint8: plain-C loop, no
            and g.t(s.ins[0]).dtype != "uint8"):                            # CMSIS-NN (emit.emit_steps)
        return avgpool(g.t(s.ins[0]).shape[3], arch)
    return 0


def aligned(n: int) -> int:
    """Buffer bytes for a requirement: at least one alignment unit (no zero-length array), rounded up to ALIGN."""
    return max(ALIGN, -(-n // ALIGN) * ALIGN)


def model_scratch(steps, g, arch: str) -> tuple[int, int | None]:
    """(buffer bytes, index of the step that needs the most) over every step's CPU variant: gfxc_steps.c holds them
    all and the CPU-only plan runs them all, so one model-wide buffer covers every plan."""
    best, at = 0, None
    for s in steps:
        n = step_need(s, g, arch)
        if n > best:
            best, at = n, s.index
    return aligned(best), at


def board_arch(core: str | None) -> str | None:
    """CMSIS-NN build of a board's CPU core (descriptor cpu.core); None if unknown (callers take the max)."""
    return CORE_ARCH.get((core or "").lower())


def header_lines(steps, g) -> list[str]:
    """gfxc_steps.h block: GFXC_CPU_SCRATCH for the CMSIS-NN build the including translation unit is compiled for
    (same feature tests as Include/arm_nn_math_types.h), and the runtime's buffer."""
    v = {a: model_scratch(steps, g, a) for a in ARCHS}

    def note(a):
        i = v[a][1]
        return f"   // largest: step {i}" if i is not None else "   // no CMSIS-NN buffer needed"
    return ["// CMSIS-NN scratch: the largest arm_*_get_buffer_size of this model's CPU kernels for the CMSIS-NN build",
            "// of the including file (gfxc.codegen.cmsis_scratch). runtime/src/gfx_cpu_nn.c sizes gfx_scratch",
            "// (GFX_CPU_MEM) with it when this header is on its include path; the planner counts the board's value.",
            "#if defined(__ARM_FEATURE_MVE) && (__ARM_FEATURE_MVE & 1)",
            f"#define GFXC_CPU_SCRATCH {v['mve'][0]}{note('mve')} (Helium build)",
            "#elif defined(__ARM_FEATURE_DSP) && (__ARM_FEATURE_DSP == 1)",
            f"#define GFXC_CPU_SCRATCH {v['dsp'][0]}{note('dsp')} (DSP build)",
            "#else",
            f"#define GFXC_CPU_SCRATCH {v['none'][0]}{note('none')} (portable C build)",
            "#endif",
            "extern int8_t gfx_scratch[];               // runtime/src/gfx_cpu_nn.c: shared by every CMSIS-NN call",
            "extern const int32_t gfx_scratch_bytes;    // its size (the ENOMEM checks use this, not the macro)"]
