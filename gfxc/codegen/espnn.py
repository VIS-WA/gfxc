"""ESP-NN 1.5.0 (PIE) scratch rule for 1x1 convolutions / fully connected layers and the output-channel split the
ESP32-P4 CPU kernel layer applies when a layer's scratch exceeds its static buffer.

ESP-NN's 1x1 fast path (stride 1, no padding, in_ch >= 16) repacks the whole weight matrix into its scratch:
((in_ch + 7) & ~7) * out_ch bytes, plus an input copy when in_ch % 8 and a transpose buffer when the layer has >= 8
output pixels (esp_nn_conv_dispatch_riscv_pie.h, esp_nn_conv_scratch_size_riscv_pie_impl). The zoo's fc 5632 -> 128
needs 720,928 B and the 1x1 448 -> 1000 448,032 B, beyond any internal-RAM scratch. The split runs the layer as
output-channel chunks; each chunk is the same kernel on a slice of the weights, bias and per-channel multiplier /
shift, writing a contiguous slice of the output when the layer has one output pixel, so the result is bit-exact. With
several output pixels a chunk's [pixels x n] output is strided in the output, so the kernel layer stages it
in the scratch after the kernel's own bytes (pixels x n more bytes per chunk) and copies it out pixel by pixel.
runtime/ppa/gfx_espnn.c (gfx_espnn_chunk) implements the same rule; tests/test_espnn_split.py checks both agree.
"""
from __future__ import annotations

SCRATCH_BYTES = 72 * 1024          # GFX_ESPNN_SCRATCH: the static scratch of runtime/ppa/gfx_espnn.c
ALIGN = 32


def conv1x1_scratch(ci: int, co: int, pixels: int) -> int:
    """ESP-NN PIE scratch bytes of a 1x1 / stride 1 / unpadded conv (fc = 1 pixel) with in_ch >= 16."""
    nc = (ci + 7) & ~7
    if ci < 16:
        return co * 4 + 16 * co + 32 + ALIGN
    tr = 0 if pixels < 8 else 2 * 8 * nc
    inp = pixels * nc if ci % 8 else 0
    return inp + nc * co + tr + ALIGN


def chunk(ci: int, co: int, pixels: int = 1, cap: int = SCRATCH_BYTES) -> int:
    """Output channels per chunk (= co when the whole layer fits; 0 when even one channel does not fit: not
    splittable). Several output pixels: the chunk's scratch plus its [pixels x n] staging area (16 B aligned) must
    fit. Chunks are even (ceil(co / n)) and, when that still fits, rounded up to a multiple of 8."""
    if ci < 16 or conv1x1_scratch(ci, co, pixels) <= cap:
        return co
    nc = (ci + 7) & ~7
    if pixels == 1:
        fixed, per = (nc if ci % 8 else 0) + ALIGN, nc
    else:
        fixed = (pixels * nc if ci % 8 else 0) + (0 if pixels < 8 else 2 * 8 * nc) + ALIGN + 16
        per = nc + pixels
    nmax = (cap - fixed) // per
    if nmax < 1:
        return 0
    n = -(-co // nmax)                       # chunks
    c = -(-co // n)                          # even chunk size
    c8 = -(-c // 8) * 8
    return c8 if c8 <= nmax else c


def pixel_block(ci: int, co: int, pixels: int, cap: int = SCRATCH_BYTES) -> int:
    """Output pixels per block (= pixels when the layer fits or splits by output channels alone; 0: not splittable).
    A 1x1 / stride 1 / unpadded layer's pixel block is contiguous in its input and output (NHWC), so the kernel
    layer runs blocks of rows-major pixels when even one output channel over all pixels does not fit (ESP-NN's input
    copy for in_ch % 8 != 0 and the staging area grow with the pixels). Blocks are even (ceil(pixels / n))."""
    if chunk(ci, co, pixels, cap):
        return pixels
    best = 0
    for pb in range(pixels - 1, 0, -1):          # largest block that splits; the scratch grows with the pixels
        if chunk(ci, co, pb, cap):
            best = pb
            break
    if not best:
        return 0
    n = -(-pixels // best)
    return -(-pixels // n)


def chunks(ci: int, co: int, pixels: int = 1, cap: int = SCRATCH_BYTES) -> list[tuple[int, int]]:
    """[(first output channel, channels)] of the split (one entry when it fits); [] when not splittable."""
    c = chunk(ci, co, pixels, cap)
    return [(c0, min(c, co - c0)) for c0 in range(0, co, c)] if c else []


# ---------------------------------------------------------------- every conv layer's PIE scratch (M24)
# Layers other than 1x1 / stride 1 / unpadded ones cannot be split (gfx_espnn.c arm_convolve_wrapper_s8): a scratch
# need above SCRATCH_BYTES makes the CPU kernel return an error on the board, so the compile refuses the model. The need comes from ESP-NN's own getter
# (esp_nn_conv_dispatch_riscv_pie.h, "built on a host too, so a code generator can size scratch ahead of time"),
# compiled once into a small shared library. a layer the PIE dispatcher runs with the generic
# esp_nn_conv_s8_opt (unpadded, window < 16 elements) needs no scratch although the getter sizes it as the tiled path
# (the whole input staged at 16 channels); the predicate is the kernel layer's own (runtime/espnn/gfx_espnn_route.h),
# compiled in here, so compiler and runtime size every layer identically.
_GETTER_C = r"""
#include "esp_nn_conv_dispatch_riscv_pie.h"
#include "gfx_espnn_route.h"
int gfxc_conv_scratch(int iw, int ih, int ic, int fw, int fh, int fc, int n, int ow, int oh, int oc,
                      int sw, int sh, int pw, int ph)
{
    data_dims_t i = {iw, ih, ic, 1}, f = {fw, fh, fc, n}, o = {ow, oh, oc, 1};
    conv_params_t p = {0, 0, {sw, sh}, {pw, ph}, {1, 1}, {-128, 127}};
    return gfx_espnn_conv_generic(&i, &f, &p) ? 0 : esp_nn_conv_scratch_size_riscv_pie_impl(&i, &f, &o, &p);
}
int gfxc_conv_getter(int iw, int ih, int ic, int fw, int fh, int fc, int n, int ow, int oh, int oc,
                     int sw, int sh, int pw, int ph)
{
    data_dims_t i = {iw, ih, ic, 1}, f = {fw, fh, fc, n}, o = {ow, oh, oc, 1};
    conv_params_t p = {0, 0, {sw, sh}, {pw, ph}, {1, 1}, {-128, 127}};
    return esp_nn_conv_scratch_size_riscv_pie_impl(&i, &f, &o, &p);
}
int gfxc_conv_generic(int ic, int fw, int fh, int fc, int sw, int sh, int pw, int ph)
{
    data_dims_t i = {1, 1, ic, 1}, f = {fw, fh, fc, 1};
    conv_params_t p = {0, 0, {sw, sh}, {pw, ph}, {1, 1}, {-128, 127}};
    return gfx_espnn_conv_generic(&i, &f, &p);
}
int gfxc_dw_scratch(int iw, int ih, int ic, int fw, int fh, int ow, int oh, int oc, int mult,
                    int sw, int sh, int pw, int ph)
{
    data_dims_t i = {iw, ih, ic, 1}, f = {fw, fh, ic, 1}, o = {ow, oh, oc, 1};
    dw_conv_params_t p = {0, 0, mult, {sw, sh}, {pw, ph}, {1, 1}, {-128, 127}};
    return esp_nn_depthwise_conv_scratch_size_riscv_pie_impl(&i, &f, &o, &p);
}
"""
_GETTER = []


def _getter():
    """ctypes handle of the compiled ESP-NN scratch getters, None when the ESP-NN tree or gcc is missing."""
    if _GETTER:
        return _GETTER[0]
    import ctypes, hashlib, os, shutil, subprocess
    from pathlib import Path
    from . import build as B
    lib = None
    if B.espnn_available() and shutil.which("gcc"):
        hdr = B.ESPNN / "src" / "convolution" / "esp_nn_conv_dispatch_riscv_pie.h"
        route = B.RT / "espnn" / "gfx_espnn_route.h"
        key = hashlib.sha256((_GETTER_C + hdr.read_text() + route.read_text()).encode()).hexdigest()[:12]
        cache = Path(os.environ.get("GFXC_CACHE", os.path.expanduser("~/.cache/gfxc")))
        so = cache / f"espnn_scratch_{key}.so"
        if not so.exists():
            so.parent.mkdir(parents=True, exist_ok=True)
            src = so.with_suffix(f".{os.getpid()}.c")
            src.write_text(_GETTER_C)
            tmp = so.with_suffix(f".{os.getpid()}.so")
            r = subprocess.run(["gcc", "-O1", "-shared", "-fPIC", f"-I{B.ESPNN / 'include'}",
                                f"-I{B.ESPNN / 'src' / 'convolution'}", f"-I{B.ESPNN / 'src' / 'common'}", f"-I{B.RT / 'espnn'}",
                                str(src), "-o", str(tmp)], capture_output=True, text=True)
            src.unlink(missing_ok=True)
            if r.returncode == 0:
                os.replace(tmp, so)
        if so.exists():
            lib = ctypes.CDLL(str(so))
    _GETTER.append(lib)
    return lib


def generic_route(d: dict) -> bool:
    """True if ESP-NN's PIE dispatcher runs this conv (emit._cpu_desc / a cost-table row shape) with the generic
    esp_nn_conv_s8_opt: unpadded, not a 1x1 stride-1 layer, filter window kh x kw x in_ch < 16. Same rule as
    runtime/espnn/gfx_espnn_route.h (tests compare both); that kernel needs no scratch and runs at its own, slower rate
    (~35 cycles / MAC for 3x3 stride-2 grey convs, against ~15 for the padded tiled path)."""
    kh, kw = d["k"], d.get("kw", d["k"])
    sh, sw = d["stride"], d.get("sw", d["stride"])
    pt, pl = d.get("pad_t", d.get("pad", 0)), d.get("pad_l", d.get("pad", 0))
    ci = d.get("cin", d.get("ci"))
    if pt or pl or (kh == 1 and kw == 1 and sh == 1 and sw == 1):
        return False
    return kh * kw * ci < 16


def layer_scratch(d: dict, kind: str, getter_only: bool = False) -> int | None:
    """PIE scratch bytes the kernel layer provides for one conv ("conv") / depthwise ("dw") layer described as
    emit._cpu_desc (padding = the top / left pad, as the CMSIS-NN params carry it): ESP-NN's getter, or 0 for a conv
    the dispatcher runs with the generic kernel (gfx_espnn_route.h; getter_only: the getter's raw value); None when
    the getter is unavailable."""
    lib = _getter()
    if lib is None:
        return None
    sw = d.get("sw", d["stride"])
    if kind == "dw":
        return int(lib.gfxc_dw_scratch(d["w"], d["h"], d["cin"], d.get("kw", d["k"]), d["k"], d["wo"], d["ho"],
                                       d["cout"], d["mult"], sw, d["stride"], d["pad_l"], d["pad_t"]))
    fn = lib.gfxc_conv_getter if getter_only else lib.gfxc_conv_scratch
    return int(fn(d["w"], d["h"], d["cin"], d.get("kw", d["k"]), d["k"], d["cin"], d["cout"],
                  d["wo"], d["ho"], d["cout"], sw, d["stride"], d["pad_l"], d["pad_t"]))


def runs_on_board(d: dict, kind: str, cap: int = SCRATCH_BYTES) -> tuple[bool, str]:
    """(True, '') when gfx_espnn.c can run the layer with its static scratch: the need fits, or the layer is a
    1x1 / stride 1 / unpadded conv or fc the kernel layer splits; else (False, why). Unknown need: (True, note)."""
    if kind == "fc":
        return True, ""
    need = layer_scratch(d, kind)
    if need is None:
        return True, "ESP-NN scratch not checked (ESP-NN tree or gcc missing)"
    if need <= cap:
        return True, ""
    pw = kind == "conv" and d["k"] == 1 and d.get("kw", 1) == 1 and d["stride"] == 1 and d.get("sw", 1) == 1 \
        and d["pad_t"] == 0 and d["pad_l"] == 0
    if pw and pixel_block(d["cin"], d["cout"], d["ho"] * d["wo"], cap):
        return True, ""
    return False, f"ESP-NN scratch {need} B > the kernel layer's {cap} B static scratch (not a splittable 1x1 layer)"
