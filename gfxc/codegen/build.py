"""Build helpers for generated code: host emulation build + run (simulation-first tests) and board cross
builds (build proof only; nothing is flashed).

Host: generated C + runtime host backend (runtime/host/gfx_host.c, bit-exact NEMA / D/AVE MAC rule) + gfx_layers.c +
gfx_cpu_nn.c + CMSIS-NN v6.0 portable C (built once into a cache directory, default ~/.cache/gfxc).
Boards: `write_board_files` drops a board entry point and a Makefile under <gen>/board/<board>/ that link ONE plan
(make PLAN=<name>), reusing the flags and SDK trees of runtime/nema and runtime/dave.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

from .. import paths
from .emit import FLEX_SECTION

# Locations are settings (gfxc.paths: GFXC_RUNTIME, GFXC_PROJECT, GFXC_AMBIQSUITE), resolved at import; the runtime is
# found relative to the package, so no folder has to be called "compiler".
ROOT = paths.project_root()                          # project tree holding the board programs
RT = paths.runtime_dir()
SWROOT = paths.ambiqsuite_dir()
NN_HOST = SWROOT / "third_party" / "CMSIS-NN"
RA8 = paths.board_program("ra8p1")
N6 = paths.board_program("stm32n6")                 # STM32N6 board program (project tree, not in the repository)
N6_REF = paths.stm32n6_ref_dir()
N6_NEMA = paths.nemagfx_n6_dir()
N6_CHECK = Path(os.environ.get("GFXC_N6_ELF_CHECK", "check_elf.py"))      # board ELF allow-list checker (not shipped)
GPUML_A4 = paths.board_program("apollo4p")
# ESP-NN 1.5.0 sources (vendored with the ESP32-P4 ranking image; Apache-2.0): host builds with the ESP32-P4 CPU
# kernel layer (runtime/espnn/gfx_espnn.c over ESP-NN's portable C kernels). Override with GFX_ESPNN_DIR.
ESPNN = Path(os.environ.get("GFX_ESPNN_DIR") or ROOT / "boards" / "esp32p4" / "board_program" / "ranking" / "components" / "esp-nn")
ESPNN_ANSI = ("src/convolution/esp_nn_conv_ansi.c", "src/convolution/esp_nn_depthwise_conv_ansi.c",
              "src/pooling/esp_nn_avg_pool_ansi.c", "src/pooling/esp_nn_max_pool_ansi.c")


def espnn_available() -> bool:
    return all((ESPNN / f).exists() for f in ESPNN_ANSI) and (ESPNN / "include" / "esp_nn.h").exists()


def espnn_host_args() -> tuple[list[str], list[str]]:
    """(include/define flags, sources) to build runtime/espnn/gfx_espnn.c with ESP-NN's portable C kernels on the host,
    scratch sized as the PIE kernels size it (so a layer that would not fit on the board fails here too)."""
    flags = ["-DGFX_ESPNN_HOST_PIE_SCRATCH", f"-I{RT / 'espnn'}", f"-I{ESPNN / 'include'}",
             f"-I{ESPNN / 'src' / 'common'}", f"-I{ESPNN / 'src' / 'convolution'}"]
    return flags, [str(RT / "espnn" / "gfx_espnn.c")] + [str(ESPNN / f) for f in ESPNN_ANSI]


CHECK_IMAGE = Path(os.environ.get("GFXC_RA8_IMAGE_CHECK", "check_image.py"))   # board image checker (not shipped)


def _progress(label, total):
    try:
        import sys
        import cprog
        return cprog.Progress(label, total=total)
    except Exception:                                   # progress bar is optional
        class _N:
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def update(self, *a, **k): pass
        return _N()


def cmsis_host_lib(cache: str | None = None, nn: Path = NN_HOST) -> Path:
    cache = Path(cache or os.environ.get("GFXC_CACHE", os.path.expanduser("~/.cache/gfxc")))
    srcs = sorted(nn.glob("Source/*/*.c"))
    key = hashlib.sha256("".join(str(s) for s in srcs).encode()).hexdigest()[:12]
    lib = cache / f"cmsisnn_host_{key}" / "libcmsisnn.a"
    if lib.exists():
        return lib
    obj = lib.parent / "o"
    obj.mkdir(parents=True, exist_ok=True)
    with _progress("CMSIS-NN host lib", len(srcs)) as p:
        for s in srcs:
            subprocess.run(["gcc", "-O2", "-w", f"-I{nn / 'Include'}", "-c", str(s), "-o", str(obj / (s.stem + ".o"))],
                           check=True)
            p.update(1)
    subprocess.run(["ar", "rcs", str(lib)] + sorted(str(o) for o in obj.glob("*.o")), check=True)
    shutil.rmtree(obj)
    return lib


def max_lists(gen) -> int:
    """GFX_MAX_CL for the runtime build: the runtime default 64, or the largest plan's list count (gfxc_model.h)."""
    m = re.search(r"#define \w+_MAX_LISTS (\d+)", (Path(gen) / "gfxc_model.h").read_text())   # <PREFIX>_MAX_LISTS
    return max(64, int(m.group(1)) if m else 0)


def gen_units(gen) -> list[dict]:
    """UNIT_RUNTIME entries of the secondary engine units the generated plans use (gfxc_model.h GFXC_UNIT_<TAG>, L1);
    [] for one-engine boards."""
    from .emit import UNIT_RUNTIME
    tags = set(re.findall(r"#define GFXC_UNIT_(\w+) 1\b", (Path(gen) / "gfxc_model.h").read_text()))
    return [rt for rt in UNIT_RUNTIME.values() if rt["tag"] in tags]


def host_build(gen: str, exe: str | None = None, sanitize: bool = True, espnn: bool = False) -> tuple[str, list[str]]:
    """Compile the generated directory for the host. Returns (exe, compiler warnings in generated files).
    espnn: CPU conv / depthwise / pools through the ESP32-P4 kernel layer (gfx_espnn.c + ESP-NN portable C) instead
    of CMSIS-NN (its objects for those symbols are then not pulled from the CMSIS-NN host library)."""
    gen = Path(gen)
    exe = exe or str(gen / "host" / "gfxc_host")
    srcs = sorted(str(p) for p in gen.glob("*.c")) + [str(gen / "host" / "main.c"), str(RT / "host" / "gfx_host.c"),
                                                     str(RT / "src" / "gfx_layers.c"), str(RT / "src" / "gfx_cpu_nn.c")]
    flags = ["-O2", "-g", "-std=gnu11", "-Wall", "-Wextra", "-Wno-unused-parameter", "-DGFX_HAVE_CMSIS_NN",
             "-DGFXC_STEP_TRACE", f"-DGFX_MAX_CL={max_lists(gen)}"]                      # step marks drive the host's poison check (GFXC_POISON)
    if sanitize:
        flags += ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"]
    inc = [f"-I{gen}", f"-I{RT / 'host'}", f"-I{RT / 'include'}", f"-I{NN_HOST / 'Include'}"]
    if espnn:
        ef, es = espnn_host_args()
        inc += ef
        srcs += es
    for rt in gen_units(gen):                          # L1: each secondary unit's host twin (renamed second backend)
        srcs += [str(RT / f) for f in rt["host_src"]]
        flags += list(rt["host_flags"])
    r = subprocess.run(["gcc"] + flags + inc + srcs + [str(cmsis_host_lib()), "-o", exe], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError("host build failed:\n" + r.stderr[-6000:])
    warn = [l for l in r.stderr.splitlines() if str(gen) in l and ("warning" in l or "error" in l)]
    return exe, warn


def engine_heaps(gen) -> dict[str, int]:
    """{plan: engine list heap bytes} from gfxc_model.h (<PREFIX>_ENGINE_HEAP_<PLAN>, set by the capacity check)."""
    t = (Path(gen) / "gfxc_model.h").read_text()
    return {m.group(1).lower(): int(m.group(2)) for m in re.finditer(r"#define \w*?ENGINE_HEAP_(\w+) (\d+)u", t)}


def unit_pool_ops(gen, tag: str) -> dict[str, int]:
    """{plan: ops of the plan's op pool of secondary engine unit <tag>} from gfxc_model.h (<PREFIX>_<TAG>_POOL_OPS_<PLAN>,
    emit_model_h); {} for older generated code (the runtime's default pool)."""
    t = (Path(gen) / "gfxc_model.h").read_text()
    return {m.group(1).lower(): int(m.group(2)) for m in re.finditer(rf"#define \w*?{tag}_POOL_OPS_(\w+) (\d+)u", t)}


def gated_plans(gen) -> list[str]:
    """plans of gfxc_model.h that power the engine memory per step (GFXC_MEM_GATED_<PLAN>)."""
    t = (Path(gen) / "gfxc_model.h").read_text()
    return sorted(m.group(1).lower() for m in re.finditer(r"#define \w*?MEM_GATED_(\w+) 1", t))


def sleep_plans(gen) -> list[str]:
    """plans of gfxc_model.h costed for the STM32N6 sleep runtime (GFXC_N6_SLEEP_<PLAN>)."""
    t = (Path(gen) / "gfxc_model.h").read_text()
    return sorted(m.group(1).lower() for m in re.finditer(r"#define \w*?N6_SLEEP_(\w+) 1", t))


def cpu_scratch(gen) -> int:
    """The model's portable-C CMSIS-NN scratch bytes (gfxc_steps.h GFXC_CPU_SCRATCH, host build), 0 if none."""
    t = (Path(gen) / "gfxc_steps.h").read_text()
    m = re.findall(r"#define GFXC_CPU_SCRATCH (\d+)", t)
    return int(m[-1]) if m else 0                      # the #else branch (portable C) is the last one


def host_build_models(gens, main_c: str, exe: str, sanitize: bool = True, extra_inc=()) -> tuple[str, list[str]]:
    """One host program linking several compiled models (each generated directory with its own symbol prefix) and
    an application main_c. The runtime is shared: its list pool holds every model's lists at once (GFX_MAX_CL = sum
    of the models' MAX_LISTS) and its CMSIS-NN scratch is the largest model's. Returns (exe, warnings)."""
    gens = [Path(x) for x in gens]
    srcs = [str(p) for d in gens for p in sorted(d.glob("*.c"))] + [
        main_c, str(RT / "host" / "gfx_host.c"), str(RT / "src" / "gfx_layers.c"), str(RT / "src" / "gfx_cpu_nn.c")]
    flags = ["-O2", "-g", "-std=gnu11", "-Wall", "-Wextra", "-Wno-unused-parameter", "-DGFX_HAVE_CMSIS_NN",
             f"-DGFX_MAX_CL={max(64, sum(max_lists(d) for d in gens))}",
             f"-DGFX_CPU_SCRATCH={max([8192] + [cpu_scratch(d) for d in gens])}"]
    if sanitize:
        flags += ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"]
    inc = [f"-I{d}" for d in extra_inc] + [f"-I{RT / 'host'}", f"-I{RT / 'include'}", f"-I{NN_HOST / 'Include'}"]
    for rt in {rt["tag"]: rt for d in gens for rt in gen_units(d)}.values():   # L1: each unit's host twin, once
        srcs += [str(RT / f) for f in rt["host_src"]]
        flags += list(rt["host_flags"])
    r = subprocess.run(["gcc"] + flags + inc + srcs + [str(cmsis_host_lib()), "-o", exe], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError("host build failed:\n" + r.stderr[-6000:])
    return exe, [l for l in r.stderr.splitlines() if ("warning" in l or "error" in l)]


def pack_samples(xs) -> np.ndarray:
    """The plan API's packed I/O bytes (gfxc_model.h): one array [N, ...] or a list of them (graph order) ->
    int8 [N, total bytes per sample], each sample's tensors back to back in their native bytes."""
    xs = xs if isinstance(xs, (list, tuple)) else [xs]
    n = len(xs[0])
    return np.concatenate([np.ascontiguousarray(a).reshape(n, -1).view(np.int8).reshape(n, -1) for a in xs], axis=1)


def unpack_samples(y: np.ndarray, g, names) -> list[np.ndarray]:
    """Inverse of pack_samples for tensors `names` of graph g: [N, bytes] -> list of [N, *shape[1:]] arrays."""
    from ..ir import NP_DTYPE
    out, off = [], 0
    for n in names:
        t = g.t(n)
        dt = np.dtype(NP_DTYPE[t.dtype])
        sz = t.size * dt.itemsize
        out.append(np.ascontiguousarray(y[:, off:off + sz]).view(dt).reshape((len(y),) + tuple(t.shape[1:])))
        off += sz
    return out


def host_run(exe: str, plan: str, x, out_bytes: int, workdir: str, poison: bool = False,
             defer: bool = False) -> tuple[np.ndarray, dict]:
    """Run one plan on x [N, ...] (N a multiple of the batch), or on a list of arrays (one per graph input, packed
    with pack_samples). Returns (y [N, out_bytes] int8 = the packed output bytes of all graph outputs, stats);
    out_bytes = GFXC_OUT_BYTES. Compare with pack_samples(simulated outputs), or split with unpack_samples.
    poison: overwrite every dead arena byte at each step mark (buffer-lifetime check); defer: GPU lists execute at
    their wait instead of their submit (asynchronous-read check)."""
    fi, fo = os.path.join(workdir, f"in_{plan}.bin"), os.path.join(workdir, f"out_{plan}.bin")
    x = pack_samples(x)
    x.tofile(fi)
    env = dict(os.environ, ASAN_OPTIONS="detect_leaks=0", GFXC_POISON=str(int(poison)), GFXC_HOST_DEFER=str(int(defer)))
    r = subprocess.run([exe, plan, fi, fo, str(len(x))], capture_output=True, text=True, env=env, timeout=600)
    if r.returncode:
        raise RuntimeError(f"host run {plan} failed ({r.returncode}):\n{r.stdout}\n{r.stderr[-4000:]}")
    stats = dict(kv.split("=") for kv in r.stdout.strip().split()[0:])
    y = np.fromfile(fo, np.int8).reshape(len(x), out_bytes)
    os.remove(fi)
    os.remove(fo)
    return y, stats


# ================================================================ board builds
def fnv1a(b: bytes) -> int:
    h = 2166136261
    for v in b:
        h = ((h ^ v) * 16777619) & 0xFFFFFFFF
    return h


BOARD_RUN = r"""// board/gfxc_board.c - generated: board-neutral run of one plan on the embedded reference input; the result is
// left in gfxc_status for SWD readback (magic 'GFXC', err, FNV-1a of the outputs vs the simulator's, done 'DONE').
#include "gfxc_model.h"
#include "gfxc_board_input.h"
extern const gfxc_plan_t GFXC_PLAN;
typedef struct { uint32_t magic, err, hash, hash_expect, ok, done; } gfxc_status_t;
volatile gfxc_status_t gfxc_status;
static int8_t gfxc_out[GFXC_BATCH * GFXC_OUT_BYTES];

int gfxc_board_run(void)
{
    gfxc_status.magic = 0x47465843u;
    int e = GFXC_PLAN.init();
    if (!e) e = GFXC_PLAN.run(gfxc_ref_in, gfxc_out);
    uint32_t h = 2166136261u;
    for (unsigned k = 0; k < sizeof gfxc_out; k++) h = (h ^ (uint8_t)gfxc_out[k]) * 16777619u;
    gfxc_status.err = (uint32_t)e;
    gfxc_status.hash = h;
    gfxc_status.hash_expect = GFXC_REF_HASH;
    gfxc_status.ok = !e && h == GFXC_REF_HASH;
    gfxc_status.done = 0x444F4E45u;
    return e;
}
"""

A4_MAIN = r"""// board/apollo4p/main.c - generated Apollo4 Plus entry (platform init as runtime/nema/main.c)
#include "am_mcu_apollo.h"
#include "am_bsp.h"
int gfxc_board_run(void);

// Plan memory hook (gfxc_model.h): SSRAM (lower 1 MB, the .ssram section) powered only when the plan places tensors,
// planes or command lists there; retained in deep sleep only when the plan keeps content there between frames.
// Recipe as boards/apollo4p/board_program/src/q3.c (eActiveWithGFX for the engine, never eActiveWithMCU) and p1w1.c (TCM
// 384 KB on and retained, MRAM not retained in deep sleep: trap).
void gfxc_mem_config(int powered, int retained)
{
    am_hal_pwrctrl_mcu_memory_config_t mcu = {
        .eCacheCfg = AM_HAL_PWRCTRL_CACHE_ALL, .bRetainCache = true,
        .eDTCMCfg = AM_HAL_PWRCTRL_DTCM_384K, .eRetainDTCM = AM_HAL_PWRCTRL_DTCM_384K,
        .bEnableNVM0 = true, .bRetainNVM0 = false };
    am_hal_pwrctrl_mcu_memory_config(&mcu);
    // powered = SSRAM groups the plan's bytes reach (0, 1 = lower 1 MB, 2 = both; planner mem_extra_groups)
    am_hal_pwrctrl_sram_select_e sel = powered >= 2 ? AM_HAL_PWRCTRL_SRAM_ALL
                                     : powered ? AM_HAL_PWRCTRL_SRAM_1M : AM_HAL_PWRCTRL_SRAM_NONE;
    am_hal_pwrctrl_sram_memcfg_t sram = g_DefaultSRAMCfg;
    sram.eSRAMCfg = sel;
    sram.eActiveWithMCU = AM_HAL_PWRCTRL_SRAM_NONE;
    sram.eActiveWithGFX = sel;
    sram.eSRAMRetain = retained ? sel : AM_HAL_PWRCTRL_SRAM_NONE;
    am_hal_pwrctrl_sram_config(&sram);
}

// gated plans: engine memory power per step phase (runtime gfx_mem_power: PWREN / PWRST, DAXI maintenance)
void gfx_mem_power(int groups);
void gfxc_mem_set(int groups) { gfx_mem_power(groups); }

int main(void)
{
    am_hal_pwrctrl_low_power_init();
    am_hal_cachectrl_config(&am_hal_cachectrl_defaults);
    am_hal_cachectrl_enable();
    am_bsp_low_power_init();
    am_hal_interrupt_master_enable();
    gfxc_board_run();
    while (1) am_hal_sysctrl_sleep(AM_HAL_SYSCTRL_SLEEP_NORMAL);
}
"""

RA8_ENTRY = r"""// board/ra8p1/hal_entry.c - generated RA8P1 entry (FSP main() calls hal_entry(); as runtime/dave/hal_entry.c)
#include "hal_data.h"
int gfxc_board_run(void);
// Plan memory hook: on-chip SRAM and DTCM stay on (RA8P1 power modes not modelled yet).
void gfxc_mem_config(int powered, int retained) { (void)powered; (void)retained; }
void glcdc_callback(display_callback_args_t *p_args) { (void)p_args; }
void hal_entry(void)
{
    gfxc_board_run();
    while (1) __WFI();
}
"""

A4_MAKE = """# Generated: Apollo4 Plus cross build (rt, gpuml: symlinks to the gfxc runtime and boards/apollo4p/board_program)
# Generated: Apollo4 Plus cross build of one gfxc plan (flags as compiler/runtime/nema/Makefile). make PLAN=<name>
SWROOT   ?= {swroot}
GPUML    ?= gpuml
RT       ?= rt
GEN      ?= ../..
PLAN     ?= {plan}
OUT      ?= build
# NemaGFX graphics heap (command lists + ring buffer) per plan: gfxc_model.h GFXC_ENGINE_HEAP_<plan>
{vmem}VMEM     ?= $(or $(VMEM_$(PLAN)),0x20000)
# plans that power SSRAM per step (gfxc_model.h GFXC_MEM_GATED_<plan>): graphics heap in TCM
{vtcm}TOOLCHAIN ?= arm-none-eabi
CC   = $(TOOLCHAIN)-gcc
SIZE = $(TOOLCHAIN)-size
CP   = $(TOOLCHAIN)-objcopy
BSP      := $(SWROOT)/boards/apollo4p_evb/bsp
NEMA_CFG := $(SWROOT)/third_party/ThinkSi/config/apollo4p_nemagfx
NEMA_SDK := $(SWROOT)/third_party/ThinkSi/NemaGFX_SDK
NN       := $(SWROOT)/third_party/CMSIS-NN
DEFINES  = -DPART_apollo4p -DAM_PACKAGE_BGA -DAM_PART_APOLLO4P -Dgcc -DBAREMETAL -DUSE_TSI_MALLOC -DVMEM_SIZE=$(VMEM)
DEFINES += -DARM_MATH_CM4 -D__FPU_PRESENT=1 -DGFX_HAVE_CMSIS_NN -DGFXC_PLAN=gfxc_plan_$(PLAN) -DGFX_MAX_CL={maxcl}
DEFINES += $(if $(VMEM_TCM_$(PLAN)),-DVMEM_TCM)
INCLUDES  = -I. -I$(GEN) -I$(GEN)/board -I$(RT)/nema -I$(RT)/include -I$(SWROOT)/devices -I$(SWROOT)/utils
INCLUDES += -I$(SWROOT)/CMSIS/ARM/Include -I$(SWROOT)/CMSIS/AmbiqMicro/Include -I$(SWROOT)/mcu/apollo4p
INCLUDES += -I$(SWROOT)/mcu/apollo4p/hal -I$(SWROOT)/mcu/apollo4p/hal/mcu -I$(SWROOT) -I$(BSP) -I$(NEMA_CFG)
INCLUDES += -I$(NEMA_SDK)/include/tsi/NemaGFX -I$(NEMA_SDK)/include/tsi/common -I$(NEMA_SDK)/NemaGFX
INCLUDES += -I$(NEMA_SDK)/common/mem -I$(NN)/Include
ARCH     = -mthumb -mcpu=cortex-m4 -mfpu=fpv4-sp-d16 -mfloat-abi=hard
# -falign-loops=16 (all generated board builds): loop timing must not depend on where the link puts it (the
# runtime xor80 loop at a 4/12-byte offset ran 1.33x slower on the RA8P1 M85, profiled rows assume aligned loops)
CFLAGS   = $(ARCH) -ffunction-sections -fdata-sections -fomit-frame-pointer -MMD -MP -std=gnu99 -Wall -g -O2 -falign-loops=16
CFLAGS  += $(DEFINES) $(INCLUDES)
LFLAGS   = $(ARCH) -nostartfiles -static -Wl,--gc-sections,--entry,Reset_Handler,-Map,$(OUT)/gfxc.map
LIBS     = $(SWROOT)/mcu/apollo4p/hal/mcu/gcc/bin/libam_hal.a $(BSP)/gcc/bin/libam_bsp.a
LIBS    += $(NEMA_CFG)/gcc/bin/lib_nema_apollo4p_nemagfx.a
GEN_SRC  = $(GEN)/gfxc_tables.c $(GEN)/gfxc_steps.c $(GEN)/gfxc_arena.c $(GEN)/plan_$(PLAN).c $(GEN)/board/gfxc_board.c main.c
RT_SRC   = $(RT)/nema/gfx_nema.c $(RT)/src/gfx_layers.c $(RT)/src/gfx_cpu_nn.c
PLAT_SRC = $(GPUML)/src/nema_hal.c $(GPUML)/gcc/startup_gcc.c $(GPUML)/src/am_resources.c
NN_SRC   = $(wildcard $(NN)/Source/*/*.c)
OBJS     = $(addprefix $(OUT)/g/,$(notdir $(GEN_SRC:.c=.o) $(RT_SRC:.c=.o))) \\
           $(addprefix $(OUT)/p/,$(notdir $(PLAT_SRC:.c=.o))) $(addprefix $(OUT)/n/,$(notdir $(NN_SRC:.c=.o)))
vpath %.c $(sort $(dir $(GEN_SRC) $(RT_SRC) $(PLAT_SRC) $(NN_SRC)))

all: $(OUT)/gfxc.axf
$(OUT)/g/%.o: %.c
\t@mkdir -p $(dir $@)
\t$(CC) -c $(CFLAGS) $< -o $@
$(OUT)/p/%.o: %.c
\t@mkdir -p $(dir $@)
\t@$(CC) -c $(CFLAGS) -w $< -o $@
$(OUT)/n/%.o: %.c
\t@mkdir -p $(dir $@)
\t@$(CC) -c $(CFLAGS) -w $< -o $@
$(OUT)/gfxc.axf: $(OBJS) $(GPUML)/gcc/linker_script.ld
\t$(CC) -Wl,-T,$(GPUML)/gcc/linker_script.ld -o $@ $(OBJS) $(LFLAGS) -Wl,--start-group -lm -lc -lgcc -lnosys $(LIBS) -Wl,--end-group
\t$(CP) -Obinary $@ $(OUT)/gfxc.bin
\t$(SIZE) $@
clean:
\trm -rf $(OUT)
-include $(OBJS:.o=.d)
.PHONY: all clean
"""

RA8_BSP_CFG = """// cfg/bsp_cfg.h - generated: the project's FSP BSP configuration (found by #include_next) with the BSP heap the
// plan's D/AVE display lists need (GFXC_HEAP_BYTES from the Makefile, gfxc.codegen.alloc.dave_heap; M28)
#include_next "bsp_cfg.h"
#ifdef GFXC_HEAP_BYTES
#undef BSP_CFG_HEAP_BYTES
#define BSP_CFG_HEAP_BYTES (GFXC_HEAP_BYTES)
#endif
"""

RA8_MAKE = """# Generated: RA8P1 cross build of one gfxc plan (flags as compiler/runtime/dave/Makefile). make PLAN=<name>
RA8   ?= ra8
RT    ?= rt
GEN   ?= ../..
PLAN  ?= {plan}
CLK   ?= 96m
OUT   ?= build
# DRW power gate of the runtime (GFX_DAVE_GATE, runtime/dave/gfx_dave.c): per clock the level the measured energy
# profile was costed with (gfxc/boards/energy/ra8p1[_<clk>]_measured.yaml board_model.gpu_gate.level)
GATE_96m        := {gate_96m}
GATE_c1000_i250 := {gate_c1000_i250}
GATE  ?= $(or $(GATE_$(CLK)),0)
# BSP heap per plan (D/AVE display lists; gfxc_model.h GFXC_ENGINE_HEAP_<plan>): cfg/bsp_cfg.h overrides the
# project's BSP_CFG_HEAP_BYTES; vendor objects are kept per heap size (they compile the heap array)
{heap}HEAP  ?= $(or $(HEAP_$(PLAN)),0x40000)
CC     = arm-none-eabi-gcc
SIZE   = arm-none-eabi-size
NN     = $(RA8)/third_party/CMSIS-NN
ARCH   = -mcpu=cortex-m85 -mthumb -mfloat-abi=hard
INCS   = -Icfg -I. -I$(GEN) -I$(GEN)/board -I$(RT)/dave -I$(RT)/include -I$(RA8)/clk/$(CLK) -I$(RA8) \\
         $(shell python3 -c "import json;print(' '.join('-I$(RA8)/'+p for p in json.load(open('$(RA8)/buildinfo.json'))['includePaths'] if p != 'src'))") \\
         -I$(NN)/Include
DEFS   = $(shell python3 -c "import json;print(' '.join('-D'+d for d in json.load(open('$(RA8)/buildinfo.json'))['definedMacros']))") \\
         -DGFX_HAVE_CMSIS_NN -DGFXC_PLAN=gfxc_plan_$(PLAN) -DGFX_MAX_CL={maxcl} -DGFX_DAVE_GATE=$(GATE) \\
         -DGFXC_HEAP_BYTES=$(HEAP)
# -falign-loops=16: link-independent loop timing (the M85 runtime xor80 loop 1.33x slower unaligned)
CFLAGS = $(ARCH) -O2 -g -std=gnu99 -fsigned-char -ffunction-sections -fdata-sections -fomit-frame-pointer -Wall -falign-loops=16 \\
         --param=min-pagesize=0 -MMD -MP $(DEFS) $(INCS)
SRCS_V = $(shell cd $(RA8) && find ra ra_gen -name '*.c')
SRCS_N = $(shell cd $(RA8) && ls third_party/CMSIS-NN/Source/*/*.c)
GEN_SRC = $(GEN)/gfxc_tables.c $(GEN)/gfxc_steps.c $(GEN)/gfxc_arena.c $(GEN)/plan_$(PLAN).c $(GEN)/board/gfxc_board.c hal_entry.c
RT_SRC  = $(RT)/dave/gfx_dave.c $(RT)/src/gfx_layers.c $(RT)/src/gfx_cpu_nn.c
# link-time check that the image's SRAM data ends below the pinned conv accumulator block (empty without one)
LDCHK   = {ldchk}
OBJS   = $(SRCS_V:%.c=$(OUT)/v$(HEAP)/%.o) $(SRCS_N:%.c=$(OUT)/v$(HEAP)/%.o) $(addprefix $(OUT)/g/,$(notdir $(GEN_SRC:.c=.o) $(RT_SRC:.c=.o)))
vpath %.c $(sort $(dir $(GEN_SRC) $(RT_SRC)))

all: $(OUT)/gfxc.elf
$(OUT)/v$(HEAP)/%.o: $(RA8)/%.c
\t@mkdir -p $(dir $@)
\t@$(CC) $(CFLAGS) -w -c $< -o $@
$(OUT)/g/%.o: %.c
\t@mkdir -p $(dir $@)
\t$(CC) $(CFLAGS) -c $< -o $@
$(OUT)/gfxc.elf: $(OBJS) $(RA8)/script/fsp.ld
\t@test ! -e $(RA8)/ra_gen/bsp_clock_cfg.h || {{ echo "ra_gen/bsp_clock_cfg.h exists: move it to clk/"; exit 1; }}
\t$(CC) $(ARCH) -T $(RA8)/script/fsp.ld -L $(RA8) -L $(RA8)/script -Wl,--gc-sections -Wl,-Map,$(OUT)/gfxc.map \\
\t    --specs=nano.specs --specs=nosys.specs $(OBJS) $(LDCHK) -o $@
\t$(SIZE) $@
clean:
\trm -rf $(OUT)
-include $(OBJS:.o=.d)
.PHONY: all clean
"""


N6_MAKE = """# Generated: STM32N6 (NUCLEO-N657X0-Q) RAM-only cross build of one gfxc plan, GPU2D via ST's NemaGFX.
# make PLAN=<name> [CLKPT=96|600|64] [DCACHE=0|1] [FRAMES=N]. The NemaGFX library is linked from NEMA (never copied,
#). FRAMES=N > 0: after the checked frame, N more frames timed per step (GFXC_STEP_TRACE marks, n6_timing.c).
N6       ?= n6
RT       ?= rt
GEN      ?= ../..
PLAN     ?= {plan}
OUT      ?= build
CLKPT    ?= 96
DCACHE   ?= 0
FRAMES   ?= 0
REF      ?= {ref}
NEMA     ?= {nema}
NN       ?= {nn}
# NemaGFX pool (command lists + ring buffer) per plan: gfxc_model.h GFXC_ENGINE_HEAP_<plan>
{vmem}VMEM     ?= $(or $(VMEM_$(PLAN)),0x10000)
TOOLCHAIN ?= arm-none-eabi
CC   = $(TOOLCHAIN)-gcc
SIZE = $(TOOLCHAIN)-size
HAL  := $(REF)/stm32n6xx-hal-driver
DEFINES  = -DSTM32N657xx -DUSE_HAL_DRIVER -mcmse -DGFX_NEMA_PORT_N6 -DGFX_HAVE_CMSIS_NN -DGFXC_PLAN=gfxc_plan_$(PLAN)
DEFINES += -DGFX_MAX_CL={maxcl} -DNEMA_POOL_SIZE=$(VMEM) -DCLKPT=$(CLKPT) -DGFX_N6_DCACHE=$(DCACHE)
# Helium (MVE) conv combine on the M55 (runtime/src/gfx_layers.c gfx_combine_use_mve; step 0 combine 1.18 -> 0.58 ms,
#)
DEFINES += -DGFX_USE_MVE=1
# Helium input pack (runtime/src/gfx_layers.c GFX_PACK_MVE, bdc00d8; on chip == scalar planes word for word, n6x4
# pack checks; step 0 pack 5197 -> 896 us at 96 MHz)
DEFINES += -DGFX_PACK_MVE=1
# DMA2D lerp steps programmed from their tables, no per-frame list recording (runtime/dma2d/gfx_dma2d.c
# gfx_d2d_lerp_direct;)
DEFINES += -DGFX_D2D_LERP_DIRECT=1
DEFINES += $(if $(filter-out 0,$(FRAMES)),-DGFXC_STEP_TRACE -DGFXC_N6_FRAMES=$(FRAMES))
{sleep}INCLUDES  = -I. -I$(N6)/src -I$(GEN) -I$(GEN)/board -I$(RT)/nema -I$(RT)/include -I$(NEMA)/include -I$(NN)/Include
INCLUDES += -I$(REF)/STM32CubeN6/Drivers/CMSIS/Core/Include -I$(REF)/cmsis-device-n6/Include -I$(HAL)/Inc
ARCH     = -mcpu=cortex-m55 -mthumb -mfloat-abi=hard -mfpu=auto
# -falign-loops=16 as every generated board build
CFLAGS   = $(ARCH) -ffunction-sections -fdata-sections -fomit-frame-pointer -MMD -MP -std=gnu11 -Wall -g -O2 -falign-loops=16
CFLAGS  += $(DEFINES) $(INCLUDES)
LFLAGS   = $(ARCH) -nostartfiles -Wl,--gc-sections,-z,max-page-size=0x20,-Map,$(OUT)/gfxc.map --specs=nano.specs --specs=nosys.specs
GEN_SRC  = $(GEN)/gfxc_tables.c $(GEN)/gfxc_steps.c $(GEN)/gfxc_arena.c $(GEN)/plan_$(PLAN).c $(GEN)/board/gfxc_board.c
RT_SRC   = $(RT)/nema/gfx_nema.c $(RT)/src/gfx_layers.c $(RT)/src/gfx_cpu_nn.c
PLAT_SRC = $(N6)/src/n6_board.c $(N6)/src/nema_hal_n6.c $(N6)/src/n6_timing.c $(N6)/src/clock.c \\
           $(N6)/sys/system_stm32n6xx_fsbl.c
PLAT_SRC += $(addprefix $(HAL)/Src/,stm32n6xx_hal.c stm32n6xx_hal_rcc.c stm32n6xx_hal_rcc_ex.c stm32n6xx_hal_cortex.c)
NN_SRC   = $(wildcard $(NN)/Source/*/*.c)
OBJS     = $(addprefix $(OUT)/g/,$(notdir $(GEN_SRC:.c=.o) $(RT_SRC:.c=.o))) \\
           $(addprefix $(OUT)/p/,$(notdir $(PLAT_SRC:.c=.o))) $(addprefix $(OUT)/n/,$(notdir $(NN_SRC:.c=.o))) \\
           $(OUT)/p/startup.o
vpath %.c $(sort $(dir $(GEN_SRC) $(RT_SRC) $(PLAT_SRC) $(NN_SRC)))

all: $(OUT)/gfxc.elf
$(OUT)/g/%.o: %.c
\t@mkdir -p $(dir $@)
\t$(CC) -c $(CFLAGS) $< -o $@
$(OUT)/p/%.o: %.c
\t@mkdir -p $(dir $@)
\t@$(CC) -c $(CFLAGS) -w $< -o $@
$(OUT)/p/startup.o: $(N6)/sys/startup_stm32n657xx_fsbl.s
\t@mkdir -p $(dir $@)
\t$(CC) $(ARCH) -c $< -o $@
$(OUT)/n/%.o: %.c
\t@mkdir -p $(dir $@)
\t@$(CC) -c $(CFLAGS) -w $< -o $@
$(OUT)/gfxc.elf: $(OBJS) $(N6)/sys/gfxc_n6.ld
\t$(CC) -T $(N6)/sys/gfxc_n6.ld -o $@ $(OBJS) $(LFLAGS) -L$(NEMA)/lib/core/cortex_m55/gcc -Wl,--start-group -lnemagfx-float-abi-hard -lm -lc -lgcc -lnosys -Wl,--end-group
\t$(SIZE) $@
clean:
\trm -rf $(OUT)
-include $(OBJS:.o=.d)
.PHONY: all clean
"""


def acc_addr(gen) -> int | None:
    """The pinned conv accumulator block address (gfxc_model.h <PREFIX>_ACC_ADDR), None without one."""
    m = re.search(r"#define \w*ACC_ADDR 0x([0-9A-Fa-f]+)u", (Path(gen) / "gfxc_model.h").read_text())
    return int(m.group(1), 16) if m else None


def write_board_files(gen: str, board: str, plan: str, ref_in: np.ndarray, ref_out: np.ndarray) -> Path:
    """Board entry + Makefile + embedded reference input (first GFXC_BATCH samples) and the expected output hash."""
    gen = Path(gen)
    (gen / "board" / board).mkdir(parents=True, exist_ok=True)
    (gen / "board" / "gfxc_board.c").write_text(BOARD_RUN)
    x = pack_samples(ref_in).reshape(-1)              # arrays or lists (several graph inputs / outputs): packed bytes
    vals = ", ".join(str(int(v)) for v in x)
    # a RAM-only image whose tables use the second load region keeps the caller's input there too
    th = gen / "gfxc_tables.h"
    flex = board == "stm32n6" and th.exists() and "#define GFXC_FLEX_INPUT 1" in th.read_text()
    if board == "stm32n6":                # one definition (n6_timing.c includes the header too: GFXC_REF_IN_DECL_ONLY)
        arr = (f"#ifdef GFXC_REF_IN_DECL_ONLY\nextern const int8_t gfxc_ref_in[{x.size}];\n#else\n"
               f"const int8_t gfxc_ref_in[{x.size}]"
               + (f' __attribute__((section("{FLEX_SECTION}"), aligned(32)))' if flex else "")
               + f" = {{{vals}}};\n#endif\n")
    else:
        arr = f"static const int8_t gfxc_ref_in[{x.size}] = {{{vals}}};\n"
    (gen / "board" / "gfxc_board_input.h").write_text(
        "// generated: reference input (first frame) and FNV-1a of the simulated plan output\n#pragma once\n" + arr
        + f"#define GFXC_REF_HASH 0x{fnv1a(pack_samples(ref_out).tobytes()):08x}u\n")
    d = gen / "board" / board

    def link(name, target):              # make cannot handle the space in the project path: relative symlinks
        p = d / name
        if p.is_symlink() or p.exists():
            p.unlink()
        os.symlink(target, p)
    link("rt", RT)
    if board == "apollo4p":
        link("gpuml", GPUML_A4)
        (d / "main.c").write_text(A4_MAIN)
        vm = "".join(f"VMEM_{k} := 0x{v:X}\n" for k, v in sorted(engine_heaps(gen).items()) if v)
        vt = "".join(f"VMEM_TCM_{k} := 1\n" for k in gated_plans(gen))
        (d / "Makefile").write_text(A4_MAKE.format(swroot=SWROOT, plan=plan, maxcl=max_lists(gen), vmem=vm, vtcm=vt))
    elif board == "ra8p1":
        link("ra8", RA8)
        (d / "hal_entry.c").write_text(RA8_ENTRY)
        from .cost import ra8p1_gate_level
        hp = "".join(f"HEAP_{k} := 0x{v:X}\n" for k, v in sorted(engine_heaps(gen).items()) if v)
        (d / "cfg").mkdir(exist_ok=True)
        (d / "cfg" / "bsp_cfg.h").write_text(RA8_BSP_CFG)
        aa, ld = acc_addr(gen), ""
        if aa is not None:                # implicit linker script (an input file): ASSERT on the FSP .ram.endof
            (d / "gfxc_acc.ld").write_text(
                "/* generated: the image's SRAM data (.data, .bss, BSP heap, stacks) must end below the pinned "
                "conv accumulator block */\n"
                f'ASSERT(__ddsc_RAM_END <= 0x{aa:08X}, "gfxc: SRAM image reaches the pinned accumulator block '
                f'0x{aa:08X} (gfxc_model.h ACC_ADDR): smaller HEAP, or compile with --acc-split off");\n')
            ld = "gfxc_acc.ld"
        (d / "Makefile").write_text(RA8_MAKE.format(plan=plan, maxcl=max_lists(gen), gate_96m=ra8p1_gate_level("96m"),
                                                    gate_c1000_i250=ra8p1_gate_level("c1000_i250"), heap=hp,
                                                    ldchk=ld))
    elif board == "stm32n6":                 # GPU2D primary engine; the DMA2D unit when a plan uses it
        link("n6", N6)
        link("nn", RA8 / "third_party" / "CMSIS-NN")     # CMSIS-NN 6.0 (the RA8P1 copy, Helium kernels for the M55)
        vm = "".join(f"VMEM_{k} := 0x{v:X}\n" for k, v in sorted(engine_heaps(gen).items()) if v)
        sp = sleep_plans(gen)
        # only images with sleep-runtime plans get the block (other Makefiles unchanged); SLEEP=1 / 0 on the
        # make line overrides the plan's mode (twin images), N6_DEFS adds board-program defines (frame period loop)
        sl = ("".join(f"SLEEP_{k} := 1\n" for k in sp)
              + "# plans costed for the sleep runtime build it with GFX_N6_SLEEP=1 (engine waits and frame gaps in\n"
                "# Sleep, runtime/include/gfx_n6_sleep.h); SLEEP=1 / 0 overrides, N6_DEFS = extra board-program defines\n"
                "SLEEP    ?= $(SLEEP_$(PLAN))\nDEFINES += $(if $(filter 1,$(SLEEP)),-DGFX_N6_SLEEP=1) $(N6_DEFS)\n"
              ) if sp else ""
        mk = N6_MAKE.format(plan=plan, maxcl=max_lists(gen), vmem=vm, ref=N6_REF, nema=N6_NEMA, nn="nn", sleep=sl)
        rt0 = "RT_SRC   = $(RT)/nema/gfx_nema.c $(RT)/src/gfx_layers.c $(RT)/src/gfx_cpu_nn.c\n"
        for rt in gen_units(gen):            # a secondary unit's board backend + its renamed gfx_layers copy
            assert mk.count(rt0) == 1
            # its op pool (CPU memory) sized to the plan's ops, as the planner and the image-fit check count it
            # (gfxc_model.h GFXC_<TAG>_POOL_OPS_<plan>), at least one op (a zero-length pool draws
            # -Warray-bounds); the runtime default for a plan not listed
            po = unit_pool_ops(gen, rt["tag"])
            mac, dflt = rt["max_ops"]
            mk = mk.replace(rt0, rt0 + f"RT_SRC  += {' '.join('$(RT)/' + f for f in rt['board_src'])}   # engine unit "
                                       f"{rt['tag']} ({rt['prefix']}* names, L1)\n"
                            + "".join(f"{rt['tag']}_OPS_{k} := {max(1, v)}\n" for k, v in sorted(po.items()))
                            + f"DEFINES += -D{mac}=$(or $({rt['tag']}_OPS_$(PLAN)),{dflt})\n")
        (d / "Makefile").write_text(mk)
    else:
        raise ValueError(board)
    return d


def board_build(gen: str, board: str, plan: str, out: str, make_vars: dict | None = None) -> dict:
    """make in <gen>/board/<board>; returns size numbers, image path, warnings from generated/runtime sources.
    make_vars: extra make variables (e.g. the N6 template's CLKPT / DCACHE / FRAMES); none by default."""
    d = Path(gen) / "board" / board
    extra = [f"{k}={v}" for k, v in sorted((make_vars or {}).items())]
    r = subprocess.run(["make", "-C", str(d), f"PLAN={plan}", f"OUT={out}", *extra, f"-j{os.cpu_count() or 4}"],
                       capture_output=True, text=True, timeout=1800)
    log = r.stdout + r.stderr
    if r.returncode:
        raise RuntimeError(f"{board} build failed:\n" + log[-5000:])
    m = re.search(r"text\s+data\s+bss\s+dec\s+hex\s+filename\n\s*(\d+)\s+(\d+)\s+(\d+)", log)
    warn = [l for l in log.splitlines() if re.search(r"(gfxc_|plan_|gfx_)\S*\.c:\d+:\d+: (warning|error)", l)]
    img = os.path.join(out, "gfxc.axf" if board == "apollo4p" else "gfxc.elf")
    return {"text": int(m.group(1)), "data": int(m.group(2)), "bss": int(m.group(3)), "image": img, "warnings": warn}


def n6_check_image(img: str) -> tuple[int, str]:
    """the board's ELF allow-list (loaded bytes only in the AXISRAM2 application window; --wide for the
    NOLOAD arenas' run addresses in AXISRAM1). Exit 0 = SAFE."""
    r = subprocess.run(["python3", str(N6_CHECK), "--wide", img], capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def ra8_check_image(img: str) -> tuple[int, str]:
    r = subprocess.run(["python3", str(CHECK_IMAGE), img], capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr
