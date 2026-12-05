# Using gfxc: from a model to firmware

1. [Prepare the inputs](#1-prepare-the-inputs)
2. [Generate the code](#2-generate-the-code)
3. [Test on your computer](#3-test-on-your-computer)
4. [Add the code to your SDK project](#4-add-the-code-to-your-sdk-project)
5. [Build and flash](#5-build-and-flash)

The commands run from the repository folder, with the virtual environment of the README active.

## 1. Prepare the inputs

### The model

gfxc takes a TFLite model with:

- full-integer quantization: int8 activations and weights, int32 biases. Float32 is allowed only at the edges (a `QUANTIZE` after the input or a `DEQUANTIZE` before an output). Convert with full-integer post-training quantization.
- one subgraph and a batch of 1 (use `--batch N` to run N inputs per call).
- these operators: `CONV_2D`, `DEPTHWISE_CONV_2D`, `TRANSPOSE_CONV`, `FULLY_CONNECTED`, `AVERAGE_POOL_2D`, `MAX_POOL_2D`, `MEAN`, `SUM`, `REDUCE_MAX`, `ADD`, `SUB`, `MUL`, `DIV` (float32, between `DEQUANTIZE` and `QUANTIZE` only), `MINIMUM`, `MAXIMUM`, `ABS`, `EXP`, `RELU`, `RELU6`, `LEAKY_RELU`, `PRELU`, `LOGISTIC`, `TANH`, `HARD_SWISH`, `SOFTMAX`, `RESHAPE`, `TRANSPOSE`, `CONCATENATION`, `SPLIT`, `SPLIT_V`, `PACK`, `UNPACK`, `STRIDED_SLICE`, `GATHER_ND` (constant indices), `PAD`, `MIRROR_PAD`, `BATCH_TO_SPACE_ND`, `RESIZE_BILINEAR`, `RESIZE_NEAREST_NEIGHBOR`, `SHAPE` (folded to a constant), `QUANTIZE`, `DEQUANTIZE`.

A model that breaks a rule stops with one line naming the layer. Check a model before compiling:

```
gfxc inspect my_model.tflite --board apollo4p          # which layers the graphics engine can run, and why not
```

Layers the engine cannot run stay on the CPU (CMSIS-NN or ESP-NN).

### Calibration data (bounded mode only)

Bounded mode checks the accuracy of every candidate plan on your data. Give it a `.npz` file with:

| array | shape | dtype | content |
|---|---|---|---|
| `input` | `[N, ...]`: the model input shape without the batch axis | the model's input type (int8) | quantized inputs: `q = clip(round(x / scale) + zero_point, -128, 127)` |
| `label` (optional) | `[N]` | integer | class index per sample; with labels gfxc checks accuracy, without labels agreement with the CPU-only program |

Use at least 300 samples (fewer than 20 is an error; fewer than 300 gives a warning). A model with several inputs uses `input_0`, `input_1`, ... instead of `input`. The input scale and zero point are in the model file (any TFLite viewer shows them) and in the generated `gfxc_model.h`.

```python
import numpy as np
x = np.load("my_images.npy").astype(np.float32)       # [N, 96, 96, 3], already preprocessed as for the float model
scale, zero_point = 0.0078125, -128                    # the model input's quantization
q = np.clip(np.round(x / scale) + zero_point, -128, 127).astype(np.int8)
np.savez("calib.npz", input=q, label=np.load("my_labels.npy").astype(np.int64))
```

### Board, clock and objectives

| choice | option | values |
|---|---|---|
| board | `--board` | `apollo4p`, `ra8p1`, `esp32p4`, `stm32n6` (README table) |
| clock | `--clock` | the board's default, or another clock from the README table. Run your firmware at that clock: the cost tables are measured there. |
| objectives | `--objective` | `energy` and `cpu_free` by default; add `latency` if you need it |

## 2. Generate the code

```
gfxc compile my_model.tflite --board apollo4p --out build/my_model                                      # exact
gfxc compile my_model.tflite --board apollo4p --quality bounded --calib calib.npz --out build/my_model  # bounded
```

The console prints one line per plan, for example:

```
cpu_only   for [baseline] latency 25.592 ms, energy 118.72 uJ, avg power 4.639 mW, CPU busy 25.592 ms; GPU steps 0/9; ...
energy     for [energy] latency 5.206 ms, energy 54.80 uJ, avg power 10.526 mW, CPU busy 2.780 ms; GPU steps 8/9; ...
```

`build/my_model` then holds:

| file | what it is | goes into firmware |
|---|---|---|
| `gfxc_model.h` | the API: plans, buffer sizes, input/output quantization, build settings | yes |
| `plan_<name>.c` | one file per plan (`cpu_only`, `energy`, `cpu_free`, ...) | the plan(s) you run |
| `gfxc_tables.c`, `gfxc_tables.h` | weights, lookup tables, engine coefficients | yes |
| `gfxc_steps.c`, `gfxc_steps.h` | the CPU kernels of every layer | yes |
| `gfxc_arena.c` | the buffer arenas shared by the plans | yes |
| `gfxc_plans.c` | a table of all plans (`gfxc_plans[]`) | only if you pick a plan at run time from the table |
| `host/main.c` | the PC test driver | no |
| `plans.json` | predicted latency, energy and CPU time, the CPU or engine choice of every layer, memory use, accuracy | no |

## 3. Test on your computer

Build the test driver with gcc and CMSIS-NN 6.0.0 (github.com/ARM-software/CMSIS-NN). The engine is emulated bit-exactly.

```
NN=path/to/CMSIS-NN
G=build/my_model
gcc -O2 -std=gnu11 -DGFX_HAVE_CMSIS_NN -I$G -Iruntime/host -Iruntime/include -I$NN/Include \
    $G/*.c $G/host/main.c runtime/host/gfx_host.c runtime/src/gfx_layers.c runtime/src/gfx_cpu_nn.c \
    $NN/Source/*/*.c -o $G/gfxc_host
```

For STM32N6 outputs that use the DMA2D (`GFXC_UNIT_DMA2D` in `gfxc_model.h`), also add `-DGFX_D2D_HOST runtime/dma2d/gfx_host_d2d.c runtime/dma2d/gfx_layers_d2d.c`.

`in.bin` holds N inputs back to back as raw bytes (`GFXC_IN_BYTES` per input, int8). The driver writes N outputs (`GFXC_OUT_BYTES` each) to `out.bin`:

```
python -c "import numpy as np; np.load('calib.npz')['input'][:16].tofile('in.bin')"
$G/gfxc_host cpu_only in.bin out_cpu.bin 16
$G/gfxc_host energy   in.bin out_energy.bin 16
python -c "import numpy as np; a, b = (np.fromfile(f, np.int8) for f in ('out_cpu.bin', 'out_energy.bin')); print(abs(a.astype(int) - b).max())"
```

In exact mode every plan's output is identical to `cpu_only` (difference 0). In bounded mode the output values can differ; the predictions (for a classifier, the arg-max) should agree as often as the compile's accuracy check reported.

## 4. Add the code to your SDK project

### Files

| from | files |
|---|---|
| gfxc output | `gfxc_model.h`, `plan_<name>.c` of the plan(s) you run, `gfxc_tables.c/.h`, `gfxc_steps.c/.h`, `gfxc_arena.c` |
| `runtime/` (all boards) | `runtime/src/gfx_layers.c`, `runtime/src/gfx_cpu_nn.c`, `runtime/src/gfx_simd.h`, the headers in `runtime/include` |
| `runtime/` (per board) | see the table below |
| CMSIS-NN 6.0.0 | `Source/*/*.c` and `Include/` |

| board | backend sources | include folders (in this order) | also needed |
|---|---|---|---|
| `apollo4p` | `runtime/nema/gfx_nema.c` | `runtime/nema`, `runtime/include` | AmbiqSuite NemaGFX: `third_party/ThinkSi/config/apollo4p_nemagfx/nema_hal.c` and `lib_nema_apollo4p_nemagfx.a` |
| `ra8p1` | `runtime/dave/gfx_dave.c` | `runtime/dave`, `runtime/include` | FSP project with the D/AVE 2D driver (`r_drw`) added |
| `esp32p4` | `runtime/ppa/gfx_ppa.c`, `runtime/espnn/gfx_espnn.c` | `runtime/ppa`, `runtime/espnn`, `runtime/include` | ESP-NN 1.5.0 component; leave out CMSIS-NN's `arm_convolve_wrapper_s8.c`, `arm_depthwise_conv_wrapper_s8.c`, `arm_avgpool_s8.c`, `arm_max_pool_s8.c` (gfx_espnn.c provides them) |
| `stm32n6` | `runtime/nema/gfx_nema.c`; if `gfxc_model.h` has `GFXC_UNIT_DMA2D`: `runtime/dma2d/gfx_dma2d.c`, `runtime/dma2d/gfx_layers_d2d.c` | `runtime/nema/n6`, `runtime/nema`, `runtime/include` | ST's NemaGFX for STM32N6 (`libnemagfx-float-abi-hard.a`, headers) and a NemaGFX platform file for the GPU2D (`nema_sys_init`, register access, command-list waits) as in ST's GPU2D examples |

Do not add `host/`, `gfxc_plans.c` (unless you use the plan table) or `plans.json`.

### Compile defines

| define | boards | value |
|---|---|---|
| `GFX_HAVE_CMSIS_NN` | all | always (CPU kernels through CMSIS-NN or ESP-NN) |
| `GFX_MAX_CL=<n>` | all | only if `<MODEL>_MAX_LISTS` in `gfxc_model.h` is above 64 (the runtime default) |
| `BAREMETAL`, `USE_TSI_MALLOC`, `VMEM_SIZE=<bytes>` | `apollo4p` | for AmbiqSuite's `nema_hal.c` (bare metal); `VMEM_SIZE` = NemaGFX heap, at least `<MODEL>_ENGINE_HEAP_<PLAN>` |
| `VMEM_TCM` | `apollo4p` | for plans marked `GFXC_MEM_GATED_<PLAN>` in `gfxc_model.h`: the NemaGFX heap (`tsi_buffer` in `nema_hal.c`) must be in TCM, not in SSRAM |
| `BSP_CFG_HEAP_BYTES` | `ra8p1` | FSP BSP heap (D/AVE display lists): at least `<MODEL>_ENGINE_HEAP_<PLAN>` |
| `GFX_DAVE_GATE=2` | `ra8p1` | engine power gating as the energy model assumes (0 = off) |
| `GFX_NEMA_PORT_N6` | `stm32n6` | selects the STM32N6 port of the NEMA backend |
| `NEMA_POOL_SIZE=<bytes>` | `stm32n6` | NemaGFX pool of your platform file: at least `<MODEL>_ENGINE_HEAP_<PLAN>` |
| `GFX_USE_MVE=1`, `GFX_PACK_MVE=1`, `GFX_D2D_LERP_DIRECT=1` | `stm32n6` | Helium kernels and direct DMA2D steps, as the cost tables were measured |
| `GFX_D2D_MAX_OPS=<n>` | `stm32n6` | DMA2D op pool: at least `GFXC_DMA2D_POOL_OPS_<PLAN>` (default 256) |
| `GFX_N6_SLEEP=1` | `stm32n6` | for plans marked `GFXC_N6_SLEEP_<PLAN>`: engine waits and frame gaps in Sleep |
| `GFX_N6_DCACHE=1` | `stm32n6` | only if your firmware runs with the D-cache on |

Compile with `-O2` (and `-fsigned-char` on ESP32-P4). On ESP32-P4 also link with `-Wl,--wrap=esp_config_l2_cache_mode` (the runtime fixes a cache set-up step of ESP-IDF v5.5 at boot).

ESP-IDF component (`main/CMakeLists.txt`), with `GEN` = the gfxc output, `GFXC` = this repository, `NN` = CMSIS-NN:

```cmake
file(GLOB NN_SRCS "${NN}/Source/*/*.c")
list(FILTER NN_SRCS EXCLUDE REGEX "/(arm_convolve_wrapper_s8|arm_depthwise_conv_wrapper_s8|arm_avgpool_s8|arm_max_pool_s8)\\.c$")
idf_component_register(
    SRCS "main.c" "${GEN}/gfxc_tables.c" "${GEN}/gfxc_steps.c" "${GEN}/gfxc_arena.c" "${GEN}/plan_energy.c"
         "${GFXC}/runtime/src/gfx_layers.c" "${GFXC}/runtime/src/gfx_cpu_nn.c"
         "${GFXC}/runtime/ppa/gfx_ppa.c" "${GFXC}/runtime/espnn/gfx_espnn.c" ${NN_SRCS}
    INCLUDE_DIRS "." "${GEN}" "${GFXC}/runtime/include" "${GFXC}/runtime/ppa" "${GFXC}/runtime/espnn" "${NN}/Include"
    PRIV_REQUIRES esp-nn esp_hw_support esp_mm esp_psram esp_timer hal soc)
target_compile_definitions(${COMPONENT_LIB} PRIVATE GFX_HAVE_CMSIS_NN)
target_compile_options(${COMPONENT_LIB} PRIVATE -fsigned-char)
target_link_libraries(${COMPONENT_LIB} INTERFACE "-Wl,--wrap=esp_config_l2_cache_mode")
```

Add ESP-NN with `idf.py add-dependency "espressif/esp-nn==1.5.0"`. The runtime drives the PPA and 2D-DMA itself: do not use `esp_driver_ppa` in the same application.

### Memory placement

The generated arenas carry section attributes from the backend's `gfx_backend.h`. Map them in your linker script:

| board | engine arena (`GFX_GPU_MEM`) | CPU arena (`GFX_CPU_MEM`) |
|---|---|---|
| `apollo4p` | section `.ssram`: put `*(.ssram*)` in the NOLOAD SSRAM section (next to `.shared`, where `nema_hal.c` puts its heap) | default `.bss` in TCM |
| `ra8p1` | `.ram` (on-chip SRAM); the FSP linker script already maps it | `.dtcm`; already mapped |
| `esp32p4` | internal RAM (128-byte aligned `.bss`) | internal RAM |
| `stm32n6` | section `.gpu` in AXISRAM1 (NOLOAD, zeroed before `init`) | section `.cpu` in DTCM (NOLOAD, zeroed before `init`) |

On `ra8p1`, if `gfxc_model.h` defines `<MODEL>_ACC_ADDR`, the convolution accumulators live at that SRAM address: your image's SRAM data must end below it (or compile with `--acc-split off`).

### Hooks your firmware provides

```c
// required: called by every plan's init; power (and retain between frames) the engine-visible memory.
// Apollo4 Plus: groups = SSRAM groups to power (0, 1 = lower 1 MB, 2 = all). Other boards: an empty function.
void gfxc_mem_config(int gpu_mem_groups, int gpu_mem_retained);
// required only for plans marked GFXC_MEM_GATED_<PLAN> (Apollo4 Plus): forward to the runtime.
void gfxc_mem_set(int groups) { gfx_mem_power(groups); }
// optional, with -DGFXC_STEP_TRACE: called at the start of every step (for timing).
void gfxc_step_mark(int k);
```

### The main loop

```c
#include "gfxc_model.h"            // one model: the GFXC_* names; several models: define GFXC_NO_ALIASES and use the prefixed names

static int8_t in[GFXC_BATCH * GFXC_IN_BYTES], out[GFXC_BATCH * GFXC_OUT_BYTES];

int app(void)
{
    if (gfxc_plan_energy.init()) return -1;        // once: records the engine command lists
    for (;;) {
        // quantize the sensor data with the input scale / zero point in gfxc_model.h:
        // in[i] = clamp(round(x[i] / scale) + zero_point, -128, 127)
        if (gfxc_plan_energy.run(in, out)) return -1;   // one frame
        // out[] holds int8 outputs: y = (out[i] - zero_point) * scale
    }
}
```

Run the CPU at the clock you compiled for. On ESP32-P4, enable `CONFIG_PM_ENABLE`, set `esp_pm_configure` with min = max = that clock, and call `gfx_pm_hold_max()` from `runtime/ppa/gfx_pm_hold.h`.

Between frames, a plan expects the CPU state in its `idle_state` field (`GFX_IDLE_SLEEP`, `GFX_IDLE_DSLP`, `GFX_IDLE_SSTBY`); call `gfx_idle_enter(plan.idle_state)` until the next frame (Apollo4 Plus, RA8P1 and STM32N6 runtimes; on ESP32-P4 use the ESP-IDF idle). If `GFXC_WAKE_LEAD_US_<PLAN>` is not 0, wake that many microseconds before the frame starts.

## 5. Build and flash

Build with the vendor tools as usual. No vendor files are shipped here (see THIRD_PARTY.md for versions and licences).

| board | build and flash |
|---|---|
| `apollo4p` | AmbiqSuite R4.3.0 Makefile with arm-none-eabi-gcc (`-mcpu=cortex-m4 -mfpu=fpv4-sp-d16 -mfloat-abi=hard`); flash with SEGGER J-Link to the application address 0x18000 |
| `ra8p1` | FSP 6.6.0 project (e2 studio or its generated Makefile, `-mcpu=cortex-m85`); flash with the on-board J-Link |
| `esp32p4` | `idf.py set-target esp32p4 build flash` (ESP-IDF v5.5) |
| `stm32n6` | STM32CubeIDE or a Makefile with STM32CubeN6 (`-mcpu=cortex-m55`); in development boot, load the image into RAM over the on-board ST-LINK |
