# gfxc

gfxc compiles int8 TFLite models for microcontrollers that have a 2D graphics engine (a GPU, blitter or pixel accelerator) next to the CPU. For every layer it decides whether the CPU or the graphics engine runs it, using measured cost and energy tables of each board, and it writes plain C code that you add to your firmware. Engine steps are checked on a bit-exact simulator of each engine. In the default `exact` mode the output of the generated program is bit-identical to the CPU-only program.

## Supported boards

| `--board` | board | graphics engine | CPU kernels | `--clock` |
|---|---|---|---|---|
| `apollo4p` | Ambiq Apollo4 Plus EVB (Cortex-M4F) | NEMA pico GPU | CMSIS-NN | `96m` (default) |
| `ra8p1` | Renesas EK-RA8P1 (Cortex-M85) | D/AVE 2D | CMSIS-NN | `96m` (default), `c1000_i250` (CPU 1 GHz, engine 250 MHz) |
| `esp32p4` | ESP32-P4 (chip rev v1.3) | PPA | ESP-NN | `90m` (default, CPU and PPA 90 MHz), `360m` (CPU 360 MHz, PPA 180 MHz) |
| `stm32n6` | ST NUCLEO-N657X0-Q (STM32N657, Cortex-M55) | GPU2D (NeoChrom) and DMA2D | CMSIS-NN (Helium) | `96m` (default), `600m` |

`gfxc boards` lists the board descriptors in `boards/`.

## Install

You need Python 3.10 or later on Linux, macOS or Windows.

```
git clone https://github.com/VIS-WA/gfxc.git
cd gfxc
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .
```

Install with `-e` (editable): gfxc reads `boards/`, `runtime/` and `zoo/` from the repository folder. SciPy 1.18 or later is required (older versions can report a non-optimal plan as optimal); pip installs it.

## Compile a model

```
gfxc compile <model.tflite> --board <board> --out <dir>
```

- `<model.tflite>` is your int8 TFLite model (one subgraph), or the name of an example pipeline below.
- `--board` is one of `apollo4p`, `ra8p1`, `esp32p4`, `stm32n6`.
- `--out` is the folder for the generated code.

Optional:

- `--quality bounded` also allows approximate engine steps, as long as accuracy on calibration data stays within 1 point of the CPU-only program. This is where most of the gains are (see below). For the example models gfxc picks the shipped calibration set by itself. For your own model add `--calib <data.npz>`: an array `input` with at least 300 samples, and optionally `label`. Without real data, bounded mode checks accuracy on random inputs only and prints a warning.
- `--clock <c>` picks another clock of the board (see the table above).
- `--objective latency,energy,cpu_free` also writes a latency plan. gfxc writes one plan per objective, plus the CPU-only plan. By default it plans for `energy` (least energy per frame) and `cpu_free` (least CPU-busy time per frame, so the CPU is free for other work). `latency` (shortest time per frame) is optional.

`gfxc compile -h` lists all options.

[docs/USAGE.md](docs/USAGE.md) walks through the whole process: model and calibration data, compiling, testing on your computer, and adding the generated code to your SDK project.

## Example models

These are example models that this repository may redistribute. Licences and sources are in [zoo/MODELS.md](zoo/MODELS.md). Replace `apollo4p` with any other board.

| model | exact mode | bounded mode |
|---|---|---|
| Visual wake words (camera pipeline + MLPerf Tiny VWW) | `gfxc compile e2e_vww_rgb_qvga --board apollo4p --out build/vww` | add `--quality bounded` |
| Person detection (camera pipeline + TFLM person_detect) | `gfxc compile e2e_pd_rgb2grey_qvga --board apollo4p --out build/pd` | add `--quality bounded` |
| Gaze (camera pipeline + stand-in with random weights, for timing only) | `gfxc compile e2e_gaze_grey_qqvga --board apollo4p --out build/gaze` | add `--quality bounded` |
| YAMNet audio events | `gfxc compile zoo/eval/models/stm_yamnet_e256_64x96_esc10.tflite --board apollo4p --out build/yamnet` | add `--quality bounded` |
| MiniResNet audio events | `gfxc compile zoo/eval/models/stm_miniresnetv2_s2_64x50.tflite --board apollo4p --out build/miniresnet` | add `--quality bounded` |
| MNIST CNN | `gfxc compile zoo/models/a1_w1_mnist_cnn.tflite --board apollo4p --out build/mnist` | add `--quality bounded` |
| Human activity recognition (1-D CNN) | `gfxc compile zoo/models/har_conv1d_s0.tflite --board apollo4p --out build/har` | add `--quality bounded` |

Exact mode takes a few seconds per model. Bounded mode runs an accuracy check for each candidate plan, so it takes longer: on the Apollo4 Plus, MNIST and HAR take about 5 s on a desktop, and with the full evaluation settings on a server CPU person detection took about 3 min, MiniResNet 4 min, Gaze 5 min, YAMNet 17 min and visual wake words 29 min.

Two compiled examples are in [examples/](examples/): MNIST and visual wake words, bounded, on the Apollo4 Plus. On MNIST the bounded energy plan uses 54 % less energy and 89 % less CPU time than the CPU-only program; exact mode on the same model saves about 8 %.
## Output

The command prints one line per plan with its predicted latency, energy and CPU-busy time, and the saving against the CPU-only program. The `--out` folder contains:

- `gfxc_model.h`: the API. Each plan has `init()` and `run(in, out)` (one frame).
- `plan_<name>.c`: one file per plan: `cpu_only` plus one per objective, `energy` and `cpu_free` (the plan that frees the most CPU time). Objectives that pick the same plan share one file. Link the ones you need.
- `gfxc_tables.[ch]`, `gfxc_steps.[ch]`, `gfxc_arena.c`, `gfxc_plans.c`: weights, layer kernels, buffers and the table of plans.
- `host/main.c`: a test driver that runs a plan on the host with the emulated engine.
- `plans.json`: predicted metrics, the CPU or engine choice of every layer, memory use and accuracy checks.

## Build for a board

The generated code calls the board runtime in `runtime/`: shared code in `runtime/src` and `runtime/include`, and one engine backend per board (`runtime/nema` for Apollo4 Plus and STM32N6 GPU2D, `runtime/dave` for RA8P1, `runtime/ppa` and `runtime/espnn` for ESP32-P4, `runtime/dma2d` for STM32N6 DMA2D). Add those files to your firmware build together with the vendor SDK of your board. The SDKs are not included here; get them from the vendor:

| board | SDK (version used) |
|---|---|
| `apollo4p` | AmbiqSuite R4.3.0 (HAL, NemaGFX), CMSIS-NN 6.0.0 |
| `ra8p1` | Renesas FSP 6.6.0 (D/AVE 2D driver), CMSIS-NN 6.0.0 |
| `esp32p4` | ESP-IDF v5.5, ESP-NN 1.5.0 |
| `stm32n6` | STM32CubeN6 (HAL, CMSIS device), NemaGFX 1.4.17 for STM32N6 from ST, CMSIS-NN 6.0.0 |

[docs/USAGE.md](docs/USAGE.md) lists the files, include folders, defines, linker sections and hooks per board, and the host test build. [THIRD_PARTY.md](THIRD_PARTY.md) lists the vendor components and their licences.

## Model and data licences

The gfxc code, the models and the calibration data have separate terms. See [zoo/MODELS.md](zoo/MODELS.md) for each model's and data set's source and licence; the licence texts are in `zoo/licenses/`.
