# Third-party components

## Code

This repository ships no third-party source code, headers or libraries. The board runtime in `runtime/` and the code gfxc generates are written for gfxc; they include the vendor headers listed below, which you get from each vendor's SDK. Do not copy the vendor files into this repository.

| component | used by | version used | where to get it | licence (vendor's) |
|---|---|---|---|---|
| CMSIS-NN | CPU kernels of the generated code (all boards); host test build | 6.0.0 | github.com/ARM-software/CMSIS-NN | Apache-2.0 |
| AmbiqSuite SDK (HAL, BSP, NemaGFX for Apollo4) | `runtime/nema` on `apollo4p` | R4.3.0 | Ambiq (ambiq.com) | see the SDK licence file (not checked here) |
| Renesas FSP (BSP, HAL, `r_drw`) and TES Dave2D driver | `runtime/dave` on `ra8p1` | FSP 6.6.0 | github.com/renesas/fsp | BSP/HAL: BSD-3-Clause; TES Dave2D: Renesas Open License v1.0 (FSP LICENSE.md) |
| ESP-IDF (PPA and 2D-DMA HAL, `esp_pm`, heap, cache) | `runtime/ppa` on `esp32p4` | v5.5 | github.com/espressif/esp-idf | Apache-2.0 |
| ESP-NN | CPU kernels on `esp32p4` (`runtime/espnn`) | 1.5.0 | github.com/espressif/esp-nn | Apache-2.0 |
| STM32CubeN6 (CMSIS device header, HAL) | `runtime/dma2d`, `runtime/nema` on `stm32n6` | STM32CubeN6 | github.com/STMicroelectronics/STM32CubeN6 | see the package licence files (not checked here) |
| NemaGFX for STM32N6 (binary library and headers) | `runtime/nema` on `stm32n6` (GPU2D) | 1.4.17 | ST (shipped with TouchGFX / X-CUBE-N6 packages) | ST SLA for Think Silicon software: use on ST devices only, no reverse engineering; not redistributable here |

## Models and data

Model files and calibration data sets are listed with their sources and licences in [zoo/MODELS.md](zoo/MODELS.md); the licence texts are in `zoo/licenses/`.
