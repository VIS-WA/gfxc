# Pre-compiled examples

Bounded-mode outputs for the Apollo4 Plus EVB (`apollo4p`, 96 MHz), so you can read generated code without installing gfxc. Savings are the predicted values in each `plans.json`, against the CPU-only plan (CMSIS-NN).

## mnist_apollo4p_bounded

```
gfxc compile zoo/models/a1_w1_mnist_cnn.tflite --board apollo4p --quality bounded --out examples/mnist_apollo4p_bounded
```

Calibration: the shipped MNIST set (`zoo/calib/mnist_a1.npz`, picked automatically). Compile time: about 5 s.

| plan | latency | energy | energy saving | CPU busy | CPU-busy saving |
|---|---|---|---|---|---|
| cpu_only | 25.59 ms | 118.72 uJ | - | 25.59 ms | - |
| energy | 5.21 ms | 54.80 uJ | 53.8 % | 2.78 ms | 89.1 % |
| cpu_free | 5.23 ms | 56.04 uJ | 52.8 % | 2.48 ms | 90.3 % |

Accuracy on the 300 calibration images and the 300 held-out images is the same as the CPU-only program (98.7 % and 99.3 %).

## mnist_apollo4p_bounded_latency

The same model with the optional latency objective added:

```
gfxc compile zoo/models/a1_w1_mnist_cnn.tflite --board apollo4p --quality bounded --objective latency,energy,cpu_free --out examples/mnist_apollo4p_bounded_latency
```

| plan | latency | latency saving | energy | energy saving | CPU busy | CPU-busy saving |
|---|---|---|---|---|---|---|
| cpu_only | 25.59 ms | - | 118.72 uJ | - | 25.59 ms | - |
| latency | 5.16 ms | 79.8 % | 56.16 uJ | 52.7 % | 2.73 ms | 89.3 % |
| energy | 5.21 ms | 79.7 % | 54.80 uJ | 53.8 % | 2.78 ms | 89.1 % |
| cpu_free | 5.23 ms | 79.6 % | 56.04 uJ | 52.8 % | 2.48 ms | 90.3 % |

The energy and cpu_free plans are the same as in `mnist_apollo4p_bounded`. Compile time: about 6 s.

## vww_apollo4p_bounded

Visual wake words camera pipeline (`e2e_vww_rgb_qvga`), compiled with the full COCO val2017 evaluation set (1000 calibration and 1000 held-out frames, not distributed here) with the two best plans kept per objective and the C symbol prefix `gfxc`.

VWW: the energy plan only, as built for the board (`plan_cpu_only.c`, `plan_energy.c`); compile it yourself for all plans and the host driver. `plans.json` lists every plan of that compile.

| plan | latency | energy | energy saving | CPU busy | CPU-busy saving |
|---|---|---|---|---|---|
| cpu_only | 335.96 ms | 1774.24 uJ | - | 335.96 ms | - |
| energy | 282.73 ms | 1394.62 uJ | 21.4 % | 278.50 ms | 17.1 % |
| cpu_free | 272.73 ms | 2415.39 uJ | -36.1 % | 260.50 ms | 22.5 % |

The cpu_free plan frees CPU time at a higher energy cost. On the held-out frames it loses 2.1 points of accuracy (budget 1 point); `plans.json` reports this as a warning.
