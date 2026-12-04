# Example models

These are the example models that may be redistributed. The third-party files are unmodified
upstream files (except where noted) under their upstream licences; the licence texts are in `licenses/`. Those
licences apply to the model files, not to gfxc.

| file | used by | source | licence |
|---|---|---|---|
| `models/mlperf_tiny_vww_mbv1_025.tflite` | `e2e_vww_rgb_qvga` | MLPerf Tiny, github.com/mlcommons/tiny at 4addd0f, `benchmark/training/visual_wake_words/trained_models/vww_96_int8.tflite` | Apache-2.0, `licenses/mlcommons_tiny_LICENSE.md` |
| `models/w2_person_detect_fixed.tflite` | `e2e_pd_rgb2grey_qvga` | TensorFlow Lite Micro, github.com/tensorflow/tflite-micro at 2c13ceb, `tensorflow/lite/micro/models/person_detect.tflite`. Modified: the bias tensors' quantized dimension is set to 0; weights unchanged | Apache-2.0, `licenses/tflite_micro_LICENSE` |
| `eval/models/stm_yamnet_e256_64x96_esc10.tflite` | YAMNet | STM32 model zoo, github.com/STMicroelectronics/stm32ai-modelzoo at 1423c78, `audio_event_detection/yamnet/ST_pretrainedmodel_public_dataset/esc10/yamnet_e256_64x96_tl/yamnet_e256_64x96_tl_int8.tflite` | Apache-2.0 (licence file of that model folder), `licenses/stm32ai_modelzoo_audio_event_detection_LICENSE.md` |
| `eval/models/stm_miniresnetv2_s2_64x50.tflite` | MiniResNet | STM32 model zoo at 1423c78, `audio_event_detection/miniresnetv2/ST_pretrainedmodel_public_dataset/esc10/miniresnetv2_s2_64x50_tl/miniresnetv2_s2_64x50_tl_int8.tflite` | Apache-2.0 (licence file of that model folder), `licenses/stm32ai_modelzoo_audio_event_detection_LICENSE.md` |
| `models/a1_w1_mnist_cnn.tflite` | MNIST | trained by the gfxc authors | same terms as gfxc |
| `models/har_conv1d_s0.tflite` | HAR | trained by the gfxc authors (UCI HAR) | same terms as gfxc |
| `eval/models/e2e_gaze_tinytracker_standin.tflite` | `e2e_gaze_grey_qqvga` | made by the gfxc authors: TinyTrackerS-shaped network with random weights, for timing and plan structure only (its outputs mean nothing) | same terms as gfxc |

`ref/*.npz` are gfxc reference inputs and outputs on random inputs. The camera pipelines (crop, resize, colour
conversion, normalisation in front of the model) are built in code by `pipelines/e2e.py`.

Not included: YOLOv5n (AGPL-3.0 weights).

## Calibration data (`calib/`)

Bounded mode checks accuracy on these sets. gfxc picks the set of a model automatically (`calib/manifest.yaml`).

| file | used by | samples (calibration + held-out) | source | licence |
|---|---|---|---|---|
| `calib/mnist_a1.npz` | MNIST CNN | 300 + 300 | MNIST test set (Y. LeCun, C. Cortes, C. J. C. Burges) | CC BY-SA 3.0 |
| `calib/uci_har_conv1d.npz` | HAR | 300 + 300 | UCI HAR test split (J. Reyes-Ortiz et al., UCI Machine Learning Repository) | CC BY 4.0 |
| `calib/esc10_yamnet64x96-9efa7a6b2d9a.npz` | YAMNet | 1013 + 402 | ESC-10 subset of ESC-50 (K. J. Piczak), log-mel patches | CC BY 3.0; per-clip attributions in `licenses/ESC-50_LICENSE.md` |
| `calib/esc10_miniresnetv2_64x50-49ed1d7162ea.npz` | MiniResNet | 1018 + 404 | ESC-10 subset of ESC-50 (K. J. Piczak), log-mel patches | CC BY 3.0; per-clip attributions in `licenses/ESC-50_LICENSE.md` |
| `calib/coco_vww_qvga_cc.npz` | `e2e_vww_rgb_qvga`, `e2e_pd_rgb2grey_qvga` | 264 + 40 | COCO val2017 (T.-Y. Lin et al., cocodataset.org), only images under CC BY 2.0 (203) or CC BY-SA 2.0 (101); camera frames 320x240 with Visual Wake Words person labels | images CC BY 2.0 / CC BY-SA 2.0 (the set: CC BY-SA 2.0); COCO annotations CC BY 4.0. Image ids, licences and Flickr URLs: `calib/coco_vww_qvga_cc_images.csv` |

The Gaze stand-in has random weights and needs no data. The COCO set is smaller than the 1000-image COCO set the examples in `examples/` were compiled with (only images whose licence allows redistribution are included), so plans chosen with it can differ; pass a larger set with `--calib` for a stronger check.
