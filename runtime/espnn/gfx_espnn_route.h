// gfx_espnn_route.h - which ESP-NN 1.5.0 PIE conv kernel the ESP32-P4 dispatcher runs, where it changes the scratch the
// kernel layer must provide. Shared by runtime/espnn/gfx_espnn.c and the compiler's scratch getter
// (gfxc.codegen.espnn, compiled with ESP-NN's own getter), so both size a layer's scratch identically.
//
// ESP-NN's getter (esp_nn_conv_scratch_size_riscv_pie_impl, esp_nn_conv_dispatch_riscv_pie.h:168-174) sizes an
// unpadded conv whose filter window kw x kh x in_ch is under 16 elements as the tiled path: the whole input staged
// with its channels padded to 16 (263,360 B for MicroNet VWW-4's 128 x 128 x 1 first conv, 597,200 B for yolo-fastest's
// 193 x 193 x 1). The dispatcher (esp_nn_conv_s8_riscv_pie, esp_nn_conv_riscv_pie.c) never sends such a layer there:
// every fast-path branch needs a padding, a 1x1 stride-1 filter, filter_wd x in_ch >= 16 or a window >= 16, so it
// falls through to the generic esp_nn_conv_s8_opt, whose scratch is 0 (esp_nn_conv_opt.c,
// esp_nn_get_conv_scratch_size_opt). The tiled path runs only padded tiny windows.
#ifndef GFX_ESPNN_ROUTE_H
#define GFX_ESPNN_ROUTE_H
#include "esp_nn_defs.h"

// 1 when esp_nn_conv_s8_riscv_pie runs the layer with esp_nn_conv_s8_opt (no scratch): same channels in input and
// filter (not grouped), not a 1x1 / stride 1 / unpadded layer (the 1x1 path), no padding, window < 16 elements.
static inline int gfx_espnn_conv_generic(const data_dims_t *in, const data_dims_t *filt, const conv_params_t *cp)
{
    if (filt->channels != in->channels) return 0;
    if (cp->padding.width != 0 || cp->padding.height != 0) return 0;
    if (filt->width == 1 && filt->height == 1 && cp->stride.width == 1 && cp->stride.height == 1) return 0;
    return filt->width * filt->height * in->channels < 16;
}
#endif
