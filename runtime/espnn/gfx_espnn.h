// gfx_espnn.h - ESP-NN backend of the CMSIS-NN entry points the gfxc CPU kernels call (ESP32-P4 images)
#ifndef GFX_ESPNN_H
#define GFX_ESPNN_H
#include <stdint.h>
#ifndef GFX_ESPNN_SCRATCH
#define GFX_ESPNN_SCRATCH (72 * 1024)    // static ESP-NN scratch (gfxc.codegen.espnn.SCRATCH_BYTES)
#endif
// output channels per chunk of a 1x1 / fc layer (same rule as gfxc.codegen.espnn.chunk): co when it fits, 0 when not
// splittable (more than one output pixel, or one channel does not fit)
int gfx_espnn_chunk(int ci, int co, int pixels, int cap);
int gfx_espnn_pixel_block(int ci, int co, int pixels, int cap);
int gfx_espnn_conv1x1_scratch(int ci, int co, int pixels);
extern volatile uint32_t gfx_espnn_calls, gfx_espnn_chunks, gfx_espnn_scratch_max, gfx_espnn_errors;
#endif
