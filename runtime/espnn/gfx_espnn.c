// gfx_espnn.c - the CMSIS-NN entry points the gfxc generated code and runtime call for conv / depthwise / pointwise /
// FC (through gfx_cpu_conv) and pools, implemented with ESP-NN 1.5.0 (PIE SIMD on the ESP32-P4): the CPU baseline the
// esp32p4 cost model uses (cost.BOARDS esp32p4 cpu_impl esp_nn). Link it instead of the CMSIS-NN sources that define
// these symbols; elementwise add / mul and softmax stay CMSIS-NN. Same TFLite int8 arithmetic (ESP-NN bit-exact
// requantisation): the ranking images check every frame against the bit-exact simulation.
// Scratch: one static buffer of GFX_ESPNN_SCRATCH bytes. ESP-NN's 1x1 fast path needs the whole repacked weight matrix
// as scratch (gfxc.codegen.espnn), so a 1x1 / fc layer with one output pixel whose scratch exceeds the buffer runs
// as output-channel chunks: weights, bias, multiplier and shift sliced, output written slice by
// slice; bit-exact, every output channel is independent. With several output pixels a chunk's output is
// [pixels x n], strided in the [pixels x co] output, so the kernel writes it to a staging area in the scratch after
// its own bytes and it is copied out pixel by pixel; when even that does not fit, the layer also runs in blocks of
// output pixels (contiguous in input and output for a 1x1 layer). Anything else that does not fit returns
// ARM_CMSIS_NN_ARG_ERROR (-> GFX_EINVAL). A layer the PIE dispatcher runs with the generic esp_nn_conv_s8_opt
// (unpadded, filter window < 16 elements) needs no scratch, whatever ESP-NN's getter says (gfx_espnn_route.h).
// The CMSIS *_get_buffer_size functions stay CMSIS-NN's (they share object files with other size functions).
#include <stdint.h>
#include <string.h>
#include "arm_nnfunctions.h"
#include "esp_nn.h"
#include "gfx_espnn.h"
#include "gfx_espnn_route.h"

static int8_t espnn_scratch[GFX_ESPNN_SCRATCH] __attribute__((aligned(16)));
volatile uint32_t gfx_espnn_calls, gfx_espnn_chunks, gfx_espnn_scratch_max, gfx_espnn_errors;

#ifdef GFX_ESPNN_HOST_PIE_SCRATCH       // host checks: size scratch as the PIE kernels do (the ANSI ones need little)
#include "esp_nn_conv_dispatch_riscv_pie.h"
#define CONV_SCRATCH(i, f, o, c) esp_nn_conv_scratch_size_riscv_pie_impl(i, f, o, c)
#define DW_SCRATCH(i, f, o, c) esp_nn_depthwise_conv_scratch_size_riscv_pie_impl(i, f, o, c)
#else
#define CONV_SCRATCH(i, f, o, c) esp_nn_get_conv_scratch_size(i, f, o, c)
#define DW_SCRATCH(i, f, o, c) esp_nn_get_depthwise_conv_scratch_size(i, f, o, c)
#endif

int gfx_espnn_conv1x1_scratch(int ci, int co, int pixels)
{
    int nc = (ci + 7) & ~7;
    if (ci < 16) return co * 4 + 16 * co + 32 + 32;
    return (ci % 8 ? pixels * nc : 0) + nc * co + (pixels < 8 ? 0 : 2 * 8 * nc) + 32;
}

int gfx_espnn_chunk(int ci, int co, int pixels, int cap)
{
    if (ci < 16 || gfx_espnn_conv1x1_scratch(ci, co, pixels) <= cap) return co;
    int nc = (ci + 7) & ~7, fixed, per;
    if (pixels == 1) {                               // the chunk's output slice is contiguous in the output
        fixed = (ci % 8 ? nc : 0) + 32; per = nc;
    } else {                                         // + a [pixels x n] staging buffer after the kernel's scratch
        fixed = (ci % 8 ? pixels * nc : 0) + (pixels < 8 ? 0 : 2 * 8 * nc) + 32 + 16; per = nc + pixels;
    }
    int nmax = (cap - fixed) / per;
    if (nmax < 1) return 0;
    int n = (co + nmax - 1) / nmax, c = (co + n - 1) / n, c8 = (c + 7) / 8 * 8;
    return c8 <= nmax ? c8 : c;
}

int gfx_espnn_pixel_block(int ci, int co, int pixels, int cap)
{
    if (gfx_espnn_chunk(ci, co, pixels, cap)) return pixels;
    int best = 0;
    for (int pb = pixels - 1; pb > 0; pb--)
        if (gfx_espnn_chunk(ci, co, pb, cap)) { best = pb; break; }
    if (!best) return 0;
    int n = (pixels + best - 1) / best;
    return (pixels + n - 1) / n;
}

// scratch the kernel ESP-NN dispatches to uses: 0 on the generic path (gfx_espnn_route.h), else ESP-NN's getter
static int conv_need(const data_dims_t *i, const data_dims_t *f, const data_dims_t *o, const conv_params_t *c)
{
    return gfx_espnn_conv_generic(i, f, c) ? 0 : CONV_SCRATCH(i, f, o, c);
}

static int scratch_ok(int need)
{
    if ((uint32_t)need > gfx_espnn_scratch_max) gfx_espnn_scratch_max = (uint32_t)need;
    return need <= GFX_ESPNN_SCRATCH;
}

arm_cmsis_nn_status arm_convolve_wrapper_s8(const cmsis_nn_context *ctx, const cmsis_nn_conv_params *p,
                                            const cmsis_nn_per_channel_quant_params *q, const cmsis_nn_dims *id,
                                            const int8_t *in, const cmsis_nn_dims *fd, const int8_t *w,
                                            const cmsis_nn_dims *bd, const int32_t *bias, const cmsis_nn_dims *od,
                                            int8_t *out)
{
    (void)ctx; (void)bd;
    if (p->dilation.w != 1 || p->dilation.h != 1) { gfx_espnn_errors++; return ARM_CMSIS_NN_ARG_ERROR; }
    data_dims_t ii = {.width = id->w, .height = id->h, .channels = id->c, .extra = 1},
                ff = {.width = fd->w, .height = fd->h, .channels = fd->c, .extra = fd->n},
                oo = {.width = od->w, .height = od->h, .channels = od->c, .extra = 1};
    conv_params_t cp = {.in_offset = p->input_offset, .out_offset = p->output_offset,
                        .stride = {p->stride.w, p->stride.h}, .padding = {p->padding.w, p->padding.h},
                        .dilation = {1, 1}, .activation = {p->activation.min, p->activation.max}};
    const int co = od->c, pix = od->w * od->h;
    int step = co, pb = pix;                         // output channels per call, output pixels per block
    if (!scratch_ok(conv_need(&ii, &ff, &oo, &cp))) {
        int pointwise = fd->w == 1 && fd->h == 1 && p->stride.w == 1 && p->stride.h == 1 && p->padding.w == 0 &&
                        p->padding.h == 0;
        pb = pointwise ? gfx_espnn_pixel_block(id->c, co, pix, GFX_ESPNN_SCRATCH) : 0;
        step = pb > 0 ? gfx_espnn_chunk(id->c, co, pb, GFX_ESPNN_SCRATCH) : 0;
        if (step <= 0 || (pb == pix && step >= co)) { gfx_espnn_errors++; return ARM_CMSIS_NN_ARG_ERROR; }
    }
    esp_nn_set_conv_scratch_buf(espnn_scratch);
    const size_t isz = (size_t)id->h * id->w * id->c, osz = (size_t)pix * co, wsz = (size_t)fd->h * fd->w * fd->c;
    for (int p0 = 0; p0 < pix; p0 += pb) {           // pixel blocks: 1x1 rows of np pixels, contiguous
        const int np = pix - p0 < pb ? pix - p0 : pb;
        data_dims_t ib = ii, ob = oo;
        if (pb < pix) { ib.width = np; ib.height = 1; ob.width = np; ob.height = 1; }
        int8_t *stage = 0;                           // [np x step] staging area (several output pixels, split)
        if (step < co && np > 1) {
            data_dims_t fs = ff, os = ob;
            fs.extra = step; os.channels = step;
            int off = (CONV_SCRATCH(&ib, &fs, &os, &cp) + 15) & ~15;
            if (!scratch_ok(off + np * step)) { gfx_espnn_errors++; return ARM_CMSIS_NN_ARG_ERROR; }
            stage = espnn_scratch + off;
        }
        for (int c0 = 0; c0 < co; c0 += step) {
            int n = co - c0 < step ? co - c0 : step;
            data_dims_t fc = ff, oc = ob;
            fc.extra = n; oc.channels = n;
            if (step < co && !scratch_ok(CONV_SCRATCH(&ib, &fc, &oc, &cp))) { gfx_espnn_errors++; return ARM_CMSIS_NN_ARG_ERROR; }
            quant_data_t qd = {.shift = q->shift + c0, .mult = q->multiplier + c0};
            for (int b = 0; b < id->n; b++) {        // one output pixel: the slice is contiguous; else staged
                int8_t *o = out + b * osz + (size_t)p0 * co;
                esp_nn_conv_s8(&ib, in + b * isz + (size_t)p0 * id->c, &fc, w + (size_t)c0 * wsz,
                               bias ? bias + c0 : NULL, &oc, stage ? stage : o + c0, &cp, &qd);
                if (stage)
                    for (int k = 0; k < np; k++) memcpy(o + (size_t)k * co + c0, stage + (size_t)k * n, n);
            }
            if (step < co || pb < pix) gfx_espnn_chunks++;
        }
    }
    gfx_espnn_calls++;
    return ARM_CMSIS_NN_SUCCESS;
}

arm_cmsis_nn_status arm_depthwise_conv_wrapper_s8(const cmsis_nn_context *ctx, const cmsis_nn_dw_conv_params *p,
                                                  const cmsis_nn_per_channel_quant_params *q, const cmsis_nn_dims *id,
                                                  const int8_t *in, const cmsis_nn_dims *fd, const int8_t *w,
                                                  const cmsis_nn_dims *bd, const int32_t *bias,
                                                  const cmsis_nn_dims *od, int8_t *out)
{
    (void)ctx; (void)bd;
    if (p->dilation.w != 1 || p->dilation.h != 1) { gfx_espnn_errors++; return ARM_CMSIS_NN_ARG_ERROR; }
    data_dims_t ii = {.width = id->w, .height = id->h, .channels = id->c, .extra = 1},
                ff = {.width = fd->w, .height = fd->h, .channels = fd->c, .extra = 1},
                oo = {.width = od->w, .height = od->h, .channels = od->c, .extra = 1};
    dw_conv_params_t cp = {.in_offset = p->input_offset, .out_offset = p->output_offset, .ch_mult = p->ch_mult,
                           .stride = {p->stride.w, p->stride.h}, .padding = {p->padding.w, p->padding.h},
                           .dilation = {1, 1}, .activation = {p->activation.min, p->activation.max}};
    quant_data_t qd = {.shift = q->shift, .mult = q->multiplier};
    if (!scratch_ok(DW_SCRATCH(&ii, &ff, &oo, &cp))) { gfx_espnn_errors++; return ARM_CMSIS_NN_ARG_ERROR; }
    esp_nn_set_depthwise_conv_scratch_buf(espnn_scratch);
    size_t isz = (size_t)id->h * id->w * id->c, osz = (size_t)od->h * od->w * od->c;
    for (int b = 0; b < id->n; b++)
        esp_nn_depthwise_conv_s8(&ii, in + b * isz, &ff, w, bias, &oo, out + b * osz, &cp, &qd);
    gfx_espnn_calls++;
    return ARM_CMSIS_NN_SUCCESS;
}

arm_cmsis_nn_status arm_avgpool_s8(const cmsis_nn_context *ctx, const cmsis_nn_pool_params *pp,
                                   const cmsis_nn_dims *id, const int8_t *in, const cmsis_nn_dims *fd,
                                   const cmsis_nn_dims *od, int8_t *out)
{
    (void)ctx;
    esp_nn_avg_pool_s8(in, (uint16_t)id->w, (uint16_t)id->h, out, (uint16_t)od->w, (uint16_t)od->h,
                       (uint16_t)pp->stride.w, (uint16_t)pp->stride.h, (uint16_t)fd->w, (uint16_t)fd->h,
                       (uint16_t)pp->padding.w, (uint16_t)pp->padding.h, pp->activation.min, pp->activation.max,
                       (uint16_t)id->c);
    gfx_espnn_calls++;
    return ARM_CMSIS_NN_SUCCESS;
}

arm_cmsis_nn_status arm_max_pool_s8(const cmsis_nn_context *ctx, const cmsis_nn_pool_params *pp,
                                    const cmsis_nn_dims *id, const int8_t *in, const cmsis_nn_dims *fd,
                                    const cmsis_nn_dims *od, int8_t *out)
{
    (void)ctx;
    esp_nn_max_pool_s8(in, (uint16_t)id->w, (uint16_t)id->h, out, (uint16_t)od->w, (uint16_t)od->h,
                       (uint16_t)pp->stride.w, (uint16_t)pp->stride.h, (uint16_t)fd->w, (uint16_t)fd->h,
                       (uint16_t)pp->padding.w, (uint16_t)pp->padding.h, pp->activation.min, pp->activation.max,
                       (uint16_t)id->c);
    gfx_espnn_calls++;
    return ARM_CMSIS_NN_SUCCESS;
}
