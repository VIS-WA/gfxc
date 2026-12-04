// gfx_cpu_nn.c - CPU conv / depthwise / pointwise through CMSIS-NN (copied from boards/apollo4p/).
// Build with -DGFX_HAVE_CMSIS_NN and CMSIS-NN v6.0 on the include path; without it these return GFX_ENOTSUP.
#include "gfx_layers.h"

#ifdef GFX_HAVE_CMSIS_NN
#include "arm_nnfunctions.h"

// One scratch buffer shared by every CMSIS-NN call (these and the generated steps). With gfxc output on the include
// path its gfxc_steps.h gives the model's largest arm_*_get_buffer_size for this CMSIS-NN build (GFXC_CPU_SCRATCH,
// counted by the planner); -DGFX_CPU_SCRATCH overrides; 8192 otherwise (runtime demos).
#if !defined(GFX_CPU_SCRATCH) && defined(__has_include)
#if __has_include("gfxc_steps.h")
#include "gfxc_steps.h"
#endif
#endif
#if !defined(GFX_CPU_SCRATCH) && defined(GFXC_CPU_SCRATCH)
#define GFX_CPU_SCRATCH GFXC_CPU_SCRATCH
#endif
#ifndef GFX_CPU_SCRATCH
#define GFX_CPU_SCRATCH 8192
#endif
int8_t gfx_scratch[GFX_CPU_SCRATCH] GFX_CPU_MEM;
const int32_t gfx_scratch_bytes = GFX_CPU_SCRATCH;

static cmsis_nn_dims dims(int n, int h, int w, int c)
{
    cmsis_nn_dims d;
    d.n = n; d.h = h; d.w = w; d.c = c;
    return d;
}

int gfx_cpu_conv(const gfx_cpu_conv_t *d, const int8_t *in, int8_t *out, int batch)
{
    cmsis_nn_conv_params p = {0};
    p.input_offset = -d->zp_in; p.output_offset = d->zp_out;
    p.stride.w = p.stride.h = d->stride;
    p.padding.w = d->pad_l; p.padding.h = d->pad_t;
    p.dilation.w = p.dilation.h = 1;
    p.activation.min = d->act_min; p.activation.max = d->act_max;
    cmsis_nn_per_channel_quant_params q = {(int32_t *)d->m0, (int32_t *)d->sh};
    cmsis_nn_dims id = dims(1, d->h, d->w, d->cin), fd = dims(d->cout, d->k, d->k, d->cin), bd = dims(1, 1, 1, d->cout),
                  od = dims(1, d->ho, d->wo, d->cout);
    cmsis_nn_context ctx = {gfx_scratch, gfx_scratch_bytes};
    if (arm_convolve_wrapper_s8_get_buffer_size(&p, &id, &fd, &od) > gfx_scratch_bytes) return GFX_ENOMEM;
    for (int b = 0; b < batch; b++)
        if (arm_convolve_wrapper_s8(&ctx, &p, &q, &id, in + (size_t)b * d->h * d->w * d->cin, &fd, d->w8, &bd, d->bias,
                                    &od, out + (size_t)b * d->ho * d->wo * d->cout) != ARM_CMSIS_NN_SUCCESS)
            return GFX_EINVAL;
    return GFX_OK;
}

int gfx_cpu_dwconv(const gfx_cpu_conv_t *d, const int8_t *in, int8_t *out, int batch)
{
    int mult = d->mult ? d->mult : 1, co = d->cin * mult;
    cmsis_nn_dw_conv_params p = {0};
    p.input_offset = -d->zp_in; p.output_offset = d->zp_out; p.ch_mult = mult;
    p.stride.w = p.stride.h = d->stride;
    p.padding.w = d->pad_l; p.padding.h = d->pad_t;
    p.dilation.w = p.dilation.h = 1;
    p.activation.min = d->act_min; p.activation.max = d->act_max;
    cmsis_nn_per_channel_quant_params q = {(int32_t *)d->m0, (int32_t *)d->sh};
    cmsis_nn_dims id = dims(1, d->h, d->w, d->cin), fd = dims(1, d->k, d->k, co), bd = dims(1, 1, 1, co),
                  od = dims(1, d->ho, d->wo, co);
    cmsis_nn_context ctx = {gfx_scratch, gfx_scratch_bytes};
    if (arm_depthwise_conv_wrapper_s8_get_buffer_size(&p, &id, &fd, &od) > gfx_scratch_bytes) return GFX_ENOMEM;
    for (int b = 0; b < batch; b++)
        if (arm_depthwise_conv_wrapper_s8(&ctx, &p, &q, &id, in + (size_t)b * d->h * d->w * d->cin, &fd, d->w8, &bd,
                                          d->bias, &od, out + (size_t)b * d->ho * d->wo * co) != ARM_CMSIS_NN_SUCCESS)
            return GFX_EINVAL;
    return GFX_OK;
}
#else
int gfx_cpu_conv(const gfx_cpu_conv_t *d, const int8_t *in, int8_t *out, int batch)
{
    (void)d; (void)in; (void)out; (void)batch;
    return GFX_ENOTSUP;
}
int gfx_cpu_dwconv(const gfx_cpu_conv_t *d, const int8_t *in, int8_t *out, int batch)
{
    (void)d; (void)in; (void)out; (void)batch;
    return GFX_ENOTSUP;
}
#endif
