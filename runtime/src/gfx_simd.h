// gfx_simd.h - the Armv7E-M / Armv8.1-M DSP SIMD32 operations the runtime's CPU kernels use, as ACLE intrinsics on
// Arm targets with __ARM_FEATURE_SIMD32 (Cortex-M4F, Cortex-M85) and as exact portable C everywhere else, so the
// host build runs (and tests) the very same SIMD algorithm bit for bit.
#ifndef GFX_SIMD_H
#define GFX_SIMD_H
#include <stdint.h>

#if defined(__ARM_FEATURE_SIMD32) && __ARM_FEATURE_SIMD32 && !defined(GFX_SIMD_PORTABLE)
#include <arm_acle.h>
#define GFX_SIMD_NATIVE 1
static inline uint32_t g_uqadd8(uint32_t a, uint32_t b) { return __uqadd8(a, b); }
static inline uint32_t g_uqsub8(uint32_t a, uint32_t b) { return __uqsub8(a, b); }
static inline uint32_t g_uxtb16(uint32_t a) { return __uxtb16(a); }
static inline uint32_t g_ssub16(uint32_t a, uint32_t b) { return (uint32_t)__ssub16((int16x2_t)a, (int16x2_t)b); }
static inline uint32_t g_sadd16(uint32_t a, uint32_t b) { return (uint32_t)__sadd16((int16x2_t)a, (int16x2_t)b); }
#define g_ssat16_8(a) ((uint32_t)__ssat16((int16x2_t)(a), 8))
static inline int32_t g_smlabb(uint32_t a, uint32_t b, int32_t c) { return __smlabb((int32_t)a, (int32_t)b, c); }
static inline int32_t g_smlatt(uint32_t a, uint32_t b, int32_t c) { return __smlatt((int32_t)a, (int32_t)b, c); }
#define g_ssat8(a) __ssat((a), 8)
#else
#define GFX_SIMD_NATIVE 0
static inline uint32_t g_uqadd8(uint32_t a, uint32_t b)
{
    uint32_t r = 0;
    for (int i = 0; i < 32; i += 8) {
        uint32_t s = ((a >> i) & 255) + ((b >> i) & 255);
        r |= (s > 255 ? 255 : s) << i;
    }
    return r;
}
static inline uint32_t g_uqsub8(uint32_t a, uint32_t b)
{
    uint32_t r = 0;
    for (int i = 0; i < 32; i += 8) {
        uint32_t x = (a >> i) & 255, y = (b >> i) & 255;
        r |= (x > y ? x - y : 0) << i;
    }
    return r;
}
static inline uint32_t g_uxtb16(uint32_t a) { return a & 0x00ff00ffu; }
static inline int16_t g_lo(uint32_t a) { return (int16_t)(uint16_t)(a & 0xffffu); }
static inline int16_t g_hi(uint32_t a) { return (int16_t)(uint16_t)(a >> 16); }
static inline uint32_t g_pk(int lo, int hi) { return (uint32_t)(uint16_t)lo | (uint32_t)(uint16_t)hi << 16; }
static inline uint32_t g_ssub16(uint32_t a, uint32_t b) { return g_pk(g_lo(a) - g_lo(b), g_hi(a) - g_hi(b)); }
static inline uint32_t g_sadd16(uint32_t a, uint32_t b) { return g_pk(g_lo(a) + g_lo(b), g_hi(a) + g_hi(b)); }
static inline int g_sat8i(int v) { return v < -128 ? -128 : v > 127 ? 127 : v; }
static inline uint32_t g_ssat16_8(uint32_t a) { return g_pk(g_sat8i(g_lo(a)), g_sat8i(g_hi(a))); }
static inline int32_t g_smlabb(uint32_t a, uint32_t b, int32_t c) { return (int32_t)g_lo(a) * g_lo(b) + c; }
static inline int32_t g_smlatt(uint32_t a, uint32_t b, int32_t c) { return (int32_t)g_hi(a) * g_hi(b) + c; }
static inline int32_t g_ssat8(int32_t v) { return v < -128 ? -128 : v > 127 ? 127 : v; }
#endif

#endif
