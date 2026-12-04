// gfx_n6_ranges.h - STM32N6 (Cortex-M55 D-cache) buffer-ranged cache maintenance around engine lists ().
// Included only by the N6 engine backends (runtime/nema/gfx_nema.c with -DGFX_NEMA_PORT_N6, runtime/dma2d/gfx_dma2d.c);
// no other board compiles it.
// A list records the byte ranges its engine reads (src) and writes (dst) while it is recorded. Around a submit:
//   before: clean (CPU writes -> SRAM) the src and dst ranges by address (SCB_CleanDCache_by_Addr), as ST does for the
//           GPU2D destination and the NN input; above GFX_N6_CLEAN_ADDR_MAX bytes the whole cache instead;
//   after:  clean + invalidate the dst ranges by address (engine writes -> CPU view; clean first so CPU data sharing a
//           line at a range edge survives); above GFX_N6_CLINV_ADDR_MAX bytes the whole cache instead.
// Measured unit costs on the N6 (dc): clean + invalidate by address 24 + 0.25
// CPU cycles per byte (8 per 32-byte line, not cached), whole clean 11.5k (no dirty lines) .. 14.4k, whole clean +
// invalidate 14.1k; the limits below are the break-even sizes (11.2k / 0.25 B, 14.1k / 0.25 B) rounded down. Dirty lines
// cost their write-back either way; a ranged clean writes back only the lines of the list's own buffers.
// Range sets: up to GFX_N6_NR line-aligned ranges per kind; overlapping or touching ranges merge; a full set merges the
// new range into the range it is closest to (the hull may then cover bytes the engine does not touch, never fewer).
#ifndef GFX_N6_RANGES_H
#define GFX_N6_RANGES_H
#include <stdint.h>
#include <stddef.h>
#include "stm32n6xx.h"

#ifndef GFX_N6_NR
#define GFX_N6_NR 4
#endif
#ifndef GFX_N6_CLEAN_ADDR_MAX
#define GFX_N6_CLEAN_ADDR_MAX 40960u      // src + dst bytes cleaned by address before a submit, else the whole cache
#endif
#ifndef GFX_N6_CLINV_ADDR_MAX
#define GFX_N6_CLINV_ADDR_MAX 57344u      // dst bytes cleaned + invalidated by address after a wait, else the whole cache
#endif
#define GFX_N6_LINE 32u

typedef struct {
    uintptr_t lo[GFX_N6_NR], hi[GFX_N6_NR];   // [lo, hi), 32-byte aligned
    uint8_t n;
} gfx_n6_rs_t;

static inline void n6rs_clear(gfx_n6_rs_t *r) { r->n = 0; }

static inline void n6rs_add(gfx_n6_rs_t *r, uintptr_t lo, uintptr_t hi)
{
    lo &= ~(uintptr_t)(GFX_N6_LINE - 1u);
    hi = (hi + GFX_N6_LINE - 1u) & ~(uintptr_t)(GFX_N6_LINE - 1u);
    if (hi <= lo) return;
    for (int i = 0; i < r->n; i++)                       // fast path: already covered (re-recorded lists, lerp chunks)
        if (lo >= r->lo[i] && hi <= r->hi[i]) return;
    for (;;) {
        int i, m = -1;
        for (i = 0; i < r->n; i++)                       // overlapping or touching: merge, then look again
            if (lo <= r->hi[i] && r->lo[i] <= hi) { m = i; break; }
        if (m < 0 && r->n == GFX_N6_NR) {                // full: merge into the closest range
            uintptr_t best = UINTPTR_MAX;
            for (i = 0; i < r->n; i++) {
                uintptr_t g = lo > r->hi[i] ? lo - r->hi[i] : r->lo[i] - hi;
                if (g < best) { best = g; m = i; }
            }
        }
        if (m < 0) { r->lo[r->n] = lo; r->hi[r->n] = hi; r->n++; return; }
        if (r->lo[m] < lo) lo = r->lo[m];
        if (r->hi[m] > hi) hi = r->hi[m];
        r->n--; r->lo[m] = r->lo[r->n]; r->hi[m] = r->hi[r->n];   // take it out and add the merged range
    }
}

// bytes of a view of h rows of w pixels of bpp bytes, stride bytes apart, starting at a
static inline void n6rs_view(gfx_n6_rs_t *r, const void *a, uint32_t w, uint32_t h, uint32_t stride, uint32_t bpp)
{
    if (!w || !h) return;
    uintptr_t lo = (uintptr_t)a;
    n6rs_add(r, lo, lo + (uintptr_t)(h - 1u) * stride + (uintptr_t)w * bpp);
}

static inline uint32_t n6rs_bytes(const gfx_n6_rs_t *r)
{
    uint32_t n = 0;
    for (int i = 0; i < r->n; i++) n += (uint32_t)(r->hi[i] - r->lo[i]);
    return n;
}

static inline int n6rs_dcache_on(void) { return (SCB->CCR & SCB_CCR_DC_Msk) != 0; }

// before a submit: CPU writes of the list's buffers -> SRAM
static inline void n6rs_pre(const gfx_n6_rs_t *src, const gfx_n6_rs_t *dst)
{
    if (!n6rs_dcache_on()) return;
    if (n6rs_bytes(src) + n6rs_bytes(dst) > GFX_N6_CLEAN_ADDR_MAX) { SCB_CleanDCache(); return; }
    for (int i = 0; i < src->n; i++) SCB_CleanDCache_by_Addr((void *)src->lo[i], (int32_t)(src->hi[i] - src->lo[i]));
    for (int i = 0; i < dst->n; i++) SCB_CleanDCache_by_Addr((void *)dst->lo[i], (int32_t)(dst->hi[i] - dst->lo[i]));
}

// after the wait: engine writes -> CPU view
static inline void n6rs_post(const gfx_n6_rs_t *dst)
{
    if (!n6rs_dcache_on()) return;
    if (n6rs_bytes(dst) > GFX_N6_CLINV_ADDR_MAX) { SCB_CleanInvalidateDCache(); return; }
    for (int i = 0; i < dst->n; i++)
        SCB_CleanInvalidateDCache_by_Addr((void *)dst->lo[i], (int32_t)(dst->hi[i] - dst->lo[i]));
}
#endif
