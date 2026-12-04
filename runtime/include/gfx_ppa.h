// gfx_ppa.h - ESP32-P4 PPA list ops beyond the portable HAL (option B lerp chains)
#ifndef GFX_PPA_H
#define GFX_PPA_H
#include "gfx_hal.h"
#ifdef __cplusplus
extern "C" {
#endif
// d = PPA source-over of fg (alpha fixed to `alpha`) on an opaque bg: the blend engine's measured lerp, which has no
// closed rule (boards/esp32p4.yaml caps.blend.lerp.rule; gfxc simulates it from the measured table). RGB888 / RGBA8888
// views of one size; d may alias bg (in-place chains). Recorded into the open list like any HAL op.
int gfx_ppa_lerp(const gfx_buf_t *d, const gfx_buf_t *bg, const gfx_buf_t *fg, uint8_t alpha);
// LUT with a byte output on chip rev v1.3 (no 1-byte destination; gpu_lut / gpu_silu). Record
// gfx_lut(&d, &s, lut) with s the L8 bytes and d a GFX_RGB565 view (stride 2 * bw) of a scratch buffer, lut built by
// gfx_ppa_lut_build565: the low byte of every output pixel is table[x] (palette B[7:3] = T[4:0], G[4:2] = T[7:5]; the
// PPA's ARGB8888 -> RGB565 conversion truncates, so the other bits do not matter). After the list's wait,
// gfx_ppa_lut_unpack(out, scratch, n) copies the n low bytes (every 2nd byte) to out. Exact on all 256 inputs for any
// table. Host twin of the unpack: gfx_gather_cpu(out, scratch, n, 2).
static inline uint32_t gfx_ppa_lut565_entry(uint8_t t)
{
    return 0xFF000000u | (uint32_t)((t >> 5) & 7) << 10 | (uint32_t)(t & 31) << 3;   // A 255, R 0, G = T[7:5] << 2, B
}
static inline void gfx_ppa_lut_build565(gfx_lut_t *lut, const uint8_t table[256])   // via gfx_lut_build4: a rebuilt
{                                                                                    // palette is reloaded (gfx_ppa.c)
    uint32_t w[256];
    for (int i = 0; i < 256; i++) w[i] = gfx_ppa_lut565_entry(table[i]);
    gfx_lut_build4(lut, w);
}
void gfx_ppa_lut_unpack(uint8_t *out, const uint8_t *px, int n);   // out[i] = px[2 i] (PIE where 16-byte aligned)

// every ESP32-P4 image that links gfx_ppa.c links with -Wl,--wrap=esp_config_l2_cache_mode (else it does
// not link): IDF v5.5 leaves .bss above 0x4FF80000 stale after a watchdog / system reset; the wrap zeroes it again right
// after the L2 cache resize. gfx_p4_bss_fixed: words zeroed again at this boot (0xFFFFFFFF = no wrap ran);
// gfx_p4_l2c_boot: the L2 cache size the boot left (bytes)
extern volatile uint32_t gfx_p4_bss_fixed;
extern volatile uint32_t gfx_p4_l2c_boot;
#ifdef __cplusplus
}
#endif
#endif
