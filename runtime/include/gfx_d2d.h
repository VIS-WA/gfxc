// gfx_d2d.h - the STM32N6 DMA2D unit's API (secondary engine unit L1): the gfx_hal.h / gfx_ppa.h / gfx_layers.h
// functions under their renamed gfx_d2d_* names (gfx_d2d_rename.h), callable from code that includes the plain headers
// (the primary engine's gfx_* API stays as it is), plus the DMA2D limits and validation shared by the board backend
// (runtime/dma2d/gfx_dma2d.c) and the host twin (runtime/host/gfx_host.c with GFX_RULE_DMA2D).
// Engine model (measured on the NUCLEO-N657, facts..):
//   gfx_d2d_fill      R2M: ARGB8888 / RGB888 / RGB565 destinations (no 1-byte output, L8 -> GFX_ENOTSUP)
//   gfx_d2d_copy      M2M same format; M2M_PFC ARGB8888 <-> RGB888 (alpha 255 in, dropped out), RGB565 in by bit
//                     replication, RGB565 out by truncation; L8 in broadcasts the byte through an internal CLUT
//   gfx_d2d_copy_rb   RGB565 -> RGB888 / ARGB8888 M2M_PFC with the output red / blue swap (OPFCCR.RBS): RGB888 bytes
//                     R, G, B (RGB565_UNPACK; RBS measured on ARGB8888 output, pfc_out_rbs)
//   gfx_d2d_lut       L8 + 256-entry ARGB8888 CLUT (gfx_lut_t) -> ARGB8888 / RGB888 / RGB565; the CLUT load finishes
//                     (CTCIF) before START
//   gfx_d2d_ppa_lerp  M2M_BLEND, FG alpha REPLACE = a over an opaque BG: floor((a*fg + (255-a)*bg) / 255) per lane,
//                     alpha 255; RGB888 / RGBA8888 views; d may alias bg or fg (in-place measured)
//   gfx_d2d_ppa_lut_build565 + gfx_d2d_lut into a GFX_RGB565 scratch + gfx_d2d_ppa_lut_unpack: byte LUT (the PPA trick
//                     of gfx_ppa.h; ARGB8888 -> RGB565 truncates)
//   no MAC / add / sat-sub / max / min / resample / decimate (GFX_ENOTSUP)
// Limits: 16383 px per line, 65535 lines; ARGB8888 addresses 4-byte aligned, RGB565 2-byte, RGB888 / L8 any;
// line offset (stride / bytes per pixel - width) <= 16383 px (the pixel-mode offset acts as 14 bits, L_OOR),
// stride a multiple of the bytes per pixel; engine memory only (DTCM / AHBSRAM give TEIF); layers of one op
// overlap only in place (gfx_d2d_overlap_ok).
#ifndef GFX_D2D_H
#define GFX_D2D_H
#include "gfx_hal.h"
#include "gfx_ppa.h"
#include "gfx_layers.h"

#ifdef __cplusplus
extern "C" {
#endif

#define GFX_D2D_MAX_W   16383         // NLR.PL 14 bit (L_MAXW_*)
#define GFX_D2D_MAX_H   65535         // NLR.NL 16 bit (L_MAXH_FILL)
#define GFX_D2D_MAX_OFF 16383         // pixel-mode line offset that the engine honours (L_OOR px: 0xFFFF acted as 0x3FFF)

// DMA2D colour mode of a gfx_fmt_t (CM field of FGPFCCR / BGPFCCR / OPFCCR), -1 none
static inline int gfx_d2d_cm(int fmt)
{
    return fmt == GFX_RGBA8888 ? 0 : fmt == GFX_RGB888 ? 1 : fmt == GFX_RGB565 ? 2 : fmt == GFX_L8 ? 5 : -1;
}
// The engine-side view rules: the w x h block at the view's origin of b (w, h: the op's size) is one DMA2D layer.
// Returns GFX_OK, GFX_EINVAL (empty, outside the allocation, misaligned, offset too large, not engine memory; an
// empty layer is a CEIF on the board, L_ZERO) or GFX_ENOTSUP
// (format). The board backend additionally checks the address range.
static inline int gfx_d2d_view_ok(const gfx_buf_t *b, int w, int h)
{
    if (!b || !b->base) return GFX_EINVAL;
    int bpp = b->fmt;
    if (gfx_d2d_cm(bpp) < 0) return GFX_ENOTSUP;
    if (b->mem != GFX_MEM_GPU) return GFX_EINVAL;                       // DTCM: TEIF (memory banks)
    if (w <= 0 || h <= 0 || w > GFX_D2D_MAX_W || h > GFX_D2D_MAX_H || b->bw > GFX_D2D_MAX_W) return GFX_EINVAL;
    if (b->x + w > b->bw || b->y + h > b->bh || b->stride < (uint32_t)b->bw * (uint32_t)bpp) return GFX_EINVAL;
    if (b->stride % (uint32_t)bpp || b->stride / (uint32_t)bpp - (uint32_t)w > GFX_D2D_MAX_OFF) return GFX_EINVAL;
    uintptr_t a = (uintptr_t)gfx_px(b, 0, 0);
    if ((bpp == 4 && (a & 3)) || (bpp == 2 && (a & 1))) return GFX_EINVAL;   // CEIF
    return GFX_OK;
}
// bytes [lo, hi) the w x h block at b's origin touches
static inline void gfx_d2d_span(const gfx_buf_t *b, int w, int h, uintptr_t *lo, uintptr_t *hi)
{
    *lo = (uintptr_t)gfx_px(b, 0, 0);
    *hi = h > 0 && w > 0 ? (uintptr_t)gfx_px(b, 0, h - 1) + (size_t)w * b->fmt : *lo;
}
// Two layers of one op may overlap only in place: the same origin, format and stride (each output pixel then reads
// only its own position: in-place lerp OUT=BG / OUT=FG exact). Other overlaps are refused: a growing in-place
// conversion is wrong on the engine (RGB565 -> ARGB8888), and shifted overlaps (exact on the engine for +-1 px,
// depend on its read-ahead, which the host twin does not model.
static inline int gfx_d2d_overlap_ok(const gfx_buf_t *d, const gfx_buf_t *s, int w, int h)
{
    uintptr_t dl, dh, sl, sh;
    gfx_d2d_span(d, w, h, &dl, &dh);
    gfx_d2d_span(s, w, h, &sl, &sh);
    if (dh <= sl || sh <= dl) return 1;
    return dl == sl && d->fmt == s->fmt && d->stride == s->stride;
}

// the DMA2D-only copy under its plain name (defined by gfx_dma2d.c and the host twin gfx_host.c; renamed in the unit)
int gfx_copy_rb(const gfx_buf_t *d, const gfx_buf_t *s);

// ---------------------------------------------------------------- the unit's API (gfx_d2d_rename.h names)
int        gfx_d2d_init(void);
gfx_rule_t gfx_d2d_rule(void);                     // GFX_RULE_DMA2D
int        gfx_d2d_power_on(void);
int        gfx_d2d_power_gate(void);
int        gfx_d2d_max_rows(void);                 // 65535
int        gfx_d2d_max_cols(void);                 // 16383
int        gfx_d2d_reserve(void);
void      *gfx_d2d_const_alloc(size_t n, int mem);
int        gfx_d2d_powered(void);
void       gfx_d2d_mem_power(int groups);
void       gfx_d2d_mem_restore(void);
int        gfx_d2d_idle_enter(int state);
gfx_cl_t  *gfx_d2d_cl_create(void);
void       gfx_d2d_cl_release_all(void);
int        gfx_d2d_cl_begin(gfx_cl_t *cl);
int        gfx_d2d_cl_end(gfx_cl_t *cl);
int        gfx_d2d_cl_submit(gfx_cl_t *cl);
int        gfx_d2d_cl_wait(gfx_cl_t *cl);
int        gfx_d2d_cl_wait_wfi(gfx_cl_t *cl);
int        gfx_d2d_cl_prep(gfx_cl_t *cl);          // band-schedule split (gfx_hal.h): the host twin
int        gfx_d2d_cl_wait_held(gfx_cl_t *cl);     // only (the DMA2D unit runs no band schedule; gfx_dma2d.c has none)
void       gfx_d2d_cl_post(gfx_cl_t *cl);
int        gfx_d2d_barrier(void);
void       gfx_d2d_lut_build(gfx_lut_t *lut, const uint8_t table[256]);
void       gfx_d2d_lut_build4(gfx_lut_t *lut, const uint32_t table[256]);
int        gfx_d2d_fill(const gfx_buf_t *d, uint32_t value);
int        gfx_d2d_copy(const gfx_buf_t *d, const gfx_buf_t *s);
int        gfx_d2d_copy_rb(const gfx_buf_t *d, const gfx_buf_t *s);
int        gfx_d2d_lut(const gfx_buf_t *d, const gfx_buf_t *s, const gfx_lut_t *lut);
int        gfx_d2d_mac(const gfx_buf_t *d, const gfx_buf_t *s, uint32_t coef);
int        gfx_d2d_add(const gfx_buf_t *d, const gfx_buf_t *s);
int        gfx_d2d_satsub(const gfx_buf_t *d, const gfx_buf_t *a, const gfx_buf_t *b, const gfx_buf_t *tmp);
int        gfx_d2d_max(const gfx_buf_t *d, const gfx_buf_t *a, const gfx_buf_t *b, const gfx_buf_t *tmp);
int        gfx_d2d_min(const gfx_buf_t *d, const gfx_buf_t *a, const gfx_buf_t *b, const gfx_buf_t *tmp);
int        gfx_d2d_resample(const gfx_buf_t *d, const gfx_buf_t *s, int filter);
int        gfx_d2d_resample_map(const gfx_buf_t *d, const gfx_buf_t *s, int filter, int32_t u0, int32_t v0,
                                int32_t stepx, int32_t stepy);
int        gfx_d2d_decimate(const gfx_buf_t *d, const gfx_buf_t *s, int r, int px, int py);
int        gfx_d2d_ppa_lerp(const gfx_buf_t *d, const gfx_buf_t *bg, const gfx_buf_t *fg, uint8_t alpha);
void       gfx_d2d_ppa_lut_unpack(uint8_t *out, const uint8_t *px, int n);

size_t gfx_d2d_conv_plane_words(const gfx_conv_t *L, int batch);
size_t gfx_d2d_conv_acc_words(const gfx_conv_t *L, int batch);
int    gfx_d2d_conv_init(gfx_conv_inst_t *I, const gfx_conv_t *L, int batch, uint32_t *planes, uint32_t *acc,
                         gfx_cl_t *cl, const gfx_buf_t *raw, const gfx_lut_t *lut);
size_t gfx_d2d_conv_inlut_tmp_bytes(const gfx_conv_t *L, int batch);
void   gfx_d2d_conv_repad(const gfx_conv_inst_t *I);
int    gfx_d2d_conv_init_inlut(gfx_conv_inst_t *I, const gfx_conv_t *L, int batch, uint32_t *planes, uint32_t *acc,
                               gfx_cl_t *cl, const gfx_buf_t *raw, const gfx_lut_t *lut, uint8_t *tmp);
void   gfx_d2d_conv_pack(const gfx_conv_inst_t *I, const uint8_t *in);
void   gfx_d2d_conv_combine(const gfx_conv_inst_t *I, int8_t *out);
void   gfx_d2d_conv_combine_scalar(const gfx_conv_inst_t *I, int8_t *out);
void   gfx_d2d_conv_combine_into(const gfx_conv_inst_t *I, int8_t *out, const gfx_conv_inst_t *next);
int    gfx_d2d_conv_combine_mode(const gfx_conv_inst_t *I, int g);
extern uint8_t gfx_d2d_combine_use_mve;
int    gfx_d2d_conv_run(const gfx_conv_inst_t *I, const uint8_t *in, int8_t *out);
void   gfx_d2d_lut_cpu(uint8_t *out, const uint8_t *in, int n, const uint8_t table[256]);
void   gfx_d2d_eltwise_cpu(int op, uint8_t *out, const uint8_t *a, const uint8_t *b, int n);
void   gfx_d2d_pad_cpu(uint8_t *out, const uint8_t *in, int batch, int h, int w, int c, int pt, int pb, int pl, int pr,
                       int pc0, int pc1, uint8_t value);
int    gfx_d2d_eltwise_rec(int op, const gfx_buf_t *d, const gfx_buf_t *a, const gfx_buf_t *b, const gfx_buf_t *tmp);
int    gfx_d2d_maxpool2_rec(const gfx_buf_t *d, const gfx_buf_t *s, const gfx_buf_t tmp[5]);
int    gfx_d2d_avgpool2_rec(const gfx_buf_t *d, const gfx_buf_t *s);
void   gfx_d2d_c4_from_nhwc(uint32_t *planes, const uint8_t *in, int rows, int w, int c, int stride, uint32_t xorv);
void   gfx_d2d_c4_to_nhwc(uint8_t *out, const uint32_t *planes, int rows, int w, int c, int stride, uint32_t xorv);
void   gfx_d2d_maxpool2_cpu(uint8_t *out, const uint8_t *in, int w, int h, int lanes);
size_t gfx_d2d_mpool_words(const gfx_mpool_t *M, int batch);
void   gfx_d2d_mpool_pack(const gfx_mpool_t *M, uint32_t *planes, const uint8_t *in, int batch);
int    gfx_d2d_mpool_rec(const gfx_mpool_t *M, int batch, const gfx_buf_t *planes, const gfx_buf_t *t,
                         const gfx_buf_t *scr);
void   gfx_d2d_mpool_unpack(const gfx_mpool_t *M, uint8_t *out, const uint32_t *planes, int batch);
void   gfx_d2d_c3_from_nhwc(uint8_t *planes, const uint8_t *in, int rows, int w, int c, int stride, uint8_t xorv);
void   gfx_d2d_c3_to_nhwc(uint8_t *out, const uint8_t *planes, int rows, int w, int c, int stride, uint8_t xorv);
void   gfx_d2d_gather_cpu(uint8_t *out, const uint8_t *in, int n, int step);
void   gfx_d2d_xor80_cpu(uint8_t *out, const uint8_t *in, int n);
void   gfx_d2d_absdiff_cpu(uint8_t *out, const uint8_t *a, const uint8_t *b, int n, int is_signed);
int    gfx_d2d_absdiff_rec(const gfx_buf_t *d, const gfx_buf_t *a, const gfx_buf_t *b, const gfx_buf_t *n,
                           const gfx_buf_t *t);
void   gfx_d2d_cconv_cpu(uint8_t *out, const uint8_t *rgb, int n, int wr, int wg, int wb, int shift);
void   gfx_d2d_resize_bilinear_cpu(const gfx_resize_bl_t *R, const uint8_t *in, uint8_t *out, int batch);
void   gfx_d2d_biquad_cpu(const gfx_biquad_t *Q, const uint8_t *in, uint8_t *out, int rows);
void   gfx_d2d_rgb565_unpack_cpu(uint8_t *out, const uint16_t *in, int n);
void   gfx_d2d_bgra_to_rgb_cpu(uint8_t *out, const uint8_t *in, int rows, int w, int stride);
void   gfx_d2d_rgb_to_rgbx_cpu(uint8_t *out, const uint8_t *in, int rows, int w, int stride);
void   gfx_d2d_rgbx_to_rgb_cpu(uint8_t *out, const uint8_t *in, int rows, int w, int stride);
void   gfx_d2d_lerp_phases(const gfx_lerp_t *L, uint8_t *planes, const uint8_t *in);
int    gfx_d2d_lerp_run(const gfx_lerp_t *L, gfx_cl_t *cl, uint8_t *planes, uint8_t *acc);
int    gfx_d2d_lerp_direct(const gfx_lerp_t *L, uint8_t *planes, uint8_t *acc);   // board only ()
void   gfx_d2d_lerp_combine(const gfx_lerp_t *L, const uint8_t *acc, uint8_t *out);
#ifdef GFX_LAYER_PROFILE
extern volatile uint32_t gfx_d2d_layer_prof[GFX_PROF_N];
#endif

// host build of a multi-engine plan (-DGFX_D2D_HOST): the unit's copy of gfx_host.c (runtime/host/gfx_backend.h types)
#ifdef GFX_D2D_HOST
void gfx_d2d_host_set_rule(int rule);
const gfx_host_stats_t *gfx_d2d_host_stats(void);
void gfx_d2d_host_reset_stats(void);
void gfx_d2d_host_set_defer(int on);
int gfx_d2d_host_ncl(void);
const gfx_host_cl_ops_t *gfx_d2d_host_cl_ops(int i);
void gfx_d2d_host_set_heap(uint32_t limit, const uint32_t per_op[5]);
uint32_t gfx_d2d_host_heap_used(void);
void gfx_d2d_gate_level(int level);
void gfx_d2d_wait_level(int level);
#endif

// the renamed static inlines (in the unit's own copy, gfx_d2d_rename.h renames the header definitions themselves)
#ifndef GFX_D2D_RENAMED
static inline int gfx_d2d_cl_run(gfx_cl_t *cl) { int e = gfx_d2d_cl_submit(cl); return e ? e : gfx_d2d_cl_wait(cl); }
static inline int gfx_d2d_conv_start(const gfx_conv_inst_t *I) { return gfx_d2d_cl_submit(I->cl); }
static inline int gfx_d2d_conv_wait(const gfx_conv_inst_t *I) { return gfx_d2d_cl_wait(I->cl); }
static inline void gfx_d2d_ppa_lut_build565(gfx_lut_t *lut, const uint8_t table[256])
{
    uint32_t w[256];
    for (int i = 0; i < 256; i++) w[i] = gfx_ppa_lut565_entry(table[i]);
    gfx_d2d_lut_build4(lut, w);
}
#endif

// ---------------------------------------------------------------- board backend only (gfx_dma2d.c)
typedef struct {
    uint32_t ops, submits, clut_loads;  // executed ops, submits, CLUT loads
    uint32_t errors, last_isr;          // failed ops (CEIF / TEIF / CAEIF / timeout), ISR of the last failure
    uint32_t last_op;                   // index (in its list) of the last failed op
} gfx_d2d_stats_t;
const gfx_d2d_stats_t *gfx_d2d_stats(void);

#ifdef __cplusplus
}
#endif
#endif
