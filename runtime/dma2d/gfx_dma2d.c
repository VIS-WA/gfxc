// gfx_dma2d.c - STM32N6 DMA2D backend of gfx_hal.h (the secondary engine unit "dma2d" of the stm32n6 image).
// Written against the plain gfx_* names and renamed by gfx_d2d_rename.h (included below unless -DGFX_D2D_PLAIN), so it
// links beside the GPU2D primary (runtime/nema/gfx_nema.c -DGFX_NEMA_PORT_N6) as gfx_d2d_* (gfx_d2d.h). The unit's
// layer code is runtime/dma2d/gfx_layers_d2d.c (gfx_layers.c renamed). Ops, rules and limits:
// gfx_d2d.h. Register level through the public CMSIS device header (stm32n657xx.h DMA2D_TypeDef), as the measured
// images (: src/d2d.c, blend.c, pfc.c).
// List model: ops record into a static pool (register images, one per op); gfx_cl_submit runs the list one DMA2D
// transaction at a time, each polled to TCIF (CTCIF for a CLUT load, which finishes before START:), any of
// CEIF / TEIF / CAEIF or a timeout stops the list with GFX_EHW (ABORT); gfx_cl_wait returns that status after the D-cache
// maintenance. Never WFI: every wait is a poll. No interrupts are used.
// D-cache (on only with GFX_N6_DCACHE=1; gfx_n6_ranges.h): every recorded op adds the bytes it reads (sources,
// CLUT) and writes (destination) to its list's range sets; submit cleans those ranges by address (CPU writes -> SRAM;
// the whole cache above GFX_N6_CLEAN_ADDR_MAX), wait cleans + invalidates the destination ranges by address (the whole
// cache above GFX_N6_CLINV_ADDR_MAX), so CPU data written between submit and wait next to a destination survives.
// RIF (as d2d.c / STM32CubeN6 DMA2D_MemoryToMemory): DMA2D bus master RIMC_ATTR[8] = CID1 | MSEC | MPRIV, its
// slave RISC SECCFGR3 / PRIVCFGR3 bit 5.
#ifndef GFX_D2D_PLAIN                              // the unit's names unless built as a plain (sole) backend
#include "gfx_d2d_rename.h"
#endif
#include <string.h>
#include "gfx_hal.h"
#include "gfx_ppa.h"
#include "gfx_layers.h"
#include "gfx_d2d.h"
#include "stm32n6xx.h"
#include "gfx_n6_ranges.h"
#if defined(GFX_N6_SLEEP) && GFX_N6_SLEEP
// energy-objective images wait for every transaction in Sleep (WFI) instead of polling ISR (wakes on the
// TC interrupt, exact, 6-8 CPU cycles; needs DMA2DLPEN + the AXISRAM sleep clock, set at gfx_init). The DMA2D NVIC line
// is enabled only while interrupts are masked around the sleep and its pending state cleared before every unmask, so no
// DMA2D handler ever runs (the image need not have one); bound and wake rules: gfx_n6_sleep.h.
#include "gfx_n6_sleep.h"
#define D2D_SLEEP 1
#define D2D_IE (DMA2D_CR_TCIE | DMA2D_CR_TEIE | DMA2D_CR_CEIE | DMA2D_CR_CAEIE)
#define D2D_IE_CLUT (DMA2D_CR_CTCIE | DMA2D_CR_TEIE | DMA2D_CR_CEIE | DMA2D_CR_CAEIE)
#else
#define D2D_SLEEP 0
#define D2D_IE 0u
#define D2D_IE_CLUT 0u
#endif

#ifndef GFX_D2D_MAX_OPS
#define GFX_D2D_MAX_OPS 256                        // recorded ops over all lists (56 B each, CPU arena); generated
#endif                                             // board builds pass the plan's ops (gfxc_model.h GFXC_DMA2D_POOL_OPS_*)
#ifndef GFX_D2D_OPS_MEM
#define GFX_D2D_OPS_MEM GFX_CPU_MEM                // the op pool: CPU-only data, kept out of the 64 KB .bss RAM
#endif
// DMA2D-reachable memory (memory banks: AXISRAM1/2/3 work; DTCM and AHBSRAM1 give TEIF): the secure AXISRAM
// alias 0x34000000..0x343FFFFF (AXISRAM1..6, VENCRAM)
#ifndef GFX_D2D_RAM_LO
#define GFX_D2D_RAM_LO 0x34000000u
#endif
#ifndef GFX_D2D_RAM_HI
#define GFX_D2D_RAM_HI 0x34400000u
#endif
#define D2D_RIMC_INDEX 8u                          // RIFSC RIMC_ATTRx index of the DMA2D master
#define D2D_RISC_REG   3u                          // RIFSC RISC SECCFGR / PRIVCFGR register and bit of the DMA2D slave
#define D2D_RISC_BIT   5u

enum { MODE_M2M = 0, MODE_PFC = 1, MODE_BLEND = 2, MODE_R2M = 3 };
enum { CM_ARGB8888 = 0, CM_RGB888 = 1, CM_RGB565 = 2, CM_L8 = 5 };
enum { AM_NONE = 0, AM_REPLACE = 1 };
#define ISR_ERR (DMA2D_ISR_TEIF | DMA2D_ISR_CAEIF | DMA2D_ISR_CEIF)
#define IFCR_ALL (DMA2D_IFCR_CTEIF | DMA2D_IFCR_CTCIF | DMA2D_IFCR_CTWIF | DMA2D_IFCR_CAECIF | DMA2D_IFCR_CCTCIF | \
                  DMA2D_IFCR_CCEIF)
#define ISR_TIMEOUT 0x80000000u                    // gfx_d2d_stats.last_isr: the poll timed out (ABORT issued)

// one DMA2D transaction: the register image (START bits added at run time)
typedef struct {
    uint32_t cr;                                   // MODE (no LOM: pixel-mode line offsets)
    uint32_t fgmar, fgor, fgpfccr, fgcolr;
    uint32_t bgmar, bgor, bgpfccr;
    uint32_t opfccr, ocolr, omar, oor, nlr;
    const gfx_lut_t *lut;                          // FG CLUT of an L8 source (loaded before START), else NULL
} d2d_op_t;
// the compiler counts the pool as GFX_D2D_MAX_OPS x 56 B in the CPU memory (gfxc.codegen.emit UNIT_RUNTIME dma2d
// pool_op_bytes; planner DTCM budget)
_Static_assert(sizeof(d2d_op_t) == 56 || sizeof(void *) != 4, "d2d_op_t size changed: update UNIT_RUNTIME pool_op_bytes");

struct gfx_cl {
    uint16_t first, n;                             // ops[first .. first + n)
    uint8_t used, open;
    int8_t err;                                    // status of the last submit (gfx_cl_wait returns it)
    gfx_n6_rs_t src, dst;                          // bytes the recorded ops read / write (D-cache)
};

static struct gfx_cl pool[GFX_MAX_CL];
static int npool, nops, powered;
static gfx_cl_t *cur;
static d2d_op_t ops[GFX_D2D_MAX_OPS] GFX_D2D_OPS_MEM;
// L8 copies broadcast the byte through a CLUT (gfx_d2d.h): pal_bc entry x = x in every byte (ARGB8888 / RGB888
// outputs), pal_bc565 entry x truncates to the RGB565 word x | x << 8 (both bytes x). Built by gfx_init.
static gfx_lut_t pal_bc GFX_GPU_MEM, pal_bc565 GFX_GPU_MEM;
static const gfx_lut_t *clut_cur;                  // CLUT in the engine (NULL: reload); dropped at every submit
static gfx_d2d_stats_t stats;

const gfx_d2d_stats_t *gfx_d2d_stats(void) { return &stats; }

// ---------------------------------------------------------------- timing (DWT; a debugger attach clears TRCENA)
static inline uint32_t cyc(void)
{
    if (!(DCB->DEMCR & DCB_DEMCR_TRCENA_Msk) || !(DWT->CTRL & DWT_CTRL_CYCCNTENA_Msk)) {
        DCB->DEMCR |= DCB_DEMCR_TRCENA_Msk;
        DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
    }
    return DWT->CYCCNT;
}
// poll bound of one transaction in CPU cycles: measured 1.5..4.5 CPU cycles per pixel + ~1.5k fixed
static inline uint32_t op_limit(uint32_t px)
{
    uint64_t t = (uint64_t)px * 64u + (1u << 22);
    return t > 0xC0000000u ? 0xC0000000u : (uint32_t)t;
}

// ---------------------------------------------------------------- engine, power
static void clock_on(void)
{
    RCC->AHB5ENSR = RCC_AHB5ENSR_DMA2DENS; (void)RCC->AHB5ENR;
}

int gfx_init(void)
{
    RCC->AHB3ENSR = RCC_AHB3ENSR_RIFSCENS; (void)RCC->AHB3ENR;
    RIFSC->RIMC_ATTRx[D2D_RIMC_INDEX] =
        (RIFSC->RIMC_ATTRx[D2D_RIMC_INDEX] & ~(RIFSC_RIMC_ATTRx_MCID | RIFSC_RIMC_ATTRx_MSEC | RIFSC_RIMC_ATTRx_MPRIV))
        | (1u << RIFSC_RIMC_ATTRx_MCID_Pos) | RIFSC_RIMC_ATTRx_MSEC | RIFSC_RIMC_ATTRx_MPRIV;   // 0x310
    RIFSC->RISC_SECCFGRx[D2D_RISC_REG] |= 1u << D2D_RISC_BIT;
    RIFSC->RISC_PRIVCFGRx[D2D_RISC_REG] |= 1u << D2D_RISC_BIT;
    clock_on();
#if D2D_SLEEP
    gfx_n6_lpen(RCC_AHB5LPENSR_DMA2DLPENS);        // DMA2D + AXISRAM1 + RIFSC clocks kept in Sleep
#endif
    RCC->AHB5RSTSR = RCC_AHB5RSTSR_DMA2DRSTS; (void)RCC->AHB5RSTR;
    RCC->AHB5RSTCR = RCC_AHB5RSTCR_DMA2DRSTC; (void)RCC->AHB5RSTR;
    (void)DMA2D->CR;
    for (uint32_t x = 0; x < 256; x++) {
        pal_bc.pal[x] = 0x01010101u * x;
        uint32_t b5 = x & 31u, g6 = (x >> 5) | ((x & 7u) << 3), r5 = x >> 3;
        pal_bc565.pal[x] = 0xFF000000u | (r5 << 3) << 16 | (g6 << 2) << 8 | b5 << 3;
    }
    clut_cur = NULL;
    powered = 1;
    return GFX_OK;
}
gfx_rule_t gfx_rule(void) { return GFX_RULE_DMA2D; }
int gfx_power_on(void)
{
    if (!powered) { clock_on(); powered = 1; clut_cur = NULL; }
    return GFX_OK;
}
int gfx_power_gate(void)                           // ops never outlive gfx_cl_submit, so the engine is idle here
{
    if (powered) { RCC->AHB5ENCR = RCC_AHB5ENCR_DMA2DENC; (void)RCC->AHB5ENR; powered = 0; clut_cur = NULL; }
    return GFX_OK;
}
int gfx_powered(void) { return powered; }
int gfx_max_rows(void) { return GFX_D2D_MAX_H; }
int gfx_max_cols(void) { return GFX_D2D_MAX_W; }
int gfx_reserve(void) { return GFX_OK; }
void *gfx_const_alloc(size_t n, int mem) { (void)n; (void)mem; return NULL; }
void gfx_mem_power(int groups) { (void)groups; }   // AXISRAM stays on (board program)
void gfx_mem_restore(void) { }                     // the broadcast CLUTs live in .gpu, which is never powered down
int gfx_idle_enter(int state) { (void)state; return GFX_OK; }   // the primary backend's gfx_idle_enter sleeps

// ---------------------------------------------------------------- lists
gfx_cl_t *gfx_cl_create(void)
{
    if (npool >= GFX_MAX_CL) return NULL;
    gfx_cl_t *c = &pool[npool++];
    memset(c, 0, sizeof *c);
    c->used = 1;
    return c;
}
void gfx_cl_release_all(void) { npool = 0; nops = 0; cur = NULL; }
int gfx_cl_begin(gfx_cl_t *cl)
{
    if (!cl || cur) return GFX_ESTATE;
    if (cl->n && cl->first + cl->n == nops) nops = cl->first;    // re-recording the newest list reuses its ops
    cl->first = (uint16_t)nops; cl->n = 0; cl->open = 1; cl->err = 0; cur = cl;
    n6rs_clear(&cl->src); n6rs_clear(&cl->dst);
    return GFX_OK;
}
int gfx_cl_end(gfx_cl_t *cl)
{
    if (!cl || cur != cl) return GFX_ESTATE;
    cl->open = 0; cur = NULL;
    return GFX_OK;
}
int gfx_barrier(void) { return cur ? GFX_OK : GFX_ESTATE; }   // ops run strictly in order, each polled to TCIF

static d2d_op_t *new_op(int *e)
{
    if (!cur) { *e = GFX_ESTATE; return NULL; }
    if (nops >= GFX_D2D_MAX_OPS) { *e = GFX_ENOMEM; return NULL; }
    d2d_op_t *o = &ops[nops++];
    memset(o, 0, sizeof *o);
    cur->n++;
    return o;
}

// ---------------------------------------------------------------- recording
static inline int ram_ok(uintptr_t a) { return a >= GFX_D2D_RAM_LO && a < GFX_D2D_RAM_HI; }
// gfx_d2d_view_ok + the board's address range; *mar / *off: the layer's address and pixel-mode line offset
static int layer(const gfx_buf_t *b, int w, int h, uint32_t *mar, uint32_t *off)
{
    int e = gfx_d2d_view_ok(b, w, h);
    if (e) return e;
    uintptr_t lo, hi;
    gfx_d2d_span(b, w, h, &lo, &hi);
    if (!ram_ok(lo) || (hi > lo && !ram_ok(hi - 1))) return GFX_EINVAL;   // TEIF outside AXISRAM
    *mar = (uint32_t)lo;
    *off = b->stride / b->fmt - (uint32_t)w;
    return GFX_OK;
}
static inline uint32_t pfc(int cm, int am, uint32_t alpha)
{
    return (uint32_t)cm | (uint32_t)am << DMA2D_FGPFCCR_AM_Pos | alpha << DMA2D_FGPFCCR_ALPHA_Pos;
}
// CLUT of an L8 FG layer: 256 ARGB8888 entries (CCM 0, CS 255), loaded by run_op before START
static inline uint32_t pfc_l8(void) { return (uint32_t)CM_L8 | 255u << DMA2D_FGPFCCR_CS_Pos; }
// the bytes of view b (w x h) into range set r (gfx_d2d_span: the layer's first and one-past-last byte)
static inline void rec_span(gfx_n6_rs_t *r, const gfx_buf_t *b, int w, int h)
{
    uintptr_t lo, hi;
    gfx_d2d_span(b, w, h, &lo, &hi);
    n6rs_add(r, lo, hi);
}
static inline void out_reg(d2d_op_t *o, const gfx_buf_t *d, uint32_t mar, uint32_t off)
{
    rec_span(&cur->dst, d, d->w, d->h);
    o->opfccr = (uint32_t)gfx_d2d_cm(d->fmt);
    o->omar = mar; o->oor = off;
    o->nlr = (uint32_t)d->w << DMA2D_NLR_PL_Pos | d->h;
}

int gfx_fill(const gfx_buf_t *d, uint32_t value)
{
    if (!d) return GFX_EINVAL;
    if (d->fmt == GFX_L8) return GFX_ENOTSUP;     // no 1-byte output
    uint32_t om, oo;
    int e = layer(d, d->w, d->h, &om, &oo);
    if (e) return e;
    if (!cur) return GFX_ESTATE;
    if (!d->w || !d->h) return GFX_OK;            // NLR 0 is a configuration error (L_ZERO): nothing to do
    d2d_op_t *o = new_op(&e);
    if (!o) return e;
    o->cr = (uint32_t)MODE_R2M << DMA2D_CR_MODE_Pos;
    out_reg(o, d, om, oo);
    // OCOLR in the output format: the destination's bytes are value's low bytes (host twin OP_FILL)
    o->ocolr = d->fmt == GFX_RGBA8888 ? value : d->fmt == GFX_RGB888 ? value & 0xFFFFFFu : value & 0xFFFFu;
    return GFX_OK;
}

// d <- s (copy / lut): M2M for one format, M2M_PFC otherwise; lut: the CLUT of an L8 source
static int rec_src(const gfx_buf_t *d, const gfx_buf_t *s, const gfx_lut_t *lut)
{
    uint32_t om, oo, fm, fo;
    int e;
    if ((e = layer(d, d->w, d->h, &om, &oo))) return e;
    if ((e = layer(s, d->w, d->h, &fm, &fo))) return e;
    if (s->mem != d->mem) return GFX_EINVAL;
    if (lut && ((uintptr_t)lut & 3)) return GFX_EINVAL;                // CLUT address 4-byte aligned
    if (!gfx_d2d_overlap_ok(d, s, d->w, d->h)) return GFX_EINVAL;
    if (lut && !ram_ok((uintptr_t)lut)) return GFX_EINVAL;
    if (!cur) return GFX_ESTATE;
    if (!d->w || !d->h) return GFX_OK;
    d2d_op_t *o = new_op(&e);
    if (!o) return e;
    out_reg(o, d, om, oo);
    rec_span(&cur->src, s, d->w, d->h);
    o->fgmar = fm; o->fgor = fo;
    if (s->fmt == GFX_L8) {
        o->cr = (uint32_t)MODE_PFC << DMA2D_CR_MODE_Pos;
        o->fgpfccr = pfc_l8();
        o->lut = lut ? lut : d->fmt == GFX_RGB565 ? &pal_bc565 : &pal_bc;
        n6rs_add(&cur->src, (uintptr_t)o->lut->pal, (uintptr_t)o->lut->pal + sizeof o->lut->pal);
    } else {
        o->cr = (uint32_t)(s->fmt == d->fmt ? MODE_M2M : MODE_PFC) << DMA2D_CR_MODE_Pos;
        o->fgpfccr = pfc(gfx_d2d_cm(s->fmt), AM_NONE, 0);
    }
    return GFX_OK;
}
int gfx_copy(const gfx_buf_t *d, const gfx_buf_t *s)
{
    if (!d || !s) return GFX_EINVAL;
    if (d->fmt == GFX_L8) return GFX_ENOTSUP;
    return rec_src(d, s, NULL);
}
// RGB565 -> RGB888 / ARGB8888 M2M_PFC with the output red / blue swap (OPFCCR.RBS; pfc_out_rbs on ARGB8888):
// an RGB888 destination gets bytes R, G, B (RGB565_UNPACK)
int gfx_copy_rb(const gfx_buf_t *d, const gfx_buf_t *s)
{
    if (!d || !s) return GFX_EINVAL;
    if (s->fmt != GFX_RGB565 || (d->fmt != GFX_RGB888 && d->fmt != GFX_RGBA8888)) return GFX_ENOTSUP;
    int n0 = nops, e = rec_src(d, s, NULL);
    if (!e && nops > n0) ops[nops - 1].opfccr |= DMA2D_OPFCCR_RBS;
    return e;
}
int gfx_lut(const gfx_buf_t *d, const gfx_buf_t *s, const gfx_lut_t *lut)
{
    if (!s || s->fmt != GFX_L8 || !lut || !d) return GFX_EINVAL;
    if (d->fmt == GFX_L8) return GFX_ENOTSUP;
    return rec_src(d, s, lut);
}
// d = floor((a fg + (255 - a) bg) / 255) per colour lane, alpha 255: M2M_BLEND, FG alpha REPLACE a, BG opaque
// (RGB888: alpha 255 from the PFC; ARGB8888: alpha REPLACE 255)
int gfx_ppa_lerp(const gfx_buf_t *d, const gfx_buf_t *bg, const gfx_buf_t *fg, uint8_t alpha)
{
    if (!d || !bg || !fg) return GFX_EINVAL;
    if (d->fmt == GFX_L8) return GFX_ENOTSUP;
    uint32_t om, oo, bm, bo, fm, fo;
    int e;
    if ((e = layer(d, d->w, d->h, &om, &oo))) return e;
    if ((e = layer(bg, d->w, d->h, &bm, &bo)) || (e = layer(fg, d->w, d->h, &fm, &fo))) return e;
    if (bg->mem != d->mem || fg->mem != d->mem) return GFX_EINVAL;
    if (bg->fmt == GFX_L8 || fg->fmt == GFX_L8) return GFX_ENOTSUP;
    if (d->fmt == GFX_RGB565 || bg->fmt == GFX_RGB565 || fg->fmt == GFX_RGB565) return GFX_ENOTSUP;
    if (!gfx_d2d_overlap_ok(d, bg, d->w, d->h) || !gfx_d2d_overlap_ok(d, fg, d->w, d->h)) return GFX_EINVAL;
    if (!cur) return GFX_ESTATE;
    if (!d->w || !d->h) return GFX_OK;
    d2d_op_t *o = new_op(&e);
    if (!o) return e;
    o->cr = (uint32_t)MODE_BLEND << DMA2D_CR_MODE_Pos;
    out_reg(o, d, om, oo);
    rec_span(&cur->src, fg, d->w, d->h);
    rec_span(&cur->src, bg, d->w, d->h);
    o->fgmar = fm; o->fgor = fo; o->fgpfccr = pfc(gfx_d2d_cm(fg->fmt), AM_REPLACE, alpha);
    o->bgmar = bm; o->bgor = bo;
    o->bgpfccr = bg->fmt == GFX_RGBA8888 ? pfc(CM_ARGB8888, AM_REPLACE, 255u) : pfc(gfx_d2d_cm(bg->fmt), AM_NONE, 0);
    return GFX_OK;
}

int gfx_mac(const gfx_buf_t *d, const gfx_buf_t *s, uint32_t coef) { (void)d; (void)s; (void)coef; return GFX_ENOTSUP; }
int gfx_add(const gfx_buf_t *d, const gfx_buf_t *s) { (void)d; (void)s; return GFX_ENOTSUP; }
int gfx_satsub(const gfx_buf_t *d, const gfx_buf_t *a, const gfx_buf_t *b, const gfx_buf_t *t)
{ (void)d; (void)a; (void)b; (void)t; return GFX_ENOTSUP; }
int gfx_max(const gfx_buf_t *d, const gfx_buf_t *a, const gfx_buf_t *b, const gfx_buf_t *t)
{ (void)d; (void)a; (void)b; (void)t; return GFX_ENOTSUP; }
int gfx_min(const gfx_buf_t *d, const gfx_buf_t *a, const gfx_buf_t *b, const gfx_buf_t *t)
{ (void)d; (void)a; (void)b; (void)t; return GFX_ENOTSUP; }
int gfx_resample(const gfx_buf_t *d, const gfx_buf_t *s, int filter) { (void)d; (void)s; (void)filter; return GFX_ENOTSUP; }
int gfx_resample_map(const gfx_buf_t *d, const gfx_buf_t *s, int filter, int32_t u0, int32_t v0, int32_t stepx,
                     int32_t stepy)
{ (void)d; (void)s; (void)filter; (void)u0; (void)v0; (void)stepx; (void)stepy; return GFX_ENOTSUP; }
int gfx_decimate(const gfx_buf_t *d, const gfx_buf_t *s, int r, int px, int py)
{ (void)d; (void)s; (void)r; (void)px; (void)py; return GFX_ENOTSUP; }

// ---------------------------------------------------------------- lookup tables
// gfx_lut_build: entry = table byte in every lane (host twin); a rebuilt loaded palette is reloaded (clut_cur)
void gfx_lut_build(gfx_lut_t *lut, const uint8_t table[256])
{
    for (int i = 0; i < 256; i++) lut->pal[i] = 0x01010101u * table[i];
    if (lut == clut_cur) clut_cur = NULL;
}
void gfx_lut_build4(gfx_lut_t *lut, const uint32_t table[256])
{
    for (int i = 0; i < 256; i++) lut->pal[i] = table[i];
    if (lut == clut_cur) clut_cur = NULL;
}
// byte LUT (gfx_ppa.h trick, truncation): the low byte of every RGB565 pixel, after gfx_cl_wait
void gfx_ppa_lut_unpack(uint8_t *out, const uint8_t *px, int n) { gfx_gather_cpu(out, px, n, 2); }

// ---------------------------------------------------------------- execution (polled; Sleep in GFX_N6_SLEEP images)
#if D2D_SLEEP
volatile uint32_t gfx_d2d_sleeps;
static uint32_t poll(uint32_t done, uint32_t t0, uint32_t limit)
{
    gfx_n6_sleep_t s;
    uint32_t isr;
    gfx_n6_sleep_begin(&s);
    NVIC_ClearPendingIRQ(DMA2D_IRQn);                 // stale pending state of the previous transaction (flags cleared)
    NVIC_EnableIRQ(DMA2D_IRQn);
    for (;;) {
        isr = DMA2D->ISR;
        if (isr & (done | ISR_ERR)) break;
        if ((uint32_t)(cyc() - t0) > limit) { isr |= ISR_TIMEOUT; break; }
        gfx_n6_sleep_wfi(&s);                       // wakes: DMA2D line, the application's or the runtime's tick
        gfx_d2d_sleeps++;
        NVIC_DisableIRQ(DMA2D_IRQn);                // no DMA2D handler call in the unmasked window
        NVIC_ClearPendingIRQ(DMA2D_IRQn);
        gfx_n6_sleep_window();
        NVIC_EnableIRQ(DMA2D_IRQn);                 // still requesting (flags not cleared): pending again at once
    }
    NVIC_DisableIRQ(DMA2D_IRQn);
    NVIC_ClearPendingIRQ(DMA2D_IRQn);
    gfx_n6_sleep_end(&s);
    return isr;
}
#else
static uint32_t poll(uint32_t done, uint32_t t0, uint32_t limit)
{
    for (;;) {
        uint32_t isr = DMA2D->ISR;
        if (isr & (done | ISR_ERR)) return isr;
        if ((uint32_t)(cyc() - t0) > limit) return isr | ISR_TIMEOUT;
    }
}
#endif
static int fail(uint32_t isr, int k)
{
    if (isr & ISR_TIMEOUT) {                       // stop the engine (CLUT load or transfer), bounded
        DMA2D->CR |= DMA2D_CR_ABORT;
        uint32_t t0 = cyc();
        while ((DMA2D->CR & (DMA2D_CR_START | DMA2D_CR_ABORT)) && (uint32_t)(cyc() - t0) < (1u << 22)) { }
    }
    DMA2D->IFCR = IFCR_ALL;
    clut_cur = NULL;
    stats.errors++; stats.last_isr = isr; stats.last_op = (uint32_t)k;
    return GFX_EHW;
}
static int run_op(const d2d_op_t *o, int k)
{
    if (o->lut && o->lut != clut_cur) {            // CLUT load, finished (CTCIF) before START
        DMA2D->CR = D2D_IE_CLUT;                   // 0 in polled images
        DMA2D->IFCR = IFCR_ALL;
        DMA2D->FGCMAR = (uint32_t)(uintptr_t)o->lut;
        DMA2D->FGPFCCR = o->fgpfccr;
        DMA2D->FGPFCCR = o->fgpfccr | DMA2D_FGPFCCR_START;
        uint32_t isr = poll(DMA2D_ISR_CTCIF, cyc(), op_limit(256));
        if (!(isr & DMA2D_ISR_CTCIF) || (isr & (ISR_ERR | ISR_TIMEOUT))) return fail(isr, k);
        DMA2D->IFCR = IFCR_ALL;
        clut_cur = o->lut;
        stats.clut_loads++;
    }
    DMA2D->CR = 0;
    DMA2D->FGMAR = o->fgmar;
    DMA2D->FGOR = o->fgor;
    DMA2D->FGPFCCR = o->fgpfccr;                   // never with START: that is the CLUT load
    DMA2D->FGCOLR = 0;
    DMA2D->BGMAR = o->bgmar;
    DMA2D->BGOR = o->bgor;
    DMA2D->BGPFCCR = o->bgpfccr;
    DMA2D->BGCOLR = 0;
    DMA2D->OPFCCR = o->opfccr;
    DMA2D->OCOLR = o->ocolr;
    DMA2D->OMAR = o->omar;
    DMA2D->OOR = o->oor;
    DMA2D->NLR = o->nlr;
    DMA2D->IFCR = IFCR_ALL;
    uint32_t px = (o->nlr >> DMA2D_NLR_PL_Pos) * (o->nlr & 0xFFFFu);
    uint32_t t0 = cyc();
    DMA2D->CR = o->cr | D2D_IE | DMA2D_CR_START;
    uint32_t isr = poll(DMA2D_ISR_TCIF, t0, op_limit(px));
    if (!(isr & DMA2D_ISR_TCIF) || (isr & (ISR_ERR | ISR_TIMEOUT))) return fail(isr, k);
    DMA2D->IFCR = IFCR_ALL;
    stats.ops++;
    return GFX_OK;
}
// ---------------------------------------------------------------- gpu_lerp@dma2d programmed from its tables
// Every lerp pass's register image is a function of the static lerp plan (gfx_lerp_t tables, generated) and the step's
// two fixed buffers (phase planes, accumulators), so the passes are programmed straight from the tables: no op
// recording into lists on every frame (~640 CPU cycles per pass), no per-list submit / wait; one clean by
// address of planes + accumulators before the first pass and one clean + invalidate of the accumulators after the last
// (gfx_n6_ranges.h; whole cache above its limits). The transactions are those of lerp_run's lists (gfx_layers.c): a
// chain's first pass copies its tap (M2M, RGB888), every further pass blends acc = lerp(acc, tap, alpha) in place
// (M2M_BLEND, FG alpha REPLACE, BG opaque RGB888), each polled to TCIF with the run_op timeout and error rules. The
// constant registers (line offsets, NLR, formats, colours) are written once per step. Called by the unit's gfx_layers
// copy when the board build sets GFX_D2D_LERP_DIRECT (generated N6 Makefile); the host twin keeps the list path.
int gfx_lerp_direct(const gfx_lerp_t *L, uint8_t *planes, uint8_t *acc)
{
    if (!L || !planes || !acc) return GFX_EINVAL;
    if (!powered || cur) return GFX_ESTATE;
    const uint32_t qw = L->qw, qh = L->qh, pw = L->pw, ho = L->ho, prow = qw * 3u, arow = pw * 3u;
    const uintptr_t p0 = (uintptr_t)planes, a0 = (uintptr_t)acc;
    const uintptr_t pn = (uintptr_t)qh * L->n_planes * prow, an = (uintptr_t)ho * L->n_chains * arow;
    if (!pw || !ho || pw > qw || ho > qh || !L->n_planes || !L->n_chains) return GFX_EINVAL;
    if (!ram_ok(p0) || !ram_ok(p0 + pn - 1u) || !ram_ok(a0) || !ram_ok(a0 + an - 1u)) return GFX_EINVAL;
    if (p0 < a0 + an && a0 < p0 + pn) return GFX_EINVAL;           // planes and accumulators never overlap
    gfx_buf_t tv = gfx_buf(planes, (int)qw, (int)qh, (int)prow, GFX_RGB888, GFX_MEM_GPU);
    gfx_buf_t tap = gfx_view(&tv, 0, 0, (int)pw, (int)ho);
    int e = gfx_d2d_view_ok(&tap, (int)pw, (int)ho);               // the engine's view limits (one tap's size)
    if (e) return e;
    gfx_n6_rs_t src, dst;
    n6rs_clear(&src); n6rs_clear(&dst);
    n6rs_add(&src, p0, p0 + pn);
    n6rs_add(&dst, a0, a0 + an);
    n6rs_pre(&src, &dst);
    clut_cur = NULL;
    stats.submits++;
    const uint32_t cp = pfc(CM_RGB888, AM_NONE, 0), lim = op_limit(pw * ho);
    const uint32_t m2m = (uint32_t)MODE_M2M << DMA2D_CR_MODE_Pos | DMA2D_CR_START;
    const uint32_t bl = (uint32_t)MODE_BLEND << DMA2D_CR_MODE_Pos | DMA2D_CR_START;
    DMA2D->CR = 0;
    DMA2D->FGOR = qw - pw;  DMA2D->FGCOLR = 0;
    DMA2D->BGOR = 0;        DMA2D->BGPFCCR = cp;  DMA2D->BGCOLR = 0;
    DMA2D->OPFCCR = CM_RGB888; DMA2D->OCOLR = 0; DMA2D->OOR = 0;
    DMA2D->NLR = pw << DMA2D_NLR_PL_Pos | ho;
    uint32_t ch = 0, next = L->n_chains > 1 ? L->ch_first[1] : UINT32_MAX;
    uint32_t a = (uint32_t)a0;
    for (uint32_t k = 0; k < L->n_passes; k++) {
        while (k >= next) {                                         // next chain: its accumulator
            ch++;
            a = (uint32_t)a0 + ch * ho * arow;
            next = ch + 1 < L->n_chains ? L->ch_first[ch + 1] : UINT32_MAX;
        }
        const uint32_t pi = L->p_plane[k], m = L->p_m[k], mr = L->p_mr[k];
        if (pi >= L->n_planes || m + pw > qw || mr + ho > qh) { e = GFX_EINVAL; break; }
        DMA2D->FGMAR = (uint32_t)p0 + (pi * qh + mr) * prow + m * 3u;
        DMA2D->OMAR = a;
        uint32_t cr;
        if (k == L->ch_first[ch]) {                                 // chain start: copy the tap
            DMA2D->FGPFCCR = cp;
            cr = m2m;
        } else {                                                    // acc = lerp(acc, tap, alpha), in place
            DMA2D->BGMAR = a;
            DMA2D->FGPFCCR = pfc(CM_RGB888, AM_REPLACE, L->p_alpha[k]);
            cr = bl;
        }
        DMA2D->IFCR = IFCR_ALL;
        uint32_t t0 = cyc();
        DMA2D->CR = cr | D2D_IE;
        uint32_t isr = poll(DMA2D_ISR_TCIF, t0, lim);
        if (!(isr & DMA2D_ISR_TCIF) || (isr & (ISR_ERR | ISR_TIMEOUT))) { e = fail(isr, (int)k); break; }
        DMA2D->IFCR = IFCR_ALL;
        stats.ops++;
    }
    n6rs_post(&dst);                                           // engine writes -> CPU view
    return e;
}

int gfx_cl_submit(gfx_cl_t *cl)
{
    if (!cl || cl->open || !powered) return GFX_ESTATE;
    n6rs_pre(&cl->src, &cl->dst);             // sources, palettes and destinations -> SRAM (by address)
    clut_cur = NULL;                               // a palette rewritten by the CPU outside gfx_lut_build* reloads too
    stats.submits++;
    cl->err = 0;
    for (int k = 0; k < cl->n; k++) {
        int e = run_op(&ops[cl->first + k], k);
        if (e) { cl->err = (int8_t)e; return e; }
    }
    return GFX_OK;
}
int gfx_cl_wait(gfx_cl_t *cl)
{
    if (!cl) return GFX_EINVAL;
    n6rs_post(&cl->dst);                      // engine writes -> CPU view (clean first: CPU data sharing a line)
    return cl->err;
}
int gfx_cl_wait_wfi(gfx_cl_t *cl) { return gfx_cl_wait(cl); }   // polled: never WFI
