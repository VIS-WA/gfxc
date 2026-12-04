// gfx_hal.h - engine-neutral 2D-engine HAL used by gfxc-generated code (NEMA pico, D/AVE 2D, host emulation).
// Model: every op *records* into the command list opened with gfx_cl_begin(); nothing runs until gfx_cl_submit().
// Lists are recorded once at boot and replayed every frame (they bake in buffer addresses, so buffers are static).
// Pixels are 8-bit unsigned lanes: GFX_L8 = 1 lane, GFX_RGBA8888 = 4 lanes, lane j = byte j of the little-endian
// 32-bit word on every engine (NEMA RGBA8888: R,G,B,A; D/AVE ARGB8888: B,G,R,A). Results saturate at 255.
// MAC rounding differs per engine (gfx_rule()): coefficients are engine-native bytes, so the compiler emits one
// coefficient table per board.
//   GFX_RULE_NEMA:  term = (x * (c + 1)) >> 8           (Apollo4 Plus NEMA pico, blend CONSTCOLOR/ONE)
//   GFX_RULE_DAVE:  term = floor(x * c / 255)            (RA8P1 D/AVE 2D texop multiply, blend one/one)
//   acc = min(255, acc + term) per lane.
//   GFX_RULE_PPA:   ESP32-P4 PPA: no MAC / add / sat-sub (fixed source-over blend only); records fill, copy (BLEND
//                   bypass), lut (L8 + CLUT, BLEND bypass) and resample (SRM; 2:1 = (a+b+c+d+2)>>2). No
//                   1-byte destinations below chip rev 3.0; strides are implicit (stride == bw * fmt).
// Views: a gfx_buf_t describes a whole allocation (base, bw x bh pixels, byte stride, format) plus a rectangle
// (x, y, w, h) inside it. Ops act on the destination rectangle; a source view supplies its origin (x, y) and must
// cover w x h pixels. Make sub-views with gfx_view().
// Memory rules the generated code must respect (section 0): RGBA row strides are multiples of 8 bytes;
// one op never mixes TCM and engine SRAM between source and destination; engine-visible buffers carry GFX_GPU_MEM.
#ifndef GFX_HAL_H
#define GFX_HAL_H

#include <stdint.h>
#include <stddef.h>

#include "gfx_backend.h"       // per-backend: GFX_GPU_MEM / GFX_CPU_MEM placement, GFX_BACKEND_NAME

#ifdef __cplusplus
extern "C" {
#endif

enum { GFX_OK = 0, GFX_EINVAL = -1, GFX_ENOTSUP = -2, GFX_ENOMEM = -3, GFX_EHW = -4, GFX_ESTATE = -5 };

typedef enum { GFX_L8 = 1, GFX_RGB565 = 2, GFX_RGB888 = 3, GFX_RGBA8888 = 4 } gfx_fmt_t;   // value = bytes per pixel
                                    // (= lanes except RGB565); RGB888 / RGB565: ESP32-P4 PPA (RGB888 bytes B,G,R;
                                    // RGB565 little-endian B[4:0] G[10:5] R[15:11], LUT output)
typedef enum { GFX_MEM_GPU = 0, GFX_MEM_TCM = 1 } gfx_mem_t;       // engine SRAM (A4P SSRAM, RA8 SRAM) or TCM
typedef enum { GFX_RULE_NEMA = 0, GFX_RULE_DAVE = 1, GFX_RULE_PPA = 2,     // PPA: no MAC (gfx_mac ENOTSUP)
               GFX_RULE_DMA2D = 3 } gfx_rule_t;    // STM32N6 DMA2D: as PPA, lerp floor((a f + (255-a) b)/255) (gfx_d2d.h)
typedef enum { GFX_FILTER_NEAREST = 0, GFX_FILTER_BILINEAR = 1 } gfx_filter_t;

typedef struct {
    void    *base;          // start of the allocation
    uint32_t stride;        // bytes per row
    uint16_t bw, bh;        // allocation size in pixels
    uint8_t  fmt, mem;      // gfx_fmt_t, gfx_mem_t
    uint16_t x, y;          // view origin inside the allocation (0..65535, as bw / bh; M25: was int16_t,
                            // which wrapped views of stacked buffers taller than 32,767 rows)
    uint16_t w, h;          // view size
} gfx_buf_t;

static inline gfx_buf_t gfx_buf(void *base, int bw, int bh, int stride, int fmt, int mem)
{
    gfx_buf_t b;
    b.base = base; b.stride = (uint32_t)stride; b.bw = (uint16_t)bw; b.bh = (uint16_t)bh;
    b.fmt = (uint8_t)fmt; b.mem = (uint8_t)mem; b.x = 0; b.y = 0; b.w = (uint16_t)bw; b.h = (uint16_t)bh;
    return b;
}
// sub-rectangle of a view (coordinates relative to the view)
static inline gfx_buf_t gfx_view(const gfx_buf_t *b, int x, int y, int w, int h)
{
    gfx_buf_t v = *b;
    v.x = (uint16_t)(b->x + x); v.y = (uint16_t)(b->y + y); v.w = (uint16_t)w; v.h = (uint16_t)h;
    return v;
}
static inline uint8_t *gfx_px(const gfx_buf_t *b, int x, int y)       // address of view pixel (x, y)
{
    return (uint8_t *)b->base + (size_t)(b->y + y) * b->stride + (size_t)(b->x + x) * b->fmt;
}

// ---------------------------------------------------------------- engine, power
int        gfx_init(void);                 // once at boot; powers the engine on
gfx_rule_t gfx_rule(void);                 // MAC rounding rule of this engine
int        gfx_power_on(void);             // no-op if already on (never re-inits a powered NEMA)
int        gfx_power_gate(void);           // power the engine off; recorded lists stay valid
// a gate the backend skips by design (D/AVE gate level 0) returns GFX_ENOTSUP: generated code treats it as done
static inline int gfx_gate_ok(int e) { return e == GFX_ENOTSUP ? GFX_OK : e; }
// Engine surface limits: the largest allocation a backend binds for one op, in pixels. D/AVE binds the whole
// gfx_buf_t (framebuffer / texture, d2_point 1:11:4 coordinates) -> bw <= max_cols, bh <= max_rows; NEMA binds the
// view -> w <= max_cols, h <= max_rows. gfx_layers splits stacked conv buffers into row bands of at most max_rows.
int        gfx_max_rows(void);
int        gfx_max_cols(void);
// constant placement: gfx_reserve takes the backend's own heap buffers (before constants are placed);
// gfx_const_alloc returns n bytes (16-aligned) in mem 1 = internal RAM (RA8P1: DTCM) or 2 = PSRAM (RA8P1: SRAM), or
// NULL (the op stays in flash / MRAM).
// Generated gfxc_tables.c has weak defaults (no reserve; plain malloc) for backends without them.
int        gfx_reserve(void);
void      *gfx_const_alloc(size_t n, int mem);
int        gfx_powered(void);
// (gated plans, Apollo4 SSRAM): gfx_mem_power(groups) powers the engine memory now (0 off: its content is
// lost; 1 lower 1 MB; 2 both groups), the CPU's DAXI cache flushed and invalidated around it; gfx_mem_restore()
// rebuilds the runtime's own data in engine memory (identity palette) after a power-up. NEMA backend (gfx_nema.c);
// the host backend's gfx_mem_restore is a no-op.
void       gfx_mem_power(int groups);
void       gfx_mem_restore(void);
// Low-power states. List waits: GFX_WAIT_LEVEL(l) before gfx_cl_wait_wfi sets the CPU state while the
// engine runs (0 = WFI; deeper levels on backends that have them). Between frames: gfx_idle_enter(state) enters
// the state once (call it with interrupts masked after checking the wake condition; it returns after a wake);
// states a backend does not have fall back to WFI. GFX_IDLE_STATE is what the plan's accounting assumed.
#define GFX_IDLE_SLEEP 0
#define GFX_IDLE_DSLP  1
#define GFX_IDLE_SSTBY 2
int gfx_idle_enter(int state);
#ifndef GFX_WAIT_LEVEL
#define GFX_WAIT_LEVEL(l) ((void)0)
#endif
#ifndef GFX_GATE_LEVEL                      // depth of the next gfx_power_gate on backends with several (D/AVE); else
#define GFX_GATE_LEVEL(l) ((void)0)         // nothing (generated code emits it before every gate of such a board)
#endif

// ---------------------------------------------------------------- command lists (record once, replay per frame)
typedef struct gfx_cl gfx_cl_t;            // backend-defined; GFX_MAX_CL lists in a static pool
gfx_cl_t *gfx_cl_create(void);
void gfx_cl_release_all(void);             // free every list (and its engine memory): the pool starts empty again;
                                           // for images that run several plans in turn (call between plans)
int  gfx_cl_begin(gfx_cl_t *cl);           // (re)start recording; discards earlier content
int  gfx_cl_end(gfx_cl_t *cl);
int  gfx_cl_submit(gfx_cl_t *cl);          // make CPU writes visible, start; returns immediately
int  gfx_cl_wait(gfx_cl_t *cl);            // busy-wait, then make engine writes visible to the CPU; a list that
                                           // does not finish within the backend's bound: GFX_EHW (engine reset)
int  gfx_cl_wait_wfi(gfx_cl_t *cl);        // same, CPU in WFI (normal sleep) while the engine runs
static inline int gfx_cl_run(gfx_cl_t *cl) { int e = gfx_cl_submit(cl); return e ? e : gfx_cl_wait(cl); }
// Band schedules on backends whose list waits do the CPU's cache maintenance (STM32N6 GPU2D): split
// gfx_cl_submit / gfx_cl_wait so that maintenance overlaps the neighbouring list. gfx_cl_prep makes the list's CPU
// writes visible ahead of its submit (while another list runs; gfx_cl_submit then only starts it); gfx_cl_wait_held
// waits like gfx_cl_wait but holds the "engine writes -> CPU view" step until gfx_cl_post (call it before the CPU
// reads the list's outputs). Generated code calls them only for boards with BOARDS band_maint "overlap".
int  gfx_cl_prep(gfx_cl_t *cl);
int  gfx_cl_wait_held(gfx_cl_t *cl);
void gfx_cl_post(gfx_cl_t *cl);
int  gfx_barrier(void);                    // order dependent passes (a later op reads what an earlier op wrote);
                                           // backends that need it also insert it automatically

// ---------------------------------------------------------------- lookup tables (engine format, in GFX_GPU_MEM)
typedef struct { uint32_t pal[256]; } gfx_lut_t;
void gfx_lut_build(gfx_lut_t *lut, const uint8_t table[256]);     // out = table[in] in every lane
void gfx_lut_build4(gfx_lut_t *lut, const uint32_t table[256]);   // lane j = byte j of table[in]

// ---------------------------------------------------------------- ops (record into the open list)
int gfx_fill(const gfx_buf_t *d, uint32_t value);                                // d = value (per lane bytes)
int gfx_copy(const gfx_buf_t *d, const gfx_buf_t *s);                            // d = s; L8 -> RGBA8888 broadcasts
int gfx_lut(const gfx_buf_t *d, const gfx_buf_t *s, const gfx_lut_t *lut);       // s L8, d = lut[s]
int gfx_mac(const gfx_buf_t *d, const gfx_buf_t *s, uint32_t coef);              // d = min(255, d + term(s, c_lane))
int gfx_add(const gfx_buf_t *d, const gfx_buf_t *s);                             // d = min(255, d + s)
// d = max(0, a - b); max(a, b); min(a, b).  tmp: scratch of the same size; d, tmp, a, b pairwise distinct.
int gfx_satsub(const gfx_buf_t *d, const gfx_buf_t *a, const gfx_buf_t *b, const gfx_buf_t *tmp);
int gfx_max(const gfx_buf_t *d, const gfx_buf_t *a, const gfx_buf_t *b, const gfx_buf_t *tmp);
int gfx_min(const gfx_buf_t *d, const gfx_buf_t *a, const gfx_buf_t *b, const gfx_buf_t *tmp);
int gfx_resample(const gfx_buf_t *d, const gfx_buf_t *s, int filter);           // s rect -> d rect
// d(x, y) = s sampled at (u0 + x stepx, v0 + y stepy), 16.16 texel coordinates relative to the source view's
// origin (texel k spans [k, k + 1)): nearest = floor, clamped to the view's right / bottom edge; bilinear = taps
// floor(u), floor(u) + 1 with 8-bit weights (D/AVE rule). D/AVE and the host emulator (rule D/AVE) only;
// other backends return GFX_ENOTSUP (they use gfx_resample).
int gfx_resample_map(const gfx_buf_t *d, const gfx_buf_t *s, int filter, int32_t u0, int32_t v0, int32_t stepx,
                     int32_t stepy);
// d(x, y) = s(r*x + px, r*y + py): exact point-sampled decimation, any phase (s view covers r*w x r*h)
int gfx_decimate(const gfx_buf_t *d, const gfx_buf_t *s, int r, int px, int py);

// reference arithmetic of one MAC term (used by the host backend and by tests)
static inline int gfx_mac_term(gfx_rule_t r, int x, int c)
{
    return r == GFX_RULE_NEMA ? (x * (c + 1)) >> 8 : (x * c) / 255;
}

#ifdef __cplusplus
}
#endif
#endif
