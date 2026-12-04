// gfx_host.c - host emulation backend of gfx_hal.h: records the op stream and replays it in portable C, bit-exactly,
// with the MAC rule of the engine being simulated (gfx_host_set_rule). Used for simulation-first testing.
// Engine arithmetic modelled (sources):
//   NEMA MAC  (x*(c+1))>>8, sat add, max/min via complement recipes: section 0, (all pairs exact)
//   D/AVE MAC floor(x*c/255) = texop rule c1 + trunc0(x*(c2-c1)/255) with (c1,c2) = (0,c), invert 255-x
//, complement-add-complement sat-sub, I8+CLUT256 lookup.
//   NEMA 2:1 bilinear down-scale, decoded exactly (host/p7.py gpu_pool2): t=(7a+9b)>>4,
//   u=(7c+9d)>>4, out=(7t+9u)>>4 with a,b / c,d the left,right texels of rows 2y / 2y+1; other bilinear ratios are
//   not modelled (GFX_ENOTSUP). Nearest = floor((x+0.5)*sw/dw) at the pixel centre (rect_fit).
//   Decimation d(x,y) = s(r*x+px, r*y+py): exact on NEMA for any phase.
// Capability model: with GFX_RULE_DAVE the host refuses what the D/AVE backend cannot do (L8 destinations except
// gfx_lut, whose L8 destination is the A8 framebuffer = byte 3 of the CLUT entry; resample other than 2:1 bilinear), so code that passes on the host also records on the board.
// GFX_RULE_DMA2D (STM32N6 DMA2D) is the PPA model with the DMA2D's own rules (gfx_d2d.h): lerp
// floor((a f + (255-a) b) / 255), RGB565 in by bit replication / out by truncation, L8 copies broadcast,
// limits 16383 x 65535, the measured alignment / line-offset / memory rules (gfx_d2d_view_ok) instead of the
// PPA's stride == width rule, no resample. The host build of an N6 plan links this file twice: plain for the GPU2D
// primary, and with -include gfx_d2d_rename.h -DGFX_HOST_DEFAULT_RULE=GFX_RULE_DMA2D for the DMA2D unit.
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include "gfx_hal.h"
#include "gfx_ppa.h"
#include "gfx_d2d.h"
void gfx_gather_cpu(uint8_t *out, const uint8_t *in, int n, int step);   // gfx_layers.c

enum { OP_FILL, OP_COPY, OP_LUT, OP_MAC, OP_ADD, OP_SATSUB, OP_MAX, OP_MIN, OP_RESAMPLE, OP_DECIM, OP_BARRIER, OP_LERP,
       OP_RMAP };

typedef struct {
    uint8_t kind, filter, r, px, py;
    uint32_t v;                                 // fill value / MAC coefficient
    int32_t mu0, mv0, msx, msy;                 // OP_RMAP: 16.16 mapping (gfx_resample_map)
    const gfx_lut_t *lut;
    gfx_buf_t d, a, b, t;                       // a = src (or first operand), b = second operand, t = tmp
} op_t;

struct gfx_cl {
    op_t *ops;
    int n, cap, used, open;
    gfx_host_cl_ops_t rec;                      // recorded op classes (NEMA list-size model, gfx_host_cl_ops)
};

static struct gfx_cl pool[GFX_MAX_CL];
static int npool;
static gfx_cl_t *cur;
#ifndef GFX_HOST_DEFAULT_RULE
#define GFX_HOST_DEFAULT_RULE GFX_RULE_NEMA
#endif
static gfx_rule_t rule = GFX_HOST_DEFAULT_RULE;
#define D2D (rule == GFX_RULE_DMA2D)
static int powered;
static gfx_host_stats_t st;
static int defer;                               // 1: lists execute at wait (latest legal time), not at submit
static gfx_cl_t *pending[GFX_MAX_CL];
static int npending;
// NEMA recording-state cache (as runtime/nema/gfx_nema.c bind_dst): an op re-binds the destination only when the
// destination view differs from the previous op's in the same list -> "full" vs "lean" ops (list bytes)
static uintptr_t cd_addr;
static uint32_t cd_w, cd_h, cd_stride, cd_fmt;

void gfx_host_set_rule(int r) { rule = r == GFX_RULE_DAVE ? GFX_RULE_DAVE : r == GFX_RULE_PPA ? GFX_RULE_PPA :
                                       r == GFX_RULE_DMA2D ? GFX_RULE_DMA2D : GFX_RULE_NEMA; }
const gfx_host_stats_t *gfx_host_stats(void) { return &st; }
void gfx_host_reset_stats(void) { memset(&st, 0, sizeof st); }
void gfx_host_set_defer(int on) { defer = on != 0; }
int gfx_host_ncl(void) { return npool; }
const gfx_host_cl_ops_t *gfx_host_cl_ops(int i) { return i >= 0 && i < npool ? &pool[i].rec : NULL; }

int gfx_init(void) { return gfx_power_on(); }
void gfx_mem_power(int groups) { (void)groups; }   // the host driver's gfxc_mem_set emulates the power loss
void gfx_mem_restore(void) { }                      // no runtime data in engine memory on the host
gfx_rule_t gfx_rule(void) { return rule; }
int gfx_power_on(void) { if (!powered) { powered = 1; st.power_on++; } return GFX_OK; }
static int gate_level = 1;                  // GFX_GATE_LEVEL (D/AVE-style depth per gate): 0 = this gate is skipped
void gfx_gate_level(int level) { gate_level = level; }
int gfx_power_gate(void) { if (!gate_level) return GFX_ENOTSUP; if (powered) { powered = 0; st.power_gate++; } return GFX_OK; }
int gfx_powered(void) { return powered; }
static int wait_level;                     // GFX_WAIT_LEVEL (D/AVE list-wait state): no effect on results here
void gfx_wait_level(int level) { wait_level = level; (void)wait_level; }
int gfx_idle_enter(int state) { (void)state; return GFX_OK; }   // host: nothing to sleep

gfx_cl_t *gfx_cl_create(void)
{
    if (npool >= GFX_MAX_CL) return NULL;
    gfx_cl_t *c = &pool[npool++];
    memset(c, 0, sizeof *c);
    c->used = 1;
    return c;
}

void gfx_cl_release_all(void)
{
    npending = 0;
    for (int i = 0; i < npool; i++) { free(pool[i].ops); memset(&pool[i], 0, sizeof pool[i]); }
    npool = 0;
    cur = NULL;
}

int gfx_cl_begin(gfx_cl_t *cl)
{
    if (!cl || cur) return GFX_ESTATE;
    cl->n = 0; cl->open = 1; cur = cl;
    memset(&cl->rec, 0, sizeof cl->rec);
    cd_addr = 0;
    return GFX_OK;
}

// NemaGFX list heap model (gfxc.codegen.alloc.nema_heap, from lib_nema_apollo4p_nemagfx.a): every list is
// 1 KB chunks of 1008 recorded bytes (16 B jump), each a tsi_malloc block (16 B header, 16 B rounding) plus a 40 B
// list struct per extension chunk; the pool takes 32 B and the ring buffer one 1 KB block. Recorded bytes per op
// class come from the cost table (gfx_host_set_heap); with a limit set and the NEMA rule, a list whose recording
// takes the heap past the limit fails at gfx_cl_end with GFX_ENOMEM, as the board's VMEM would.
static uint32_t heap_limit, op_bytes[5];
static inline uint32_t tsi_block(uint32_t n) { return 16u + (n < 16u ? 16u : (n + 15u) / 16u * 16u); }
static uint32_t list_heap(const gfx_host_cl_ops_t *r)
{
    uint64_t b = (uint64_t)r->fill * op_bytes[0] + (uint64_t)r->mac_full * op_bytes[1] + (uint64_t)r->mac_lean * op_bytes[2]
               + (uint64_t)r->lut * op_bytes[3] + (uint64_t)r->other * op_bytes[4];
    uint64_t chunks = b ? (b + 1007u) / 1008u : 1u;
    return (uint32_t)(chunks * tsi_block(1024) + (chunks - 1) * tsi_block(40));
}
void gfx_host_set_heap(uint32_t limit, const uint32_t per_op[5])
{
    heap_limit = limit;
    for (int i = 0; i < 5; i++) op_bytes[i] = per_op ? per_op[i] : 0;
}
uint32_t gfx_host_heap_used(void)
{
    uint64_t h = 32u + tsi_block(1024);
    for (int i = 0; i < npool; i++) h += list_heap(&pool[i].rec);
    return (uint32_t)h;
}

int gfx_cl_end(gfx_cl_t *cl)
{
    if (!cl || cur != cl) return GFX_ESTATE;
    cl->open = 0; cur = NULL;
    if (heap_limit && rule == GFX_RULE_NEMA && gfx_host_heap_used() > heap_limit) return GFX_ENOMEM;
    return GFX_OK;
}

static int push(const op_t *o)
{
    if (!cur) return GFX_ESTATE;
    if (cur->n == cur->cap) {
        int cap = cur->cap ? cur->cap * 2 : 64;
        op_t *p = (op_t *)realloc(cur->ops, (size_t)cap * sizeof *p);
        if (!p) return GFX_ENOMEM;
        cur->ops = p; cur->cap = cap;
    }
    cur->ops[cur->n++] = *o;
    st.ops_recorded++;
    if (o->kind != OP_BARRIER) {
        const gfx_buf_t *d = &o->d;
        uintptr_t a = (uintptr_t)gfx_px(d, 0, 0);
        int full = a != cd_addr || d->w != cd_w || d->h != cd_h || d->stride != cd_stride || (uint32_t)d->fmt != cd_fmt;
        cd_addr = a; cd_w = d->w; cd_h = d->h; cd_stride = d->stride; cd_fmt = d->fmt;
        gfx_host_cl_ops_t *r = &cur->rec;
        switch (o->kind) {
        case OP_FILL: r->fill++; break;
        case OP_MAC: if (full) r->mac_full++; else r->mac_lean++; break;
        case OP_LUT: r->lut++; break;
        default: r->other++; break;
        }
    }
    return GFX_OK;
}

// ---------------------------------------------------------------- validation
// Engine surface limits per rule, as the board backends enforce them: NEMA binds each op's view (gfx_nema.c,
// 2048 x 2048, board-measured); D/AVE binds the allocation, from the view's first row when it is taller than 1024 rows
// (gfx_dave.c surf: views <= 1024 rows, x + w and the allocation width <= 2048); PPA 2D-DMA fields are 14 bit
// (gfx_ppa.c view_ok: allocations <= 16383 x 16383); DMA2D 16383 px per line, 65535 lines (allocation width
// and view, gfx_d2d_view_ok).
int gfx_max_rows(void) { return D2D ? GFX_D2D_MAX_H : rule == GFX_RULE_PPA ? 16383 : rule == GFX_RULE_NEMA ? 2048 : 1024; }
int gfx_max_cols(void) { return D2D ? GFX_D2D_MAX_W : rule == GFX_RULE_PPA ? 16383 : 2048; }
static int lim_ok(const gfx_buf_t *b, int w, int h)
{
    int R = gfx_max_rows(), C = gfx_max_cols();
    if (w > C || h > R) return 0;
    if (rule == GFX_RULE_DAVE) return b->x + w <= C && b->bw <= C;
    if (rule == GFX_RULE_PPA || D2D) return b->bw <= C && b->bh <= R;
    return 1;
}
static int dave565_src;                     // set while gfx_copy validates a D/AVE RGB565 -> ARGB8888 copy
static int in_alloc(const gfx_buf_t *b, int w, int h)
{
    return b && b->base && (b->fmt == GFX_L8 || b->fmt == GFX_RGBA8888 ||       // RGB888 / RGB565: PPA, and NEMA
                            ((b->fmt == GFX_RGB888 || b->fmt == GFX_RGB565) && rule != GFX_RULE_DAVE) ||
                            (b->fmt == GFX_RGB565 && dave565_src)) &&
           b->x + w <= b->bw && b->y + h <= b->bh && b->stride >= (uint32_t)b->bw * b->fmt && lim_ok(b, w, h);
}
static int lut_l8_dst;                      // set while gfx_lut validates: D/AVE takes L8 (A8) destinations there only
static int dst_ok(const gfx_buf_t *d)
{
    if (!in_alloc(d, d ? d->w : 0, d ? d->h : 0)) return GFX_EINVAL;
    if (d->fmt == GFX_RGBA8888 && (d->stride & 7) && rule != GFX_RULE_PPA && !D2D) return GFX_EINVAL;   // NEMA hangs on such strides
    // D/AVE A8 destinations: gfx_lut, the L8 copy and gfx_resample_map
    if (rule == GFX_RULE_DAVE && d->fmt != GFX_RGBA8888 && !(lut_l8_dst && d->fmt == GFX_L8)) return GFX_ENOTSUP;
    if (rule == GFX_RULE_PPA && d->fmt == GFX_L8) return GFX_ENOTSUP;        // GRAY8 output needs rev >= 3.0
    if (rule == GFX_RULE_PPA && d->stride != (uint32_t)d->bw * d->fmt) return GFX_EINVAL;   // 2D-DMA: stride = HA*pbyte
    if (D2D) {                                  // no 1-byte output; alignment / offset / memory
        if (d->fmt == GFX_L8) return GFX_ENOTSUP;
        return gfx_d2d_view_ok(d, d->w, d->h);
    }
    return GFX_OK;
}
static int src_ok(const gfx_buf_t *d, const gfx_buf_t *s)
{
    if (!in_alloc(s, d->w, d->h)) return GFX_EINVAL;
    if (s->mem != d->mem) return GFX_EINVAL;    // never mix TCM and engine SRAM within one op
    if (rule == GFX_RULE_PPA && s->stride != (uint32_t)s->bw * s->fmt) return GFX_EINVAL;
    if (D2D) return gfx_d2d_view_ok(s, d->w, d->h);
    return GFX_OK;
}

// ---------------------------------------------------------------- recording
int gfx_fill(const gfx_buf_t *d, uint32_t value)
{
    int e = dst_ok(d); if (e) return e;
    op_t o = {0}; o.kind = OP_FILL; o.d = *d; o.v = value;
    return push(&o);
}

static int rec2(int kind, const gfx_buf_t *d, const gfx_buf_t *s, uint32_t v, const gfx_lut_t *lut, int same_fmt)
{
    int e = dst_ok(d); if (e) return e;
    e = src_ok(d, s); if (e) return e;
    if (same_fmt && s->fmt != d->fmt) return GFX_EINVAL;
    op_t o = {0}; o.kind = (uint8_t)kind; o.d = *d; o.a = *s; o.v = v; o.lut = lut;
    return push(&o);
}

// DMA2D only: RGB565 -> RGB888 / RGBA8888 PFC copy with the output red / blue swap (OPFCCR.RBS): lanes R and
// B exchanged after the bit-replicating expansion, so an RGB888 destination holds bytes R, G, B (gfx_d2d.h)
int gfx_copy_rb(const gfx_buf_t *d, const gfx_buf_t *s)
{
    if (!D2D) return GFX_ENOTSUP;
    if (!d || !s) return GFX_EINVAL;
    if (s->fmt != GFX_RGB565 || (d->fmt != GFX_RGB888 && d->fmt != GFX_RGBA8888)) return GFX_ENOTSUP;
    int e = dst_ok(d); if (e) return e;
    if ((e = src_ok(d, s))) return e;
    if (!gfx_d2d_overlap_ok(d, s, d->w, d->h)) return GFX_EINVAL;
    return rec2(OP_COPY, d, s, 1, NULL, 0);     // v = 1: red / blue swap
}

int gfx_copy(const gfx_buf_t *d, const gfx_buf_t *s)
{
    if (rule == GFX_RULE_DAVE && s && d && s->fmt == GFX_L8 && d->fmt == GFX_L8) {   // I8 -> A8
        lut_l8_dst = 1;
        int e = rec2(OP_COPY, d, s, 0, NULL, 1);
        lut_l8_dst = 0;
        return e;
    }
    if (rule == GFX_RULE_DAVE && s && d && s->fmt == GFX_RGB565) {   // RGB565 texture -> ARGB8888
        if (d->fmt != GFX_RGBA8888) return GFX_ENOTSUP;
        dave565_src = 1;
        int e = rec2(OP_COPY, d, s, 0, NULL, 0);
        dave565_src = 0;
        return e;
    }
    // NEMA format conversions: RGB24 / RGBA8888 / RGB565 -> L8 ((2R+5G+B)>>3), RGB565 ->
    // RGB24 / RGBA8888 (bit replication, A = 255), RGB24 <-> RGBA8888 (alpha 255 in, dropped out)
    if (D2D) {                                  // M2M / M2M_PFC (any non-L8 pair; L8 broadcasts through a CLUT)
        int e = dst_ok(d); if (e) return e;
        if (!s || (e = src_ok(d, s))) return e ? e : GFX_EINVAL;
        if (!gfx_d2d_overlap_ok(d, s, d->w, d->h)) return GFX_EINVAL;   // overlap only in place (gfx_d2d.h)
        return rec2(OP_COPY, d, s, 0, NULL, 0);
    }
    int nema_cvt = rule == GFX_RULE_NEMA && s && d && s->fmt != GFX_L8 && d->fmt != GFX_RGB565;
    if (s && d && s->fmt != d->fmt && !(s->fmt == GFX_L8 && d->fmt != GFX_L8) && !nema_cvt &&
        !(rule == GFX_RULE_PPA && s->fmt != GFX_L8 && d->fmt != GFX_L8)) return GFX_EINVAL;
    return rec2(OP_COPY, d, s, 0, NULL, 0);
}
int gfx_ppa_lerp(const gfx_buf_t *d, const gfx_buf_t *bg, const gfx_buf_t *fg, uint8_t alpha)
{
    if (rule != GFX_RULE_PPA && !D2D) return GFX_ENOTSUP;
    int e = dst_ok(d); if (e) return e;
    if ((e = src_ok(d, bg)) || (e = src_ok(d, fg))) return e;
    if (bg->fmt == GFX_L8 || fg->fmt == GFX_L8) return GFX_ENOTSUP;
    if (D2D) {                                  // M2M_BLEND on RGB888 / ARGB8888 layers; d may alias bg or fg
        if (d->fmt == GFX_RGB565 || bg->fmt == GFX_RGB565 || fg->fmt == GFX_RGB565) return GFX_ENOTSUP;
        if (!gfx_d2d_overlap_ok(d, bg, d->w, d->h) || !gfx_d2d_overlap_ok(d, fg, d->w, d->h)) return GFX_EINVAL;
    }
    op_t o = {0}; o.kind = OP_LERP; o.d = *d; o.a = *bg; o.b = *fg; o.v = alpha;
    return push(&o);
}
int gfx_lut(const gfx_buf_t *d, const gfx_buf_t *s, const gfx_lut_t *lut)
{
    if (!s || s->fmt != GFX_L8 || !lut) return GFX_EINVAL;
    if (D2D) {                                  // M2M_PFC L8 + CLUT; CLUT address 4-byte aligned
        int e = dst_ok(d); if (e) return e;
        if ((e = src_ok(d, s))) return e;
        if (((uintptr_t)lut & 3) || !gfx_d2d_overlap_ok(d, s, d->w, d->h)) return GFX_EINVAL;
    }
    lut_l8_dst = 1;                         // D/AVE: L8 destination = A8 framebuffer (gfx_dave.c)
    int e = rec2(OP_LUT, d, s, 0, lut, 0);
    lut_l8_dst = 0;
    return e;
}
// host twin of the ESP32-P4 byte-output LUT unpack (gfx_ppa.c: PIE esp.vunzip.8 where aligned)
void gfx_ppa_lut_unpack(uint8_t *out, const uint8_t *px, int n) { gfx_gather_cpu(out, px, n, 2); }
int gfx_mac(const gfx_buf_t *d, const gfx_buf_t *s, uint32_t coef)
{
    if (rule == GFX_RULE_PPA || D2D) return GFX_ENOTSUP;
    if (!d || d->fmt != GFX_RGBA8888) return GFX_ENOTSUP;     // MAC is characterised on 4-lane formats only
    return rec2(OP_MAC, d, s, coef, NULL, 1);
}
int gfx_add(const gfx_buf_t *d, const gfx_buf_t *s) { return rule == GFX_RULE_PPA || D2D ? GFX_ENOTSUP : rec2(OP_ADD, d, s, 0, NULL, 1); }

static int rec3(int kind, const gfx_buf_t *d, const gfx_buf_t *a, const gfx_buf_t *b, const gfx_buf_t *t)
{
    if (rule == GFX_RULE_PPA || D2D) return GFX_ENOTSUP;
    int e = dst_ok(d); if (e) return e;
    if ((e = src_ok(d, a)) || (e = src_ok(d, b))) return e;
    if (!t || (e = dst_ok(t))) return e ? e : GFX_EINVAL;
    if (a->fmt != d->fmt || b->fmt != d->fmt || t->fmt != d->fmt || t->w < d->w || t->h < d->h) return GFX_EINVAL;
    const uint8_t *pd = gfx_px(d, 0, 0), *pa = gfx_px(a, 0, 0), *pb = gfx_px(b, 0, 0), *pt = gfx_px(t, 0, 0);
    if (pd == pt || pd == pa || pd == pb || pt == pa || pt == pb)
        return GFX_EINVAL;                        // d, tmp, a, b must be distinct (engine recipes need it)
    op_t o = {0}; o.kind = (uint8_t)kind; o.d = *d; o.a = *a; o.b = *b; o.t = *t;
    return push(&o);
}
int gfx_satsub(const gfx_buf_t *d, const gfx_buf_t *a, const gfx_buf_t *b, const gfx_buf_t *t) { return rec3(OP_SATSUB, d, a, b, t); }
int gfx_max(const gfx_buf_t *d, const gfx_buf_t *a, const gfx_buf_t *b, const gfx_buf_t *t) { return rec3(OP_MAX, d, a, b, t); }
int gfx_min(const gfx_buf_t *d, const gfx_buf_t *a, const gfx_buf_t *b, const gfx_buf_t *t) { return rec3(OP_MIN, d, a, b, t); }

int gfx_resample(const gfx_buf_t *d, const gfx_buf_t *s, int filter)
{
    if (D2D) return GFX_ENOTSUP;                  // the DMA2D does not scale
    if (rule == GFX_RULE_DAVE && filter != GFX_FILTER_BILINEAR) return GFX_ENOTSUP;   // D/AVE: 2:1 bilinear only
    int e = dst_ok(d); if (e) return e;
    if (!in_alloc(s, s ? s->w : 0, s ? s->h : 0) || s->mem != d->mem || s->fmt != d->fmt) return GFX_EINVAL;
    if (rule == GFX_RULE_PPA) {                   // PPA SRM: any s16/16 scale whose output is whole pixels (gfx_ppa.c),
        if (filter != GFX_FILTER_BILINEAR || d->fmt == GFX_L8 || s->stride != (uint32_t)s->bw * s->fmt ||
            (16 * d->w) % s->w || (16 * d->h) % s->h || 16 * d->w < s->w || 16 * d->h < s->h) return GFX_ENOTSUP;
    } else if (filter == GFX_FILTER_BILINEAR && rule == GFX_RULE_DAVE && !(s->w == 2 * d->w && s->h == 2 * d->h))
        return GFX_ENOTSUP;                       // D/AVE gfx_resample: 2:1 (other ratios: gfx_resample_map)
    op_t o = {0}; o.kind = OP_RESAMPLE; o.d = *d; o.a = *s; o.filter = (uint8_t)filter;
    return push(&o);
}

// the D/AVE 16.16 mapped resample (point, bilinear); RGBA8888 or L8 (A8) pairs; the source
// view must start at column 0 (the engine clamps at the allocation's left edge, this model at the view's)
int gfx_resample_map(const gfx_buf_t *d, const gfx_buf_t *s, int filter, int32_t u0, int32_t v0, int32_t stepx,
                     int32_t stepy)
{
    if (rule != GFX_RULE_DAVE) return GFX_ENOTSUP;
    if ((filter != GFX_FILTER_NEAREST && filter != GFX_FILTER_BILINEAR) || stepx <= 0 || stepy <= 0 || !s || !d ||
        s->x != 0 || s->fmt != d->fmt) return GFX_EINVAL;
    if (((stepy | v0) & 0xFFFF) && s->stride / s->fmt >= 2048) return GFX_ENOTSUP;   // pitch mod 2048
    lut_l8_dst = d->fmt == GFX_L8;
    int e = dst_ok(d);
    lut_l8_dst = 0;
    if (e) return e;
    if (!in_alloc(s, s->w, s->h) || s->mem != d->mem) return GFX_EINVAL;
    op_t o = {0}; o.kind = OP_RMAP; o.d = *d; o.a = *s; o.filter = (uint8_t)filter;
    o.mu0 = u0; o.mv0 = v0; o.msx = stepx; o.msy = stepy;
    return push(&o);
}

int gfx_decimate(const gfx_buf_t *d, const gfx_buf_t *s, int r, int px, int py)
{
    if (rule == GFX_RULE_PPA || D2D) return GFX_ENOTSUP;
    int e = dst_ok(d); if (e) return e;
    if ((r != 2 && r != 4) || px < 0 || py < 0 || px >= r || py >= r) return GFX_EINVAL;
    if (!in_alloc(s, r * d->w, r * d->h) || s->mem != d->mem || s->fmt != d->fmt) return GFX_EINVAL;
    op_t o = {0}; o.kind = OP_DECIM; o.d = *d; o.a = *s; o.r = (uint8_t)r; o.px = (uint8_t)px; o.py = (uint8_t)py;
    return push(&o);
}

int gfx_barrier(void) { op_t o = {0}; o.kind = OP_BARRIER; return push(&o); }

void gfx_lut_build(gfx_lut_t *lut, const uint8_t table[256])
{
    for (int i = 0; i < 256; i++) lut->pal[i] = 0x01010101u * table[i];
}
void gfx_lut_build4(gfx_lut_t *lut, const uint32_t table[256])
{
    for (int i = 0; i < 256; i++) lut->pal[i] = table[i];
}

// ---------------------------------------------------------------- execution
static inline int sat(int v) { return v > 255 ? 255 : v; }

// PPA blend (gfx_ppa_lerp), opaque background, fg alpha a: the engine's exact rule (gfxc.rules.ppa_srcover
// equal to the measured out[a][b][f] table on every entry). Sign-magnitude lerp with D = 65280 + a (65536 Aout for
// Ab = 255/256, Af = a/256): |out - b| = floor(256 a x / D) + (floor(2 a (256 - a) x / D) & 1), x = |f - b|; a = 255 -> f.
static inline int ppa_lerp(int a, int b, int f)
{
    if (a >= 255) return f;
    int x = f >= b ? f - b : b - f;
    int32_t D = 65280 + a;
    int m = (int)((256 * a * x) / D + (((2 * a * (256 - a) * x) / D) & 1));
    return f >= b ? b + m : b - m;
}
// DMA2D blend, opaque background, fg alpha a (0 / 16,777,216 per lane): floor((a f + (255-a) b)/255)
static inline int d2d_lerp(int a, int b, int f) { return (a * f + (255 - a) * b) / 255; }
static inline int ssub(int a, int b) { return a > b ? a - b : 0; }

// PPA SRM taps along one axis at scale s16/16 (gfxc.rules.ppa_srm_coords): centre phase
// p = ((2j+1) 16 - s16) / (2 s16), p < 0 -> 0, 8-bit weight f = floor(frac(p) 256), clamp at the last texel
static void srm_tap(int j, int n_in, int s16, int *i0, int *i1, int *f)
{
    int64_t num = (int64_t)(2 * j + 1) * 16 - s16, den = 2 * (int64_t)s16;
    if (num < 0) num = 0;
    int64_t a = num / den;
    int ff = (int)(((num - a * den) * 256) / den);
    if (a >= n_in - 1) { a = n_in - 1; ff = 0; }
    *i0 = (int)a; *i1 = a + 1 < n_in ? (int)a + 1 : n_in - 1; *f = ff;
}

// NEMA bilinear rect_fit taps along one axis (gfxc.rules.nema_bl_axis): u = (k + 1/2) S / N - 1/2,
// f4 = floor(16 frac u), weight of the second tap w = f4 + (f4 >> 3), taps clamped
static void nema_bl_tap(int k, int S, int N, int *a, int *b, int *w)
{
    int64_t num = (int64_t)(2 * k + 1) * S - N, den = 2 * (int64_t)N;
    int64_t i0 = num >= 0 ? num / den : -((-num + den - 1) / den);       // floor
    int f4 = (int)(((num - i0 * den) * 16) / den);
    *w = f4 + (f4 >> 3);
    *a = i0 < 0 ? 0 : i0 > S - 1 ? S - 1 : (int)i0;
    *b = i0 + 1 < 0 ? 0 : i0 + 1 > S - 1 ? S - 1 : (int)i0 + 1;
}
// NEMA pixel codecs: source pixel x of format f -> (R, G, B, A); RGB565 bit-replicated, RGB24
// byte 0 = R; destination of L bytes: L8 = (2R+5G+B)>>3, RGB24 drops alpha, RGBA8888 as is
static void nema_decode(const uint8_t *p, int f, int x, uint8_t c[4])
{
    if (f == GFX_RGB565) {
        int v = p[2 * x] | p[2 * x + 1] << 8, r = v >> 11, g = (v >> 5) & 63, b = v & 31;
        c[0] = (uint8_t)(r << 3 | r >> 2); c[1] = (uint8_t)(g << 2 | g >> 4); c[2] = (uint8_t)(b << 3 | b >> 2); c[3] = 255;
    } else if (f == GFX_RGB888) {
        c[0] = p[3 * x]; c[1] = p[3 * x + 1]; c[2] = p[3 * x + 2]; c[3] = 255;
    } else {
        c[0] = p[4 * x]; c[1] = p[4 * x + 1]; c[2] = p[4 * x + 2]; c[3] = p[4 * x + 3];
    }
}
static void nema_encode(uint8_t *p, int L, int x, const uint8_t c[4])
{
    if (L == 1) p[x] = (uint8_t)((2 * c[0] + 5 * c[1] + c[2]) >> 3);
    else for (int j = 0; j < L; j++) p[L * x + j] = c[j];
}

static void exec_op(const op_t *o)
{
    const gfx_buf_t *d = &o->d;
    int w = d->w, h = d->h, L = d->fmt;
    st.px_written += (unsigned long)w * h;
    for (int y = 0; y < h; y++) {
        uint8_t *dp = gfx_px(d, 0, y);
        const uint8_t *ap = o->a.base ? gfx_px(&o->a, 0, y) : NULL;
        const uint8_t *bp = o->b.base ? gfx_px(&o->b, 0, y) : NULL;
        switch (o->kind) {
        case OP_FILL:
            for (int x = 0; x < w; x++)
                for (int j = 0; j < L; j++) dp[x * L + j] = (uint8_t)(o->v >> (8 * j));
            break;
        case OP_COPY:
            if (rule == GFX_RULE_NEMA && o->a.fmt != L && o->a.fmt != GFX_L8) {   // NEMA conversion
                for (int x = 0; x < w; x++) {
                    uint8_t c[4];
                    nema_decode(ap, o->a.fmt, x, c);
                    nema_encode(dp, L, x, c);
                }
                break;
            }
            if (rule == GFX_RULE_DAVE && o->a.fmt == GFX_RGB565) {   // D/AVE: bytes B, G, R, A = expanded B
                for (int x = 0; x < w; x++) {
                    int v = ap[2 * x] | ap[2 * x + 1] << 8, r = v >> 11, g = (v >> 5) & 63, b = v & 31;
                    uint8_t b8 = (uint8_t)(b << 3 | b >> 2);
                    dp[4 * x] = b8; dp[4 * x + 1] = (uint8_t)(g << 2 | g >> 4); dp[4 * x + 2] = (uint8_t)(r << 3 | r >> 2);
                    dp[4 * x + 3] = b8;
                }
                break;
            }
            if (D2D && o->a.fmt != L && o->a.fmt != GFX_L8 && (o->a.fmt == GFX_RGB565 || L == GFX_RGB565)) {
                for (int x = 0; x < w; x++) {          // DMA2D PFC via ARGB8888 lanes B, G, R, A
                    uint8_t c[4];
                    if (o->a.fmt == GFX_RGB565) {      // bit replication, alpha 255
                        int v = ap[2 * x] | ap[2 * x + 1] << 8, r = v >> 11, g = (v >> 5) & 63, b = v & 31;
                        c[0] = (uint8_t)(b << 3 | b >> 2); c[1] = (uint8_t)(g << 2 | g >> 4); c[2] = (uint8_t)(r << 3 | r >> 2);
                        c[3] = 255;
                    } else {
                        c[0] = ap[o->a.fmt * x]; c[1] = ap[o->a.fmt * x + 1]; c[2] = ap[o->a.fmt * x + 2];
                        c[3] = o->a.fmt == GFX_RGBA8888 ? ap[4 * x + 3] : 255;
                    }
                    if (o->v) { uint8_t t = c[0]; c[0] = c[2]; c[2] = t; }   // gfx_copy_rb: OPFCCR.RBS
                    if (L == GFX_RGB565) {             // truncation
                        int q = (c[2] >> 3) << 11 | (c[1] >> 2) << 5 | c[0] >> 3;
                        dp[2 * x] = (uint8_t)q; dp[2 * x + 1] = (uint8_t)(q >> 8);
                    } else for (int j = 0; j < L; j++) dp[L * x + j] = c[j];
                }
                break;
            }
            if (o->a.fmt == L) memmove(dp, ap, (size_t)w * L);
            else if (o->a.fmt == GFX_L8) for (int x = 0; x < w; x++) for (int j = 0; j < L; j++) dp[L * x + j] = ap[x];
            else for (int x = 0; x < w; x++)            // PPA RGB888 <-> ARGB8888: alpha 255 in, dropped out
                for (int j = 0; j < L; j++) dp[L * x + j] = j < 3 ? ap[o->a.fmt * x + j] : 255;
            break;
        case OP_LUT:
            if (L == 1 && rule == GFX_RULE_DAVE) {      // A8 framebuffer: the CLUT entry's alpha lane
                for (int x = 0; x < w; x++) dp[x] = (uint8_t)(o->lut->pal[ap[x]] >> 24);
                break;
            }
            if (d->fmt == GFX_RGB565) {                 // PPA blend output ARGB8888 -> RGB565 truncates
                for (int x = 0; x < w; x++) {
                    uint32_t v = o->lut->pal[ap[x]];
                    uint32_t q = (v >> 19 & 31) << 11 | (v >> 10 & 63) << 5 | (v >> 3 & 31);
                    dp[2 * x] = (uint8_t)q; dp[2 * x + 1] = (uint8_t)(q >> 8);
                }
                break;
            }
            for (int x = 0; x < w; x++) {
                uint32_t v = o->lut->pal[ap[x]];
                for (int j = 0; j < L; j++) dp[x * L + j] = (uint8_t)(v >> (8 * j));
            }
            break;
        case OP_MAC:
            for (int x = 0; x < w; x++)
                for (int j = 0; j < 4; j++)
                    dp[4 * x + j] = (uint8_t)sat(dp[4 * x + j] + gfx_mac_term(rule, ap[4 * x + j], (o->v >> (8 * j)) & 255));
            break;
        case OP_ADD:
            for (int i = 0; i < w * L; i++) dp[i] = (uint8_t)sat(dp[i] + ap[i]);
            break;
        case OP_LERP: {                                           // opaque bg, fixed fg alpha (lanes B, G, R)
            int La = o->a.fmt, Lb = o->b.fmt;
            for (int x = 0; x < w; x++)
                for (int j = 0; j < L; j++)
                    dp[L * x + j] = (uint8_t)(j < 3 ? (D2D ? d2d_lerp((int)o->v, ap[La * x + j], bp[Lb * x + j])
                                                          : ppa_lerp((int)o->v, ap[La * x + j], bp[Lb * x + j])) : 255);
            break;
        }
        case OP_SATSUB: case OP_MAX: case OP_MIN: {
            uint8_t *tp = gfx_px(&o->t, 0, y);
            for (int i = 0; i < w * L; i++) {
                int a = ap[i], b = bp[i], s = ssub(a, b);
                tp[i] = (uint8_t)s;                                   // tmp holds a (-) b afterwards (undefined in the API)
                dp[i] = (uint8_t)(o->kind == OP_SATSUB ? s : o->kind == OP_MAX ? sat(b + s) : ssub(a, s));
            }
            break;
        }
        case OP_RESAMPLE: {
            const gfx_buf_t *s = &o->a;
            if (o->filter == GFX_FILTER_BILINEAR && rule == GFX_RULE_PPA) {   // PPA SRM at scale s16/16 (
                int sx16 = 16 * w / s->w, sy16 = 16 * h / s->h;               //; 0.5 = box2_rnd)
                int y0, y1, fy;
                srm_tap(y, s->h, sy16, &y0, &y1, &fy);
                const uint8_t *r0 = gfx_px(s, 0, y0), *r1 = gfx_px(s, 0, y1);
                for (int x = 0; x < w; x++) {
                    int x0, x1, fx;
                    srm_tap(x, s->w, sx16, &x0, &x1, &fx);
                    for (int j = 0; j < L; j++) {
                        int64_t t = (((int64_t)r0[x0 * L + j] * (256 - fx) * (256 - fy)) >> 4) +
                                    (((int64_t)r0[x1 * L + j] * fx * (256 - fy)) >> 4) +
                                    (((int64_t)r1[x0 * L + j] * (256 - fx) * fy) >> 4) +
                                    (((int64_t)r1[x1 * L + j] * fx * fy) >> 4);
                        dp[x * L + j] = (uint8_t)((t + 2048) >> 12);
                    }
                }
            } else if (o->filter == GFX_FILTER_BILINEAR && rule == GFX_RULE_DAVE) {   // D/AVE 2:1: floor mean per axis
                const uint8_t *r0 = gfx_px(s, 0, 2 * y), *r1 = gfx_px(s, 0, 2 * y + 1);   //, u first
                for (int x = 0; x < w; x++)
                    for (int j = 0; j < L; j++) {
                        int t = (r0[2 * x * L + j] + r0[(2 * x + 1) * L + j]) >> 1;
                        int u = (r1[2 * x * L + j] + r1[(2 * x + 1) * L + j]) >> 1;
                        dp[x * L + j] = (uint8_t)((t + u) >> 1);
                    }
            } else if (o->filter == GFX_FILTER_BILINEAR) {        // NEMA bilinear rect_fit, any ratio (
                int y0, y1, wy;                                   // 2:1 = (7a+9b)>>4 per axis)
                nema_bl_tap(y, s->h, h, &y0, &y1, &wy);
                const uint8_t *r0 = gfx_px(s, 0, y0), *r1 = gfx_px(s, 0, y1);
                for (int x = 0; x < w; x++) {
                    int x0, x1, wx;
                    nema_bl_tap(x, s->w, w, &x0, &x1, &wx);
                    for (int j = 0; j < L; j++) {
                        int t = (r0[x0 * L + j] * (16 - wx) + r0[x1 * L + j] * wx) >> 4;
                        int u = (r1[x0 * L + j] * (16 - wx) + r1[x1 * L + j] * wx) >> 4;
                        dp[x * L + j] = (uint8_t)((t * (16 - wy) + u * wy) >> 4);
                    }
                }
            } else {
                int sy = (int)(((2 * y + 1) * (long)s->h) / (2 * h));
                const uint8_t *sr = gfx_px(s, 0, sy);
                for (int x = 0; x < w; x++) {
                    int sx = (int)(((2 * x + 1) * (long)s->w) / (2 * w));
                    memcpy(dp + x * L, sr + sx * L, (size_t)L);
                }
            }
            break;
        }
        case OP_RMAP: {                                           // D/AVE mapped resample
            const gfx_buf_t *s = &o->a;
            int64_t v = (int64_t)o->mv0 + (int64_t)y * o->msy;
            int iv = (int)(v >> 16), wv = (int)((v & 0xFFFF) >> 8);
            int r0 = iv < 0 ? 0 : iv > s->h - 1 ? s->h - 1 : iv, r1 = iv + 1 < 0 ? 0 : iv + 1 > s->h - 1 ? s->h - 1 : iv + 1;
            const uint8_t *p0 = gfx_px(s, 0, r0), *p1 = gfx_px(s, 0, r1);
            for (int x = 0; x < w; x++) {
                int64_t u = (int64_t)o->mu0 + (int64_t)x * o->msx;
                int iu = (int)(u >> 16), wu = (int)((u & 0xFFFF) >> 8);
                int c0 = iu < 0 ? 0 : iu > s->w - 1 ? s->w - 1 : iu, c1 = iu + 1 < 0 ? 0 : iu + 1 > s->w - 1 ? s->w - 1 : iu + 1;
                for (int j = 0; j < L; j++) {
                    if (o->filter == GFX_FILTER_NEAREST) { dp[x * L + j] = p0[c0 * L + j]; continue; }
                    int t = (p0[c0 * L + j] * (256 - wu) + p0[c1 * L + j] * wu) >> 8;
                    int b = (p1[c0 * L + j] * (256 - wu) + p1[c1 * L + j] * wu) >> 8;
                    dp[x * L + j] = (uint8_t)((t * (256 - wv) + b * wv) >> 8);
                }
            }
            break;
        }
        case OP_DECIM: {
            const uint8_t *sr = gfx_px(&o->a, 0, o->r * y + o->py);
            for (int x = 0; x < w; x++) memcpy(dp + x * L, sr + (o->r * x + o->px) * L, (size_t)L);
            break;
        }
        default:
            break;
        }
    }
}

static void exec_cl(gfx_cl_t *cl)
{
    for (int i = 0; i < cl->n; i++) {
        if (cl->ops[i].kind == OP_BARRIER) { st.barriers++; continue; }
        exec_op(&cl->ops[i]);
        st.ops_executed++;
    }
}

int gfx_cl_submit(gfx_cl_t *cl)
{
    if (!cl || cl->open) return GFX_ESTATE;
    if (!powered) return GFX_ESTATE;                  // submitting to a gated engine is a schedule bug
    st.submits++;
    if (!defer) { exec_cl(cl); return GFX_OK; }
    if (npending >= GFX_MAX_CL) return GFX_ESTATE;
    pending[npending++] = cl;                         // deferred: the engine runs it at the latest at its wait
    return GFX_OK;
}
int gfx_cl_wait(gfx_cl_t *cl)
{
    if (!cl) return GFX_EINVAL;
    int k = -1;                                       // in submission order up to and including cl (engine FIFO)
    for (int i = 0; i < npending; i++) if (pending[i] == cl) k = i;
    if (k < 0) return GFX_OK;
    if (!powered) return GFX_ESTATE;                  // gated while the list was still in flight
    for (int i = 0; i <= k; i++) exec_cl(pending[i]);
    memmove(pending, pending + k + 1, (size_t)(npending - k - 1) * sizeof pending[0]);
    npending -= k + 1;
    return GFX_OK;
}
int gfx_cl_wait_wfi(gfx_cl_t *cl) { return gfx_cl_wait(cl); }
// band-schedule split: no caches on the host, so prep / post only check the list; the held wait is a wait
int gfx_cl_prep(gfx_cl_t *cl) { return !cl || cl->open ? GFX_ESTATE : GFX_OK; }
int gfx_cl_wait_held(gfx_cl_t *cl) { return gfx_cl_wait(cl); }
void gfx_cl_post(gfx_cl_t *cl) { (void)cl; }
