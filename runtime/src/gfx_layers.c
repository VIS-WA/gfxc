// gfx_layers.c - generic conv/depthwise (P/N accumulators), pack, combine, LUT and elementwise wrappers over gfx_hal.h
// Generalises the hand-written MNIST CNN (boards/apollo4p/ record/combine, batching) and CIFAR-10 CNN
// (q3.c setup_layer/rec_rows/pack/combine; RA8 drw_a2.c) kernels to any k, stride, cin, cout and batch.
#include <string.h>
#include "gfx_layers.h"
#include "gfx_simd.h"
// Optional CPU-cycle counters of the runtime's CPU loops (GFX_LAYER_PROFILE: the board image provides
// gfx_prof_now(), a cycle counter; gfx_layer_prof[] accumulates cycles per loop kind)
#ifdef GFX_LAYER_PROFILE
volatile uint32_t gfx_layer_prof[GFX_PROF_N];
#define GFX_PROF_BEGIN() uint32_t gfx_prof_t0_ = gfx_prof_now()
#define GFX_PROF_END(k) (gfx_layer_prof[k] += gfx_prof_now() - gfx_prof_t0_)
#else
#define GFX_PROF_BEGIN() ((void)0)
#define GFX_PROF_END(k) ((void)0)
#endif
#if defined(__ARM_FEATURE_MVE) && __ARM_FEATURE_MVE
#include <arm_mve.h>
#endif

static inline int cdiv(int a, int b) { return (a + b - 1) / b; }
static inline int kw_of(const gfx_conv_t *L) { return L->kw ? L->kw : L->k; }   // kernel width (k = height)

static void geom(const gfx_conv_t *L, int B, uint16_t *nsrc, uint16_t *nph, uint16_t *PH, uint16_t *PW, uint16_t *G,
                 uint16_t *AW, uint16_t *AH)
{
    int s = L->stride, k = L->k;
    *G = (uint16_t)cdiv(L->cout, 4);
    *nsrc = (uint16_t)(L->kind == GFX_CONV ? L->cin : (L->cin == 1 ? 1 : *G));
    *nph = (uint16_t)(s * s);
    *PH = (uint16_t)(L->ho - 1 + cdiv(k, s));                // phase-plane rows per image (covers every tap)
    *PW = (uint16_t)((L->wo - 1 + cdiv(kw_of(L), s) + 1) & ~1);   // even width: RGBA stride multiple of 8 bytes
    *AW = (uint16_t)((L->wo + 1) & ~1);
    *AH = (uint16_t)((B - 1) * *PH + L->ho);                 // image b at accumulator row b*PH
}

size_t gfx_conv_plane_words(const gfx_conv_t *L, int batch)
{
    uint16_t nsrc, nph, PH, PW, G, AW, AH;
    geom(L, batch, &nsrc, &nph, &PH, &PW, &G, &AW, &AH);
    return (size_t)nsrc * nph * batch * PH * PW;
}

size_t gfx_conv_acc_words(const gfx_conv_t *L, int batch)
{
    uint16_t nsrc, nph, PH, PW, G, AW, AH;
    geom(L, batch, &nsrc, &nph, &PH, &PW, &G, &AW, &AH);
    return (size_t)2 * G * AH * AW;
}

// view of phase plane (src, phase) for image row offset r0 (in plane rows), origin (x, y)
static gfx_buf_t plane_view(const gfx_conv_inst_t *I, int src, int ph, int x, int y, int w, int h)
{
    int rows = I->batch * I->PH;
    return gfx_view(&I->pbuf, x, (src * I->nph + ph) * rows + y, w, h);
}

// Engine input pack (gpu_inlut): rows / columns of the input any tap reads, as gfx_conv_pack.
static void inlut_extent(const gfx_conv_t *L, int *hmax, int *wmax)
{
    int s = L->stride, HP = (L->ho - 1) * s + L->k, WP = (L->wo - 1) * s + kw_of(L);
    *hmax = HP - L->pad_t < L->h ? HP - L->pad_t : L->h;
    *wmax = WP - L->pad_l < L->w ? WP - L->pad_l : L->w;
}

// samples of input phase p0 (0 <= p0 < s) among the first n: p0, p0 + s, ...
static inline int phase_count(int n, int p0, int s) { return n > p0 ? (n - p0 + s - 1) / s : 0; }
static inline int tmp_stride(int nx) { return (nx + 7) & ~7; }      // L8 scratch rows: multiples of 8 bytes

size_t gfx_conv_inlut_tmp_bytes(const gfx_conv_t *L, int batch)
{
    int s = L->stride, hmax, wmax;
    if (s <= 1) return 0;
    inlut_extent(L, &hmax, &wmax);
    size_t n = 0;
    for (int py = 0; py < s; py++)
        for (int px = 0; px < s; px++)
            n += (size_t)phase_count(hmax, py, s) * tmp_stride(phase_count(wmax, px, s));
    return n * (size_t)batch;
}

static int conv_init(gfx_conv_inst_t *I, const gfx_conv_t *L, int batch, uint32_t *planes, uint32_t *acc,
                     gfx_cl_t *cl, const gfx_buf_t *raw, const gfx_lut_t *lut, uint8_t *tmp)
{
    memset(I, 0, sizeof *I);
    if (!L || batch < 1 || !planes || !acc || !cl || L->k < 1 || L->stride < 1 || L->stride > GFX_MAX_STRIDE || L->cout < 1 || L->cin < 1)
        return GFX_EINVAL;
    if (L->kind == GFX_DW && L->cout != L->cin * (L->mult ? L->mult : 1)) return GFX_EINVAL;
    I->L = L; I->batch = batch; I->planes = planes; I->acc = acc; I->cl = cl;
    geom(L, batch, &I->nsrc, &I->nph, &I->PH, &I->PW, &I->G, &I->AW, &I->AH);
    size_t prow = (size_t)I->nsrc * I->nph * batch * I->PH, arow = (size_t)2 * I->G * I->AH;
    if (prow > 65535 || arow > 65535) return GFX_EINVAL;
    // engine surface limits: the stacked planes / accumulators may be taller than one engine op may be, so
    // the accumulator clear and every tap's MAC are recorded in row bands of at most gfx_max_rows() rows (one band,
    // the list as before, when they fit); widths must fit as they are
    int maxr = gfx_max_rows();
    if (maxr < 1 || I->AW > gfx_max_cols() || I->PW > gfx_max_cols()) return GFX_EINVAL;
    I->pbuf = gfx_buf(planes, I->PW, (int)prow, I->PW * 4, GFX_RGBA8888, GFX_MEM_GPU);
    I->abuf = gfx_buf(acc, I->AW, (int)arow, I->AW * 4, GFX_RGBA8888, GFX_MEM_GPU);
    if (raw) I->pbuf.mem = I->abuf.mem = raw->mem;

    // pad value everywhere; pack only ever writes interior positions, so borders stay valid across frames
    uint32_t pad = 0x01010101u * (uint8_t)(128 + L->zp_in);
    size_t np = gfx_conv_plane_words(L, batch);
    for (size_t i = 0; i < np; i++) planes[i] = pad;

    // engine input pack: one broadcast source plane (cin 1); stride s > 1 decimates each input phase first (exact
    // s:1 point sampling; the runtime HAL takes s = 2, 4) into tmp, then LUTs it into its phase plane
    I->gpu_inlut = raw && lut;
    int s = L->stride, hmax = 0, wmax = 0;
    if (I->gpu_inlut) {
        inlut_extent(L, &hmax, &wmax);
        if (!(L->cin == 1 && raw->fmt == GFX_L8 && raw->w >= L->w && raw->h >= L->h * batch && (s == 1 || tmp)))
            return GFX_EINVAL;
        for (int py = 0; py < s && s > 1; py++)                      // the decimation views stay inside each image
            for (int px = 0; px < s; px++)
                if (s * phase_count(hmax, py, s) > L->h || s * phase_count(wmax, px, s) > L->w) return GFX_EINVAL;
    }

    for (uint32_t t = 0; t < L->ntap; t++) {
        const gfx_tap_t *e = &L->taps[t];
        if (e->g >= I->G || e->src >= I->nsrc || e->ky >= L->k || e->kx >= kw_of(L) || e->neg > 1) return GFX_EINVAL;
    }

    int err = gfx_cl_begin(cl);
    if (err) return err;
    if (I->gpu_inlut && s == 1) {
        for (int b = 0; b < batch; b++) {
            gfx_buf_t d = plane_view(I, 0, 0, L->pad_l, b * I->PH + L->pad_t, wmax, hmax);
            gfx_buf_t sv = gfx_view(raw, 0, b * L->h, wmax, hmax);
            if ((err = gfx_lut(&d, &sv, lut))) goto out;
        }
        if ((err = gfx_barrier())) goto out;                         // planes are read as textures next
    } else if (I->gpu_inlut) {
        gfx_buf_t tb = gfx_buf(tmp, 8, 1, 8, GFX_L8, raw->mem);
        uint8_t *t = tmp;
        gfx_buf_t tv[GFX_MAX_STRIDE * GFX_MAX_STRIDE];
        for (int b = 0; b < batch; b++) {
            int k = 0;
            for (int py = 0; py < s; py++)                           // pass 1: decimate every phase of image b
                for (int px = 0; px < s; px++, k++) {
                    int ny = phase_count(hmax, py, s), nx = phase_count(wmax, px, s), ts = tmp_stride(nx);
                    if (!ny || !nx) { tv[k].base = NULL; continue; }
                    tb = gfx_buf(t, ts, ny, ts, GFX_L8, raw->mem);
                    tv[k] = gfx_view(&tb, 0, 0, nx, ny);
                    gfx_buf_t sv = gfx_view(raw, 0, b * L->h, s * nx, s * ny);
                    if ((err = gfx_decimate(&tv[k], &sv, s, px, py))) goto out;
                    t += (size_t)ny * ts;
                }
            if ((err = gfx_barrier())) goto out;                     // the LUTs read the decimated phases
            k = 0;
            for (int py = 0; py < s; py++)                           // pass 2: LUT each phase into its phase plane
                for (int px = 0; px < s; px++, k++) {
                    if (!tv[k].base) continue;
                    int r = py + L->pad_t, c = px + L->pad_l;
                    gfx_buf_t d = plane_view(I, 0, (r % s) * s + c % s, c / s, b * I->PH + r / s, tv[k].w, tv[k].h);
                    if ((err = gfx_lut(&d, &tv[k], lut))) goto out;
                }
        }
        if ((err = gfx_barrier())) goto out;                         // planes are read as textures next
    }
    for (int r0 = 0; r0 < (int)arow; r0 += maxr) {                   // clear every P/N accumulator (one fill
        int n = (int)arow - r0 < maxr ? (int)arow - r0 : maxr;      // per band of at most maxr rows)
        gfx_buf_t all = gfx_view(&I->abuf, 0, r0, I->AW, n);
        if ((err = gfx_fill(&all, 0))) goto out;
    }
    for (uint32_t t = 0; t < L->ntap; t++) {
        const gfx_tap_t *e = &L->taps[t];
        for (int r0 = 0; r0 < I->AH; r0 += maxr) {
            int n = I->AH - r0 < maxr ? I->AH - r0 : maxr;
            gfx_buf_t d = gfx_view(&I->abuf, 0, (e->g * 2 + e->neg) * I->AH + r0, L->wo, n);
            gfx_buf_t src = plane_view(I, e->src, (e->ky % s) * s + e->kx % s, e->kx / s, e->ky / s + r0, L->wo, n);
            if ((err = gfx_mac(&d, &src, e->coef))) goto out;
        }
    }
out:
    {
        int e2 = gfx_cl_end(cl);
        return err ? err : e2;
    }
}

void gfx_conv_repad(const gfx_conv_inst_t *I)
{
    uint32_t pad = 0x01010101u * (uint8_t)(128 + I->L->zp_in);
    size_t np = gfx_conv_plane_words(I->L, I->batch);
    for (size_t i = 0; i < np; i++) I->planes[i] = pad;
}

int gfx_conv_init(gfx_conv_inst_t *I, const gfx_conv_t *L, int batch, uint32_t *planes, uint32_t *acc,
                  gfx_cl_t *cl, const gfx_buf_t *raw, const gfx_lut_t *lut)
{
    return conv_init(I, L, batch, planes, acc, cl, raw, lut, NULL);
}

int gfx_conv_init_inlut(gfx_conv_inst_t *I, const gfx_conv_t *L, int batch, uint32_t *planes, uint32_t *acc,
                        gfx_cl_t *cl, const gfx_buf_t *raw, const gfx_lut_t *lut, uint8_t *tmp)
{
    if (!raw || !lut) return GFX_EINVAL;
    return conv_init(I, L, batch, planes, acc, cl, raw, lut, tmp);
}

static inline uint8_t u8in(const gfx_conv_t *L, uint8_t v) { return L->in_lut ? L->in_lut[v] : (uint8_t)(v ^ 0x80); }

typedef uint32_t gfx_w32 __attribute__((may_alias));   // word access to byte tensors (keep stores visible)

void gfx_conv_pack(const gfx_conv_inst_t *I, const uint8_t *in)
{
    const gfx_conv_t *L = I->L; GFX_PACK_MVE_HOOK(I, in)
    if (I->gpu_inlut) return;                                        // the engine LUT writes the planes
    int s = L->stride, B = I->batch, h = L->h, w = L->w, cin = L->cin;
    int HP = (L->ho - 1) * s + L->k, WP = (L->wo - 1) * s + kw_of(L);   // padded rows/cols any tap reads
    int hmax = HP - L->pad_t < h ? HP - L->pad_t : h, wmax = WP - L->pad_l < w ? WP - L->pad_l : w;
    size_t pstride = (size_t)B * I->PH * I->PW;                      // words per phase plane
    size_t sstep = (size_t)I->nph * pstride;                         // next source plane
    int mult = L->mult ? L->mult : 1, np = I->nsrc;
    int mode = (L->kind == GFX_CONV || cin == 1) ? 0 : (mult == 1 && (cin & 3) == 0 && !L->in_lut) ? 1 : 2;
    int nb = L->kind == GFX_CONV ? cin : 1;                          // broadcast planes
    for (int b = 0; b < B; b++)
        for (int y = 0; y < hmax; y++) {
            int r = y + L->pad_t, c0 = L->pad_l;
            uint32_t *row[GFX_MAX_STRIDE];
            for (int pc = 0; pc < s; pc++)
                row[pc] = I->planes + (size_t)((r % s) * s + pc) * pstride + ((size_t)b * I->PH + r / s) * I->PW;
            const uint8_t *px = in + ((size_t)b * h + y) * w * cin;
            int pc = c0 % s, cc = c0 / s;
            for (int x = 0; x < wmax; x++, px += cin) {
                uint32_t *d = row[pc] + cc;
                if (mode == 1) {                                     // depthwise, 4 channels per word: XOR to u8
                    const gfx_w32 *pw = (const gfx_w32 *)(const void *)px;
                    if (((uintptr_t)px & 3) == 0)
                        for (int p = 0; p < np; p++) d[p * sstep] = pw[p] ^ 0x80808080u;
                    else
                        for (int p = 0; p < np; p++) { uint32_t v; memcpy(&v, px + 4 * p, 4); d[p * sstep] = v ^ 0x80808080u; }
                } else if (mode == 0) {                              // broadcast plane per input channel
                    for (int ci = 0; ci < nb; ci++) d[ci * sstep] = 0x01010101u * u8in(L, px[ci]);
                } else {
                    for (int p = 0; p < np; p++) {
                        uint32_t v = d[p * sstep];
                        for (int j = 0; j < 4; j++) {
                            int o = 4 * p + j;
                            if (o >= L->cout) break;
                            v = (v & ~(0xffu << (8 * j))) | ((uint32_t)u8in(L, px[o / mult]) << (8 * j));
                        }
                        d[p * sstep] = v;
                    }
                }
                if (++pc == s) { pc = 0; cc++; }
            }
        }
}

// ---------------------------------------------------------------- combine
// Reference (scalar) combine: y = clamp(zp_out + ((bias + gmul*(P - N) + 2^(sh-1)) >> sh), act_min, act_max).
void gfx_conv_combine_scalar(const gfx_conv_inst_t *I, int8_t *out)
{
    const gfx_conv_t *L = I->L;
    int ho = L->ho, wo = L->wo, co = L->cout, sh = L->shift, amin = L->act_min, amax = L->act_max;
    int32_t one = (int32_t)1 << sh, rnd = sh ? (int32_t)1 << (sh - 1) : 0;
    int unit = 1;
    for (int o = 0; o < co && L->gmul; o++) unit &= L->gmul[o] == one;
    for (int g = 0; g < I->G; g++) {
        int nl = co - 4 * g < 4 ? co - 4 * g : 4;
        int32_t bq[4], gm[4], bb[4];
        for (int j = 0; j < nl; j++) {
            int o = 4 * g + j;
            bb[j] = L->bias[o] + rnd;
            gm[j] = L->gmul ? L->gmul[o] : one;
            bq[j] = L->zp_out + (bb[j] >> sh);                     // exact when gmul == 2^shift (gamma 1)
        }
        for (int b = 0; b < I->batch; b++)
            for (int y = 0; y < ho; y++) {
                const uint8_t *P = (const uint8_t *)(I->acc + ((size_t)(g * 2) * I->AH + (size_t)b * I->PH + y) * I->AW);
                const uint8_t *N = P + (size_t)I->AH * I->AW * 4;
                int8_t *op = out + (((size_t)b * ho + y) * wo) * co + 4 * g;
                for (int x = 0; x < wo; x++, P += 4, N += 4, op += co)
                    for (int j = 0; j < nl; j++) {
                        int d = (int)P[j] - (int)N[j];
                        int v = unit ? bq[j] + d : L->zp_out + ((bb[j] + gm[j] * d) >> sh);
                        op[j] = (int8_t)(v < amin ? amin : v > amax ? amax : v);
                    }
            }
    }
}

// SIMD combine, one group (4 output channels = 4 byte lanes) at a time. Mode per group:
//   U8SAT (gamma 1, bq + 128 in [0,255] on every lane; p1w1.c comb4): u = sat(sat(B + (P -sat N)) -sat (N -sat P))
//   S16   (gamma 1, any bq; q3.c combine): 16-bit lanes P - N + bq, saturate to int8
//   GEN   (any gmul with |gmul| < 2^15): SMLA per lane (bias + rnd + zp*2^sh + gmul*(P-N)) >> sh, saturate to int8
//   SCALAR otherwise. act_min/act_max are applied in the u8 domain: max(u,lo) = (u -sat lo) +sat lo,
//   min(u,hi) = u -sat (u -sat hi). All modes equal gfx_conv_combine_scalar bit for bit (tests/test_runtime_host.py).
enum { CB_SCALAR = 0, CB_U8SAT = 1, CB_S16 = 2, CB_GEN = 3 };
typedef struct {
    int mode, act, sh, nl;
    uint32_t B, blo, bhi, g02, g13, alo, ahi;
    int32_t c[4], bq[4], gm[4], bb[4];
    int amin, amax, zp;
} cgrp_t;

#ifndef GFX_USE_MVE
#define GFX_USE_MVE 0                 // Helium path compiled on MVE targets; enabled after the board check
#endif
uint8_t gfx_combine_use_mve = GFX_USE_MVE;

static void cgrp_setup(const gfx_conv_t *L, int g, cgrp_t *k)
{
    int sh = L->shift, co = L->cout;
    int32_t one = (int32_t)1 << sh, rnd = sh ? (int32_t)1 << (sh - 1) : 0;
    int unit = 1, u8ok = 1, s16ok = 1, genok = 1;
    memset(k, 0, sizeof *k);
    k->sh = sh; k->zp = L->zp_out; k->amin = L->act_min; k->amax = L->act_max;
    k->nl = co - 4 * g < 4 ? co - 4 * g : 4;
    for (int j = 0; j < 4; j++) {
        int o = 4 * g + j, live = j < k->nl;
        int32_t bias = live ? L->bias[o] : 0, gm = live && L->gmul ? L->gmul[o] : one;
        k->bb[j] = bias + rnd; k->gm[j] = gm;
        k->bq[j] = L->zp_out + (k->bb[j] >> sh);
        int64_t c = (int64_t)k->bb[j] + (int64_t)L->zp_out * one;
        unit &= gm == one;
        u8ok &= k->bq[j] >= -128 && k->bq[j] <= 127;
        s16ok &= k->bq[j] >= -32000 && k->bq[j] <= 32000;
        genok &= gm > -32768 && gm < 32768 && c > -(1LL << 30) && c < (1LL << 30);
        k->c[j] = (int32_t)c;
        k->B |= (uint32_t)(uint8_t)(k->bq[j] + 128) << (8 * j);
    }
    k->mode = unit ? (u8ok ? CB_U8SAT : s16ok ? CB_S16 : CB_SCALAR) : (genok ? CB_GEN : CB_SCALAR);
    k->blo = (uint32_t)(uint16_t)k->bq[0] | (uint32_t)(uint16_t)k->bq[2] << 16;
    k->bhi = (uint32_t)(uint16_t)k->bq[1] | (uint32_t)(uint16_t)k->bq[3] << 16;
    k->g02 = (uint32_t)(uint16_t)k->gm[0] | (uint32_t)(uint16_t)k->gm[2] << 16;
    k->g13 = (uint32_t)(uint16_t)k->gm[1] | (uint32_t)(uint16_t)k->gm[3] << 16;
    int lo = L->act_min < -128 ? -128 : L->act_min, hi = L->act_max > 127 ? 127 : L->act_max;
    k->act = lo > -128 || hi < 127;
    k->alo = 0x01010101u * (uint32_t)(lo + 128);
    k->ahi = 0x01010101u * (uint32_t)(hi + 128);
}

int gfx_conv_combine_mode(const gfx_conv_inst_t *I, int g)
{
    cgrp_t k;
    cgrp_setup(I->L, g, &k);
    return k.mode;
}

static inline uint32_t act_u8(const cgrp_t *k, uint32_t u)
{
    u = g_uqadd8(g_uqsub8(u, k->alo), k->alo);
    return g_uqsub8(u, g_uqsub8(u, k->ahi));
}
static inline uint32_t pack_s16(uint32_t lo, uint32_t hi)       // int8 in halfword lanes (0,2) / (1,3) -> 4 bytes
{
    return (lo & 0x00ff00ffu) | ((hi & 0x00ff00ffu) << 8);
}

// n words of group g: dst[i * dstep] = result ^ xorv, where the result is u8 (= int8 ^ 0x80); xorv 0x80808080 -> int8
static void comb_row(const cgrp_t *k, const uint32_t *P, const uint32_t *N, int n, gfx_w32 *dst, int dstep, uint32_t xorv)
{
    int i = 0;
#if defined(__ARM_FEATURE_MVE) && __ARM_FEATURE_MVE
    if (gfx_combine_use_mve && (k->mode == CB_U8SAT || k->mode == CB_S16) && n >= 4) {
        int16_t e[8], od[8];
        for (int t = 0; t < 8; t++) { e[t] = (int16_t)k->bq[(t & 1) ? 2 : 0]; od[t] = (int16_t)k->bq[(t & 1) ? 3 : 1]; }
        int16x8_t be = vld1q(e), bo = vld1q(od);
        int16x8_t lo = vdupq_n_s16((int16_t)(k->amin < -128 ? -128 : k->amin));
        int16x8_t hi = vdupq_n_s16((int16_t)(k->amax > 127 ? 127 : k->amax));
        uint32x4_t off = vmulq_n_u32(vidupq_n_u32(0, 1), (uint32_t)dstep);
        uint32x4_t xv = vdupq_n_u32(xorv ^ 0x80808080u);              // native result is int8
        for (; i + 4 <= n; i += 4) {
            uint8x16_t pv = vld1q((const uint8_t *)(P + i)), nv = vld1q((const uint8_t *)(N + i));
            int16x8_t ye = vaddq(be, vsubq(vreinterpretq_s16(vmovlbq(pv)), vreinterpretq_s16(vmovlbq(nv))));
            int16x8_t yo = vaddq(bo, vsubq(vreinterpretq_s16(vmovltq(pv)), vreinterpretq_s16(vmovltq(nv))));
            ye = vminq(vmaxq(ye, lo), hi); yo = vminq(vmaxq(yo, lo), hi);
            uint32x4_t r = veorq(vreinterpretq_u32(vqmovntq(vqmovnbq(vdupq_n_s8(0), ye), yo)), xv);
            vstrwq_scatter_shifted_offset_u32((uint32_t *)(dst + (size_t)i * dstep), off, r);
        }
    }
#endif
    switch (k->mode) {
    case CB_U8SAT:
        for (; i < n; i++) {
            uint32_t p = P[i], q = N[i];
            uint32_t u = g_uqsub8(g_uqadd8(k->B, g_uqsub8(p, q)), g_uqsub8(q, p));
            if (k->act) u = act_u8(k, u);
            dst[(size_t)i * dstep] = u ^ xorv;
        }
        break;
    case CB_S16:
        for (; i < n; i++) {
            uint32_t p = P[i], q = N[i];
            uint32_t lo = g_ssat16_8(g_sadd16(g_ssub16(g_uxtb16(p), g_uxtb16(q)), k->blo));
            uint32_t hi = g_ssat16_8(g_sadd16(g_ssub16(g_uxtb16(p >> 8), g_uxtb16(q >> 8)), k->bhi));
            uint32_t u = pack_s16(lo, hi) ^ 0x80808080u;
            if (k->act) u = act_u8(k, u);
            dst[(size_t)i * dstep] = u ^ xorv;
        }
        break;
    case CB_GEN: {
        int sh = k->sh;
        for (; i < n; i++) {
            uint32_t p = P[i], q = N[i];
            uint32_t lo = g_ssub16(g_uxtb16(p), g_uxtb16(q)), hi = g_ssub16(g_uxtb16(p >> 8), g_uxtb16(q >> 8));
            int32_t y0 = g_ssat8(g_smlabb(lo, k->g02, k->c[0]) >> sh), y2 = g_ssat8(g_smlatt(lo, k->g02, k->c[2]) >> sh);
            int32_t y1 = g_ssat8(g_smlabb(hi, k->g13, k->c[1]) >> sh), y3 = g_ssat8(g_smlatt(hi, k->g13, k->c[3]) >> sh);
            uint32_t u = ((uint32_t)(uint8_t)y0 | (uint32_t)(uint8_t)y1 << 8 | (uint32_t)(uint8_t)y2 << 16 |
                          (uint32_t)(uint8_t)y3 << 24) ^ 0x80808080u;
            if (k->act) u = act_u8(k, u);
            dst[(size_t)i * dstep] = u ^ xorv;
        }
        break;
    }
    default:
        for (; i < n; i++) {
            const uint8_t *p = (const uint8_t *)(P + i), *q = (const uint8_t *)(N + i);
            uint32_t u = 0;
            for (int j = 0; j < 4; j++) {
                int d = (int)p[j] - (int)q[j];
                int v = k->gm[j] == ((int32_t)1 << k->sh) ? k->bq[j] + d : k->zp + ((k->bb[j] + k->gm[j] * d) >> k->sh);
                v = v < k->amin ? k->amin : v > k->amax ? k->amax : v;
                v = v < -128 ? -128 : v > 127 ? 127 : v;
                u |= (uint32_t)(uint8_t)(v + 128) << (8 * j);
            }
            dst[(size_t)i * dstep] = u ^ xorv;
        }
    }
}

#define CHUNK 64
static inline const uint32_t *accP(const gfx_conv_inst_t *I, int g, int b, int y)
{
    return I->acc + ((size_t)(g * 2) * I->AH + (size_t)b * I->PH + y) * I->AW;
}

// out: B images NHWC int8 (NULL: nothing). Direct word stores when every group is full and out is word aligned.
static void combine_out(const gfx_conv_inst_t *I, int8_t *out)
{
    const gfx_conv_t *L = I->L;
    int ho = L->ho, wo = L->wo, co = L->cout, G = I->G;
    int direct = (co & 3) == 0 && ((uintptr_t)out & 3) == 0;
    uint32_t tmp[CHUNK];
    for (int g = 0; g < G; g++) {
        cgrp_t k;
        cgrp_setup(L, g, &k);
        for (int b = 0; b < I->batch; b++)
            for (int y = 0; y < ho; y++) {
                const uint32_t *P = accP(I, g, b, y), *N = P + (size_t)I->AH * I->AW;
                int8_t *orow = out + ((size_t)b * ho + y) * wo * co + 4 * g;
                if (direct) { comb_row(&k, P, N, wo, (gfx_w32 *)(void *)orow, G, 0x80808080u); continue; }
                for (int x0 = 0; x0 < wo; x0 += CHUNK) {
                    int n = wo - x0 < CHUNK ? wo - x0 : CHUNK;
                    comb_row(&k, P + x0, N + x0, n, (gfx_w32 *)tmp, 1, 0x80808080u);
                    for (int x = 0; x < n; x++) memcpy(orow + (size_t)(x0 + x) * co, &tmp[x], (size_t)k.nl);
                }
            }
    }
}

void gfx_conv_combine(const gfx_conv_inst_t *I, int8_t *out) { combine_out(I, out); }

// Combine straight into the zero-point padded input planes of the next recorded conv (its pack is skipped), and to
// NHWC out when out != NULL. Plane positions follow gfx_conv_pack (same element values as pack(out)).
void gfx_conv_combine_into(const gfx_conv_inst_t *I, int8_t *out, const gfx_conv_inst_t *next)
{
    const gfx_conv_t *L = I->L, *Nx = next->L;
    int ho = L->ho, wo = L->wo, co = L->cout, G = I->G;
    int s = Nx->stride, HP = (Nx->ho - 1) * s + Nx->k, WP = (Nx->wo - 1) * s + kw_of(Nx);
    int hmax = HP - Nx->pad_t < ho ? HP - Nx->pad_t : ho, wmax = WP - Nx->pad_l < wo ? WP - Nx->pad_l : wo;
    int nmult = Nx->mult ? Nx->mult : 1;
    size_t pstride = (size_t)next->batch * next->PH * next->PW, sstep = (size_t)next->nph * pstride;
    // fast path: next is a depthwise layer with multiplier 1 over these channels -> next plane g = our group g
    int fast = Nx->kind == GFX_DW && nmult == 1 && Nx->cin == co && (co & 3) == 0 && !Nx->in_lut && next->nsrc == G;
    if (out) combine_out(I, out);
    uint32_t tmp[CHUNK];
    for (int g = 0; g < G; g++) {
        cgrp_t k;
        cgrp_setup(L, g, &k);
        for (int b = 0; b < I->batch && b < next->batch; b++)
            for (int y = 0; y < hmax; y++) {
                int r = y + Nx->pad_t;
                const uint32_t *P = accP(I, g, b, y), *N = P + (size_t)I->AH * I->AW;
                uint32_t *prow = next->planes + (size_t)((r % s) * s) * pstride + ((size_t)b * next->PH + r / s) * next->PW;
                if (fast && s == 1 && !out) {                              // results land in the plane row directly
                    comb_row(&k, P, N, wmax, (gfx_w32 *)(prow + (size_t)g * sstep + Nx->pad_l), 1, 0);
                    continue;
                }
                for (int x0 = 0; x0 < wmax; x0 += CHUNK) {
                    int n = wmax - x0 < CHUNK ? wmax - x0 : CHUNK;
                    if (out) {                                             // reuse the NHWC result
                        const int8_t *orow = out + (((size_t)b * ho + y) * wo + x0) * co + 4 * g;
                        for (int x = 0; x < n; x++) {
                            uint32_t v = 0;
                            memcpy(&v, orow + (size_t)x * co, (size_t)k.nl);
                            tmp[x] = v ^ 0x80808080u;
                        }
                    } else {
                        comb_row(&k, P + x0, N + x0, n, (gfx_w32 *)tmp, 1, 0);   // u8
                    }
                    for (int x = 0; x < n; x++) {
                        int c = x0 + x + Nx->pad_l;
                        uint32_t *d = prow + (size_t)(c % s) * pstride + c / s;
                        uint32_t u = tmp[x];
                        if (fast) { d[(size_t)g * sstep] = u; continue; }
                        for (int j = 0; j < k.nl; j++) {
                            int o = 4 * g + j;
                            uint8_t uj = (uint8_t)(u >> (8 * j));
                            if (Nx->in_lut) uj = Nx->in_lut[(uint8_t)(uj ^ 0x80)];
                            if (Nx->kind == GFX_CONV) { if (o < Nx->cin) d[(size_t)o * sstep] = 0x01010101u * uj; }
                            else if (Nx->cin == 1) { if (o == 0) d[0] = 0x01010101u * uj; }
                            else
                                for (int oo = o * nmult; oo < (o + 1) * nmult && oo < Nx->cout; oo++)
                                    ((uint8_t *)&d[(size_t)(oo >> 2) * sstep])[oo & 3] = uj;
                        }
                    }
                }
            }
    }
    (void)wo;
}

int gfx_conv_run(const gfx_conv_inst_t *I, const uint8_t *in, int8_t *out)
{
    gfx_conv_pack(I, in);
    int e = gfx_cl_submit(I->cl);
    if (!e) e = gfx_cl_wait(I->cl);
    if (!e) gfx_conv_combine(I, out);
    return e;
}

// ---------------------------------------------------------------- LUT and elementwise
void gfx_lut_cpu(uint8_t *out, const uint8_t *in, int n, const uint8_t table[256])
{
    for (int i = 0; i < n; i++) out[i] = table[in[i]];
}

// Constant pad of B NHWC byte tensors (TFLite PAD, int8/uint8; value = the output zero point): in h x w x c ->
// out (pt + h + pb) x (pl + w + pr) x (pc0 + c + pc1). Writes every output byte exactly once (borders = value);
// out must not overlap in.
void gfx_pad_cpu(uint8_t *out, const uint8_t *in, int batch, int h, int w, int c, int pt, int pb, int pl, int pr,
                 int pc0, int pc1, uint8_t value)
{
    const int co = pc0 + c + pc1, wo = pl + w + pr, ho = pt + h + pb;
    const size_t orow = (size_t)wo * co, irow = (size_t)w * c;
    for (int b = 0; b < batch; b++) {
        uint8_t *o = out + (size_t)b * ho * orow;
        const uint8_t *x = in + (size_t)b * h * irow;
        memset(o, value, (size_t)pt * orow);
        o += (size_t)pt * orow;
        for (int y = 0; y < h; y++, o += orow, x += irow) {
            memset(o, value, (size_t)pl * co);
            if (!pc0 && !pc1) {
                memcpy(o + (size_t)pl * co, x, irow);
            } else {
                for (int i = 0; i < w; i++) {
                    uint8_t *q = o + (size_t)(pl + i) * co;
                    memset(q, value, (size_t)pc0);
                    memcpy(q + pc0, x + (size_t)i * c, (size_t)c);
                    memset(q + pc0 + c, value, (size_t)pc1);
                }
            }
            memset(o + (size_t)(pl + w) * co, value, (size_t)pr * co);
        }
        memset(o, value, (size_t)pb * orow);
    }
}

// ---------------------------------------------------------------- image / signal CPU kernels (gfxc ops, bit-exact)
// u8 <-> int8 offset bytes (x ^ 0x80); word loop when both pointers are word aligned. out may equal in.
void gfx_xor80_cpu(uint8_t *out, const uint8_t *in, int n)
{
    int i = 0;
    if (!(((uintptr_t)out | (uintptr_t)in) & 3)) {
        gfx_w32 *o = (gfx_w32 *)out;
        const gfx_w32 *x = (const gfx_w32 *)in;
        for (; i + 4 <= n; i += 4) o[i >> 2] = x[i >> 2] ^ 0x80808080u;
    }
    for (; i < n; i++) out[i] = (uint8_t)(in[i] ^ 0x80);
}

// |a - b| of two byte tensors read as int8 (is_signed) or uint8, saturating at 255 (gfxc ABSDIFF)
void gfx_absdiff_cpu(uint8_t *out, const uint8_t *a, const uint8_t *b, int n, int is_signed)
{
    if (is_signed) {
        const int8_t *x = (const int8_t *)a, *y = (const int8_t *)b;
        for (int i = 0; i < n; i++) { int d = x[i] - y[i]; out[i] = (uint8_t)(d < 0 ? -d : d); }
    } else {
        for (int i = 0; i < n; i++) { int d = a[i] - b[i]; out[i] = (uint8_t)(d < 0 ? -d : d); }
    }
}

// Engine |a - b| on u8 views (records into the open list): d = a (-) b, n = b (-) a, d = sat(d + n); exactly one
// term is non-zero, so d = |a - b| exactly (recipe absdiff.satsub). n, t: scratch of d's size; d, n, t, a, b distinct.
int gfx_absdiff_rec(const gfx_buf_t *d, const gfx_buf_t *a, const gfx_buf_t *b, const gfx_buf_t *n, const gfx_buf_t *t)
{
    int e = gfx_satsub(d, a, b, t);
    if (!e) e = gfx_satsub(n, b, a, t);
    return e ? e : gfx_add(d, n);
}

// RGB888 -> one channel: y = (wr*R + wg*G + wb*B) >> shift, n pixels (gfxc COLOR_CONVERT rules are all of this form)
void gfx_cconv_cpu(uint8_t *out, const uint8_t *rgb, int n, int wr, int wg, int wb, int shift)
{
    for (int i = 0; i < n; i++, rgb += 3)
        out[i] = (uint8_t)((wr * rgb[0] + wg * rgb[1] + wb * rgb[2]) >> shift);
}

// Bilinear resize, TFLite reference_ops::ResizeBilinearInteger (10-bit weights): the per-axis source indices and
// weights come from the compiler (gfxc ops.image._interp10), the kernel only interpolates and rounds:
//   o = g00 (1024-fy)(1024-fx) + g10 fy (1024-fx) + g01 (1024-fy) fx + g11 fy fx,
//   y = trunc((o + (o > 0 ? 2^19 : -2^19)) / 2^20)
void gfx_resize_bilinear_cpu(const gfx_resize_bl_t *R, const uint8_t *in, uint8_t *out, int batch)
{
    const int c = R->c;
    const size_t irow = (size_t)R->w * c;
    for (int b = 0; b < batch; b++) {
        const uint8_t *img = in + (size_t)b * R->h * irow;
        for (int oy = 0; oy < R->ho; oy++) {
            const int32_t wy = R->fy[oy];
            const uint8_t *r0 = img + R->y0[oy] * irow, *r1 = img + R->y1[oy] * irow;
            for (int ox = 0; ox < R->wo; ox++) {
                const int32_t wx = R->fx[ox];
                const int32_t w00 = (1024 - wy) * (1024 - wx), w10 = wy * (1024 - wx), w01 = (1024 - wy) * wx,
                              w11 = wy * wx;
                const int x0 = R->x0[ox] * c, x1 = R->x1[ox] * c;
                for (int ch = 0; ch < c; ch++) {
                    int32_t g00, g10, g01, g11;
                    if (R->is_signed) {
                        g00 = (int8_t)r0[x0 + ch]; g10 = (int8_t)r1[x0 + ch];
                        g01 = (int8_t)r0[x1 + ch]; g11 = (int8_t)r1[x1 + ch];
                    } else {
                        g00 = r0[x0 + ch]; g10 = r1[x0 + ch]; g01 = r0[x1 + ch]; g11 = r1[x1 + ch];
                    }
                    int64_t o = (int64_t)g00 * w00 + (int64_t)g10 * w10 + (int64_t)g01 * w01 + (int64_t)g11 * w11;
                    o += o > 0 ? (1 << 19) : -(1 << 19);
                    *out++ = (uint8_t)(int32_t)(o / (1 << 20));         // C division truncates toward 0, as the ref
                }
            }
        }
    }
}

// IIR biquad per channel along W (gfxc BIQUAD, direct form I, zero initial state), B x h rows of w x c bytes:
//   acc = b0 x[n] + b1 x[n-1] + b2 x[n-2] - a1 y[n-1] - a2 y[n-2]   (x, y = code - zero point, int64)
//   y[n] = clamp(floor((acc + 2^(shift-1)) / 2^shift), lo - zo, hi - zo); out = y + zo
void gfx_biquad_cpu(const gfx_biquad_t *Q, const uint8_t *in, uint8_t *out, int rows)
{
    const int64_t rnd = Q->shift ? (int64_t)1 << (Q->shift - 1) : 0;
    const int64_t lo = Q->lo - Q->zo, hi = Q->hi - Q->zo;
    for (int r = 0; r < rows; r++)
        for (int ch = 0; ch < Q->c; ch++) {
            int64_t x1 = 0, x2 = 0, y1 = 0, y2 = 0;
            const uint8_t *x = in + (size_t)r * Q->w * Q->c + ch;
            uint8_t *y = out + (size_t)r * Q->w * Q->c + ch;
            for (int t = 0; t < Q->w; t++) {
                int64_t x0 = (Q->is_signed ? (int64_t)(int8_t)x[(size_t)t * Q->c] : (int64_t)x[(size_t)t * Q->c]) - Q->zi;
                int64_t acc = Q->b0 * x0 + Q->b1 * x1 + Q->b2 * x2 - Q->a1 * y1 - Q->a2 * y2 + rnd;
                int64_t y0 = acc >= 0 ? acc >> Q->shift : -((-acc + ((int64_t)1 << Q->shift) - 1) >> Q->shift);  // floor
                y0 = y0 < lo ? lo : y0 > hi ? hi : y0;
                y[(size_t)t * Q->c] = (uint8_t)(int32_t)(y0 + Q->zo);
                x2 = x1; x1 = x0; y2 = y1; y1 = y0;
            }
        }
}

// RGB565 (uint16, little endian) -> RGB888 with bit-replicated 5/6-bit fields, n pixels (gfxc RGB565_UNPACK)
void gfx_rgb565_unpack_cpu(uint8_t *out, const uint16_t *in, int n)
{
    for (int i = 0; i < n; i++, out += 3) {
        uint32_t v = in[i], r = (v >> 11) & 31, g = (v >> 5) & 63, b = v & 31;
        out[0] = (uint8_t)((r << 3) | (r >> 2));
        out[1] = (uint8_t)((g << 2) | (g >> 4));
        out[2] = (uint8_t)((b << 3) | (b >> 2));
    }
}

void gfx_bgra_to_rgb_cpu(uint8_t *out, const uint8_t *in, int rows, int w, int stride)
{
    for (int r = 0; r < rows; r++) {
        const uint8_t *p = in + (size_t)r * stride;
        for (int i = 0; i < w; i++, p += 4, out += 3) { out[0] = p[2]; out[1] = p[1]; out[2] = p[0]; }
    }
}

// little-endian words; w0..w2 hold pixels 0..3 as R0 G0 B0 R1 | B1 R2 G2 | B2 R3 G3 B3
static inline uint32_t ld32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static inline void st32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }

void gfx_rgb_to_rgbx_cpu(uint8_t *out, const uint8_t *in, int rows, int w, int stride)
{
    for (int r = 0; r < rows; r++) {
        uint8_t *o = out + (size_t)r * stride;
        int i = 0;
        for (; i + 4 <= w; i += 4, in += 12, o += 16) {
            uint32_t w0 = ld32(in), w1 = ld32(in + 4), w2 = ld32(in + 8);
            st32(o, w0 | 0xFF000000u);
            st32(o + 4, (w0 >> 24) | (w1 << 8) | 0xFF000000u);
            st32(o + 8, (w1 >> 16) | (w2 << 16) | 0xFF000000u);
            st32(o + 12, (w2 >> 8) | 0xFF000000u);
        }
        for (; i < w; i++, in += 3, o += 4) { o[0] = in[0]; o[1] = in[1]; o[2] = in[2]; o[3] = 0xFF; }
    }
}

void gfx_rgbx_to_rgb_cpu(uint8_t *out, const uint8_t *in, int rows, int w, int stride)
{
    for (int r = 0; r < rows; r++) {
        const uint8_t *p = in + (size_t)r * stride;
        int i = 0;
        for (; i + 4 <= w; i += 4, p += 16, out += 12) {
            uint32_t i0 = ld32(p), i1 = ld32(p + 4), i2 = ld32(p + 8), i3 = ld32(p + 12);
            st32(out, (i0 & 0x00FFFFFFu) | (i1 << 24));
            st32(out + 4, ((i1 >> 8) & 0xFFFFu) | (i2 << 16));
            st32(out + 8, ((i2 >> 16) & 0xFFu) | (i3 << 8));
        }
        for (; i < w; i++, p += 4, out += 3) { out[0] = p[0]; out[1] = p[1]; out[2] = p[2]; }
    }
}

void gfx_eltwise_cpu(int op, uint8_t *out, const uint8_t *a, const uint8_t *b, int n)
{
    for (int i = 0; i < n; i++) {
        int x = a[i], y = b[i], s = x > y ? x - y : 0;
        out[i] = (uint8_t)(op == GFX_ELT_ADD ? (x + y > 255 ? 255 : x + y) : op == GFX_ELT_MAX ? (x > y ? x : y)
                           : op == GFX_ELT_MIN ? (x < y ? x : y) : s);
    }
}

int gfx_eltwise_rec(int op, const gfx_buf_t *d, const gfx_buf_t *a, const gfx_buf_t *b, const gfx_buf_t *tmp)
{
    switch (op) {
    case GFX_ELT_ADD: {
        int same = d->base == a->base && d->x == a->x && d->y == a->y;
        int e = same ? GFX_OK : gfx_copy(d, a);
        return e ? e : gfx_add(d, b);
    }
    case GFX_ELT_MAX: return gfx_max(d, a, b, tmp);
    case GFX_ELT_MIN: return gfx_min(d, a, b, tmp);
    case GFX_ELT_SATSUB: return gfx_satsub(d, a, b, tmp);
    default: return GFX_EINVAL;
    }
}

// ---------------------------------------------------------------- NHWC <-> 4-channel group planes (engine pooling)
// plane g, pixel (r, x) = word planes[((size_t)g * rows + r) * stride + x], lane j = channel 4g + j; rows = B * H.
// xorv 0x80808080 turns int8 bytes into u8 offset bytes (and back). Lanes past c are written as xorv bytes.
void gfx_c4_from_nhwc(uint32_t *planes, const uint8_t *in, int rows, int w, int c, int stride, uint32_t xorv)
{
    int G = (c + 3) / 4;
    size_t ps = (size_t)rows * stride;
    if (!(c & 3) && !((uintptr_t)in & 3)) {                          // word path: NHWC words are already lane groups
        const gfx_w32 *x = (const gfx_w32 *)(const void *)in;
        for (int r = 0; r < rows; r++)
            for (int g = 0; g < G; g++) {
                gfx_w32 *d = (gfx_w32 *)(planes + g * ps + (size_t)r * stride);
                const gfx_w32 *s = x + (size_t)r * w * G + g;
                for (int i = 0; i < w; i++) d[i] = s[(size_t)i * G] ^ xorv;
            }
        return;
    }
    for (int r = 0; r < rows; r++)
        for (int i = 0; i < w; i++) {
            const uint8_t *px = in + ((size_t)r * w + i) * c;
            for (int g = 0; g < G; g++) {
                uint32_t v = 0;
                for (int j = 0; j < 4; j++) v |= (uint32_t)(4 * g + j < c ? px[4 * g + j] : 0) << (8 * j);
                planes[g * ps + (size_t)r * stride + i] = v ^ xorv;
            }
        }
}

void gfx_c4_to_nhwc(uint8_t *out, const uint32_t *planes, int rows, int w, int c, int stride, uint32_t xorv)
{
    int G = (c + 3) / 4;
    size_t ps = (size_t)rows * stride;
    if (!(c & 3) && !((uintptr_t)out & 3)) {
        gfx_w32 *y = (gfx_w32 *)(void *)out;
        for (int r = 0; r < rows; r++)
            for (int g = 0; g < G; g++) {
                const gfx_w32 *s = (const gfx_w32 *)(planes + g * ps + (size_t)r * stride);
                gfx_w32 *d = y + (size_t)r * w * G + g;
                for (int i = 0; i < w; i++) d[(size_t)i * G] = s[i] ^ xorv;
            }
        return;
    }
    for (int r = 0; r < rows; r++)
        for (int i = 0; i < w; i++) {
            uint8_t *px = out + ((size_t)r * w + i) * c;
            for (int g = 0; g < G; g++) {
                uint32_t v = planes[g * ps + (size_t)r * stride + i] ^ xorv;
                for (int j = 0; j < 4 && 4 * g + j < c; j++) px[4 * g + j] = (uint8_t)(v >> (8 * j));
            }
        }
}

// ---------------------------------------------------------------- pooling
int gfx_maxpool2_rec(const gfx_buf_t *d, const gfx_buf_t *s, const gfx_buf_t tmp[5])
{
    int e;
    for (int p = 0; p < 4; p++)                                       // t_p = s[py::2, px::2]
        if ((e = gfx_decimate(&tmp[p], s, 2, p & 1, p >> 1))) return e;
    if ((e = gfx_max(&tmp[4], &tmp[0], &tmp[1], d))) return e;        // row 0 pair (d is scratch here)
    if ((e = gfx_max(&tmp[0], &tmp[2], &tmp[3], d))) return e;        // row 1 pair
    return gfx_max(d, &tmp[4], &tmp[0], &tmp[1]);
}

int gfx_avgpool2_rec(const gfx_buf_t *d, const gfx_buf_t *s) { return gfx_resample(d, s, GFX_FILTER_BILINEAR); }

// ---------------------------------------------------------------- max pool on phase planes (gfx_layers.h)
size_t gfx_mpool_words(const gfx_mpool_t *M, int batch)
{
    return (size_t)M->nphy * M->nphx * M->G * batch * M->Hp * M->Wp;
}

void gfx_mpool_pack(const gfx_mpool_t *M, uint32_t *planes, const uint8_t *in, int batch)
{
    const int G = M->G, c = M->c, NB = G * batch, Hp = M->Hp, Wp = M->Wp;
    const int word = !(c & 3) && !((uintptr_t)in & 3);
    for (int py = 0; py < M->nphy; py++)
        for (int px = 0; px < M->nphx; px++) {
            const int p = py * M->nphx + px;
            // valid plane columns: input column x*sw + px - pl in [0, w)
            int x0 = 0, x1;
            while (x0 < Wp && x0 * M->sw + px < M->pl) x0++;
            x1 = x0;
            while (x1 < Wp && x1 * M->sw + px - M->pl < M->w) x1++;
            for (int k = 0; k < NB; k++) {
                const int g = k / batch, b = k % batch;
                for (int r = 0; r < Hp; r++) {
                    uint32_t *d = planes + ((size_t)(p * NB + k) * Hp + r) * Wp;
                    const int iy = r * M->sh + py - M->pt;
                    if (iy < 0 || iy >= M->h) { memset(d, 0, (size_t)Wp * 4); continue; }
                    for (int x = 0; x < x0; x++) d[x] = 0;
                    const uint8_t *row = in + ((size_t)b * M->h + iy) * M->w * c;
                    if (word) {
                        const gfx_w32 *s = (const gfx_w32 *)(const void *)row + g;
                        for (int x = x0; x < x1; x++) d[x] = s[(size_t)(x * M->sw + px - M->pl) * G] ^ M->xorv;
                    } else {
                        for (int x = x0; x < x1; x++) {
                            const uint8_t *q = row + (size_t)(x * M->sw + px - M->pl) * c + 4 * g;
                            uint32_t v = 0;
                            for (int j = 0; j < 4 && 4 * g + j < c; j++) v |= (uint32_t)q[j] << (8 * j);
                            d[x] = v ^ M->xorv;
                        }
                    }
                    for (int x = x1; x < Wp; x++) d[x] = 0;
                }
            }
        }
}

// m = max(m, a) in place: t = a (-) m, m = sat(m + t); a may overlap m (both are read before m is written)
static int mpool_max(const gfx_buf_t *m, const gfx_buf_t *a, const gfx_buf_t *t, const gfx_buf_t *scr)
{
    gfx_buf_t tv = gfx_view(t, 0, 0, m->w, m->h), sv = gfx_view(scr, 0, 0, m->w, m->h);
    int e = gfx_satsub(&tv, a, m, &sv);
    return e ? e : gfx_add(m, &tv);
}

int gfx_mpool_rec(const gfx_mpool_t *M, int batch, const gfx_buf_t *planes, const gfx_buf_t *t, const gfx_buf_t *scr)
{
    const int NB = M->G * batch, Hp = M->Hp, Wp = M->Wp, wo = M->wo;
    if (!M->blk || M->blk * Hp > gfx_max_rows() || M->nphy > GFX_MAX_STRIDE || M->nphx > GFX_MAX_STRIDE ||
        t->h < M->blk * Hp || scr->h < M->blk * Hp || t->w < Wp || scr->w < Wp)
        return GFX_EINVAL;
    int e;
    for (int k0 = 0; k0 < NB; k0 += M->blk) {
        const int nr = (NB - k0 < M->blk ? NB - k0 : M->blk) * Hp;
        gfx_buf_t P[GFX_MAX_STRIDE * GFX_MAX_STRIDE];
        for (int p = 0; p < M->nphy * M->nphx; p++) P[p] = gfx_view(planes, 0, (p * NB + k0) * Hp, Wp, nr);
        for (int py = 0; py < M->nphy; py++) {
            for (int px = 0; px < M->nphx; px++) {                     // window of n column taps on plane (py, px)
                const int n = (M->kw - px + M->sw - 1) / M->sw;
                for (int w = 1, d; w < n; w += d) {
                    d = w < n - w ? w : n - w;
                    const int cnt = wo + n - w - d;
                    gfx_buf_t m = gfx_view(&P[py * M->nphx + px], 0, 0, cnt, nr),
                              a = gfx_view(&P[py * M->nphx + px], d, 0, cnt, nr);
                    if ((e = mpool_max(&m, &a, t, scr))) return e;
                }
            }
            for (int px = 1; px < M->nphx; px++) {                      // column phases -> plane (py, 0)
                gfx_buf_t m = gfx_view(&P[py * M->nphx], 0, 0, wo, nr), a = gfx_view(&P[py * M->nphx + px], 0, 0, wo, nr);
                if ((e = mpool_max(&m, &a, t, scr))) return e;
            }
        }
        for (int py = 0; py < M->nphy; py++) {                          // window of n row taps on plane (py, 0)
            const int n = (M->kh - py + M->sh - 1) / M->sh;
            for (int w = 1, d; w < n; w += d) {
                d = w < n - w ? w : n - w;
                gfx_buf_t m = gfx_view(&P[py * M->nphx], 0, 0, wo, nr - d), a = gfx_view(&P[py * M->nphx], 0, d, wo, nr - d);
                if ((e = mpool_max(&m, &a, t, scr))) return e;
            }
        }
        for (int py = 1; py < M->nphy; py++) {                          // row phases -> plane (0, 0)
            gfx_buf_t m = gfx_view(&P[0], 0, 0, wo, nr), a = gfx_view(&P[py * M->nphx], 0, 0, wo, nr);
            if ((e = mpool_max(&m, &a, t, scr))) return e;
        }
    }
    return GFX_OK;
}

void gfx_mpool_unpack(const gfx_mpool_t *M, uint8_t *out, const uint32_t *planes, int batch)
{
    const int G = M->G, c = M->c, Hp = M->Hp, Wp = M->Wp, wo = M->wo;
    const uint8_t x8 = (uint8_t)M->xorv, lo = M->lo, hi = M->hi;
    const int word = !(c & 3) && !((uintptr_t)out & 3) && lo == 0 && hi == 255;
    for (int g = 0; g < G; g++)
        for (int b = 0; b < batch; b++)
            for (int r = 0; r < M->ho; r++) {
                const uint32_t *s = planes + ((size_t)(g * batch + b) * Hp + r) * Wp;
                uint8_t *row = out + ((size_t)b * M->ho + r) * wo * c;
                if (word) {
                    gfx_w32 *d = (gfx_w32 *)(void *)row + g;
                    for (int x = 0; x < wo; x++) d[(size_t)x * G] = s[x] ^ M->xorv;
                    continue;
                }
                for (int x = 0; x < wo; x++) {
                    uint8_t *q = row + (size_t)x * c + 4 * g;
                    for (int j = 0; j < 4 && 4 * g + j < c; j++) {
                        uint8_t u = (uint8_t)(s[x] >> (8 * j));
                        u = u < lo ? lo : u > hi ? hi : u;
                        q[j] = u ^ x8;
                    }
                }
            }
}

// NHWC <-> RGB888 group planes (gpu_pool on the PPA): plane g holds channels 3g..3g+2 of every pixel, lanes past c
// are written as 0 ^ xorv. Loops per plane with pointer steps (ranking, the per-byte loop with its
// lane test cost 16.5 CPU cycles per plane byte on the ESP32-P4).
void gfx_c3_from_nhwc(uint8_t *planes, const uint8_t *in, int rows, int w, int c, int stride, uint8_t xorv)
{
    GFX_PROF_BEGIN();
    int G = (c + 2) / 3;
    size_t ps = (size_t)rows * stride * 3;
    for (int g = 0; g < G; g++) {
        int n = c - 3 * g < 3 ? c - 3 * g : 3;          // lanes carrying a channel in this plane
        for (int r = 0; r < rows; r++) {
            const uint8_t *px = in + (size_t)r * w * c + 3 * g;
            uint8_t *d = planes + g * ps + (size_t)r * stride * 3;
            if (n == 3)
                for (int i = 0; i < w; i++, px += c, d += 3) {
                    d[0] = px[0] ^ xorv; d[1] = px[1] ^ xorv; d[2] = px[2] ^ xorv;
                }
            else if (n == 2)
                for (int i = 0; i < w; i++, px += c, d += 3) { d[0] = px[0] ^ xorv; d[1] = px[1] ^ xorv; d[2] = xorv; }
            else
                for (int i = 0; i < w; i++, px += c, d += 3) { d[0] = px[0] ^ xorv; d[1] = xorv; d[2] = xorv; }
        }
    }
    GFX_PROF_END(GFX_PROF_C3_FROM);
}

void gfx_c3_to_nhwc(uint8_t *out, const uint8_t *planes, int rows, int w, int c, int stride, uint8_t xorv)
{
    GFX_PROF_BEGIN();
    int G = (c + 2) / 3;
    size_t ps = (size_t)rows * stride * 3;
    for (int g = 0; g < G; g++) {
        int n = c - 3 * g < 3 ? c - 3 * g : 3;
        for (int r = 0; r < rows; r++) {
            uint8_t *px = out + (size_t)r * w * c + 3 * g;
            const uint8_t *sp = planes + g * ps + (size_t)r * stride * 3;
            if (n == 3)
                for (int i = 0; i < w; i++, px += c, sp += 3) {
                    px[0] = sp[0] ^ xorv; px[1] = sp[1] ^ xorv; px[2] = sp[2] ^ xorv;
                }
            else
                for (int i = 0; i < w; i++, px += c, sp += 3)
                    for (int j = 0; j < n; j++) px[j] = sp[j] ^ xorv;
        }
    }
    GFX_PROF_END(GFX_PROF_C3_TO);
}

void gfx_gather_cpu(uint8_t *out, const uint8_t *in, int n, int step)
{
    int i = 0;
    // word loops for the engine LUT unpack (ESP32-P4: RGB565 / RGB888 / ARGB8888 pixels -> bytes), 4 output
    // bytes per 32-bit store; little-endian, both pointers 4-byte aligned (engine buffers are), else the byte loop
    if ((((uintptr_t)out | (uintptr_t)in) & 3) == 0) {
        const uint32_t *w = (const uint32_t *)in;
        uint32_t *o = (uint32_t *)out;
        int n4 = n >> 2;
        if (step == 2)
            for (int k = 0; k < n4; k++, w += 2)
                o[k] = (w[0] & 0xFFu) | (w[0] >> 8 & 0xFF00u) | (w[1] & 0xFFu) << 16 | (w[1] << 8 & 0xFF000000u);
        else if (step == 3)
            for (int k = 0; k < n4; k++, w += 3)
                o[k] = (w[0] & 0xFFu) | (w[0] >> 16 & 0xFF00u) | (w[1] & 0xFF0000u) | (w[2] << 16 & 0xFF000000u);
        else if (step == 4)
            for (int k = 0; k < n4; k++, w += 4)
                o[k] = (w[0] & 0xFFu) | (w[1] & 0xFFu) << 8 | (w[2] & 0xFFu) << 16 | w[3] << 24;
        if (step >= 2 && step <= 4) i = n4 << 2;
    }
    for (; i < n; i++) out[i] = in[(size_t)i * step];
}

void gfx_maxpool2_cpu(uint8_t *out, const uint8_t *in, int w, int h, int lanes)
{
    int W = 2 * w * lanes;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            for (int j = 0; j < lanes; j++) {
                const uint8_t *p = in + (size_t)(2 * y) * W + (2 * x) * lanes + j;
                int m = p[0];
                if (p[lanes] > m) m = p[lanes];
                if (p[W] > m) m = p[W];
                if (p[W + lanes] > m) m = p[W + lanes];
                out[((size_t)y * w + x) * lanes + j] = (uint8_t)m;
            }
}

// ---------------------------------------------------------------- ESP32-P4 option B: lerp chains (gfx_layers.h)
// Lane k = 3P + j of plane row ry reads padded column sx*k + q (input column ix = sx*k + q - pl): the row is split
// into its left padding, the input span (pointer step sx*cin) and its right padding; no per-byte division or test
// (ranking,.. the per-byte loop cost ~32 CPU cycles per plane byte on the ESP32-P4).
void gfx_lerp_phases(const gfx_lerp_t *L, uint8_t *planes, const uint8_t *in)
{
    GFX_PROF_BEGIN();
    size_t psz = (size_t)L->qh * L->qw * 3;
    const int nk = L->qw * 3, sx = L->sx;
    for (int i = 0; i < L->n_planes; i++) {
        uint8_t *Q = planes + (size_t)i * psz;
        int c = L->pl_c[i], q = L->pl_q[i], r = L->pl_r[i];
        int ix0 = q - L->pl;                               // input column of lane 0
        int k0 = ix0 >= 0 ? 0 : (-ix0 + sx - 1) / sx;     // first lane with ix >= 0
        int k1 = L->w - 1 - ix0 < 0 ? 0 : (L->w - 1 - ix0) / sx + 1;   // first lane with ix >= w
        if (k0 > nk) k0 = nk;
        if (k1 > nk) k1 = nk;
        if (k1 < k0) k1 = k0;
        for (int ry = 0; ry < L->qh; ry++) {
            int iy = L->sy * ry + r - L->pt;
            uint8_t *row = Q + (size_t)ry * nk;
            if (iy < 0 || iy >= L->h) { memset(row, L->pad_u, (size_t)nk); continue; }
            if (k0) memset(row, L->pad_u, (size_t)k0);
            const uint8_t *src = in + ((size_t)iy * L->w + ix0 + sx * k0) * L->cin + c;
            const size_t step = (size_t)sx * L->cin;
            const uint8_t xv = L->xorv;
            for (int k = k0; k < k1; k++, src += step) row[k] = (uint8_t)(*src ^ xv);
            if (k1 < nk) memset(row + k1, L->pad_u, (size_t)(nk - k1));
        }
    }
    GFX_PROF_END(GFX_PROF_PHASES);
}

#ifdef GFX_HAS_PPA_LERP
#include "gfx_ppa.h"
#if defined(GFX_D2D_RENAMED) && defined(GFX_D2D_LERP_DIRECT)
// STM32N6 DMA2D board build: the passes are programmed from the lerp tables (runtime/dma2d/gfx_dma2d.c)
int gfx_lerp_direct(const gfx_lerp_t *L, uint8_t *planes, uint8_t *acc);   // gfx_d2d_lerp_direct in the unit
#endif
static int lerp_run(const gfx_lerp_t *L, gfx_cl_t *cl, uint8_t *planes, uint8_t *acc)
{
#if defined(GFX_D2D_RENAMED) && defined(GFX_D2D_LERP_DIRECT)
    (void)cl;
    return gfx_lerp_direct(L, planes, acc);
#endif
    size_t psz = (size_t)L->qh * L->qw * 3, asz = (size_t)L->ho * L->pw * 3;
    gfx_buf_t pb = gfx_buf(planes, L->qw, L->qh * L->n_planes, L->qw * 3, GFX_RGB888, GFX_MEM_GPU);
    gfx_buf_t ab = gfx_buf(acc, L->pw, L->ho * L->n_chains, L->pw * 3, GFX_RGB888, GFX_MEM_GPU);
    uint32_t done = 0;
    int ch = 0, e;
    while (done < L->n_passes) {
        if ((e = gfx_cl_begin(cl))) return e;
        for (int k = 0; k < GFX_LERP_CHUNK && done < L->n_passes; k++, done++) {
            while (ch + 1 < L->n_chains && done >= L->ch_first[ch + 1]) ch++;
            int pi = L->p_plane[done];
            gfx_buf_t t = gfx_view(&pb, L->p_m[done], pi * L->qh + L->p_mr[done], L->pw, L->ho);
            gfx_buf_t a = gfx_view(&ab, 0, ch * L->ho, L->pw, L->ho);
            e = done == L->ch_first[ch] ? gfx_copy(&a, &t) : gfx_ppa_lerp(&a, &a, &t, L->p_alpha[done]);
            if (e) { gfx_cl_end(cl); return e; }
        }
        if ((e = gfx_cl_end(cl)) || (e = gfx_cl_submit(cl)) || (e = gfx_cl_wait_wfi(cl))) return e;
    }
    (void)psz; (void)asz;
    return GFX_OK;
}
int gfx_lerp_run(const gfx_lerp_t *L, gfx_cl_t *cl, uint8_t *planes, uint8_t *acc)
{
    GFX_PROF_BEGIN();
    int e = lerp_run(L, cl, planes, acc);
    GFX_PROF_END(GFX_PROF_LERP_RUN);
    return e;
}
#endif

// y[oy][ox][o] = clamp((c[o] + g[iP] * accP - g[iN] * accN) >> sh): per output row and channel, the gains and the
// two accumulator rows are fixed, ox walks them contiguously (same int32 sequence as before; ranking: ~59 CPU
// cycles per output element with the per-element lookups).
void gfx_lerp_combine(const gfx_lerp_t *L, const uint8_t *acc, uint8_t *out)
{
    GFX_PROF_BEGIN();
    size_t asz = (size_t)L->ho * L->pw * 3;
    const int sh = L->sh, lo = L->act_min, hi = L->act_max, wo = L->wo, co = L->co;
    for (int oy = 0; oy < L->ho; oy++)
        for (int o = 0; o < co; o++) {
            const int32_t c0 = L->c[o];
            const int ip = L->acc_of[2 * o], in_ = L->acc_of[2 * o + 1];
            const uint8_t *aP = ip >= 0 ? acc + (size_t)ip * asz + (size_t)oy * L->pw * 3 : NULL;
            const uint8_t *aN = in_ >= 0 ? acc + (size_t)in_ * asz + (size_t)oy * L->pw * 3 : NULL;
            const int32_t gP = ip >= 0 ? L->g[ip] : 0, gN = in_ >= 0 ? L->g[in_] : 0;
            uint8_t *d = out + (size_t)oy * wo * co + o;
            for (int ox = 0; ox < wo; ox++, d += co) {
                int32_t t = c0;
                if (aP) t += gP * (int32_t)aP[ox];
                if (aN) t -= gN * (int32_t)aN[ox];
                t >>= sh;                                  // arithmetic shift (gcc), = numpy >> in gfxc.codegen.lerp
                *d = (uint8_t)(t < lo ? lo : t > hi ? hi : t);
            }
        }
    GFX_PROF_END(GFX_PROF_COMBINE);
}

// ---------------------------------------------------------------- Helium input pack (opt-in: -DGFX_PACK_MVE=1)
// The same plane words as gfx_conv_pack (bit-exact: tests/test_runtime_pack_mve.py on the host with an intrinsic
// model, and the N6 board image n6x4_x5c), compiled only with GFX_PACK_MVE on an MVE target (Cortex-M55 / M85); no
// current board build sets it (the RA8P1 and Apollo4 objects of this file are unchanged). gfx_conv_pack calls it
// first (GFX_PACK_MVE_HOOK, gfx_layers.h) while gfx_pack_use_mve is set: 1 = done (also for engine-packed gpu_inlut
// layers), 0 = a layout it does not cover (pack mode 2: depthwise with an input LUT, a multiplier or cin % 4 != 0;
// mode 1 with a misaligned input), which then runs the scalar loops.
//   mode 1 (depthwise, 4 channels per plane word): per pixel, 4 plane words per step: one contiguous word load of the
//          pixel's channels, XOR 0x80808080, one scatter store into 4 planes (sstep apart)
//   mode 0, one broadcast plane (cin 1): per row and column phase, 4 samples per step: byte gather at the stride,
//          u = x ^ 0x80 (or in_lut[x] by a byte gather from the table), word = u * 0x01010101, contiguous store
//   mode 0, nb broadcast planes (conv, cin > 1): per pixel, 4 channels per step: byte load, map, scatter into planes
#if GFX_PACK_MVE_ON
uint8_t gfx_pack_use_mve = 1;

int gfx_conv_pack_mve(const gfx_conv_inst_t *I, const uint8_t *in)
{
    const gfx_conv_t *L = I->L;
    int s = L->stride, B = I->batch, h = L->h, w = L->w, cin = L->cin;
    int HP = (L->ho - 1) * s + L->k, WP = (L->wo - 1) * s + kw_of(L);
    int hmax = HP - L->pad_t < h ? HP - L->pad_t : h, wmax = WP - L->pad_l < w ? WP - L->pad_l : w;
    size_t pstride = (size_t)B * I->PH * I->PW;
    size_t sstep = (size_t)I->nph * pstride;
    int mult = L->mult ? L->mult : 1, np = I->nsrc;
    int mode = (L->kind == GFX_CONV || cin == 1) ? 0 : (mult == 1 && (cin & 3) == 0 && !L->in_lut) ? 1 : 2;
    int nb = L->kind == GFX_CONV ? cin : 1;
    if (I->gpu_inlut) return 1;                                      // the engine LUT writes the planes
    if (mode == 2 || (mode == 1 && ((uintptr_t)in & 3))) return 0;
    if (sstep * 4u * 3u > 0xFFFFFFFFu) return 0;                    // scatter offsets are 32-bit byte offsets
    const uint32x4_t soff = vmulq_n_u32(vidupq_n_u32(0u, 1), (uint32_t)(sstep * 4u));   // 4 consecutive planes
    const uint32x4_t k80 = vdupq_n_u32(0x80808080u), k80b = vdupq_n_u32(0x80u);
    for (int b = 0; b < B; b++)
        for (int y = 0; y < hmax; y++) {
            int r = y + L->pad_t;
            uint32_t *row[GFX_MAX_STRIDE];
            for (int pc = 0; pc < s; pc++)
                row[pc] = I->planes + (size_t)((r % s) * s + pc) * pstride + ((size_t)b * I->PH + r / s) * I->PW;
            const uint8_t *px = in + ((size_t)b * h + y) * w * cin;
            if (mode == 0 && nb == 1) {                              // one broadcast plane: vectorise along x
                const uint32x4_t xoff = vmulq_n_u32(vidupq_n_u32(0u, 1), (uint32_t)s);
                for (int pcx = 0; pcx < s; pcx++) {
                    int x0 = ((pcx - L->pad_l) % s + s) % s;         // first input column of this column phase
                    if (x0 >= wmax) continue;
                    int n = (wmax - 1 - x0) / s + 1;
                    uint32_t *d = row[pcx] + (L->pad_l + x0) / s;
                    const uint8_t *p = px + x0;
                    for (int k = 0; k < n; k += 4) {
                        mve_pred16_t pr = vctp32q((uint32_t)(n - k));
                        uint32x4_t v = vldrbq_gather_offset_z_u32(p + (size_t)k * s, xoff, pr);
                        v = L->in_lut ? vldrbq_gather_offset_z_u32(L->in_lut, v, pr) : veorq_u32(v, k80b);
                        vstrwq_p_u32(d + k, vmulq_n_u32(v, 0x01010101u), pr);
                    }
                }
                continue;
            }
            int pc = L->pad_l % s, cc = L->pad_l / s;
            for (int x = 0; x < wmax; x++, px += cin) {
                uint32_t *d = row[pc] + cc;
                if (mode == 1) {                                     // depthwise: XOR whole channel words
                    for (int p = 0; p < np; p += 4) {
                        mve_pred16_t pr = vctp32q((uint32_t)(np - p));
                        uint32x4_t v = vldrwq_z_u32((const uint32_t *)(const void *)(px + 4 * p), pr);
                        vstrwq_scatter_offset_p_u32(d + (size_t)p * sstep, soff, veorq_u32(v, k80), pr);
                    }
                } else {                                             // conv: one broadcast plane per channel
                    for (int ci = 0; ci < nb; ci += 4) {
                        mve_pred16_t pr = vctp32q((uint32_t)(nb - ci));
                        uint32x4_t v = vldrbq_z_u32(px + ci, pr);
                        v = L->in_lut ? vldrbq_gather_offset_z_u32(L->in_lut, v, pr) : veorq_u32(v, k80b);
                        vstrwq_scatter_offset_p_u32(d + (size_t)ci * sstep, soff, vmulq_n_u32(v, 0x01010101u), pr);
                    }
                }
                if (++pc == s) { pc = 0; cc++; }
            }
        }
    return 1;
}
#endif
