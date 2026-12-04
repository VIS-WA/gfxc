// gfx_layers.h - generic, table-driven layer wrappers over gfx_hal.h (what gfxc-generated code calls).
// conv2d / depthwise kh x kw (k x kw; kw 0 = square), stride s, any cin/cout, on the 2D engine with P/N accumulators:
//   input  : int8 NHWC (or raw bytes through an input LUT), B images back to back
//   pack   : CPU writes the input into zero-point padded RGBA planes (s*s phase planes per source plane when s > 1);
//            conv: one broadcast plane per input channel; depthwise: plane p lane j = input channel (4p+j)/mult
//   engine : clear P/N accumulators (one RGBA plane per 4 output channels and sign), one MAC blit per table entry
//            (group, sign, source plane, tap) with the four lane coefficients; B images stacked vertically so each
//            blit covers the whole batch (batching)
//   combine: CPU  y = clamp(zp_out + ((bias[o] + gmul[o]*(P - N) + 2^(shift-1)) >> shift), act_min, act_max) -> int8
//            NHWC. The requant (multiplier/shift/zero points) is folded into the coefficients, bias and gmul by the
//            compiler; act_min/act_max are applied here.
// pointwise / CPU conv: CMSIS-NN (gfx_cpu_conv, gfx_cpu_dwconv). LUT activation and elementwise ops: gfx_*_cpu
// twins and HAL ops on u8 planes.
#ifndef GFX_LAYERS_H
#define GFX_LAYERS_H

#include "gfx_hal.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint16_t g;            // output group (output channels 4g..4g+3 = lanes 0..3)
    uint16_t src;          // source plane (conv: input channel; depthwise: plane index)
    uint8_t  ky, kx;       // tap
    uint8_t  neg;          // 0 -> P accumulator, 1 -> N accumulator
    uint8_t  _pad;
    uint32_t coef;         // engine-native lane coefficients, byte j = lane j
} gfx_tap_t;

enum { GFX_CONV = 0, GFX_DW = 1 };
#define GFX_MAX_STRIDE 8

typedef struct {
    uint8_t  kind;         // GFX_CONV / GFX_DW
    uint8_t  k, stride, pad_t, pad_l, mult;   // mult: depthwise multiplier (cout = cin*mult)
    uint16_t h, w, cin, ho, wo, cout;
    int16_t  zp_in, zp_out, act_min, act_max;  // int8 domain; pad value = zp_in (u8: 128 + zp_in)
    uint8_t  shift;        // combine fixed point
    const int32_t *bias;   // [cout] Q(shift), without zp_out (includes the floor-bias correction)
    const int32_t *gmul;   // [cout] Q(shift) scale of (P - N); NULL = 1 << shift (gamma 1); |gmul| < 2^22
    uint32_t ntap;
    const gfx_tap_t *taps; // recommended order: by (g, neg) so the accumulator binding changes rarely
    const uint8_t *in_lut; // optional: u = in_lut[byte] instead of u = byte ^ 0x80 (e.g. MNIST CNN raw image -> u8)
    uint8_t  kw;           // kernel width for a kh x kw kernel (k = kh); 0 = k (square). Last, so positional
                           // initializers of square layers stay valid
} gfx_conv_t;

typedef struct {
    const gfx_conv_t *L;
    int batch;
    uint16_t nsrc, nph, PH, PW, G, AW, AH;   // source planes, phases, plane rows/image, plane width, groups, acc w/h
    uint32_t *planes, *acc;
    gfx_buf_t pbuf, abuf;                    // whole plane / accumulator allocations as 2D buffers
    gfx_cl_t *cl;
    int gpu_inlut;                           // input pack recorded on the engine (cin 1; gfx_conv_init_inlut)
} gfx_conv_inst_t;

// sizes in 32-bit words for B images
size_t gfx_conv_plane_words(const gfx_conv_t *L, int batch);
size_t gfx_conv_acc_words(const gfx_conv_t *L, int batch);

// Fill plane borders with the pad value and record the layer's list into cl (once, at boot).
// planes/acc: GFX_GPU_MEM memory of the sizes above (same memory type). raw/lut: optional engine input-LUT path
// (cin == 1, stride 1): raw is an L8 buffer holding B images of h x w (rows b*h..), lut the engine table of in_lut.
int  gfx_conv_init(gfx_conv_inst_t *I, const gfx_conv_t *L, int batch, uint32_t *planes, uint32_t *acc,
                   gfx_cl_t *cl, const gfx_buf_t *raw, const gfx_lut_t *lut);
// Engine input pack for single-source-plane layers (conv or depthwise with cin 1, any stride the HAL decimates: 1, 2,
// 4): per image, stride 1 records one LUT blit of the input rows into the padded broadcast plane; stride s > 1 first
// decimates every input phase exactly into tmp (s:1 point sampling) and then LUTs each phase into its phase plane.
// raw: L8 view of the B stacked input images (rows b*h..) in the engine memory; lut: gfx_lut_build of the u8 table
// (int8 input: byte ^ 0x80); tmp: gfx_conv_inlut_tmp_bytes() bytes of engine memory (NULL for stride 1). gfx_conv_pack
// is then a no-op. EINVAL if a phase's decimation would read past its image (odd sizes the runtime does not split).
size_t gfx_conv_inlut_tmp_bytes(const gfx_conv_t *L, int batch);
// (gated plans): write the pad value into every plane word again, as gfx_conv_init did, after the engine
// memory holding the planes was powered down (its content is lost); pack / the list rewrite the interior each frame.
void gfx_conv_repad(const gfx_conv_inst_t *I);
int  gfx_conv_init_inlut(gfx_conv_inst_t *I, const gfx_conv_t *L, int batch, uint32_t *planes, uint32_t *acc,
                         gfx_cl_t *cl, const gfx_buf_t *raw, const gfx_lut_t *lut, uint8_t *tmp);
void gfx_conv_pack(const gfx_conv_inst_t *I, const uint8_t *in);     // B images, NHWC bytes (int8 or raw)
void gfx_conv_combine(const gfx_conv_inst_t *I, int8_t *out);         // B images, NHWC int8 (DSP SIMD / Helium)
void gfx_conv_combine_scalar(const gfx_conv_inst_t *I, int8_t *out);  // reference (bit-identical, slower)
// Combine straight into the padded input planes of the next recorded conv `next` (skip its pack); also to
// NHWC out unless out is NULL. Same plane contents as gfx_conv_pack(next, out).
void gfx_conv_combine_into(const gfx_conv_inst_t *I, int8_t *out, const gfx_conv_inst_t *next);
int  gfx_conv_combine_mode(const gfx_conv_inst_t *I, int g);           // 0 scalar, 1 u8sat, 2 s16, 3 gen (group g)
extern uint8_t gfx_combine_use_mve;      // Helium combine on MVE targets (default GFX_USE_MVE, 0 until board-checked)
static inline int gfx_conv_start(const gfx_conv_inst_t *I) { return gfx_cl_submit(I->cl); }
static inline int gfx_conv_wait(const gfx_conv_inst_t *I) { return gfx_cl_wait(I->cl); }
int  gfx_conv_run(const gfx_conv_inst_t *I, const uint8_t *in, int8_t *out);   // pack, submit, wait, combine

// ---------------------------------------------------------------- CPU kernels
void gfx_lut_cpu(uint8_t *out, const uint8_t *in, int n, const uint8_t table[256]);
enum { GFX_ELT_ADD = 0, GFX_ELT_MAX = 1, GFX_ELT_MIN = 2, GFX_ELT_SATSUB = 3 };
void gfx_eltwise_cpu(int op, uint8_t *out, const uint8_t *a, const uint8_t *b, int n);   // u8 lanes, saturating
// constant pad of B NHWC byte tensors h x w x c by (pt, pb) rows, (pl, pr) columns, (pc0, pc1) channels
void gfx_pad_cpu(uint8_t *out, const uint8_t *in, int batch, int h, int w, int c, int pt, int pb, int pl, int pr,
                 int pc0, int pc1, uint8_t value);
// Engine twin of gfx_eltwise_cpu on u8 planes (records into the open list). tmp: scratch for max/min/satsub.
// Exact for int8 tensors (u8 = int8 ^ 0x80) when inputs and output share scale and zero point and, for add, the zero
// point is -128 (u8 0 = real 0); the compiler checks these conditions.
int  gfx_eltwise_rec(int op, const gfx_buf_t *d, const gfx_buf_t *a, const gfx_buf_t *b, const gfx_buf_t *tmp);

// 2x2 / stride-2 pooling on u8 planes, recorded into the open list. d: w x h; s: 2w x 2h view.
// max: 4 phase decimations + 3 max recipes (exact); tmp: 5 scratch buffers of d's size.
int  gfx_maxpool2_rec(const gfx_buf_t *d, const gfx_buf_t *s, const gfx_buf_t tmp[5]);
// avg: one 2:1 bilinear resample (NEMA rule t=(7a+9b)>>4 ...; not the int8 reference average, best-effort mode)
int  gfx_avgpool2_rec(const gfx_buf_t *d, const gfx_buf_t *s);
// NHWC bytes <-> 4-channel group planes for engine pooling: plane g pixel (r, x) = word planes[(g*rows + r)*stride + x]
// (lane j = channel 4g + j), rows = B*H; xorv 0x80808080 maps int8 <-> u8 offset bytes. Word loop when c % 4 == 0.
void gfx_c4_from_nhwc(uint32_t *planes, const uint8_t *in, int rows, int w, int c, int stride, uint32_t xorv);
void gfx_c4_to_nhwc(uint8_t *out, const uint32_t *planes, int rows, int w, int c, int stride, uint32_t xorv);
void gfx_maxpool2_cpu(uint8_t *out, const uint8_t *in, int w, int h, int lanes);   // u8 twin, in 2w x 2h x lanes
// Max pool, any window / stride, VALID or SAME, exact (gpu_maxpool, recipe maxpool.satsub_phase):
//   pack   : CPU NHWC -> 4-channel u8 *phase planes*: padded pixel (R, X) = (r*sh + py, x*sw + px) goes to plane
//            p = py*nphx + px (py < nphy = min(kh, sh), px < nphx = min(kw, sw)) at (r, x); words
//            planes[((p*NB + k)*Hp + r)*Wp + x], block k = g*B + b (NB = G*B), lane j = channel 4g + j. Padding and
//            out-of-range cells are u8 0 (the minimum, so max is unchanged).
//   engine : running max in place, m = max(m, a) as t = a (-) m, m = sat(m + t) (2 ops; exact). Per plane a window of
//            n taps along x by doubling (shift d = min(w, n - w), window w -> w + d), the column phases into plane
//            (py, 0), the same along rows (stacked blocks; rows past a block's valid count are never output), the row
//            phases into plane (0, 0). Chunks of blk blocks (blk*Hp rows <= the engine's max rows).
//   unpack : CPU plane (0, 0) rows < ho, columns < wo -> NHWC, clamp to [lo, hi] (u8 domain), xor back.
typedef struct {
    uint16_t h, w, c, ho, wo;          // input / output size of one image
    uint8_t  kh, kw, sh, sw, pt, pl;   // window, stride, top / left padding
    uint8_t  nphy, nphx;               // phases used: min(kh, sh), min(kw, sw)
    uint16_t Hp, Wp, G, blk;           // plane rows / width (even) per block, channel groups, blocks per chunk
    uint32_t xorv;                     // 0x80808080 for int8, 0 for uint8
    uint8_t  lo, hi;                   // output clamp in the u8 domain (0, 255: none)
} gfx_mpool_t;
size_t gfx_mpool_words(const gfx_mpool_t *M, int batch);                        // phase planes, 32-bit words
void gfx_mpool_pack(const gfx_mpool_t *M, uint32_t *planes, const uint8_t *in, int batch);
// planes: RGBA8888 buffer of Wp x nphy*nphx*G*batch*Hp px over the planes; t, scr: Wp x blk*Hp px scratch each
int  gfx_mpool_rec(const gfx_mpool_t *M, int batch, const gfx_buf_t *planes, const gfx_buf_t *t, const gfx_buf_t *scr);
void gfx_mpool_unpack(const gfx_mpool_t *M, uint8_t *out, const uint32_t *planes, int batch);
// NHWC bytes <-> 3-channel group planes (RGB888 pixels, ESP32-P4 PPA: the alpha lane does not carry data through the
// SRM/BLEND): plane g pixel (r, x) = bytes planes + ((g*rows + r)*stride + x)*3, byte j = channel 3g + j (j = 0, 1, 2 =
// B, G, R lanes); stride in pixels. Lanes past c are written as the xor byte (xorv & 255).
void gfx_c3_from_nhwc(uint8_t *planes, const uint8_t *in, int rows, int w, int c, int stride, uint8_t xorv);
void gfx_c3_to_nhwc(uint8_t *out, const uint8_t *planes, int rows, int w, int c, int stride, uint8_t xorv);
// out[i] = in[i * step] (rev < 3 PPA LUT output: one element per 3- or 4-byte pixel back to bytes)
void gfx_gather_cpu(uint8_t *out, const uint8_t *in, int n, int step);

// ---------------------------------------------------------------- image / signal CPU kernels (gfxc ops, bit-exact)
void gfx_xor80_cpu(uint8_t *out, const uint8_t *in, int n);                       // int8 <-> u8 offset bytes
void gfx_absdiff_cpu(uint8_t *out, const uint8_t *a, const uint8_t *b, int n, int is_signed);   // |a - b|, sat 255
// engine twin on u8 views (records into the open list): d = |a - b| via two sat-subs and an add (exact);
// n, t: scratch views of d's size; d, n, t, a, b pairwise distinct
int  gfx_absdiff_rec(const gfx_buf_t *d, const gfx_buf_t *a, const gfx_buf_t *b, const gfx_buf_t *n,
                     const gfx_buf_t *t);
void gfx_cconv_cpu(uint8_t *out, const uint8_t *rgb, int n, int wr, int wg, int wb, int shift);  // RGB888 -> 1 ch
typedef struct {           // bilinear resize tables (compiler-computed, TFLite ResizeBilinearInteger)
    uint16_t h, w, c, ho, wo;
    uint8_t is_signed;     // int8 (1) or uint8 (0) values
    const uint16_t *y0, *y1, *x0, *x1;   // source row / column per output row / column
    const int16_t *fy, *fx;              // 10-bit weights of row y1 / column x1
} gfx_resize_bl_t;
void gfx_resize_bilinear_cpu(const gfx_resize_bl_t *R, const uint8_t *in, uint8_t *out, int batch);
typedef struct {           // IIR biquad, direct form I along w per channel (gfxc BIQUAD)
    int64_t b0, b1, b2, a1, a2;
    uint8_t shift, is_signed;
    uint16_t w, c;
    int16_t zi, zo, lo, hi;  // input / output zero points, output dtype range
} gfx_biquad_t;
void gfx_biquad_cpu(const gfx_biquad_t *Q, const uint8_t *in, uint8_t *out, int rows);   // rows = batch * h
void gfx_rgb565_unpack_cpu(uint8_t *out, const uint16_t *in, int n);              // n pixels -> 3n bytes
// (RA8P1 gpu_convert RGB565_UNPACK): D/AVE ARGB8888 pixels (bytes B, G, R, A) -> RGB888 bytes R, G, B; rows of
// w pixels, source row stride in bytes (the engine's 8-byte aligned pitch)
void gfx_bgra_to_rgb_cpu(uint8_t *out, const uint8_t *in, int rows, int w, int stride);
// (RA8P1 gpu_resize of RGB888, the engine has no 3-byte format): RGB888 rows of w pixels (contiguous) -> RGBX
// words (bytes R, G, B, 0xFF) at a destination row stride in bytes, and back (bytes 0..2 of every word, same order;
// source row stride in bytes). Word loops, 4 pixels per 3 / 4 words; the tail of a row byte by byte. Exact byte moves.
void gfx_rgb_to_rgbx_cpu(uint8_t *out, const uint8_t *in, int rows, int w, int stride);
void gfx_rgbx_to_rgb_cpu(uint8_t *out, const uint8_t *in, int rows, int w, int stride);

typedef struct {
    uint16_t h, w, cin, cout, k, stride, pad_t, pad_l, ho, wo, mult;   // mult only for depthwise
    int16_t zp_in, zp_out, act_min, act_max;
    const int8_t *w8;      // conv: OHWI; depthwise: 1HWC (C = cin*mult)
    const int32_t *bias, *m0, *sh;   // per output channel (TFLite requant)
} gfx_cpu_conv_t;
int gfx_cpu_conv(const gfx_cpu_conv_t *d, const int8_t *in, int8_t *out, int batch);     // CMSIS-NN; pointwise = k 1
int gfx_cpu_dwconv(const gfx_cpu_conv_t *d, const int8_t *in, int8_t *out, int batch);

// ESP32-P4 option B (gfxc/codegen/lerp.py): conv / depthwise as convex lerp chains on the PPA blend.
//   phases : CPU builds phase planes Q[i][ry][P] lane j = u_pad[sy*ry + r][3*sx*P + q + sx*j] for (c, q, r) =
//            planes[i] (u = x ^ xorv as u8, padding = pad_u), RGB888, qh rows x qw pixels each
//   engine : per chain: gfx_copy of its first tap, then gfx_ppa_lerp(acc, acc, tap, alpha) per further tap; a tap is
//            the qh x qw plane viewed at pixel (m, mr), size pw x ho; accumulators are ho x pw RGB888 images. Lists
//            are recorded at run time in chunks of GFX_LERP_CHUNK ops into `cl`, which must be the newest list
//            (gfx_cl_begin then reuses its op slots), so any number of passes fits the backend's op pool.
//   combine: y[oy][ox][o] = clamp((c[o] + g[iP]*accP - g[iN]*accN) >> sh), lane j of pixel P = column 3P + j
#ifndef GFX_LERP_CHUNK
#define GFX_LERP_CHUNK 128
#endif
typedef struct {
    uint16_t h, w, cin, ho, wo, co, pw, qh, qw, n_planes, n_chains;
    uint8_t sy, sx, pt, pl, xorv, pad_u, sh;
    int16_t act_min, act_max;
    uint32_t n_passes;
    const uint16_t *pl_c;            // [n_planes] input channel, column phase, row phase
    const uint8_t *pl_q, *pl_r;
    const uint16_t *p_plane;         // [n_passes] in execution order (chain by chain)
    const uint8_t *p_m, *p_mr, *p_alpha;
    const uint32_t *ch_first;        // [n_chains] first pass, pass count
    const uint16_t *ch_len;
    const int16_t *acc_of;           // [co][2] chain (= accumulator) of (o, +), (o, -); -1 none
    const int32_t *g;                // [n_chains] gains
    const int32_t *c;                // [co] constants (bias, offsets, zp_out, rounding)
} gfx_lerp_t;
void gfx_lerp_phases(const gfx_lerp_t *L, uint8_t *planes, const uint8_t *in);
int  gfx_lerp_run(const gfx_lerp_t *L, gfx_cl_t *cl, uint8_t *planes, uint8_t *acc);   // GFX_HAS_PPA_LERP backends
void gfx_lerp_combine(const gfx_lerp_t *L, const uint8_t *acc, uint8_t *out);
// GFX_LAYER_PROFILE builds: CPU cycles spent in these runtime loops, cumulative (the board provides gfx_prof_now)
enum { GFX_PROF_PHASES, GFX_PROF_COMBINE, GFX_PROF_C3_FROM, GFX_PROF_C3_TO, GFX_PROF_LERP_RUN, GFX_PROF_N };
#ifdef GFX_LAYER_PROFILE
uint32_t gfx_prof_now(void);
extern volatile uint32_t gfx_layer_prof[GFX_PROF_N];
#endif
// Helium input pack (opt-in, -DGFX_PACK_MVE=1 on an MVE target; GFX_MVE_EMU: host tests with an intrinsic model).
// Not in the DMA2D unit's renamed copy. gfx_conv_pack runs it first while gfx_pack_use_mve is set (default 1);
// gfx_conv_pack_mve returns 0 for the layouts it leaves to the scalar loops.
#if defined(GFX_PACK_MVE) && GFX_PACK_MVE && !defined(GFX_D2D_RENAMED) && \
    ((defined(__ARM_FEATURE_MVE) && __ARM_FEATURE_MVE) || defined(GFX_MVE_EMU))
#define GFX_PACK_MVE_ON 1
extern uint8_t gfx_pack_use_mve;
int gfx_conv_pack_mve(const gfx_conv_inst_t *I, const uint8_t *in);
#define GFX_PACK_MVE_HOOK(I, in) if (gfx_pack_use_mve && gfx_conv_pack_mve((I), (in))) return;
#else
#define GFX_PACK_MVE_ON 0
#define GFX_PACK_MVE_HOOK(I, in)
#endif

#ifdef __cplusplus
}
#endif
#endif
