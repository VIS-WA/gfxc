// gfx_ppa.c - gfx_hal.h backend for the ESP32-P4 PPA (SRM + BLEND) and its 2D-DMA, ESP-IDF v5.5.
// Execution path: register level ("lean"): this file owns the 2D-DMA channels (TX0 BLEND bg, TX1 BLEND fg, TX2 SRM in,
//                    RX0 BLEND out, RX1 SRM out) and programs the PPA registers itself. Ops are recorded into a list
//                    at boot with their 2D-DMA descriptors already built and written back. Wait mode (gfx_ppa_wait,
// IRQ (default) = a submit starts the first op and returns, the RX SUC_EOF interrupt of
//                    each op starts the next one (program registers, start, trigger) and gfx_cl_wait_wfi sleeps in
//                    WFI until the last; POLL = a submit runs the list op by op (program registers, start, poll the
//                    RX SUC_EOF raw status) with every channel interrupt disabled. No RTOS calls in either mode.
//                    Cache maintenance is per list: at submit the source windows of CPU-written buffers are written
//                    back (esp_cache_msync C2M), at wait the destination windows are invalidated (M2C). Each phase is
//                    timed separately in gfx_ppa_stats (CPU cycles) for the profiler (profiling spec sec. A).
// The IDF-driver path (esp_driver_ppa, blocking) is timed by the profiler app directly (runtime/ppa/prof), for the
// driver-vs-register comparison of the profiling spec. This file must not share the 2D-DMA with the IDF dma2d
// driver: unregister every esp_driver_ppa client (pool released) before gfx_init().
// gfx_ppa_raw() runs one fully parameterised PPA op immediately (alpha pre-ops, A8 foreground, colour key, SRM
// scale / rotate / mirror): the profiler's bit-exactness micro-tests (profiling spec sec. B) use it.
// Arithmetic (descriptor boards/esp32p4.yaml): fill exact; copy = BLEND bypass ("directly outputs the
// background", TRM p.2265); lut = BLEND bypass with an L8 background through the BG CLUT (TRM p.2260; CLUT RAM at
// PPA + 0x400, memory mode); resample 2:1 = SRM scale 0.5 = (a+b+c+d+2)>>2. No MAC, add or sat-sub on
// this engine (gfx_rule() = GFX_RULE_PPA). Chip rev v1.3 has no 1-byte (GRAY8) output: L8 destinations are refused.
// Formats: GFX_RGBA8888 = PPA ARGB8888 (bytes B,G,R,A), GFX_RGB888 = PPA RGB888 (bytes B,G,R), GFX_RGB565 = PPA RGB565
// (blend / fill / lut output and blend input; the LUT's byte output, see gfx_ppa_lut_build565), GFX_L8 = L8
// input only. The 2D-DMA stride is implicit (HA x bytes/pixel): every view's stride must equal bw * fmt.
#include <stdlib.h>
#include <string.h>
#include "sdkconfig.h"
#include "esp_cpu.h"
#include "esp_cache.h"
#include "esp_heap_caps.h"
#include "esp_private/periph_ctrl.h"
#include "hal/ppa_ll.h"
#include "hal/dma2d_ll.h"
#include "hal/dma2d_hal.h"
#include "hal/dma2d_types.h"
#include "soc/dma2d_channel.h"
#include "soc/interrupts.h"
#include "soc/soc.h"                              // SOC_DRAM_LOW / SOC_DRAM_HIGH (HP L2MEM)
#include "esp_intr_alloc.h"
#include "gfx_hal.h"
#include "gfx_ppa.h"
#include "gfx_layers.h"

#ifndef GFX_PPA_MAX_OPS
#define GFX_PPA_MAX_OPS 512                       // recorded ops over all lists (descriptor pool)
#endif
#define TXBG 0
#define TXFG 1
#define TXSRM 2
#define RXBL 0
#define RXSRM 1
#define LINE 128                                  // cache-line alignment of engine-written buffers (board documentation)

enum { K_FILL, K_COPY, K_LUT, K_SRM, K_LERP };

typedef struct {                                  // 3 descriptors per op (unused ones stay zero)
    dma2d_descriptor_align8_t d[3];
} __attribute__((aligned(LINE))) op_desc_t;

typedef struct {
    uint8_t kind, in_cm, out_cm;                  // PPA colour-mode register values
    uint8_t sx_int, sx_frag, sy_int, sy_frag;
    uint8_t fg_cm, alpha;                         // K_LERP: FG colour mode, fixed FG alpha
    uint32_t fill;                                // fill colour word
    const gfx_lut_t *lut;
    op_desc_t *dsc;
    uintptr_t s_lo, s_hi, d_lo, d_hi;             // cache windows (source, destination)
    uintptr_t s2_lo, s2_hi;                       // second source (K_LERP foreground)
    uint16_t hb, vb;
} pop_t;

struct gfx_cl {
    int first, n;                                 // ops [first, first + n) of the global op array
    uint8_t used, open;
};

static struct gfx_cl pool[GFX_MAX_CL];
static int npool, powered;
static gfx_cl_t *cur;
static pop_t ops[GFX_PPA_MAX_OPS];
static op_desc_t *descs;                          // GFX_PPA_MAX_OPS descriptor triples, internal DMA memory
static int nops;
static uint32_t rec_t0;                            // gfx_cl_begin time (gfx_ppa_stats.record_cycles)
static const gfx_lut_t *clut_loaded;
static dma2d_dev_t *dma;
static ppa_dev_t *ppa;
static dma2d_hal_context_t dma_hal;

volatile gfx_ppa_stats_t gfx_ppa_stats;            // CPU cycles per phase (profiler readback)

static inline uint32_t now(void) { return esp_cpu_get_cycle_count(); }

// ---------------------------------------------------------------- formats
static int cm_blend(int fmt)                      // PPA blend / fill colour-mode register value
{
    return fmt == GFX_RGBA8888 ? 0 : fmt == GFX_RGB888 ? 1 : fmt == GFX_RGB565 ? 2 : fmt == GFX_L8 ? 4 : -1;
}
static int cm_srm(int fmt) { return fmt == GFX_RGBA8888 ? 0 : fmt == GFX_RGB888 ? 1 : -1; }
static int pbyte(int fmt)
{
    return fmt == GFX_RGBA8888 ? 5 : fmt == GFX_RGB888 ? 4 : fmt == GFX_RGB565 ? DMA2D_DESCRIPTOR_PBYTE_2B0_PER_PIXEL :
           fmt == GFX_L8 ? DMA2D_DESCRIPTOR_PBYTE_1B0_PER_PIXEL : -1;
}
static int view_ok(const gfx_buf_t *b)
{
    return b && b->base && b->stride == (uint32_t)b->bw * b->fmt &&
           b->x + b->w <= b->bw && b->y + b->h <= b->bh && b->w && b->h && b->bw <= 16383 && b->bh <= 16383;
}
static void window(const gfx_buf_t *b, uintptr_t *lo, uintptr_t *hi)
{
    *lo = (uintptr_t)gfx_px(b, 0, 0);
    *hi = (uintptr_t)gfx_px(b, 0, b->h - 1) + (uintptr_t)b->w * b->fmt;
}
static void desc(dma2d_descriptor_align8_t *d, const gfx_buf_t *b, int hb, int vb, int pb)
{
    memset(d, 0, sizeof *d);
    d->vb_size = (uint32_t)vb; d->hb_length = (uint32_t)hb;
    d->err_eof = 0; d->dma2d_en = 1; d->suc_eof = 1; d->owner = DMA2D_DESCRIPTOR_BUFFER_OWNER_DMA;
    d->va_size = b->bh; d->ha_length = b->bw; d->pbyte = (uint32_t)pb;
    d->y = (uint32_t)b->y; d->x = (uint32_t)b->x;
    d->mode = DMA2D_DESCRIPTOR_BLOCK_RW_MODE_SINGLE;
    d->buffer = b->base; d->next = NULL;
}

// ---------------------------------------------------------------- 2D-DMA channel setup (as dma2d_connect, IDF v5.5)
static void tx_connect(int ch, dma2d_trigger_peripheral_t periph, int sel, int dscr_port)
{
    dma2d_ll_tx_stop(dma, ch);
    dma2d_hal_tx_reset_channel(&dma_hal, ch);
    dma2d_ll_tx_connect_to_periph(dma, ch, periph, sel);
    dma2d_ll_tx_enable_reorder(dma, ch, false);
    dma2d_ll_tx_enable_dscr_port(dma, ch, dscr_port);
    dma2d_ll_tx_enable_owner_check(dma, ch, false);
    dma2d_ll_tx_enable_auto_write_back(dma, ch, false);
    dma2d_ll_tx_enable_eof_mode(dma, ch, true);
    dma2d_ll_tx_enable_descriptor_burst(dma, ch, true);
    dma2d_ll_tx_set_data_burst_length(dma, ch, DMA2D_DATA_BURST_LENGTH_128);
    dma2d_ll_tx_enable_page_bound_wrap(dma, ch, true);
    dma2d_ll_tx_set_macro_block_size(dma, ch, DMA2D_MACRO_BLOCK_SIZE_NONE);
    if ((1 << ch) & DMA2D_LL_TX_CHANNEL_SUPPORT_CSC_MASK) dma2d_ll_tx_configure_color_space_conv(dma, ch, DMA2D_CSC_TX_NONE);
    dma2d_ll_tx_enable_interrupt(dma, ch, UINT32_MAX, false);
    dma2d_ll_tx_clear_interrupt_status(dma, ch, UINT32_MAX);
    if (dscr_port) dma2d_ll_tx_set_dscr_port_block_size(dma, ch, PPA_LL_SRM_DEFAULT_BLOCK_SIZE, PPA_LL_SRM_DEFAULT_BLOCK_SIZE);
}
static void rx_connect(int ch, dma2d_trigger_peripheral_t periph, int sel, int dscr_port)
{
    dma2d_ll_rx_stop(dma, ch);
    dma2d_hal_rx_reset_channel(&dma_hal, ch);
    dma2d_ll_rx_connect_to_periph(dma, ch, periph, sel);
    dma2d_ll_rx_enable_reorder(dma, ch, false);
    dma2d_ll_rx_enable_dscr_port(dma, ch, dscr_port);
    dma2d_ll_rx_enable_owner_check(dma, ch, false);
    dma2d_ll_rx_set_auto_return_owner(dma, ch, DMA2D_DESCRIPTOR_BUFFER_OWNER_CPU);
    dma2d_ll_rx_enable_descriptor_burst(dma, ch, true);
    dma2d_ll_rx_set_data_burst_length(dma, ch, DMA2D_DATA_BURST_LENGTH_128);
    dma2d_ll_rx_enable_page_bound_wrap(dma, ch, true);
    dma2d_ll_rx_set_macro_block_size(dma, ch, DMA2D_MACRO_BLOCK_SIZE_NONE);
    if ((1 << ch) & DMA2D_LL_RX_CHANNEL_SUPPORT_CSC_MASK) dma2d_ll_rx_configure_color_space_conv(dma, ch, DMA2D_CSC_RX_NONE);
    dma2d_ll_rx_enable_interrupt(dma, ch, UINT32_MAX, false);       // off; irq_set() enables SUC_EOF in IRQ mode
    dma2d_ll_rx_clear_interrupt_status(dma, ch, UINT32_MAX);
}

// ---------------------------------------------------------------- engine, power
int gfx_ppa_bypass_fg;                            // 1: bypass ops also start the FG TX channel (profiler probe)

static void shadow_drop(void);
static void ck_off(void)                          // colour keying off as ppa_do_blend() does: low = FF, high = 00
{
    shadow_drop();
    color_pixel_rgb888_data_t lo = {.r = 255, .g = 255, .b = 255}, hi = {0};
    ppa_ll_blend_configure_rx_bg_ck_range(ppa, &lo, &hi);
    ppa_ll_blend_configure_rx_fg_ck_range(ppa, &lo, &hi);
    ppa_ll_blend_set_ck_default_rgb(ppa, &hi);
    ppa_ll_blend_enable_ck_fg_bg_reverse(ppa, false);
}

static int irq_en;                                // SUC_EOF interrupt enabled on RXBL / RXSRM (IRQ wait mode)
static uint16_t bl_hb, bl_vb;                     // block size of the last blend-engine op (0: unknown)
static void connect_all(void)
{
    irq_en = 0;                                   // rx_connect disables every channel interrupt
    tx_connect(TXBG, DMA2D_TRIG_PERIPH_PPA_BLEND, SOC_DMA2D_TRIG_PERIPH_PPA_BLEND_BG_TX, 0);
    tx_connect(TXFG, DMA2D_TRIG_PERIPH_PPA_BLEND, SOC_DMA2D_TRIG_PERIPH_PPA_BLEND_FG_TX, 0);
    tx_connect(TXSRM, DMA2D_TRIG_PERIPH_PPA_SRM, SOC_DMA2D_TRIG_PERIPH_PPA_SRM_TX, 1);
    rx_connect(RXBL, DMA2D_TRIG_PERIPH_PPA_BLEND, SOC_DMA2D_TRIG_PERIPH_PPA_BLEND_RX, 0);
    rx_connect(RXSRM, DMA2D_TRIG_PERIPH_PPA_SRM, SOC_DMA2D_TRIG_PERIPH_PPA_SRM_RX, 1);
}

// after a timeout: reset both peripherals at the clock/reset controller and re-connect every channel. Diag run 1
//: engine resets + channel resets alone left the SRM hung for every later op.
static void recover(void)
{
    PERIPH_RCC_ATOMIC() {
        ppa_ll_enable_bus_clock(false);
        dma2d_ll_enable_bus_clock(0, false);
    }
    powered = 0;
    gfx_power_on();
}
static void irq_alloc(void);
gfx_rule_t gfx_rule(void) { return GFX_RULE_PPA; }
int gfx_powered(void) { return powered; }
int gfx_max_rows(void) { return 16383; }               // 2D-DMA size fields are 14 bit (view_ok; TRM p.831-832)
int gfx_max_cols(void) { return 16383; }

// descriptor pool (GFX_PPA_MAX_OPS x 128 B, DMA-capable internal RAM, one contiguous block): taken at the first
// gfx_reserve / gfx_power_on. Placed constants are allocated after it (gfxc_const_init calls gfx_reserve first),
// so they can never take the block the engine needs (a 200 KB placement left no 64 KB block).
// the generated code sizes the pool to the ops its image records (gfx_ppa_pool_ops, called first by every
// plan's init); without a request (firmware not generated by gfxc) the pool keeps GFX_PPA_MAX_OPS descriptors.
static int pool_n = GFX_PPA_MAX_OPS;              // descriptors in the pool (the last one is gfx_ppa_raw's)
static int pool_req;                              // largest request so far (0: none)
// heap blocks the runtime hands to the engine or to ESP-NN must lie in the HP L2MEM. MALLOC_CAP_INTERNAL alone
// also matches the 8 KB HP TCM and, with CONFIG_ESP_SYSTEM_ALLOW_RTC_FAST_MEM_AS_HEAP, the LP RAM at 0x50108000
// (IDF v5.5 heap/port/esp32p4/memory_layout.c; LP RAM is the lowest-priority INTERNAL match, taken once the L2MEM
// is short): a MiniResNet constant placed at 0x50108380 faulted on the first ESP-NN (PIE, 128-bit) load. Only the
// L2MEM carries MALLOC_CAP_SIMD (128-bit access) and MALLOC_CAP_DMA; the address check guards other IDF versions.
#ifdef MALLOC_CAP_SIMD
#define GFX_HP_CAPS (MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT | MALLOC_CAP_SIMD)
#else
#define GFX_HP_CAPS (MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT | MALLOC_CAP_DMA)
#endif
static int in_hp_l2mem(const void *p, size_t n)
{
    uintptr_t a = (uintptr_t)p;
    return a >= SOC_DRAM_LOW && a + n <= SOC_DRAM_HIGH;
}
static void *hp_alloc(size_t align, size_t n, uint32_t caps)
{
    void *p = heap_caps_aligned_alloc(align, n, caps);
    if (p && !in_hp_l2mem(p, n)) { heap_caps_free(p); p = NULL; }      // never outside the HP L2MEM
    return p;
}
int gfx_reserve(void)
{
    if (!descs) {
        if (pool_req) pool_n = pool_req;
        size_t nb = (size_t)pool_n * sizeof(op_desc_t);
        descs = hp_alloc(LINE, nb, MALLOC_CAP_DMA | GFX_HP_CAPS);
        if (descs) memset(descs, 0, nb);
    }
    return descs ? GFX_OK : GFX_ENOMEM;
}
int gfx_ppa_pool_ops(int n)
{
    if (n < 1 || n > GFX_PPA_MAX_OPS - 1) return GFX_EINVAL;
    int k = n + 1;                                // + gfx_ppa_raw's slot
    if (k > pool_req) pool_req = k;
    if (!descs) return GFX_OK;                    // taken at the first gfx_reserve / gfx_power_on
    if (k <= pool_n) return GFX_OK;
    if (nops || cur) return GFX_ENOMEM;           // a smaller pool holds recorded lists (or one is running): keep it
    heap_caps_free(descs);                        // nothing recorded yet: take the larger pool
    descs = NULL;
    return gfx_reserve();
}

#ifndef GFX_CONST_KEEP
#define GFX_CONST_KEEP (32 * 1024)        // internal heap left free after placing constants (tasks, drivers)
#endif
void *gfx_const_alloc(size_t n, int mem)
{
    if (mem == 1) {
        if (heap_caps_get_free_size(GFX_HP_CAPS) < n + GFX_CONST_KEEP) return NULL;   // HP L2MEM only;
        return hp_alloc(16, n, GFX_HP_CAPS);              // NULL -> the generated code tries PSRAM, then flash
    }
    if (mem == 2) return heap_caps_aligned_alloc(16, n, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    return NULL;
}

int gfx_power_on(void)
{
    if (powered) return GFX_OK;
    if (gfx_reserve()) return GFX_ENOMEM;
    PERIPH_RCC_ATOMIC() {
        dma2d_ll_enable_bus_clock(0, true);
        dma2d_ll_reset_register(0);
        ppa_ll_enable_bus_clock(true);
        ppa_ll_reset_register();
    }
    dma2d_hal_init(&dma_hal, 0);
    dma = dma_hal.dev;
    irq_alloc();
    dma2d_ll_hw_enable(dma, true);
    ppa = PPA_LL_GET_HW;
    connect_all();
    ck_off();
    clut_loaded = NULL;                           // CLUT RAM content is lost with the reset
    shadow_drop();
    bl_hb = bl_vb = 0;
    powered = 1;
    return GFX_OK;
}

static int irq_wait(int wfi);
int gfx_power_gate(void)
{
    if (!powered) return GFX_OK;
    irq_wait(0);                                  // IRQ mode: a list still running finishes first
    PERIPH_RCC_ATOMIC() {
        ppa_ll_enable_bus_clock(false);
        dma2d_ll_enable_bus_clock(0, false);
    }
    powered = 0;
    return GFX_OK;
}

// ESP-IDF v5.5 boot order: cpu_start.c clears .bss before esp_config_l2_cache_mode() shrinks the L2
// cache from the size the boot left (ROM: 256 KB after a power-on / watchdog / system reset; the cache then uses L2MEM
// from 0x4FF80000 up) to CONFIG_CACHE_L2_CACHE_SIZE. After such a reset the part of .bss in [L2MEM end - boot size,
// L2MEM end - configured size) was cache memory during that clear, so it starts with stale data (9,010 non-zero words
// from 0x4FF80000; the SW_CPU_RESET boot after it is clean because the cache keeps its size). IDF keeps its
// own state there too (cache_hal's context, the interrupt handler table, s_cpu_up, ...) when the image's .bss is large.
// Every image that links this runtime must link with -Wl,--wrap=esp_config_l2_cache_mode: the wrap below runs right
// after the resize and, when the boot cache was larger than the configured one, zeroes that part of .bss again and
// sets again the one value IDF wrote there in between (cache_hal_init()'s context, written while the window was cache).
// Boots that start at the configured size (software resets) are left alone. Without the linker option the image does
// not link (undefined __real_esp_config_l2_cache_mode: the wrap's section is retained). -DGFX_P4_BSSFIX=0 drops the
// wrap (A/B checks only).
#ifndef GFX_P4_BSSFIX
#define GFX_P4_BSSFIX 1
#endif
// words zeroed again at boot (0 on a boot without a stale window); 0xFFFFFFFF = no wrap ran (.data: loaded from flash)
volatile uint32_t gfx_p4_bss_fixed __attribute__((section(".data.gfx_p4_bss_fixed"))) = 0xFFFFFFFFu;
volatile uint32_t gfx_p4_l2c_boot __attribute__((section(".data.gfx_p4_l2c_boot"))) = 0;   // boot L2 cache size (B)
#if GFX_P4_BSSFIX
#include "esp_attr.h"
#include "soc/cache_reg.h"
#include "hal/cache_types.h"
#define GFX_P4_L2MEM_END 0x4FFC0000u
extern uint32_t _bss_start_high, _bss_end_high;
extern void __real_esp_config_l2_cache_mode(void);   // defined only under -Wl,--wrap=esp_config_l2_cache_mode
extern void s_cache_hal_init_ctx(void);               // hal/cache_hal.c (IDF v5.5): the context cache_hal_init() sets
extern void s_update_cache_state(uint32_t cache_level, cache_type_t type, bool en);
__attribute__((retain, used)) void IRAM_ATTR __wrap_esp_config_l2_cache_mode(void)
{
    uint32_t conf = REG_READ(CACHE_L2_CACHE_CACHESIZE_CONF_REG), boot = 0;
    for (uint32_t kb = 128, bit = CACHE_L2_CACHE_CACHESIZE_128K_S; kb <= 512; kb *= 2, bit++)
        if (conf & (1u << bit)) boot = kb * 1024u;
    __real_esp_config_l2_cache_mode();
    gfx_p4_l2c_boot = boot;
    uint32_t n = 0;
    if (boot > (uint32_t)CONFIG_CACHE_L2_CACHE_SIZE) {
        uintptr_t lo = (uintptr_t)&_bss_start_high, hi = (uintptr_t)&_bss_end_high;
        uintptr_t w_lo = GFX_P4_L2MEM_END - boot, w_hi = GFX_P4_L2MEM_END - (uintptr_t)CONFIG_CACHE_L2_CACHE_SIZE;
        if (lo < w_lo) lo = w_lo;
        if (hi > w_hi) hi = w_hi;
        for (volatile uint32_t *q = (volatile uint32_t *)lo; (uintptr_t)q < hi; q++, n++) *q = 0;
        s_cache_hal_init_ctx();                       // cache_hal_init() ran between the clear and the resize
        s_update_cache_state(1, CACHE_TYPE_ALL, true);
        s_update_cache_state(2, CACHE_TYPE_ALL, true);
    }
    gfx_p4_bss_fixed = n;
}
#endif

int gfx_init(void) { return gfx_power_on(); }

// The CLUT RAM is reloaded only when an op's palette pointer differs from the loaded one (clut_loaded); rebuilding the
// loaded palette in place must force a reload (a rebuilt palette replayed the previous table without this)
void gfx_lut_build(gfx_lut_t *lut, const uint8_t table[256])
{
    for (int i = 0; i < 256; i++) lut->pal[i] = 0xFF000000u | 0x00010101u * table[i];   // ARGB: A 255, B=G=R=t
    if (lut == clut_loaded) clut_loaded = NULL;
}
void gfx_lut_build4(gfx_lut_t *lut, const uint32_t table[256])
{
    for (int i = 0; i < 256; i++) lut->pal[i] = table[i];
    if (lut == clut_loaded) clut_loaded = NULL;
}

// byte output of a LUT on chip rev v1.3 (no 1-byte destination). gfx_lut into a GFX_RGB565 view with a palette
// from gfx_ppa_lut_build565 (gfx_ppa.h) writes table[x] as the low byte of every 2-byte pixel (the BLEND output's
// ARGB8888 -> RGB565 conversion truncates: 0/8192 random entries off); after the list's wait the
// CPU takes every 2nd byte: PIE (esp.vunzip.8, 16 output bytes per iteration) where out / px are 16-byte aligned, the
// portable gfx_gather_cpu word loop for the rest. Measured at 360 MHz, 192x192 L2MEM: 0.84 CPU cyc/byte (in-cache
// 9216 B: 0.44) vs 4.39 for the word loop (p4 run7).
static void unpack2_pie(uint8_t *out, const uint8_t *px, int n16)
{
    __asm__ volatile("1: esp.vld.128.ip q0, %1, 16\n"
                     "   esp.vld.128.ip q1, %1, 16\n"
                     "   esp.vunzip.8 q0, q1\n"          // q0 = even bytes (low byte of each RGB565 pixel), q1 = odd
                     "   esp.vst.128.ip q0, %0, 16\n"
                     "   addi %2, %2, -16\n"
                     "   bnez %2, 1b\n"
                     : "+r"(out), "+r"(px), "+r"(n16) : : "memory");
}
void gfx_ppa_lut_unpack(uint8_t *out, const uint8_t *px, int n)
{
    int k = 0;
    if (n >= 16 && (((uintptr_t)out | (uintptr_t)px) & 15) == 0) {
        k = n & ~15;
        unpack2_pie(out, px, k);
    }
    if (k < n) gfx_gather_cpu(out + k, px + 2 * k, n - k, 2);
}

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
    cl->first = nops; cl->n = 0; cl->open = 1; cur = cl;
    rec_t0 = now();
    return GFX_OK;
}
int gfx_cl_end(gfx_cl_t *cl)
{
    if (!cl || cur != cl) return GFX_ESTATE;
    if (cl->n)                                    // descriptors -> memory once (the DMA reads them on every replay)
        esp_cache_msync(&descs[cl->first], (size_t)cl->n * sizeof(op_desc_t), ESP_CACHE_MSYNC_FLAG_DIR_C2M);
    cl->open = 0; cur = NULL;
    gfx_ppa_stats.record_cycles += now() - rec_t0;   // recording + descriptor write-back
    gfx_ppa_stats.lists_recorded++;
    return GFX_OK;
}
int gfx_barrier(void) { return cur ? GFX_OK : GFX_ESTATE; }   // ops run strictly in order (each polled to EOF)

static pop_t *new_op(int kind)
{
    if (!cur) return NULL;
    if (nops >= pool_n - 1) return NULL;                     // last descriptor slot: gfx_ppa_raw()
    pop_t *o = &ops[nops];
    memset(o, 0, sizeof *o);
    o->kind = (uint8_t)kind;
    o->dsc = &descs[nops];
    memset(o->dsc, 0, sizeof *o->dsc);
    nops++; cur->n++;
    return o;
}

// ---------------------------------------------------------------- recording
int gfx_fill(const gfx_buf_t *d, uint32_t value)
{
    if (!view_ok(d)) return GFX_EINVAL;
    if (d->fmt == GFX_L8) return GFX_ENOTSUP;                          // GRAY8 output: chip rev >= 3.0 only
    pop_t *o = new_op(K_FILL);
    if (!o) return cur ? GFX_ENOMEM : GFX_ESTATE;
    o->out_cm = (uint8_t)cm_blend(d->fmt);
    o->fill = value;
    o->hb = d->w; o->vb = d->h;
    desc(&o->dsc->d[2], d, d->w, d->h, pbyte(d->fmt));                // out: hw_exec takes RX from d[2]
    window(d, &o->d_lo, &o->d_hi);
    return GFX_OK;
}

static int bypass(int kind, const gfx_buf_t *d, const gfx_buf_t *s, const gfx_lut_t *lut)
{
    if (!view_ok(d) || !view_ok(s) || s->w < d->w || s->h < d->h) return GFX_EINVAL;
    if (d->fmt == GFX_L8) return GFX_ENOTSUP;
    if (s->fmt == GFX_L8 && !lut) return GFX_ENOTSUP;                  // L8 needs the CLUT (gfx_lut)
    pop_t *o = new_op(kind);
    if (!o) return cur ? GFX_ENOMEM : GFX_ESTATE;
    o->in_cm = (uint8_t)cm_blend(s->fmt); o->out_cm = (uint8_t)cm_blend(d->fmt); o->lut = lut;
    o->hb = d->w; o->vb = d->h;
    desc(&o->dsc->d[0], s, d->w, d->h, pbyte(s->fmt));                // BG
    desc(&o->dsc->d[1], s, d->w, d->h, pbyte(s->fmt));                // FG (unused by bypass; same block size)
    desc(&o->dsc->d[2], d, d->w, d->h, pbyte(d->fmt));                // out
    window(s, &o->s_lo, &o->s_hi);
    window(d, &o->d_lo, &o->d_hi);
    return GFX_OK;
}
int gfx_copy(const gfx_buf_t *d, const gfx_buf_t *s) { return bypass(K_COPY, d, s, NULL); }
// d = PPA source-over of fg (alpha fixed to `alpha`) on an opaque bg: the blend engine's lerp, exact rule
// gfxc.rules.ppa_srcover (boards/esp32p4.yaml caps.blend.lerp.rule; equal to the measured table).
// bg / fg / d RGB888 or RGBA8888 views of the same size; d may alias bg (in-place chains).
int gfx_ppa_lerp(const gfx_buf_t *d, const gfx_buf_t *bg, const gfx_buf_t *fg, uint8_t alpha)
{
    if (!view_ok(d) || !view_ok(bg) || !view_ok(fg) || bg->w < d->w || bg->h < d->h || fg->w < d->w || fg->h < d->h)
        return GFX_EINVAL;
    if (cm_blend(d->fmt) < 0 || d->fmt == GFX_L8 || cm_blend(bg->fmt) < 0 || bg->fmt == GFX_L8 || cm_blend(fg->fmt) < 0 ||
        fg->fmt == GFX_L8) return GFX_ENOTSUP;
    pop_t *o = new_op(K_LERP);
    if (!o) return cur ? GFX_ENOMEM : GFX_ESTATE;
    o->in_cm = (uint8_t)cm_blend(bg->fmt); o->fg_cm = (uint8_t)cm_blend(fg->fmt); o->out_cm = (uint8_t)cm_blend(d->fmt);
    o->alpha = alpha; o->hb = d->w; o->vb = d->h;
    desc(&o->dsc->d[0], bg, d->w, d->h, pbyte(bg->fmt));
    desc(&o->dsc->d[1], fg, d->w, d->h, pbyte(fg->fmt));
    desc(&o->dsc->d[2], d, d->w, d->h, pbyte(d->fmt));
    window(bg, &o->s_lo, &o->s_hi);
    window(fg, &o->s2_lo, &o->s2_hi);
    window(d, &o->d_lo, &o->d_hi);
    return GFX_OK;
}
int gfx_lut(const gfx_buf_t *d, const gfx_buf_t *s, const gfx_lut_t *lut)
{
    if (!s || s->fmt != GFX_L8 || !lut) return GFX_EINVAL;
    return bypass(K_LUT, d, s, lut);
}

int gfx_resample(const gfx_buf_t *d, const gfx_buf_t *s, int filter)
{
    if (!view_ok(d) || !view_ok(s) || filter != GFX_FILTER_BILINEAR) return GFX_EINVAL;
    if (cm_srm(d->fmt) < 0 || cm_srm(s->fmt) < 0) return GFX_ENOTSUP;
    if (s->base == d->base) return GFX_EINVAL;                         // SRM in and out must differ
    // scale per axis in 1/16 steps; only exact ratios are accepted (output = floor(scale * in) must equal d's size)
    int fx = (16 * d->w) / s->w, fy = (16 * d->h) / s->h;
    if (fx < 1 || fy < 1 || fx * s->w != 16 * d->w || fy * s->h != 16 * d->h || fx >= 16 * 256 || fy >= 16 * 256)
        return GFX_ENOTSUP;
    pop_t *o = new_op(K_SRM);
    if (!o) return cur ? GFX_ENOMEM : GFX_ESTATE;
    o->in_cm = (uint8_t)cm_srm(s->fmt); o->out_cm = (uint8_t)cm_srm(d->fmt);
    o->sx_int = (uint8_t)(fx >> 4); o->sx_frag = (uint8_t)(fx & 15);
    o->sy_int = (uint8_t)(fy >> 4); o->sy_frag = (uint8_t)(fy & 15);
    desc(&o->dsc->d[0], s, s->w, s->h, pbyte(s->fmt));
    desc(&o->dsc->d[2], d, 2, 2, pbyte(d->fmt));       // SRM RX: hb/vb written back by the DMA (ppa_srm.c uses 2)
    window(s, &o->s_lo, &o->s_hi);
    window(d, &o->d_lo, &o->d_hi);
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
// explicit 16.16 mappings are a D/AVE path; this backend resamples with gfx_resample / gfx_decimate
int gfx_resample_map(const gfx_buf_t *d, const gfx_buf_t *s, int filter, int32_t u0, int32_t v0, int32_t stepx,
                     int32_t stepy)
{ (void)d; (void)s; (void)filter; (void)u0; (void)v0; (void)stepx; (void)stepy; return GFX_ENOTSUP; }
int gfx_decimate(const gfx_buf_t *d, const gfx_buf_t *s, int r, int px, int py)
{ (void)d; (void)s; (void)r; (void)px; (void)py; return GFX_ENOTSUP; }   // SRM 1/2 averages, no point sampling

// ---------------------------------------------------------------- execution (lean path)
static void load_clut(const gfx_lut_t *lut)
{
    uint32_t t0 = now();
    ppa_ll_blend_enable_clut_mem(ppa);
    ppa_ll_configure_clut_access_mode(ppa, false);                     // memory mode: PPA + 0x400 (BG)
    for (int i = 0; i < 256; i++) ppa_ll_blend_wr_rx_bg_clut_data_by_mem(ppa, (uint32_t)i, lut->pal[i]);
    clut_loaded = lut;
    gfx_ppa_stats.clut_cycles += now() - t0;
    gfx_ppa_stats.clut_loads++;
}

// RX raw status: dma2d_ll_rx_get_interrupt_status() reads IN_INT_ST (= raw & enable), and this path leaves every
// channel interrupt disabled (no ISR), so poll IN_INT_RAW instead. IN_INT_CLR clears the raw bit.
static inline uint32_t rx_raw(int ch)
{
    return ((volatile dma2d_in_int_raw_chn_reg_t *)DMA2D_LL_IN_CHANNEL_GET_REG_ADDR(dma, ch, in_int_raw))->val;
}

static int wait_rx(int ch)
{
    uint32_t t0 = now();
    while (!(rx_raw(ch) & DMA2D_LL_EVENT_RX_SUC_EOF)) {
        if (now() - t0 > GFX_PPA_TIMEOUT_CYCLES) { gfx_ppa_stats.timeouts++; recover(); return GFX_EHW; }
    }
    dma2d_ll_rx_clear_interrupt_status(dma, ch, UINT32_MAX);
    gfx_ppa_stats.engine_cycles += now() - t0;
    return GFX_OK;
}

// ---------------------------------------------------------------- one op: registers, then DMA, then trigger
// Board run with the IDF order (start the 2D-DMA, then write the PPA registers) the engine starts on
// the first pixels with the PREVIOUS op's configuration (blend sweep: the first 5-40 pixels carry the previous alpha;
// stale output colour mode, rotation and mirror broke the ARGB outputs and the SRM moves; a changed SRM geometry
// hung). Default here: write every register first, then start RX and TX, then trigger (gfx_ppa_order = 0).
// gfx_ppa_order = 1 restores the IDF order and gfx_ppa_reconnect = 1 re-connects the channels before every op (what
// esp_driver_ppa does per transaction): both only for the diagnostic image.
int gfx_ppa_order = 0;
int gfx_ppa_reconnect = GFX_PPA_RECONNECT_EACH_OP;
// Blend engine transfer mode (bypass / fill / blend) is latched only by blend_trans_mode_update (ppa_struct.h), and the
// engine stays enabled after an op. Diag run 1 (variant 0): a blend right after a bypass op (copy, LUT, RGB565
// convert) timed out every time, while blend after blend, bypass after anything and every SRM op were exact: data
// reaching the still-enabled engine before the update is processed in the previous op's mode. gfx_ppa_modefix picks
// the remedy. Diag2 (6 x 6 op transition matrix, each pair after a peripheral reset): RESET (blend_rst pulse
// before every blend-engine op) 0 bad pairs and a mixed fill/copy/lut/resample list exact on 3 replays -> default;
// NONE 7 bad pairs (bypass/blend -> lut or blend hang); TRIGGER_FIRST (latch the mode before the DMA starts) 3 bad
// (copy/blend -> lut); DISABLE (blend_en 0 + update after each op) 18 bad, the engine never restarts cleanly.
int gfx_ppa_modefix = GFX_PPA_MODEFIX;
static inline void blend_trigger(void)
{
    ppa->blend_trans_mode.blend_en = 1;
    ppa->blend_trans_mode.blend_trans_mode_update = 1;
}

typedef struct {
    uint8_t engine, bypass, in_cm, fg_cm, out_cm;
    uint8_t bg_am, bg_av, fg_am, fg_av, fg_rgb[3];
    uint8_t ck_bg_en, ck_fg_en, ck_rev, ck_bg[6], ck_fg[6], ck_def[3];
    uint16_t hb, vb;
    uint32_t fill;
    uint8_t rot, mx, my, sxi, sxf, syi, syf;
} hw_t;

static void pre_op(int engine_srm)
{
    if (!gfx_ppa_reconnect) return;
    if (engine_srm) { tx_connect(TXSRM, DMA2D_TRIG_PERIPH_PPA_SRM, SOC_DMA2D_TRIG_PERIPH_PPA_SRM_TX, 1);
                      rx_connect(RXSRM, DMA2D_TRIG_PERIPH_PPA_SRM, SOC_DMA2D_TRIG_PERIPH_PPA_SRM_RX, 1); }
    else { tx_connect(TXBG, DMA2D_TRIG_PERIPH_PPA_BLEND, SOC_DMA2D_TRIG_PERIPH_PPA_BLEND_BG_TX, 0);
           tx_connect(TXFG, DMA2D_TRIG_PERIPH_PPA_BLEND, SOC_DMA2D_TRIG_PERIPH_PPA_BLEND_FG_TX, 0);
           rx_connect(RXBL, DMA2D_TRIG_PERIPH_PPA_BLEND, SOC_DMA2D_TRIG_PERIPH_PPA_BLEND_RX, 0); }
}

static void post_bypass(void);

// Shadow registers (gfx_ppa_shadow = 1): a PPA register write from the CPU is slow (~1.5k cycles of setup for
// ~25 configuration writes per blend op, vs 0.5k on the code), so hw_regs() can skip every field whose value
// equals the one it wrote last. The shadow is dropped whenever the hardware may have changed under it: power-on,
// recover() (both via gfx_power_on), ck_off() of the raw path. Whether blend_rst (GFX_PPA_MODEFIX_RESET) also clears
// the configuration registers was checked by prof_diag3: shadow + RESET exact on a 24-op mixed list (fill, copy,
// two LUTs, SRM 0.5, lerps of varied alpha / size) over 2 replays, per-op fixed cost of blend ops 2.0k -> 1.0k cycles.
int gfx_ppa_shadow = GFX_PPA_SHADOW;
static hw_t sh_srm, sh_bl;
static uint8_t sv_srm, sv_bl, sv_blcfg, sv_fill, sv_bl_engine = 0xff;   // sv_bl: out_cm/hb/vb; sv_blcfg: blend-only
static void shadow_drop(void) { sv_srm = sv_bl = sv_blcfg = sv_fill = 0; sv_bl_engine = 0xff; }

#define CH(sh, sv, f) (!(sv) || h->f != (sh).f)
#define CH3(sh, sv, f) (!(sv) || memcmp(h->f, (sh).f, sizeof h->f))
static void hw_regs(const hw_t *h)
{
    if (h->engine == GFX_PPA_SRM) {
        int v = gfx_ppa_shadow && sv_srm;
        if (CH(sh_srm, v, in_cm)) ppa->sr_color_mode.sr_rx_cm = h->in_cm;
        if (CH(sh_srm, v, out_cm)) ppa->sr_color_mode.sr_tx_cm = h->out_cm;
        if (!v) { ppa_ll_srm_enable_rx_byte_swap(ppa, false); ppa_ll_srm_enable_rx_rgb_swap(ppa, false); }
        if (CH(sh_srm, v, bg_am) || CH(sh_srm, v, bg_av))
            ppa_ll_srm_configure_rx_alpha(ppa, (ppa_alpha_update_mode_t)h->bg_am, h->bg_av);
        if (CH(sh_srm, v, rot)) ppa_ll_srm_set_rotation_angle(ppa, (ppa_srm_rotation_angle_t)h->rot);
        if (CH(sh_srm, v, sxi) || CH(sh_srm, v, sxf)) ppa_ll_srm_set_scaling_x(ppa, h->sxi, h->sxf);
        if (CH(sh_srm, v, syi) || CH(sh_srm, v, syf)) ppa_ll_srm_set_scaling_y(ppa, h->syi, h->syf);
        if (CH(sh_srm, v, mx)) ppa_ll_srm_enable_mirror_x(ppa, h->mx);
        if (CH(sh_srm, v, my)) ppa_ll_srm_enable_mirror_y(ppa, h->my);
        sh_srm = *h; sv_srm = 1;
        return;
    }
    int v = gfx_ppa_shadow && sv_bl;
    if (CH(sh_bl, v, out_cm)) ppa->blend_color_mode.blend_tx_cm = h->out_cm;
    if (CH(sh_bl, v, hb)) ppa->blend_tx_size.blend_hb = h->hb;
    if (CH(sh_bl, v, vb)) ppa->blend_tx_size.blend_vb = h->vb;
    int vf = gfx_ppa_shadow && sv_fill;
    if (h->engine == GFX_PPA_FILL) {
        if (CH(sh_bl, vf, fill)) ppa->blend_fix_pixel.blend_tx_fix_pixel = h->fill;
        ppa->blend_trans_mode.blend_bypass = 0;                      // transfer mode: always written (latched by
        ppa->blend_trans_mode.blend_fix_pixel_fill_en = 1;           //  the trigger; blend_rst may clear it)
        sh_bl.out_cm = h->out_cm; sh_bl.hb = h->hb; sh_bl.vb = h->vb; sh_bl.fill = h->fill; sh_bl.bypass = 0;
        sv_bl = 1; sv_fill = 1; sv_bl_engine = GFX_PPA_FILL;
        return;
    }
    v = gfx_ppa_shadow && sv_blcfg;                            // blend-only fields
    if (CH(sh_bl, v, in_cm)) ppa->blend_color_mode.blend0_rx_cm = h->in_cm;   // 4 = L8 (field written directly: v5.5
    if (CH(sh_bl, v, fg_cm)) ppa->blend_color_mode.blend1_rx_cm = h->fg_cm;   //  LL has the L8 case commented out)
    if (!v) {
        ppa_ll_blend_enable_rx_bg_byte_swap(ppa, false);
        ppa_ll_blend_enable_rx_bg_rgb_swap(ppa, false);
        ppa_ll_blend_enable_rx_fg_byte_swap(ppa, false);
        ppa_ll_blend_enable_rx_fg_rgb_swap(ppa, false);
    }
    if (CH(sh_bl, v, bg_am) || CH(sh_bl, v, bg_av))
        ppa_ll_blend_configure_rx_bg_alpha(ppa, (ppa_alpha_update_mode_t)h->bg_am, h->bg_av);
    if (CH(sh_bl, v, fg_am) || CH(sh_bl, v, fg_av))
        ppa_ll_blend_configure_rx_fg_alpha(ppa, (ppa_alpha_update_mode_t)h->fg_am, h->fg_av);
    if (CH3(sh_bl, v, fg_rgb)) {
        color_pixel_rgb888_data_t rgb = {.r = h->fg_rgb[0], .g = h->fg_rgb[1], .b = h->fg_rgb[2]};
        ppa_ll_blend_set_rx_fg_fix_rgb(ppa, &rgb);
    }
    if (CH(sh_bl, v, ck_bg_en) || CH(sh_bl, v, ck_fg_en) || CH(sh_bl, v, ck_rev) || CH3(sh_bl, v, ck_bg) ||
        CH3(sh_bl, v, ck_fg) || CH3(sh_bl, v, ck_def)) {
        color_pixel_rgb888_data_t lo = {.r = 255, .g = 255, .b = 255}, hi = {0};
        color_pixel_rgb888_data_t bl = {.r = h->ck_bg[0], .g = h->ck_bg[1], .b = h->ck_bg[2]},
                                  bh = {.r = h->ck_bg[3], .g = h->ck_bg[4], .b = h->ck_bg[5]},
                                  fl = {.r = h->ck_fg[0], .g = h->ck_fg[1], .b = h->ck_fg[2]},
                                  fh = {.r = h->ck_fg[3], .g = h->ck_fg[4], .b = h->ck_fg[5]},
                                  dv = {.r = h->ck_def[0], .g = h->ck_def[1], .b = h->ck_def[2]};
        ppa_ll_blend_configure_rx_bg_ck_range(ppa, h->ck_bg_en ? &bl : &lo, h->ck_bg_en ? &bh : &hi);
        ppa_ll_blend_configure_rx_fg_ck_range(ppa, h->ck_fg_en ? &fl : &lo, h->ck_fg_en ? &fh : &hi);
        ppa_ll_blend_set_ck_default_rgb(ppa, (h->ck_bg_en && h->ck_fg_en) ? &dv : &hi);
        ppa_ll_blend_enable_ck_fg_bg_reverse(ppa, h->ck_rev);
    }
    ppa->blend_trans_mode.blend_bypass = h->bypass;
    ppa->blend_trans_mode.blend_fix_pixel_fill_en = 0;
    uint32_t keep_fill = sh_bl.fill;
    sh_bl = *h; sh_bl.fill = keep_fill;
    sv_bl = sv_blcfg = 1; sv_bl_engine = GFX_PPA_BLEND;
}
#undef CH
#undef CH3

// Wait mode. IRQ: the RX SUC_EOF interrupt of the running op ends it and starts the next op of the list
// (run state below); POLL: wait_rx busy-polls the raw status with the channel interrupts off.
int gfx_ppa_wait = GFX_PPA_WAIT;
static intr_handle_t irq_h[2];
static int irq_ok;                                // both handlers allocated (else the IRQ mode falls back to POLL)
typedef struct { uint8_t srm, fill, fg, bypass; } fin_t;     // what an op needs after its EOF
// Fill size change: a fill whose block size differs from the previous blend-engine op wrote
// only part of its block or never ended (shadow 0 and 1 alike); same-size fills were exact. gfx_ppa_fillfix picks the
// remedy, applied before the fill's registers: 0 none, 1 re-connect (stop, reset, configure) the blend RX channel when
// the fill's size differs from the last blend-engine op, 2 re-connect it before every fill; diagnostics: 3 fill
// registers written after the RX start (IDF order), 4 no blend_rst before fills; 5 after every fill's EOF: blend_rst
// + re-connect the blend RX channel (the fill generator can run on past its block into the RX FIFO, prof_clk run 3:
// a fill then shows the previous fill's colour and size); 6 = 5 + blend_rst and RX re-connect before every fill; 7 =
// 5 with blend_en cleared first.
int gfx_ppa_fillfix = GFX_PPA_FILLFIX;
int gfx_ppa_fill_readback;                        // 1: count fills whose size / colour registers read back wrong
static struct {
    volatile int active;                          // a list is running (IRQ mode)
    int i, end, rx;
    fin_t fin;
    uint32_t t_trig, t_ret;
} run;

static void irq_set(int on)
{
    if (on == irq_en) return;
    dma2d_ll_rx_clear_interrupt_status(dma, RXBL, UINT32_MAX);
    dma2d_ll_rx_clear_interrupt_status(dma, RXSRM, UINT32_MAX);
    dma2d_ll_rx_enable_interrupt(dma, RXBL, DMA2D_LL_EVENT_RX_SUC_EOF, on);
    dma2d_ll_rx_enable_interrupt(dma, RXSRM, DMA2D_LL_EVENT_RX_SUC_EOF, on);
    irq_en = on;
}

// d[0] BG / SRM in, d[1] FG, d[2] out (descriptors already in memory): program and start one op; returns its RX
// channel. *f gets what hw_finish needs; *t_trig the cycle count just before the trigger.
static int hw_start(const hw_t *h, const op_desc_t *dd, fin_t *f, uint32_t *t_trig)
{
    int srm = h->engine == GFX_PPA_SRM, fill = h->engine == GFX_PPA_FILL;
    int fg = !srm && !fill && (!h->bypass || gfx_ppa_bypass_fg);
    f->srm = (uint8_t)srm; f->fill = (uint8_t)fill; f->fg = (uint8_t)fg; f->bypass = h->bypass;
    uint32_t t0 = now();
    pre_op(srm);
    if (!srm) {
        if (fill && (gfx_ppa_fillfix == 2 || gfx_ppa_fillfix == 6 ||
                     (gfx_ppa_fillfix == 1 && (h->hb != bl_hb || h->vb != bl_vb)))) {
            if (gfx_ppa_fillfix == 6) ppa_ll_blend_reset(ppa);
            rx_connect(RXBL, DMA2D_TRIG_PERIPH_PPA_BLEND, SOC_DMA2D_TRIG_PERIPH_PPA_BLEND_RX, 0);
            irq_en = 0;                               // rx_connect turned the channel interrupts off
            gfx_ppa_stats.fillfix_count++;
        }
        bl_hb = h->hb; bl_vb = h->vb;
    }
    if ((gfx_ppa_reconnect || !irq_en) && run.active) { irq_en = 0; irq_set(1); }   // after any rx_connect
    int rx = srm ? RXSRM : RXBL;
    dma2d_ll_rx_clear_interrupt_status(dma, rx, UINT32_MAX);
    dma2d_ll_rx_set_desc_addr(dma, rx, (uint32_t)&dd->d[2]);
    if (srm) dma2d_ll_tx_set_desc_addr(dma, TXSRM, (uint32_t)&dd->d[0]);
    else if (!fill) {
        dma2d_ll_tx_set_desc_addr(dma, TXBG, (uint32_t)&dd->d[0]);
        if (fg) dma2d_ll_tx_set_desc_addr(dma, TXFG, (uint32_t)&dd->d[1]);
    }
    int fill_late = fill && gfx_ppa_fillfix == 3;                     // fill registers after the DMA start (IDF order)
    if (!srm && gfx_ppa_modefix == GFX_PPA_MODEFIX_RESET && !(fill && gfx_ppa_fillfix == 4)) ppa_ll_blend_reset(ppa);
    if (!gfx_ppa_order && !fill_late) hw_regs(h);                      // registers before any data moves
    if (!srm && gfx_ppa_modefix == GFX_PPA_MODEFIX_TRIGGER_FIRST) blend_trigger();
    dma2d_ll_rx_start(dma, rx);
    if (srm) dma2d_ll_tx_start(dma, TXSRM);
    else if (!fill) {
        dma2d_ll_tx_start(dma, TXBG);
        if (fg) dma2d_ll_tx_start(dma, TXFG);
    }
    if (gfx_ppa_order || fill_late) hw_regs(h);                        // IDF order (diagnostic only)
    if (fill && gfx_ppa_fill_readback && (ppa->blend_tx_size.blend_hb != h->hb || ppa->blend_tx_size.blend_vb != h->vb ||
                 ppa->blend_fix_pixel.blend_tx_fix_pixel != h->fill)) gfx_ppa_stats.fill_rb_bad++;
    uint32_t t1 = now();
    gfx_ppa_stats.setup_cycles += t1 - t0;
    *t_trig = t1;
    if (srm) ppa_ll_srm_start(ppa);
    else if (gfx_ppa_modefix != GFX_PPA_MODEFIX_TRIGGER_FIRST) blend_trigger();
    return rx;
}

static void hw_finish(const fin_t *f)
{
    if (f->fill && gfx_ppa_fillfix >= 5) {          // the fill generator may run on past its block: stop, flush
        if (gfx_ppa_fillfix == 7) { ppa->blend_trans_mode.blend_en = 0; ppa->blend_trans_mode.blend_trans_mode_update = 1; }
        ppa_ll_blend_reset(ppa);
        rx_connect(RXBL, DMA2D_TRIG_PERIPH_PPA_BLEND, SOC_DMA2D_TRIG_PERIPH_PPA_BLEND_RX, 0);
        irq_en = 0;
        gfx_ppa_stats.fillfix_count++;
    }
    if (!f->srm && gfx_ppa_modefix == GFX_PPA_MODEFIX_DISABLE) {     // engine off until the next op's trigger
        ppa->blend_trans_mode.blend_en = 0;
        ppa->blend_trans_mode.blend_trans_mode_update = 1;
    }
    if (f->fg && f->bypass) post_bypass();
}

// polled op (POLL mode, gfx_ppa_raw). Returns GFX_OK or GFX_EHW (timeout).
static int hw_exec(const hw_t *h, const op_desc_t *dd)
{
    fin_t f;
    uint32_t tt;
    irq_set(0);                                   // the poll reads the raw bit, which the handler would clear
    int rx = hw_start(h, dd, &f, &tt);
    int e = wait_rx(rx);
    hw_finish(&f);
    return e;
}

// after a bypass op that started the FG channel (gfx_ppa_bypass_fg): the engine may not drain it, so stop and reset it
static void post_bypass(void)
{
    dma2d_ll_tx_stop(dma, TXFG);
    dma2d_hal_tx_reset_channel(&dma_hal, TXFG);
}

static void op_hw(const pop_t *o, hw_t *hp)
{
    hw_t h = {0};
    if (o->kind == K_LUT && clut_loaded != o->lut) load_clut(o->lut);
    h.in_cm = h.fg_cm = o->in_cm; h.out_cm = o->out_cm; h.hb = o->hb; h.vb = o->vb;
    if (o->kind == K_LERP) h.fg_cm = o->fg_cm;
    if (o->kind == K_SRM) {
        h.engine = GFX_PPA_SRM;
        h.sxi = o->sx_int; h.sxf = o->sx_frag; h.syi = o->sy_int; h.syf = o->sy_frag;
    } else if (o->kind == K_FILL) {
        h.engine = GFX_PPA_FILL; h.fill = o->fill;
    } else if (o->kind == K_LERP) {               // opaque background, fixed foreground alpha (source-over)
        h.engine = GFX_PPA_BLEND;
        h.bg_am = 1; h.bg_av = 255; h.fg_am = 1; h.fg_av = o->alpha;
    } else {
        h.engine = GFX_PPA_BLEND; h.bypass = 1;
    }
    *hp = h;
}
static int run_op(const pop_t *o)
{
    hw_t h;
    op_hw(o, &h);
    return hw_exec(&h, o->dsc);
}

// ---------------------------------------------------------------- IRQ mode: op chaining in the RX EOF handler
static void irq_start(int i)                      // start op i of the running list (task or handler context)
{
    hw_t h;
    op_hw(&ops[i], &h);
    run.rx = h.engine == GFX_PPA_SRM ? RXSRM : RXBL;           // before the trigger (the handler checks it)
    hw_start(&h, ops[i].dsc, &run.fin, &run.t_trig);
}

// the running op ended (its SUC_EOF seen at cycle t0): finish it, start the next op or end the list
static inline void op_done(uint32_t t0)
{
    gfx_ppa_stats.engine_cycles += t0 - run.t_trig;                   // trigger -> EOF seen
    hw_finish(&run.fin);
    gfx_ppa_stats.ops++;
    if (++run.i < run.end) irq_start(run.i);
    else { gfx_ppa_stats.submits++; run.active = 0; }
}

static void ppa_isr(void *arg)
{
    uint32_t t0 = now();
    int ch = (int)(intptr_t)arg;
    uint32_t st = dma2d_ll_rx_get_interrupt_status(dma, ch);
    dma2d_ll_rx_clear_interrupt_status(dma, ch, st);
    if (!(st & DMA2D_LL_EVENT_RX_SUC_EOF) || !run.active || ch != run.rx) return;   // stray (e.g. after a recover)
    op_done(t0);
    gfx_ppa_stats.isr_cycles += now() - t0;
    gfx_ppa_stats.isr_count++;
}

// interrupt handlers for both RX channels, once per boot (they survive peripheral resets / power gating: only the
// channel's enable bits are reset). Failure (e.g. the IDF dma2d driver still holds the sources): POLL only.
static void irq_alloc(void)
{
    static int tried;
    if (tried) return;
    tried = 1;
    int e = esp_intr_alloc(ETS_DMA2D_IN_CH0_INTR_SOURCE, 0, ppa_isr, (void *)(intptr_t)RXBL, &irq_h[0]);
    if (!e) e = esp_intr_alloc(ETS_DMA2D_IN_CH1_INTR_SOURCE, 0, ppa_isr, (void *)(intptr_t)RXSRM, &irq_h[1]);
    irq_ok = !e;
}
int gfx_ppa_irq_ok(void) { return irq_ok; }

// Wait until the running list is done. gfx_ppa_inline = 1 (default): the waiting CPU masks interrupts (mstatus.MIE)
// and chains the remaining ops itself: it reads the running op's EOF status, and if it is not set sleeps in WFI (wfi
// = 1; WFI resumes on a pending enabled interrupt with MIE clear, RISC-V privileged spec 3.3.3) or spins (wfi = 0).
// The EOF interrupt only wakes it; the handler never runs for these ops (no dispatch cost). A wake by anything else
// (the RTOS tick) opens MIE once so that interrupt is served. gfx_ppa_inline = 0: the handler chains every op and the
// waiter sleeps (WFI with MIE masked around the done check) or spins on the done flag. GFX_EHW on timeout.
int gfx_ppa_inline = 1;
static int irq_wait(int wfi)
{
    if (!run.active) return GFX_OK;
    uint32_t t0 = now(), ms;
    int e = GFX_OK;
    __asm__ volatile("csrrci %0, mstatus, 8" : "=r"(ms));
    while (run.active) {
        if (gfx_ppa_inline) {
            uint32_t st = dma2d_ll_rx_get_interrupt_status(dma, run.rx);
            if (st & DMA2D_LL_EVENT_RX_SUC_EOF) {
                uint32_t t = now();
                dma2d_ll_rx_clear_interrupt_status(dma, run.rx, st);
                op_done(t);
                continue;
            }
        }
        if (wfi) {
            uint32_t tw = now();
            __asm__ volatile("wfi");
            gfx_ppa_stats.wfi_cycles += now() - tw;
            gfx_ppa_stats.wfi_count++;
        }
        // let pending interrupts run: the handler (gfx_ppa_inline 0) or a non-PPA wake (tick) once per loop
        if (!gfx_ppa_inline || !(dma2d_ll_rx_get_interrupt_status(dma, run.rx) & DMA2D_LL_EVENT_RX_SUC_EOF)) {
            if (ms & 8) __asm__ volatile("csrsi mstatus, 8\n\tnop\n\tcsrci mstatus, 8");
        }
        if (run.active && now() - t0 > GFX_PPA_TIMEOUT_CYCLES) {
            irq_set(0);
            run.active = 0;
            gfx_ppa_stats.timeouts++;
            recover();
            e = GFX_EHW;
        }
    }
    if (ms & 8) __asm__ volatile("csrsi mstatus, 8");
    gfx_ppa_stats.wait_cycles += now() - t0;
    return e;
}

// Cache maintenance once per list over coalesced windows. one esp_cache_msync costs ~1300 CPU cycles even
// for a few bytes (PL m2c column), which per op was most of the register path's fixed cost.
typedef struct { uintptr_t lo, hi; } win_t;
static win_t wins[2 * GFX_PPA_MAX_OPS];
static int win_cmp(const void *a, const void *b)
{
    uintptr_t x = ((const win_t *)a)->lo, y = ((const win_t *)b)->lo;
    return x < y ? -1 : x > y;
}
// sort windows by start (qsort: ranking, the insertion sort cost ~50-90 element moves per op on lerp lists,
// whose windows alternate between planes and accumulators), merge overlapping / touching ones; same merged set
static int coalesce(int n)
{
    qsort(wins, (size_t)n, sizeof wins[0], win_cmp);
    int m = 0;
    for (int i = 0; i < n; i++) {
        if (m && wins[i].lo <= wins[m - 1].hi) { if (wins[i].hi > wins[m - 1].hi) wins[m - 1].hi = wins[i].hi; }
        else wins[m++] = wins[i];
    }
    return m;
}
static void sync_windows(const gfx_cl_t *cl, int dst, int flags, int align)
{
    int n = 0;
    for (int i = cl->first; i < cl->first + cl->n; i++) {
        uintptr_t lo = dst ? ops[i].d_lo : ops[i].s_lo, hi = dst ? ops[i].d_hi : ops[i].s_hi;
        if (hi <= lo) continue;
        if (align) { lo &= ~(uintptr_t)(LINE - 1); hi = (hi + LINE - 1) & ~(uintptr_t)(LINE - 1); }
        wins[n].lo = lo; wins[n].hi = hi; n++;
        if (!dst && ops[i].s2_hi > ops[i].s2_lo) { wins[n].lo = ops[i].s2_lo; wins[n].hi = ops[i].s2_hi; n++; }
    }
    n = coalesce(n);
    for (int i = 0; i < n; i++) esp_cache_msync((void *)wins[i].lo, wins[i].hi - wins[i].lo, flags);
}

int gfx_cl_submit(gfx_cl_t *cl)
{
    if (!cl || cl->open || !powered || run.active) return GFX_ESTATE;
    uint32_t t0 = now();
    // CPU-written sources -> memory; destinations too, so no dirty line of a destination can be evicted over the
    // engine's output later (C2M allows unaligned windows)
    sync_windows(cl, 0, ESP_CACHE_MSYNC_FLAG_DIR_C2M | ESP_CACHE_MSYNC_FLAG_UNALIGNED, 0);
    sync_windows(cl, 1, ESP_CACHE_MSYNC_FLAG_DIR_C2M | ESP_CACHE_MSYNC_FLAG_UNALIGNED, 0);
    gfx_ppa_stats.msync_c2m_cycles += now() - t0;
    if (gfx_ppa_wait == GFX_PPA_WAIT_IRQ && irq_ok) {
        if (!cl->n) { gfx_ppa_stats.submits++; return GFX_OK; }
        irq_set(1);
        run.i = cl->first; run.end = cl->first + cl->n;
        run.active = 1;                           // before the trigger: the handler may run right after it
        irq_start(run.i);
        return GFX_OK;
    }
    for (int i = cl->first; i < cl->first + cl->n; i++) {
        int e = run_op(&ops[i]);
        gfx_ppa_stats.ops++;
        if (e) return e;
    }
    gfx_ppa_stats.submits++;
    return GFX_OK;
}

static int cl_wait(gfx_cl_t *cl, int wfi)
{
    if (!cl) return GFX_EINVAL;
    int e = irq_wait(wfi);                                    // IRQ mode: until the last op's interrupt
    uint32_t t0 = now();
    sync_windows(cl, 1, ESP_CACHE_MSYNC_FLAG_DIR_M2C, 1);     // engine-written windows: drop stale cache lines
    gfx_ppa_stats.msync_m2c_cycles += now() - t0;
    return e;
}
int gfx_cl_wait(gfx_cl_t *cl) { return cl_wait(cl, 0); }       // IRQ mode: spins on the done flag
int gfx_cl_wait_wfi(gfx_cl_t *cl) { return cl_wait(cl, 1); }   // IRQ mode: sleeps in WFI

// ---------------------------------------------------------------- raw single op (profiler micro-tests)
static void raw_desc(dma2d_descriptor_align8_t *d, const gfx_ppa_pic_t *p, int hb, int vb)
{
    memset(d, 0, sizeof *d);
    d->vb_size = (uint32_t)vb; d->hb_length = (uint32_t)hb;
    d->dma2d_en = 1; d->suc_eof = 1; d->owner = DMA2D_DESCRIPTOR_BUFFER_OWNER_DMA;
    d->va_size = p->pic_h; d->ha_length = p->pic_w; d->pbyte = p->pbyte;
    d->y = p->y; d->x = p->x; d->mode = DMA2D_DESCRIPTOR_BLOCK_RW_MODE_SINGLE;
    d->buffer = (void *)p->buf; d->next = NULL;
}
static size_t pic_bytes(const gfx_ppa_pic_t *p)
{
    static const uint8_t num[8] = {1, 2, 3, 4, 6, 8, 0, 0};          // pbyte code -> bytes x2 (0.5..4 B/px)
    return (size_t)p->pic_w * p->pic_h * num[p->pbyte & 7] / 2;
}

int gfx_ppa_raw(const gfx_ppa_raw_t *c)
{
    if (!powered || cur || run.active) return GFX_ESTATE;
    op_desc_t *dd = &descs[pool_n - 1];                                // last slot: never used by lists
    uint32_t t0 = now();
    if (c->engine != GFX_PPA_FILL) {
        esp_cache_msync((void *)c->bg.buf, pic_bytes(&c->bg), ESP_CACHE_MSYNC_FLAG_DIR_C2M | ESP_CACHE_MSYNC_FLAG_UNALIGNED);
        if (c->engine == GFX_PPA_BLEND && c->fg.buf)
            esp_cache_msync((void *)c->fg.buf, pic_bytes(&c->fg), ESP_CACHE_MSYNC_FLAG_DIR_C2M | ESP_CACHE_MSYNC_FLAG_UNALIGNED);
    }
    esp_cache_msync((void *)c->out.buf, pic_bytes(&c->out), ESP_CACHE_MSYNC_FLAG_DIR_C2M | ESP_CACHE_MSYNC_FLAG_UNALIGNED);
    gfx_ppa_stats.msync_c2m_cycles += now() - t0;
    if (c->clut_bg) { clut_loaded = NULL; load_clut((const gfx_lut_t *)c->clut_bg); }
    if (c->clut_fg) {
        ppa_ll_blend_enable_clut_mem(ppa);
        ppa_ll_configure_clut_access_mode(ppa, false);
        for (int i = 0; i < 256; i++) ppa_ll_blend_wr_rx_fg_clut_data_by_mem(ppa, (uint32_t)i, c->clut_fg[i]);
    }
    memset(dd, 0, sizeof *dd);
    hw_t h = {0};
    h.engine = c->engine; h.bypass = c->bypass; h.in_cm = c->bg.cm; h.fg_cm = c->fg.buf ? c->fg.cm : c->bg.cm;
    h.out_cm = c->out.cm; h.hb = c->w; h.vb = c->h; h.fill = c->fill;
    h.bg_am = c->bg_alpha_mode; h.bg_av = c->bg_alpha_val; h.fg_am = c->fg_alpha_mode; h.fg_av = c->fg_alpha_val;
    memcpy(h.fg_rgb, c->fg_rgb, 3);
    h.ck_bg_en = c->ck_bg_en; h.ck_fg_en = c->ck_fg_en; h.ck_rev = c->ck_reverse;
    memcpy(h.ck_bg, c->ck_bg, 6); memcpy(h.ck_fg, c->ck_fg, 6); memcpy(h.ck_def, c->ck_default, 3);
    h.rot = c->rotate; h.mx = c->mirror_x; h.my = c->mirror_y;
    h.sxi = (uint8_t)(c->scale_x16 >> 4); h.sxf = c->scale_x16 & 15; h.syi = (uint8_t)(c->scale_y16 >> 4); h.syf = c->scale_y16 & 15;
    if (c->engine == GFX_PPA_SRM) {
        raw_desc(&dd->d[0], &c->bg, c->w, c->h);
        raw_desc(&dd->d[2], &c->out, 2, 2);            // SRM RX: hb/vb written back by the DMA (ppa_srm.c uses 2)
    } else {
        raw_desc(&dd->d[2], &c->out, c->w, c->h);
        if (c->engine == GFX_PPA_BLEND) {
            raw_desc(&dd->d[0], &c->bg, c->w, c->h);
            raw_desc(&dd->d[1], c->fg.buf ? &c->fg : &c->bg, c->w, c->h);
        }
    }
    esp_cache_msync(dd, sizeof *dd, ESP_CACHE_MSYNC_FLAG_DIR_C2M);
    int e = hw_exec(&h, dd);
    if (c->engine == GFX_PPA_BLEND) ck_off();          // the HAL's list ops assume colour keying off
    t0 = now();
    uintptr_t lo = (uintptr_t)c->out.buf & ~(uintptr_t)(LINE - 1);
    uintptr_t hi = ((uintptr_t)c->out.buf + pic_bytes(&c->out) + LINE - 1) & ~(uintptr_t)(LINE - 1);
    esp_cache_msync((void *)lo, hi - lo, ESP_CACHE_MSYNC_FLAG_DIR_M2C);
    gfx_ppa_stats.msync_m2c_cycles += now() - t0;
    return e;
}
