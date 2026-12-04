// gfx_nema.c - gfx_hal.h backend for the NEMA pico GPU of the Apollo4 Plus (NemaGFX SDK, AmbiqSuite R4.3.0).
// Copied and adapted from boards/apollo4p/ (op layer, lean MAC recording), q3.c (gpu_on/gpu_off/
// wait_gpu: power, clock gating, WFI wait) and maxmin.c (complement/add recipes). Originals are unchanged.
// Rules kept from the measured prototypes (s0 and s4):
// - nema_init() only right after powering the GPU on (never while it is powered);
// - wait with WFI in NORMAL sleep only (GPU power gating + DEEP sleep during a job gave wrong results);
// - DAXI flush before submit, invalidate after wait;
// - decimation phase by texture base shift + rect_fit (..).
#ifdef GFX_NEMA_PORT_N6
#include "gfx_nema_n6.h"      // STM32N6 GPU2D port: clock/RIF, D-cache, DWT-timed polled waits
#include "gfx_n6_ranges.h"    // buffer-ranged D-cache maintenance per list (src / dst ranges recorded with the ops)
#if defined(GFX_N6_SLEEP) && GFX_N6_SLEEP
#include "gfx_n6_sleep.h"     // list waits in Sleep (WFI) and gfx_idle_enter, energy-objective images only
#endif
#else
#include "am_mcu_apollo.h"
#endif
#include "nema_core.h"
#include "nema_graphics.h"
#include "nema_blender.h"
#include "nema_cmdlist.h"
#ifndef GFX_NEMA_PORT_N6
#include "nema_regs.h"
#endif
#include "nema_error.h"
#include "gfx_hal.h"

struct gfx_cl {
    nema_cmdlist_t cl;
    uint8_t used, open;
#ifdef GFX_NEMA_PORT_N6
    gfx_n6_rs_t src, dst;                           // bytes the list's ops read / write (ranged maintenance)
    uint8_t prepped, post_due;                      // gfx_cl_prep done / gfx_cl_post pending
#endif
};

static struct gfx_cl pool[GFX_MAX_CL];
static int npool, powered;
static gfx_cl_t *cur;
static GFX_GPU_MEM gfx_lut_t ident;                 // identity broadcast palette (L8 -> RGBA copy)

// recording state cache (reset at gfx_cl_begin): avoid re-binding the destination / blend mode per blit
static uintptr_t cd_addr;
static uint32_t cd_w, cd_h, cd_stride, cd_fmt, c_blend;
static int c_blend_valid;

// RGB888 = NEMA_RGB24 (byte 0 = R; read A = 255, write drops alpha), RGB565 (bit-replicated read,
static inline uint32_t nfmt(int f)
{
    return f == GFX_L8 ? NEMA_L8 : f == GFX_RGB888 ? NEMA_RGB24 : f == GFX_RGB565 ? NEMA_RGB565 : NEMA_RGBA8888;
}

// Surface limits (measured). The NemaGFX headers document none: sizes go to 16-bit register
// fields (nema_programHW.h YX16TOREG32). This backend binds the view of every op (bind_dst / bind_src), so the limit
// applies to views, not allocations. On the Apollo4 Plus EVB (nemalim_t0067): destinations bind to 32,767 rows (fill
// exact), but source textures read correctly only up to 2048 px per dimension (MAC wrong past texture row 2048, copy
// and LUT wrong past column 2048). One limit for sources and destinations: 2048 x 2048.
#ifndef GFX_NEMA_MAX_H
#define GFX_NEMA_MAX_H 2048
#endif
#ifndef GFX_NEMA_MAX_W
#define GFX_NEMA_MAX_W 2048
#endif
int gfx_max_rows(void) { return GFX_NEMA_MAX_H; }
int gfx_max_cols(void) { return GFX_NEMA_MAX_W; }
static inline int size_ok(int w, int h) { return w >= 1 && h >= 1 && w <= GFX_NEMA_MAX_W && h <= GFX_NEMA_MAX_H; }
// NemaGFX errors that mean a list lost commands or could not get memory (nema_error.h; nema_get_error reads and
// clears): non-expandable list full, list expansion failed, graphics / host memory full
#define NEMA_LIST_ERRS (NEMA_ERR_NON_EXPANDABLE_CL_FULL | NEMA_ERR_CL_EXPANSION | NEMA_ERR_OUT_OF_GFX_MEMORY | \
                        NEMA_ERR_OUT_OF_HOST_MEMORY)

#ifdef GFX_NEMA_PORT_N6
int gfx_power_on(void)
{
    if (powered) return GFX_OK;
    gfx_n6_gpu2d_on();                              // clock + reset release + RIF master/slave attributes
#if defined(GFX_N6_SLEEP) && GFX_N6_SLEEP
    gfx_n6_lpen(RCC_AHB5LPENSR_GPU2DLPENS);         // GPU2D + AXISRAM1 + RIFSC clocks kept in Sleep
#endif
    if (nema_init() != 0) return GFX_EHW;
    powered = 1;
    return GFX_OK;
}

int gfx_power_gate(void)
{
    if (!powered) return GFX_OK;
    gfx_n6_gpu2d_off();                             // clock off (nema_init runs again at the next power-on)
    powered = 0;
    return GFX_OK;
}
#else
int gfx_power_on(void)
{
    if (powered) return GFX_OK;
    am_hal_pwrctrl_periph_enable(AM_HAL_PWRCTRL_PERIPH_GFX);
    if (nema_init() != 0) return GFX_EHW;
    nema_reg_write(NEMA_CGCTRL, 0);                 // GPU-internal clock gating on (as q3.c gpu_on)
    powered = 1;
    return GFX_OK;
}

int gfx_power_gate(void)
{
    if (!powered) return GFX_OK;
    am_hal_pwrctrl_periph_disable(AM_HAL_PWRCTRL_PERIPH_GFX);
    powered = 0;
    return GFX_OK;
}
#endif

int gfx_powered(void) { return powered; }
gfx_rule_t gfx_rule(void) { return GFX_RULE_NEMA; }

void gfx_lut_build(gfx_lut_t *lut, const uint8_t table[256])
{
    for (int i = 0; i < 256; i++) lut->pal[((i & 15) << 4) | (i >> 4)] = 0x01010101u * table[i];   // index nibbles swapped
}
void gfx_lut_build4(gfx_lut_t *lut, const uint32_t table[256])
{
    for (int i = 0; i < 256; i++) lut->pal[((i & 15) << 4) | (i >> 4)] = table[i];
}

int gfx_init(void)
{
    int e = gfx_power_on();
    uint8_t id[256];
    for (int i = 0; i < 256; i++) id[i] = (uint8_t)i;
    gfx_lut_build(&ident, id);
    return e;
}

// SSRAM power per step (gated plans). PWREN group bits: 1 = group 0 (0x10060000, lower 1 MB), 3 = both (group
// 1 alone does not hold data). Power-up 33 cycles, power-down ~58 cycles at 96 MHz to the PWRST match, memory
// usable right after. No retention while the CPU runs: content is lost at every power-down. The DAXI cache is
// flushed + invalidated before the change (no dirty line may be written back into a powered-down group) and
// invalidated after a power-up. Requires the graphics heap (lists, ring buffer) in TCM (-DVMEM_TCM).
#ifdef GFX_NEMA_PORT_N6
void gfx_mem_power(int groups) { (void)groups; }    // STM32N6: no per-step SRAM power groups in this port
#else
void gfx_mem_power(int groups)
{
    uint32_t g = groups >= 2 ? 3u : groups ? 1u : 0u;
    if ((PWRCTRL->SSRAMPWREN & 3u) == g) return;
    am_hal_daxi_control(AM_HAL_DAXI_CONTROL_FLUSH, 0);
    am_hal_daxi_control(AM_HAL_DAXI_CONTROL_INVALIDATE, 0);
    PWRCTRL->SSRAMPWREN = g;
    for (uint32_t n = 0; (PWRCTRL->SSRAMPWRST & 3u) != g && n < 1000000u; n++) { }
    if (g) am_hal_daxi_control(AM_HAL_DAXI_CONTROL_INVALIDATE, 0);
}
#endif

void gfx_mem_restore(void)
{
    uint8_t id[256];
    for (int i = 0; i < 256; i++) id[i] = (uint8_t)i;
    gfx_lut_build(&ident, id);
}

gfx_cl_t *gfx_cl_create(void)
{
    if (npool >= GFX_MAX_CL || !powered) return NULL;   // the list heap needs nema_init
    gfx_cl_t *c = &pool[npool];
    c->cl = nema_cl_create();
    if (!c->cl.bo.base_virt) {                          // graphics heap (VMEM) full: no first 1 KB chunk
        (void)nema_get_error();
        return NULL;
    }
    npool++;
    c->used = 1; c->open = 0;
    return c;
}

void gfx_cl_release_all(void)
{
    for (int i = 0; i < npool; i++)
        if (pool[i].used) { nema_cl_destroy(&pool[i].cl); pool[i].used = 0; }
    npool = 0;
    cur = NULL;
}

int gfx_cl_begin(gfx_cl_t *cl)
{
    if (!cl || cur) return GFX_ESTATE;
    nema_cl_rewind(&cl->cl);
    nema_cl_bind(&cl->cl);
    (void)nema_get_error();                             // read-and-clear: gfx_cl_end reports this list's errors only
#ifdef GFX_NEMA_PORT_N6
    n6rs_clear(&cl->src); n6rs_clear(&cl->dst);
    cl->prepped = 0; cl->post_due = 0;
#endif
    cl->open = 1; cur = cl;
    cd_addr = 0; c_blend_valid = 0;
    return GFX_OK;
}

int gfx_cl_end(gfx_cl_t *cl)
{
    if (!cl || cur != cl) return GFX_ESTATE;
    nema_cl_unbind();
    cl->open = 0; cur = NULL;
    // a list that could not grow (graphics heap VMEM full) silently dropped commands: refuse it (S1)
    return (nema_get_error() & NEMA_LIST_ERRS) ? GFX_ENOMEM : GFX_OK;
}

int gfx_cl_submit(gfx_cl_t *cl)
{
    if (!cl || cl->open || !powered) return GFX_ESTATE;
#ifdef GFX_NEMA_PORT_N6
    if (!cl->prepped) n6rs_pre(&cl->src, &cl->dst);        // CPU writes of the list's buffers -> SRAM
    cl->prepped = 0;                                       // (done ahead by gfx_cl_prep)
#else
    am_hal_daxi_control(AM_HAL_DAXI_CONTROL_FLUSH, 0);          // CPU writes -> SSRAM
#endif
    nema_cl_submit(&cl->cl);
    return GFX_OK;
}

// ---------------------------------------------------------------- bounded list waits
// A list is done when the engine is idle (NEMA_STATUS 0, as before) and has written the list's id into NEMA_CLID:
// nema_cl_submit appends "CLID = id; INTERRUPT = 1" to the ring buffer (nema_rb_submit_cl_id), nema_rb_init sets
// CLID to 0 and restarts the ids at 1, ids are 24-bit (SUBMISSION_ID_MASK). The board's IRQ handler copies CLID into
// the private last_cl_id that nema_cl_wait spins on without a limit; these waits read CLID themselves and then do
// what nema_cl_wait does on success (submission_id = -1), so no wait depends on an interrupt arriving.
// Every wait gives up after GFX_NEMA_WAIT_MS (default 1000 ms, 0 = unbounded; gfx_nema_wait_ms at run time). The
// longest predicted engine list of the zoo models is 17.5 ms (mcunet_vww1 gpu_rows, scan of every GPU variant)
// and the compiler warns when a plan's list is predicted above 1/10 of the bound (boards/apollo4p.yaml
// limits.list_wait_s). Time comes from the STIMER, which runs in sleep; if the application left it without a clock
// the first wait starts it on the LFRC (~1 kHz, always on). The WFI wait arms STIMER compare GFX_NEMA_WAIT_CMPR (0..7,
// default 7 = H; the application must not use that compare) as a wake source, its NVIC line enabled only inside the
// masked sleep and its pending state cleared before unmasking, so its handler never runs. On a timeout the engine is
// powered off (reset), the list is dropped and the wait returns GFX_EHW (gfx_nema_timeouts counts them); the next
// gfx_init() / gfx_power_on() runs nema_init() again. The recorded lists stay allocated (free them with
// gfx_cl_release_all and re-run the plan's init). A normal wait adds one STIMER read and a few register writes.
#ifdef GFX_NEMA_PORT_N6
// STM32N6: the same bounded waits, polled (WFI kills the SWD link in development boot, the descriptor's
// engine.wait is poll), timed with the DWT cycle counter at SystemCoreClock; gfx_cl_wait_wfi is the polled wait.
#ifndef GFX_NEMA_WAIT_MS
#define GFX_NEMA_WAIT_MS 1000
#endif
volatile uint32_t gfx_nema_timeouts;        // waits that hit the limit (board readback)
volatile uint32_t gfx_nema_wait_ms = GFX_NEMA_WAIT_MS;   // harnesses may change it (0 = unbounded)

static inline int cl_done(const gfx_cl_t *cl)
{
    int32_t id = cl->cl.submission_id;
    if (id < 0) return 1;                                       // never submitted / already waited for
    if (nema_reg_read(GFX_N6_GPU2D_STATUS) != 0) return 0;      // engine busy (as the Apollo NEMA_STATUS check)
    return ((nema_reg_read(GFX_N6_GPU2D_CLID) - (uint32_t)id) & 0xFFFFFFu) < 0x800000u;   // CLID >= id (24-bit)
}

static int wait_timeout(gfx_cl_t *cl)
{
    gfx_nema_timeouts++;
    cl->cl.submission_id = -1;
    NVIC_DisableIRQ(GPU2D_IRQn);                                // no handler call into the reset engine
    gfx_n6_gpu2d_reset_off();
    NVIC_ClearPendingIRQ(GPU2D_IRQn);                           // nema_init (nema_sys_init) enables it again
    powered = 0; cur = NULL;
    gfx_n6_dcache_invalidate();
    return GFX_EHW;
}

static int wait_end(gfx_cl_t *cl)
{
    cl->cl.submission_id = -1;                                  // as nema_cl_wait after its wait
    n6rs_post(&cl->dst);                                   // drop stale CPU view of the list's destinations
    return GFX_OK;
}

#if defined(GFX_N6_SLEEP) && GFX_N6_SLEEP
// sleeping list wait. The CPU sleeps (WFI) until the list's id reaches CLID (the GPU2D completion interrupt wakes
// it; its handler, nema_hal_n6.c, runs in the unmasked window of each sleep), then polls the engine idle (NEMA STATUS)
// as the polled wait does: the measured WFI waits slept on CLID only. Same bound
// (gfx_nema_wait_ms, DWT-timed: the counter runs in Sleep), same timeout handling. gfx_nema_sleeps counts the sleeps.
volatile uint32_t gfx_nema_sleeps;
static inline int clid_reached(const gfx_cl_t *cl)
{
    int32_t id = cl->cl.submission_id;
    return id < 0 || ((nema_reg_read(GFX_N6_GPU2D_CLID) - (uint32_t)id) & 0xFFFFFFu) < 0x800000u;
}
static int wait_spin(gfx_cl_t *cl)                              // 0 = done, else wait_timeout's code
{
    if (cl_done(cl)) return 0;
    uint64_t lim = (uint64_t)gfx_nema_wait_ms * (SystemCoreClock / 1000u), el = 0;
    uint32_t t = gfx_n6_cycles();
    if (!clid_reached(cl)) {
        gfx_n6_sleep_t s;
        gfx_n6_sleep_begin(&s);
        while (!clid_reached(cl)) {
            uint32_t n = gfx_n6_cycles();
            el += (uint32_t)(n - t); t = n;
            if (lim && el >= lim) break;
            gfx_n6_sleep_once(&s);
            gfx_nema_sleeps++;
        }
        gfx_n6_sleep_end(&s);
    }
    while (!cl_done(cl)) {
        uint32_t n = gfx_n6_cycles();
        el += (uint32_t)(n - t); t = n;                         // 64-bit elapsed: no wrap at 600 MHz
        if (lim && el >= lim) return wait_timeout(cl);
    }
    return 0;
}
#else
static int wait_spin(gfx_cl_t *cl)                              // 0 = done, else wait_timeout's code
{
    if (!cl_done(cl)) {
        uint64_t lim = (uint64_t)gfx_nema_wait_ms * (SystemCoreClock / 1000u), el = 0;
        uint32_t t = gfx_n6_cycles();
        while (!cl_done(cl)) {
            uint32_t n = gfx_n6_cycles();
            el += (uint32_t)(n - t); t = n;                         // 64-bit elapsed: no wrap at 600 MHz
            if (lim && el >= lim) return wait_timeout(cl);
        }
    }
    return 0;
}
#endif

// (band schedules): clean list k's buffers while list k-1 runs; the engine reads them only after the
// submit, and no CPU write to them follows (gfx_conv_pack of band k is done). A whole-cache clean is safe as well:
// the running list's destinations hold no dirty lines (cleaned at their own prep/submit, not CPU-written since).
int gfx_cl_prep(gfx_cl_t *cl)
{
    if (!cl || cl->open) return GFX_ESTATE;
    n6rs_pre(&cl->src, &cl->dst);
    cl->prepped = 1;
    return GFX_OK;
}

// wait for the list, hold its post-wait maintenance (gfx_cl_post) so the next list's submit comes first
int gfx_cl_wait_held(gfx_cl_t *cl)
{
    if (!cl) return GFX_EINVAL;
    if (cl->cl.submission_id >= 0 && !powered) return GFX_ESTATE;
    int e = wait_spin(cl);
    if (e) return e;
    cl->cl.submission_id = -1;                                  // as wait_end, whose n6rs_post is now due
    cl->post_due = 1;
    return GFX_OK;
}

// engine writes of a held list -> CPU view (the clean + invalidate of its destinations), while the next list runs:
// those lines are not the running list's (its own buffers), and none is dirty (cleaned before the list's submit)
void gfx_cl_post(gfx_cl_t *cl)
{
    if (cl && cl->post_due) {
        n6rs_post(&cl->dst);
        cl->post_due = 0;
    }
}

int gfx_cl_wait(gfx_cl_t *cl)
{
    if (!cl) return GFX_EINVAL;
    if (cl->cl.submission_id >= 0 && !powered) return GFX_ESTATE;   // engine registers unreadable
#if defined(GFX_N6_SLEEP) && GFX_N6_SLEEP
    int e = wait_spin(cl);
    if (e) return e;
#else
    if (!cl_done(cl)) {
        uint64_t lim = (uint64_t)gfx_nema_wait_ms * (SystemCoreClock / 1000u), el = 0;
        uint32_t t = gfx_n6_cycles();
        while (!cl_done(cl)) {
            uint32_t n = gfx_n6_cycles();
            el += (uint32_t)(n - t); t = n;                         // 64-bit elapsed: no wrap at 600 MHz
            if (lim && el >= lim) return wait_timeout(cl);
        }
    }
#endif
    return wait_end(cl);
}

int gfx_cl_wait_wfi(gfx_cl_t *cl) { return gfx_cl_wait(cl); }
#if defined(GFX_N6_SLEEP) && GFX_N6_SLEEP
// between frames: state 0 = Sleep (WFI) with the runtime's sleep clocks at the run clock; state >= 1 = the
// low-clock idle (gfx_n6_sleep.h: HSI 64 MHz, PLL1 off, WFI, clock restored before returning). Stop is not used (it
// stops the engines' clocks, no working wake on the rig,..). Caller holds PRIMASK.
volatile uint32_t gfx_nema_idle_n, gfx_n6_lc_n, gfx_n6_lc_skip, gfx_n6_lc_pll_kept, gfx_n6_lc_err;
int gfx_idle_enter(int state)
{
    if (state >= 1) {
        gfx_n6_lowclk_t c;
        int r = gfx_n6_lowclk_enter(&c);
        gfx_n6_idle_wfi();
        if (!r) gfx_n6_lowclk_exit(&c);
    } else {
        gfx_n6_idle_wfi();
    }
    gfx_nema_idle_n++;
    return GFX_OK;
}
#endif
#else
#ifndef GFX_NEMA_WAIT_MS
#define GFX_NEMA_WAIT_MS 1000
#endif
#ifndef GFX_NEMA_WAIT_CMPR
#define GFX_NEMA_WAIT_CMPR 7
#endif
#define WAIT_IRQ   ((IRQn_Type)(STIMER_CMPR0_IRQn + GFX_NEMA_WAIT_CMPR))
#define WAIT_SLACK 4u                       // STIMER ticks: a compare write takes 2 ticks, the interrupt 1 more
volatile uint32_t gfx_nema_timeouts;        // waits that hit the limit (board readback)
volatile uint32_t gfx_nema_wait_ms = GFX_NEMA_WAIT_MS;   // harnesses may change it (0 = unbounded)

// T-CLID (Apollo4 board, gated YOLOv5n energy plan): NEMA_CLID is not a reliable completion signal. After
// a list whose ring entry "CLID = id; INTERRUPT = 1" follows it, the engine finished the list (output right), raised the
// interrupt and went idle with its command fetch at the ring stop, yet NEMA_CLID still read 0 in a timing-dependent
// share of the submissions (13 of 156 waits with WFI or polling, 20 of 85 polling with the GPU IRQ masked; also
// with clock gating off and with 50 us between nema_init and the submit), so a wait on CLID alone never ended and
// timed out (GFX_EHW). Done is therefore: engine idle (NEMA_STATUS 0) and either CLID >= id or the ring drained, i.e.
// the command fetch address equals the ring stop (CMDRINGSTOP without its flag bits): the list's call entry sits
// before that stop in the ring, so a drained ring means the list and its CLID / INTERRUPT entries were fetched and
// executed. Right after a submit the fetch address is still the previous stop (behind the new one), and while a list
// runs it points into the list. gfx_nema_clid_stale counts the waits that ended on the drained ring with CLID stale.
volatile uint32_t gfx_nema_clid_stale;
static inline int cl_done(const gfx_cl_t *cl)
{
    int32_t id = cl->cl.submission_id;
    if (id < 0) return 1;                                       // never submitted / already waited for
    if (nema_reg_read(NEMA_STATUS) != 0) return 0;
    if (((nema_reg_read(NEMA_CLID) - (uint32_t)id) & 0xFFFFFFu) < 0x800000u) return 1;   // CLID >= id (24-bit serial)
    uint32_t stop = nema_reg_read(NEMA_CMDRINGSTOP) & ~7u;
    if (nema_reg_read(NEMA_CMDADDR) != stop || nema_reg_read(NEMA_STATUS) != 0) return 0;
    gfx_nema_clid_stale++;
    return 1;
}

// limit in STIMER ticks (0 = no limit), starting the STIMER on the LFRC if it has no clock
static uint32_t wait_ticks(void)
{
    uint32_t ms = gfx_nema_wait_ms, hz;
    if (!ms) return 0;
    uint32_t cfg = STIMER->STCFG;
    switch ((cfg & STIMER_STCFG_CLKSEL_Msk) >> STIMER_STCFG_CLKSEL_Pos) {
    case STIMER_STCFG_CLKSEL_NOCLK:
        STIMER->STCFG = (cfg & ~STIMER_STCFG_CLKSEL_Msk) |
                        ((uint32_t)STIMER_STCFG_CLKSEL_LFRC_1KHZ << STIMER_STCFG_CLKSEL_Pos);
        hz = 1024; break;
    case STIMER_STCFG_CLKSEL_HFRC_6MHZ:   hz = 6000000; break;
    case STIMER_STCFG_CLKSEL_HFRC_375KHZ: hz = 375000; break;
    case STIMER_STCFG_CLKSEL_XTAL_32KHZ:  hz = 32768; break;
    case STIMER_STCFG_CLKSEL_XTAL_16KHZ:  hz = 16384; break;
    case STIMER_STCFG_CLKSEL_XTAL_1KHZ:
    case STIMER_STCFG_CLKSEL_LFRC_1KHZ:   hz = 1024; break;
    default: return 0;                                          // timer-clocked STIMER: rate unknown, no limit
    }
    uint64_t t = (uint64_t)ms * hz / 1000u + WAIT_SLACK + 1u;
    return t > 0x7FFFFFFFu ? 0x7FFFFFFFu : (uint32_t)t;
}

// wake the WFI wait at the latest `lim` ticks from now (compare register = delta from the current count)
static void wait_arm(uint32_t lim)
{
    uint32_t en = STIMER_STCFG_COMPAREAEN_Msk << GFX_NEMA_WAIT_CMPR, ib = AM_HAL_STIMER_INT_COMPAREA << GFX_NEMA_WAIT_CMPR;
    uint32_t cfg = STIMER->STCFG;
    if (!(cfg & en)) STIMER->STCFG = cfg | en;
    if (!(STIMER->STMINTEN & ib)) STIMER->STMINTEN |= ib;
    AM_REGVAL(AM_REG_STIMER_COMPARE(0, GFX_NEMA_WAIT_CMPR)) = lim;
    STIMER->STMINTCLR = ib;
    NVIC_ClearPendingIRQ(WAIT_IRQ);
}

// the list did not finish within the limit: reset the engine (power off) and drop the list
static int wait_timeout(gfx_cl_t *cl)
{
    gfx_nema_timeouts++;
    cl->cl.submission_id = -1;
    NVIC_DisableIRQ(GPU_IRQn);                                  // no handler call into the powered-off engine
    am_hal_pwrctrl_periph_disable(AM_HAL_PWRCTRL_PERIPH_GFX);
    NVIC_ClearPendingIRQ(GPU_IRQn);                             // nema_init (nema_sys_init) enables it again
    powered = 0; cur = NULL;
    am_hal_daxi_control(AM_HAL_DAXI_CONTROL_INVALIDATE, 0);
    return GFX_EHW;
}

static int wait_end(gfx_cl_t *cl)
{
    cl->cl.submission_id = -1;                                  // as nema_cl_wait after its wait
    am_hal_daxi_control(AM_HAL_DAXI_CONTROL_INVALIDATE, 0);     // drop stale CPU view
    return GFX_OK;
}

int gfx_cl_wait(gfx_cl_t *cl)
{
    if (!cl) return GFX_EINVAL;
    if (cl->cl.submission_id >= 0 && !powered) return GFX_ESTATE;   // engine registers unreadable
    if (!cl_done(cl)) {
        uint32_t lim = wait_ticks(), t0 = am_hal_stimer_counter_get();
        while (!cl_done(cl))
            if (lim && am_hal_stimer_counter_get() - t0 >= lim - WAIT_SLACK) return wait_timeout(cl);
    }
    return wait_end(cl);
}

int gfx_cl_wait_wfi(gfx_cl_t *cl)
{
    if (!cl) return GFX_EINVAL;
    if (cl->cl.submission_id >= 0 && !powered) return GFX_ESTATE;
    if (!cl_done(cl)) {
        uint32_t lim = wait_ticks(), t0 = am_hal_stimer_counter_get();
        if (lim) wait_arm(lim);
        while (1) {
            bool busy;
            AM_CRITICAL_BEGIN
            busy = !cl_done(cl);
            if (busy) {
                if (lim) NVIC_EnableIRQ(WAIT_IRQ);              // wake source only while masked
                am_hal_sysctrl_sleep(AM_HAL_SYSCTRL_SLEEP_NORMAL);
                if (lim) { NVIC_DisableIRQ(WAIT_IRQ); NVIC_ClearPendingIRQ(WAIT_IRQ); }
            }
            AM_CRITICAL_END
            if (!busy) break;
            if (lim) {
                uint32_t dt = am_hal_stimer_counter_get() - t0;
                if (dt >= lim - WAIT_SLACK) return wait_timeout(cl);
                // an earlier wait's compare fired before this one's write took effect: re-arm for the rest
                if (STIMER->STMINTSTAT & (AM_HAL_STIMER_INT_COMPAREA << GFX_NEMA_WAIT_CMPR)) wait_arm(lim - dt);
            }
        }
    }
    return wait_end(cl);
}

#endif

int gfx_barrier(void) { return cur ? GFX_OK : GFX_ESTATE; }    // the NEMA pipeline orders dependent passes itself

// ---------------------------------------------------------------- helpers
#ifdef GFX_NEMA_PORT_N6
#define REC_SRC(p, w, h, stride, bpp) n6rs_view(&cur->src, (p), (w), (h), (stride), (bpp))
#else
#define REC_SRC(p, w, h, stride, bpp) ((void)0)
#endif
static int bind_dst(const gfx_buf_t *d)
{
    if (!cur) return GFX_ESTATE;
    if (d->fmt == GFX_RGBA8888 && (d->stride & 7)) return GFX_EINVAL;   // odd RGBA widths hang the GPU
    if (!size_ok(d->w, d->h)) return GFX_EINVAL;
    uintptr_t a = (uintptr_t)gfx_px(d, 0, 0);
#ifdef GFX_NEMA_PORT_N6
    n6rs_view(&cur->dst, (const void *)a, d->w, d->h, d->stride, d->fmt);   // written (and read by blends)
#endif
    if (a != cd_addr || d->w != cd_w || d->h != cd_h || d->stride != cd_stride || d->fmt != cd_fmt) {
        nema_bind_dst_tex(a, d->w, d->h, (nema_tex_format_t)nfmt(d->fmt), (int)d->stride);
        nema_set_clip(0, 0, d->w, d->h);
        cd_addr = a; cd_w = d->w; cd_h = d->h; cd_stride = d->stride; cd_fmt = d->fmt;
    }
    return GFX_OK;
}
static void blend_blit(uint32_t m)
{
    if (!c_blend_valid || c_blend != m) { nema_set_blend_blit(m); c_blend = m; c_blend_valid = 1; }
}
static void blend_fill(uint32_t m)
{
    nema_set_blend_fill(m);
    c_blend_valid = 0;
}
static void bind_src(const gfx_buf_t *s, int w, int h, int filter)
{
    REC_SRC(gfx_px(s, 0, 0), (uint32_t)w, (uint32_t)h, s->stride, s->fmt);
    nema_bind_src_tex((uintptr_t)gfx_px(s, 0, 0), w, h, (nema_tex_format_t)nfmt(s->fmt), (int)s->stride,
                      filter == GFX_FILTER_BILINEAR ? NEMA_FILTER_BL : NEMA_FILTER_PS);
}
static inline uint32_t fillval(const gfx_buf_t *d, uint32_t v) { return d->fmt == GFX_L8 ? 0x01010101u * (v & 255) : v; }

// ---------------------------------------------------------------- ops
int gfx_fill(const gfx_buf_t *d, uint32_t value)
{
    int e = bind_dst(d); if (e) return e;
    blend_fill(NEMA_BL_SRC);
    nema_fill_rect(0, 0, d->w, d->h, fillval(d, value));
    return GFX_OK;
}

int gfx_lut(const gfx_buf_t *d, const gfx_buf_t *s, const gfx_lut_t *lut)
{
    if (s->fmt != GFX_L8) return GFX_EINVAL;
    int e = bind_dst(d); if (e) return e;
    REC_SRC(gfx_px(s, 0, 0), d->w, d->h, s->stride, 1u);
    REC_SRC(lut->pal, 256u, 1u, 1024u, 4u);
    nema_bind_lut_tex((uintptr_t)gfx_px(s, 0, 0), d->w, d->h, NEMA_L8, (int)s->stride, NEMA_FILTER_PS,
                      (uintptr_t)lut->pal, NEMA_RGBA8888);
    blend_blit(NEMA_BL_SRC | NEMA_BLOP_LUT);
    nema_blit(0, 0);
    return GFX_OK;
}

int gfx_copy(const gfx_buf_t *d, const gfx_buf_t *s)
{
    if (s->fmt == GFX_L8 && d->fmt == GFX_RGBA8888) return gfx_lut(d, s, &ident);   // exact 4-lane broadcast
    // format conversions on the blit: RGB24 / RGBA8888 / RGB565 -> L8 = (2R+5G+B)>>3,
    // RGB565 -> RGB24 / RGBA8888 (bit replication), RGB24 <-> RGBA8888
    if (s->fmt != d->fmt && (s->fmt == GFX_L8 || d->fmt == GFX_RGB565)) return GFX_EINVAL;
    int e = bind_dst(d); if (e) return e;
    bind_src(s, d->w, d->h, GFX_FILTER_NEAREST);
    blend_blit(NEMA_BL_SRC);
    nema_blit(0, 0);
    return GFX_OK;
}

int gfx_mac(const gfx_buf_t *d, const gfx_buf_t *s, uint32_t coef)
{
    if (d->fmt != GFX_RGBA8888 || s->fmt != GFX_RGBA8888) return GFX_ENOTSUP;
    int e = bind_dst(d); if (e) return e;
    bind_src(s, d->w, d->h, GFX_FILTER_NEAREST);
    blend_blit(nema_blending_mode(NEMA_BF_CONSTCOLOR, NEMA_BF_ONE, NEMA_BLOP_NONE));
    nema_set_const_color(coef);
    nema_blit(0, 0);
    return GFX_OK;
}

int gfx_add(const gfx_buf_t *d, const gfx_buf_t *s)
{
    if (s->fmt != d->fmt) return GFX_EINVAL;
    int e = bind_dst(d); if (e) return e;
    bind_src(s, d->w, d->h, GFX_FILTER_NEAREST);
    blend_blit(NEMA_BL_ADD);
    nema_blit(0, 0);
    return GFX_OK;
}

// d = 255 - s   (fill 255, blit with blend (ZERO, INVSRCCOLOR))
static int comp_from(const gfx_buf_t *d, const gfx_buf_t *s)
{
    int e = gfx_fill(d, 0xffffffffu); if (e) return e;
    bind_src(s, d->w, d->h, GFX_FILTER_NEAREST);
    blend_blit(nema_blending_mode(NEMA_BF_ZERO, NEMA_BF_INVSRCCOLOR, NEMA_BLOP_NONE));
    nema_blit(0, 0);
    return GFX_OK;
}
// d = 255 - d   (fill 255 with blend (INVDESTCOLOR, ZERO))
static int comp_inplace(const gfx_buf_t *d)
{
    int e = bind_dst(d); if (e) return e;
    blend_fill(nema_blending_mode(NEMA_BF_INVDESTCOLOR, NEMA_BF_ZERO, NEMA_BLOP_NONE));
    nema_fill_rect(0, 0, d->w, d->h, 0xffffffffu);
    return GFX_OK;
}
// a (-) b = C(sat(C(a) + b)) into d (d distinct from a, b)
static int satsub_into(const gfx_buf_t *d, const gfx_buf_t *a, const gfx_buf_t *b)
{
    int e = comp_from(d, a); if (e) return e;
    if ((e = gfx_add(d, b))) return e;
    return comp_inplace(d);
}

int gfx_satsub(const gfx_buf_t *d, const gfx_buf_t *a, const gfx_buf_t *b, const gfx_buf_t *t)
{
    (void)t;
    return satsub_into(d, a, b);
}
int gfx_max(const gfx_buf_t *d, const gfx_buf_t *a, const gfx_buf_t *b, const gfx_buf_t *t)   // sat(b + (a (-) b))
{
    gfx_buf_t tv = gfx_view(t, 0, 0, d->w, d->h);
    int e = satsub_into(&tv, a, b); if (e) return e;
    if ((e = gfx_copy(d, b))) return e;
    return gfx_add(d, &tv);
}
int gfx_min(const gfx_buf_t *d, const gfx_buf_t *a, const gfx_buf_t *b, const gfx_buf_t *t)   // a (-) (a (-) b)
{
    gfx_buf_t tv = gfx_view(t, 0, 0, d->w, d->h);
    int e = satsub_into(&tv, a, b); if (e) return e;
    return satsub_into(d, a, &tv);
}

int gfx_resample(const gfx_buf_t *d, const gfx_buf_t *s, int filter)
{
    if (s->fmt != d->fmt || !size_ok(s->w, s->h)) return GFX_EINVAL;
    int e = bind_dst(d); if (e) return e;
    bind_src(s, s->w, s->h, filter);
    blend_blit(NEMA_BL_SRC);
    nema_blit_rect_fit(0, 0, d->w, d->h);
    return GFX_OK;
}

// explicit 16.16 mappings are a D/AVE path; this backend resamples with gfx_resample / gfx_decimate
int gfx_resample_map(const gfx_buf_t *d, const gfx_buf_t *s, int filter, int32_t u0, int32_t v0, int32_t stepx,
                     int32_t stepy)
{ (void)d; (void)s; (void)filter; (void)u0; (void)v0; (void)stepx; (void)stepy; return GFX_ENOTSUP; }
int gfx_decimate(const gfx_buf_t *d, const gfx_buf_t *s, int r, int px, int py)
{
    if ((r != 2 && r != 4) || px < 0 || py < 0 || px >= r || py >= r || s->fmt != d->fmt) return GFX_EINVAL;
    if (!size_ok(r * d->w, r * d->h)) return GFX_EINVAL;
    int e = bind_dst(d); if (e) return e;
    // rect_fit r:1 samples phase r/2; bind the texture (p - r/2) px / rows away to select phase p.
    // Only texels inside the source view are sampled, even when the bound base lies before it.
    intptr_t off = (intptr_t)(py - r / 2) * (intptr_t)s->stride + (intptr_t)(px - r / 2) * s->fmt;
    REC_SRC(gfx_px(s, 0, 0), s->w, s->h, s->stride, s->fmt);    // the sampled texels: inside the source view
    nema_bind_src_tex((uintptr_t)((intptr_t)gfx_px(s, 0, 0) + off), r * d->w, r * d->h,
                      (nema_tex_format_t)nfmt(s->fmt), (int)s->stride, NEMA_FILTER_PS);
    blend_blit(NEMA_BL_SRC);
    nema_blit_rect_fit(0, 0, d->w, d->h);
    return GFX_OK;
}
