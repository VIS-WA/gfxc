// gfx_dave.c - gfx_hal.h backend for the D/AVE 2D ("DRW") engine of the RA8P1 (FSP 6.6.0 r_drw + TES dave2d).
// Adapted from boards/renesas_ra8p1/, drw_a1.c, drw_a2.c and drw_texop.c (originals unchanged).
// Arithmetic used (all measured on the board): texop with constants (c1,c2) gives
// out = c1 + trunc0(x*(c2-c1)/255): multiply (0,c) = floor(x*c/255) is the MAC term (blend one/one,
// min(255, d + f)); invert (255,0) = 255 - x; blend (v,v) = v (constant fill); complement-add-complement
// sat-sub; I8 + CLUT256 lookup exact; I8 without CLUT replicates the index into all four channels.
// Lane j = byte j of the little-endian ARGB8888 word: 0 = B, 1 = G, 2 = R, 3 = A.
// Rules kept: one fresh renderbuffer per (re)recording, replay by re-executing it; the driver's cache hooks
// are overridden and engine-written buffers are invalidated before CPU reads; a full pipeline wait is
// inserted before a texture read of anything written earlier in the same list (drw_a1.c step 2).
// Not supported (GFX_ENOTSUP): L8 destinations except gfx_lut (A8 framebuffer) and the L8 -> L8 copy /
// gfx_resample_map (I8 texture -> A8); gfx_resample other than 2:1 bilinear: use
// gfx_resample_map (any 16.16 mapping).
// Power gating (measured on the EK-RA8P1, results bit-identical): compile option GFX_DAVE_GATE (default 0)
//   0  none: gfx_power_gate returns GFX_ENOTSUP and the DRW stays clocked once opened
//   1  module stop: gfx_power_gate stops the DRW clock (MSTPCRC), gfx_power_on starts it again; registers are kept.
//      FSP waits BSP_CFG_CLOCK_SETTLING_DELAY_US (150 us) per change, so a gate+wake pair costs ~0.3 ms of CPU time
//   2  Graphics power domain: as 1, then the Graphics domain (DRW, GLCDC, MIPI, VIN; UM 11.5.1 Table 11.7) is
//      powered off (PDCTRGD.PDDE = 1) after d2_deinithw (IRQ off, module stop); on wake the domain is powered on and
//      d2_inithw re-binds the engine (the domain loses its registers). Recorded lists stay valid (they are in SRAM).
// -DGFX_DAVE_MSTP (older name) = GFX_DAVE_GATE 1. gfx_dave_gate_level (below) holds the level in use; a board harness
// may change it while the engine is powered (the measurement images run one plan gated and ungated).
// Bounded waits: a board that defines gfx_dave_ticks() (free-running counter) and gfx_dave_wait_limit()
// (ticks, 0 = none) gets list waits that give up after the limit and return GFX_EHW: the recorded lists are dropped
// (re-run the plan's init), gfx_init()/gfx_power_on() return GFX_EHW while the DRW is still busy and reopen the device
// once it is idle (dave_timeout below; a DRW that never goes idle needs a chip reset). The WFI wait arms a deadline wake (gfx_dave_wake_arm, below) so that the limit is noticed at
// every wait level; without one it never sleeps deeper than WFI, where the board's periodic SysTick must wake it.
// Weak defaults: no limit, unchanged behaviour (d2_flushframe waits).
#include <string.h>
#include "hal_data.h"
#include "dave_driver.h"
#include "r_drw_base.h"
#include "gfx_hal.h"

d2_s32 d2_insertwaitfulldlist_intern(d2_device *handle);   // dave_dlist.c (pipeline flush + cache write complete)

#define DAVE_STATUS          0          // D2_STATUS register index (dave_registermap.h)
#define DAVE_DLISTACTIVE     (1u << 3)  // D2C_DLISTACTIVE

static d2_device *g_d;

// D-cache is on: the driver's cache hooks are weak no-ops in FSP
d1_int_t d1_cacheflush(d1_device *handle, d1_int_t memtype)
{
    (void)handle; (void)memtype;
    SCB_CleanDCache();
    return 1;
}
d1_int_t d1_cacheblockflush(d1_device *handle, d1_int_t memtype, const void *ptr, d1_uint_t size)
{
    (void)handle; (void)memtype;
    SCB_CleanDCache_by_Addr((void *)ptr, (int32_t)size);
    return 1;
}

struct gfx_cl {
    d2_renderbuffer *rb;
    uint8_t used, open;
};
static struct gfx_cl pool[GFX_MAX_CL];
static int npool, powered;
static uint8_t mstopped;                                // DRW module stopped by gfx_power_gate (level 1)
static gfx_cl_t *cur;

// ranges written by the open list since the last pipeline wait
#define NDIRTY 8
static uintptr_t dlo[NDIRTY], dhi[NDIRTY];
static int ndirty;

static void range(const gfx_buf_t *b, uintptr_t *lo, uintptr_t *hi)
{
    *lo = (uintptr_t)gfx_px(b, 0, 0);
    *hi = (uintptr_t)gfx_px(b, 0, b->h - 1) + (uintptr_t)b->w * b->fmt;
}
static void wait_all(void)
{
    d2_insertwaitfulldlist_intern(g_d);
    ndirty = 0;
}
static void before_read(const gfx_buf_t *s)
{
    uintptr_t lo, hi;
    range(s, &lo, &hi);
    for (int i = 0; i < ndirty; i++)
        if (lo < dhi[i] && dlo[i] < hi) { wait_all(); return; }
}
static void after_write(const gfx_buf_t *d)
{
    if (ndirty == NDIRTY) wait_all();
    range(d, &dlo[ndirty], &dhi[ndirty]);
    ndirty++;
}

__attribute__((weak)) uint32_t gfx_dave_ticks(void) { return 0; }
__attribute__((weak)) uint32_t gfx_dave_wait_limit(void) { return 0; }
volatile uint32_t gfx_dave_timeouts;                    // waits that hit the limit (board readback)

static int dave_busy(void)
{
    return ((uint32_t)d1_getregister(d2_level1interface(g_d), D1_DAVE2D, DAVE_STATUS) & DAVE_DLISTACTIVE) != 0;
}
static int dave_timeout(void);                          // below gd_set

gfx_rule_t gfx_rule(void) { return GFX_RULE_DAVE; }
int gfx_powered(void) { return powered; }

#if !defined(GFX_DAVE_GATE) && defined(GFX_DAVE_MSTP)
#define GFX_DAVE_GATE 1
#endif
#ifndef GFX_DAVE_GATE
#define GFX_DAVE_GATE 0
#endif
// gfx_dave_gate_level: depth of the next gfx_power_gate (the generated code sets it per gate, GFX_GATE_LEVEL ->
// gfx_gate_level; 0 = do not gate); gfx_dave_gate_max caps it (compile default GFX_DAVE_GATE; a harness may set 0 to
// run a gated plan ungated)
volatile uint8_t gfx_dave_gate_level = GFX_DAVE_GATE;
volatile uint8_t gfx_dave_gate_max = GFX_DAVE_GATE;
volatile int8_t gfx_dave_gate_force = -1;              // >= 0: every gate at this level (measurement harnesses)
static uint8_t gd_off;                                  // Graphics domain powered off by gfx_power_gate (level 2)
void gfx_gate_level(int level) { gfx_dave_gate_level = (uint8_t)(level < 0 ? 0 : level); }

// Graphics power domain on/off, UM 11.5.1 procedure (PDCSF idle before a change, wait for PDPGSF); MOCO runs (BSP)
static int gd_set(int on)
{
    uint32_t t0 = gfx_dave_ticks(), lim = gfx_dave_wait_limit();
    R_BSP_RegisterProtectDisable(BSP_REG_PROTECT_OM_LPC_BATT);
    while (R_SYSTEM->PDCTRGD & R_SYSTEM_PDCTRGD_PDCSF_Msk)
        if (lim && gfx_dave_ticks() - t0 > lim) break;
    R_SYSTEM->PDCTRGD = on ? 0u : R_SYSTEM_PDCTRGD_PDDE_Msk;
    int ok = 0;
    for (;;) {
        uint8_t v = R_SYSTEM->PDCTRGD;
        if (!(v & R_SYSTEM_PDCTRGD_PDCSF_Msk) && (on ? !(v & R_SYSTEM_PDCTRGD_PDPGSF_Msk) : (v & R_SYSTEM_PDCTRGD_PDPGSF_Msk))) {
            ok = 1;
            break;
        }
        if (lim && gfx_dave_ticks() - t0 > lim) break;
    }
    R_BSP_RegisterProtectEnable(BSP_REG_PROTECT_OM_LPC_BATT);
    return ok ? GFX_OK : GFX_EHW;
}

// A list did not finish within the limit: give up on it without touching the engine. On the EK-RA8P1 no
// reset brings the DRW back while a list is still running: a module stop keeps the registers (the cut list resumes at
// the next module start) and a Graphics power-domain off/on after a module stop left it busy for good (later lists
// never finished; a repeated reset hung the CPU). So the runtime drops the lists and the plan state, keeps the device,
// and returns GFX_EHW. The next gfx_init()/gfx_power_on() returns GFX_EHW at once while the DRW is still busy; once
// it is idle (a slow list ended) the module is stopped and restarted and the device reopened (the reset that the
// old code did, safe on an idle engine). A DRW that never goes idle needs a chip reset by the application.
static uint8_t dave_failed;
static int dave_timeout(void)
{
    gfx_dave_timeouts++;
    dave_failed = 1;
    for (int i = 0; i < npool; i++) { pool[i].rb = NULL; pool[i].used = 0; }   // renderbuffers of the old device leak
    npool = 0; cur = NULL; powered = 0;
    SCB_CleanInvalidateDCache();
    return GFX_EHW;
}

int gfx_power_on(void)
{
    if (powered) return GFX_OK;
    if (dave_failed) {                                  // after a timeout: reopen once the engine is idle
        if (g_d && !mstopped && !gd_off && dave_busy()) return GFX_EHW;
        R_BSP_MODULE_STOP(FSP_IP_DRW, 0);
        R_BSP_MODULE_START(FSP_IP_DRW, 0);
        g_d = NULL; mstopped = 0; dave_failed = 0;
    }
    if (gd_off) {                                       // level 2: domain on, then re-initialise the engine
        if (gd_set(1)) return GFX_EHW;
        gd_off = 0;
        if (g_d) {                                      // re-bind (module start + IRQ + default buffers)
            if (d2_inithw(g_d, 0) != D2_OK) return GFX_EHW;
            powered = 1;
            return GFX_OK;
        }
    }
    if (!g_d) {
        g_d = d2_opendevice(0);
        if (!g_d || d2_inithw(g_d, 0) != D2_OK) return GFX_EHW;
    } else if (mstopped) {                              // the wake follows what the gate did, not the level
        R_BSP_MODULE_START(FSP_IP_DRW, 0);              // variable (the code sets it per gate)
        mstopped = 0;
    }
    powered = 1;
    return GFX_OK;
}

int gfx_power_gate(void)
{
    int lv = gfx_dave_gate_force >= 0 ? gfx_dave_gate_force : gfx_dave_gate_level;
    if (lv > gfx_dave_gate_max) lv = gfx_dave_gate_max;
    if (!lv) return GFX_ENOTSUP;
    if (!g_d) {                                         // never opened (boot, CPU-only plans): level 2 powers the
        if (lv >= 2 && !gd_off) {                       // Graphics domain off (the BSP turned it on at reset)
            if (gd_set(0)) return GFX_EHW;
            gd_off = 1;
        }
        return GFX_OK;
    }
    if (!powered) return GFX_OK;
    powered = 0;                                        // the generated code gates after the list's wait
    if (lv >= 2) {                                      // unbind (IRQ off, module stop), then the domain off
        d2_deinithw(g_d);
        if (gd_set(0)) return GFX_EHW;
        gd_off = 1;
        return GFX_OK;
    }
    R_BSP_MODULE_STOP(FSP_IP_DRW, 0);
    mstopped = 1;
    return GFX_OK;
}

int gfx_init(void) { return gfx_power_on(); }

void gfx_lut_build(gfx_lut_t *lut, const uint8_t table[256])
{
    for (int i = 0; i < 256; i++) lut->pal[i] = 0x01010101u * table[i];
}
void gfx_lut_build4(gfx_lut_t *lut, const uint32_t table[256])
{
    for (int i = 0; i < 256; i++) lut->pal[i] = table[i];
}

gfx_cl_t *gfx_cl_create(void)
{
    if (npool >= GFX_MAX_CL) return NULL;
    gfx_cl_t *c = &pool[npool++];
    c->rb = NULL; c->used = 1; c->open = 0;
    return c;
}

void gfx_cl_release_all(void)
{
    for (int i = 0; i < npool; i++) {
        if (pool[i].rb && g_d) d2_freerenderbuffer(g_d, pool[i].rb);
        pool[i].rb = NULL; pool[i].used = 0;
    }
    npool = 0;
    cur = NULL;
}

int gfx_cl_begin(gfx_cl_t *cl)
{
    if (!cl || cur || !g_d) return GFX_ESTATE;
    if (cl->rb) d2_freerenderbuffer(g_d, cl->rb);   // an executed buffer is not reset by select
    cl->rb = d2_newrenderbuffer(g_d, 1024, 1024);
    if (!cl->rb) return GFX_ENOMEM;
    d2_selectrenderbuffer(g_d, cl->rb);
    d2_setantialiasing(g_d, 0);
    d2_selectrendermode(g_d, d2_rm_solid);
    d2_setalphamode(g_d, d2_am_opaque);
    d2_settexturemode(g_d, 0);
    d2_setfillmode(g_d, d2_fm_texture);
    cl->open = 1; cur = cl; ndirty = 0;
    return GFX_OK;
}

int gfx_cl_end(gfx_cl_t *cl)
{
    if (!cl || cur != cl) return GFX_ESTATE;
    d2_selectrenderbuffer(g_d, NULL);
    cl->open = 0; cur = NULL;
    return GFX_OK;
}

int gfx_cl_submit(gfx_cl_t *cl)
{
    if (!cl || cl->open || !cl->rb || !powered) return GFX_ESTATE;
    SCB_CleanDCache();                                  // CPU-written inputs -> SRAM
    return d2_executerenderbuffer(g_d, cl->rb, 0) == D2_OK ? GFX_OK : GFX_EHW;
}

int gfx_cl_wait(gfx_cl_t *cl)
{
    if (!cl) return GFX_EINVAL;
    if (!g_d) return GFX_ESTATE;
    uint32_t lim = gfx_dave_wait_limit();
    if (lim) {                                          // bounded: poll until the list is done, then flushframe returns
        uint32_t t0 = gfx_dave_ticks();
        while (dave_busy())
            if (gfx_dave_ticks() - t0 > lim) return dave_timeout();
    }
    d2_s32 e = d2_flushframe(g_d);
    SCB_CleanInvalidateDCache();                        // drop stale lines of engine-written buffers, keep CPU writes
    return e == D2_OK ? GFX_OK : GFX_EHW;
}

// ---------------------------------------------------------------- low-power states
// Measured at 96 MHz on the EK-RA8P1 (results bit-exact in every mode below):
//   list waits (gfx_cl_wait_wfi), level per step from the generated code (GFX_WAIT_LEVEL -> gfx_wait_level):
//     0  Sleep (WFI)
//     1  CPU Deep Sleep, CPU power-gated (CPUDSCR = 0). The DRW_IRQ wakes it only with its IELSR slot bit in
//        DSLPWUPIRQEN, set here at the first such wait; the wake adds ~8.6 us. The D-cache is
//        cleaned before entry.
//   between frames (gfx_idle_enter, called by the application's frame loop with PRIMASK set, once per wake):
//     GFX_IDLE_SLEEP / GFX_IDLE_DSLP as above;
//     GFX_IDLE_SSTBY  Software Standby, UM Figure 11.11 flow (PSSTCRn = 0x00B0, PGSCR.PGS = 0, 30 us, MSTPCRA..E to
//        their reset values, 30 us, LPSCR.LPMD = 5, SLEEPDEEP, WFI; module stops restored after the wake), main
//        oscillator stopped (MOSCSOKP = 0: wake 30.8 ms; keeping it running (1, ~91 us) hangs
//        so the application must arm the wake timer >= 30.8 ms before the deadline). Refused with GFX_ESTATE
//        while a DRW list is in flight: standby with a running list corrupts it. Needs CPUCLK = ICLK
//        (GFX_ENOTSUP otherwise, e.g. 1 GHz / ICLK 250 MHz). The wake source (e.g. ULPT0 underflow, WUPEN) and the
//        timer are the application's; standby stops every module clock, so tick counters that run on them pause.
// Compile option GFX_DAVE_LP caps the deepest state (default 2 = Software Standby allowed; 1 = CPU
// Deep Sleep at most, the default before; 0 = WFI everywhere, the behaviour before). Standby hung on the
// board while the main oscillator was kept through it (MOSCSOKP = 1); with it stopped the runtime
// ran ~78,000 entries clean. The planner offers it only for gaps >= the 30.8 ms wake + margin (GFXC_SSTBY=0
// turns that off). gfx_dave_lp_force >= 0 forces one list-wait level (harnesses).
#ifndef GFX_DAVE_LP
#define GFX_DAVE_LP 2
#endif
#define SYSC_PGSCR     (*(volatile uint8_t *)0x4001E104u)
#define SYSC_PSSTCR(n) (*(volatile uint16_t *)(0x4001E210u + 2u * (n)))
volatile uint8_t gfx_dave_wait_lvl, gfx_dave_lp_max = GFX_DAVE_LP;
volatile int8_t gfx_dave_lp_force = -1;
volatile uint32_t gfx_dave_dslp_waits, gfx_dave_idle_n[3];
static uint8_t dslp_irq_on;
void gfx_wait_level(int level) { gfx_dave_wait_lvl = (uint8_t)(level < 0 ? 0 : level); }

static void lp_regs(uint8_t lpmd, int deep)
{
    R_BSP_RegisterProtectDisable(BSP_REG_PROTECT_OM_LPC_BATT);
    R_SYSTEM->CPUDSCR = 0;                              // CPU power-gated in Deep Sleep (the measured mode)
    R_SYSTEM->LPSCR = lpmd;
    (void)R_SYSTEM->LPSCR;
    R_BSP_RegisterProtectEnable(BSP_REG_PROTECT_OM_LPC_BATT);
    if (deep) SCB->SCR |= SCB_SCR_SLEEPDEEP_Msk;
    else SCB->SCR &= ~SCB_SCR_SLEEPDEEP_Msk;
    __DSB();
}
// one CPU Deep Sleep entry (caller holds PRIMASK; a pending enabled wake IRQ returns at once)
static void lp_dslp(void)
{
    SCB_CleanDCache();
    lp_regs(0, 1);
    __WFI();
    lp_regs(0, 0);
}
static void dslp_drw_wake(void)
{
    if (dslp_irq_on) return;
    R_BSP_RegisterProtectDisable(BSP_REG_PROTECT_OM_LPC_BATT);
    R_ICU->DSLPWUPIRQEN[(uint32_t)DRW_INT_IRQn / 32u] |= 1u << ((uint32_t)DRW_INT_IRQn % 32u);
    R_BSP_RegisterProtectEnable(BSP_REG_PROTECT_OM_LPC_BATT);
    dslp_irq_on = 1;
}
static int lp_sstby(void)
{
    static volatile uint32_t *const M[5] = {&R_MSTP->MSTPCRA, &R_MSTP->MSTPCRB, &R_MSTP->MSTPCRC, &R_MSTP->MSTPCRD,
                                           &R_MSTP->MSTPCRE};
    static const uint32_t RST[5] = {0xFF3FFFF0u, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    uint32_t save[5];
    if (R_FSP_SystemClockHzGet(FSP_PRIV_CLOCK_CPUCLK) != R_FSP_SystemClockHzGet(FSP_PRIV_CLOCK_ICLK))
        return GFX_ENOTSUP;
    if (g_d && !mstopped && !gd_off &&                  // registers readable only while clocked and powered
        ((uint32_t)d1_getregister(d2_level1interface(g_d), D1_DAVE2D, DAVE_STATUS) & DAVE_DLISTACTIVE))
        return GFX_ESTATE;                              // never with a list in flight
    // Never with the DRW gated at level 2 (Graphics domain off by gfx_power_gate): on the board standby then never
    // woke, also with the domain powered on again just for the standby (lpcal 1117a/1117b); at level 1 or
    // with the DRW never gated it runs. The planner gates the DRW at level 1 between frames of a plan that sleeps in
    // standby (gfxc.plan.gating), so the code never asks for it there.
    if (gd_off) return GFX_ESTATE;
    R_BSP_RegisterProtectDisable(BSP_REG_PROTECT_OM_LPC_BATT);
    for (int n = 0; n < 6; n++) SYSC_PSSTCR(n) = 0x00B0u;
    SYSC_PGSCR = 0;
    R_BSP_RegisterProtectEnable(BSP_REG_PROTECT_OM_LPC_BATT);
    // MOSCSCR is not written: MOSCSOKP stays 0 (reset value), the main oscillator stops in standby and the wake waits
    // for its restart (~30.8 ms). With MOSCSOKP = 1 the chip wedged in 16/16 soaks after 28-7483 entries
    // (power controller stuck at ~46 mW, not in standby), also when MOSCSOKP was set before the oscillator
    // started as UM 9.2.36 requires, and with the system clock on the main oscillator across the WFI;
    // with MOSCSOKP = 0 no hang in ~36,500 entries.
    SCB_CleanDCache();
    R_BSP_SoftwareDelay(30, BSP_DELAY_UNITS_MICROSECONDS);
    for (int i = 0; i < 5; i++) save[i] = *M[i];
    for (int i = 0; i < 5; i++) { *M[i] = RST[i]; (void)*M[i]; }
    R_BSP_SoftwareDelay(30, BSP_DELAY_UNITS_MICROSECONDS);
    lp_regs(5, 1);
    __WFI();
    lp_regs(0, 0);
    for (int i = 0; i < 5; i++) { *M[i] = save[i]; (void)*M[i]; }
    return GFX_OK;
}
int gfx_idle_enter(int state)
{
    if (state > gfx_dave_lp_max) state = gfx_dave_lp_max;
    if (state < 0) state = 0;
    int e = GFX_OK;
    if (state == GFX_IDLE_SSTBY) e = lp_sstby();
    else if (state == GFX_IDLE_DSLP) lp_dslp();
    else { __DSB(); __WFI(); }
    if (e == GFX_OK) gfx_dave_idle_n[state]++;
    return e;
}

// Wake timer for bounded WFI waits. At level 1 (CPU Deep Sleep, CPU power-gated) SysTick stops
// and only interrupts whose IELSR slot is set in DSLPWUPIRQEN wake the core, so a hung list was never noticed. A
// bounded wait (gfx_dave_wait_limit() != 0) therefore arms a board timer that runs in CPU Deep Sleep to raise an
// interrupt by the deadline: gfx_dave_wake_arm(ticks) arms it `ticks` (gfx_dave_ticks units) from now and returns its
// IELSR slot, or -1 if the board has none; gfx_dave_wake_disarm() stops it. The runtime sets the slot in DSLPWUPIRQEN
// and enables its NVIC line only while PRIMASK is set around the sleep, clearing its request (IELSR.IR, NVIC pending)
// before unmasking, so the board needs no handler. Compile option GFX_DAVE_WAKE_GPT=<n> builds the hooks here on GPT
// channel n compare match A (the channel gfx_dave_ticks() must count; IELSR slot GFX_DAVE_WAKE_SLOT, default 95, left
// unused by the FSP configuration); a board may define the hooks itself instead. Without a wake timer a bounded wait
// sleeps at level 0 (WFI: the board's periodic SysTick wakes it; gfx_dave_dslp_demoted counts these), never in a
// state that only the DRW interrupt can end. Unbounded waits (limit 0) are unchanged.
#ifdef GFX_DAVE_WAKE_GPT
#ifndef GFX_DAVE_WAKE_SLOT
#define GFX_DAVE_WAKE_SLOT 95
#endif
#define GFX_CAT_(a, b) a##b
#define GFX_CAT(a, b) GFX_CAT_(a, b)
#define WAKE_GPT GFX_CAT(R_GPT, GFX_DAVE_WAKE_GPT)
#define WAKE_EVT GFX_CAT(GFX_CAT(ELC_EVENT_GPT, GFX_DAVE_WAKE_GPT), _CAPTURE_COMPARE_A)
int gfx_dave_wake_arm(uint32_t ticks)
{
    static uint8_t setup;
    if (!setup) {                                       // compare A interrupt and its IELSR link, once
        WAKE_GPT->GTCCR[0] = WAKE_GPT->GTCNT + ticks;
        R_ICU->IELSR[GFX_DAVE_WAKE_SLOT] = WAKE_EVT;
        WAKE_GPT->GTINTAD_b.GTINTA = 1;
        setup = 1;
    }
    WAKE_GPT->GTCCR[0] = WAKE_GPT->GTCNT + ticks;       // compare match A (output compare: GTIOR reset value)
    return GFX_DAVE_WAKE_SLOT;
}
void gfx_dave_wake_disarm(void) { }                     // a later match only latches IELSR.IR (cleared at each wait)
#else
__attribute__((weak)) int gfx_dave_wake_arm(uint32_t ticks) { (void)ticks; return -1; }
__attribute__((weak)) void gfx_dave_wake_disarm(void) { }
#endif
volatile uint32_t gfx_dave_dslp_demoted;            // bounded level >= 1 waits run at level 0 (no wake timer)
static uint32_t wake_slots[3];                      // slots this runtime set in DSLPWUPIRQEN

static void wake_clear(int irq)                     // drop a latched request (a match outside this wait)
{
    if (R_ICU->IELSR_b[irq].IR) {
        R_ICU->IELSR_b[irq].IR = 0;
        (void)R_ICU->IELSR[irq];
    }
    NVIC_ClearPendingIRQ((IRQn_Type)irq);
}

int gfx_cl_wait_wfi(gfx_cl_t *cl)
{
    if (!g_d) return GFX_ESTATE;
    d1_device *d1 = d2_level1interface(g_d);
    uint32_t lim = gfx_dave_wait_limit(), t0 = gfx_dave_ticks();
    int lv = gfx_dave_lp_force >= 0 ? gfx_dave_lp_force : gfx_dave_wait_lvl;
    if (lv > gfx_dave_lp_max) lv = gfx_dave_lp_max;
    int irq = lim ? gfx_dave_wake_arm(lim) : -1;
    if (irq >= (int)(sizeof R_ICU->IELSR / sizeof R_ICU->IELSR[0])) irq = -1;   // not an IELSR slot
    if (irq >= 0) {
        uint32_t m = 1u << (irq % 32);
        if (!(wake_slots[irq / 32] & m)) {              // deep-sleep wake source, set once
            R_BSP_RegisterProtectDisable(BSP_REG_PROTECT_OM_LPC_BATT);
            R_ICU->DSLPWUPIRQEN[irq / 32] |= m;
            R_BSP_RegisterProtectEnable(BSP_REG_PROTECT_OM_LPC_BATT);
            wake_slots[irq / 32] |= m;
        }
        wake_clear(irq);
    } else if (lim && lv >= 1) {                        // nothing but the DRW could end a deep sleep: WFI instead
        lv = 0;
        gfx_dave_dslp_demoted++;
    }
    if (lv >= 1) { dslp_drw_wake(); gfx_dave_dslp_waits++; }
    int e = GFX_OK;
    while (1) {                                         // the DRW display-list IRQ (enabled by r_drw) wakes the core
        __disable_irq();
        int busy = ((uint32_t)d1_getregister(d1, D1_DAVE2D, DAVE_STATUS) & DAVE_DLISTACTIVE) != 0;
        if (busy) {
            if (irq >= 0) NVIC_EnableIRQ((IRQn_Type)irq);   // the deadline wakes the core only while masked
            if (lv >= 1) lp_dslp(); else __WFI();
            if (irq >= 0) { NVIC_DisableIRQ((IRQn_Type)irq); wake_clear(irq); }
        }
        __enable_irq();
        if (!busy) break;
        if (lim && gfx_dave_ticks() - t0 >= lim) {     // the wake timer fires at >= t0 + lim; the list may have
            if (dave_busy()) e = GFX_EHW;               // ended meanwhile without its interrupt waking the core
            break;
        }
    }
    if (irq >= 0) gfx_dave_wake_disarm();
    return e ? dave_timeout() : gfx_cl_wait(cl);
}

int gfx_barrier(void)
{
    if (!cur) return GFX_ESTATE;
    wait_all();
    return GFX_OK;
}

// ---------------------------------------------------------------- draw helpers
// Surface limits (S2): blits up to 2048 x 1024 px (dave_blit.c), and box coordinates are d2_point
// (signed 1:11:4, dave_driver.h), so a row >= 2048 wraps. An allocation within the limits is bound whole, with the
// view as coordinates (the measured lists); a taller one (stacked conv planes / accumulators) is bound from the
// view's first row with the view's height, as sample() binds every resample / decimation (board-run).
#ifndef GFX_DAVE_MAX_H
#define GFX_DAVE_MAX_H 1024
#endif
#ifndef GFX_DAVE_MAX_W
#define GFX_DAVE_MAX_W 2048
#endif
int gfx_max_rows(void) { return GFX_DAVE_MAX_H; }
int gfx_max_cols(void) { return GFX_DAVE_MAX_W; }
static inline int view_ok(const gfx_buf_t *b)
{
    return b->w >= 1 && b->h >= 1 && b->h <= GFX_DAVE_MAX_H && b->x + b->w <= GFX_DAVE_MAX_W && b->bw <= GFX_DAVE_MAX_W;
}
// bound surface of view b: (base, height, row of the view's origin in it)
static inline void *surf(const gfx_buf_t *b, int *bh, int *y)
{
    if (b->bh <= GFX_DAVE_MAX_H) { *bh = b->bh; *y = b->y; return b->base; }
    *bh = b->h; *y = 0;
    return (uint8_t *)b->base + (size_t)b->y * b->stride;
}
static int dst(const gfx_buf_t *d)
{
    if (!cur) return GFX_ESTATE;
    if (d->fmt != GFX_RGBA8888 && d->fmt != GFX_L8) return GFX_ENOTSUP;
    if (!view_ok(d)) return GFX_EINVAL;
    int bh, y;
    void *p = surf(d, &bh, &y);
    // L8 = A8 framebuffer: the engine writes the alpha lane of its ARGB8888 result; only gfx_lut uses it
    d2_framebuffer(g_d, p, (d2_s32)(d->stride / d->fmt), d->bw, bh, d->fmt == GFX_L8 ? d2_mode_alpha8 : d2_mode_argb8888);
    d2_cliprect(g_d, d->x, y, d->x + d->w - 1, y + d->h - 1);
    return GFX_OK;
}
static inline int dst_y(const gfx_buf_t *d) { return d->bh <= GFX_DAVE_MAX_H ? d->y : 0; }   // as dst()
static int tex(const gfx_buf_t *d, const gfx_buf_t *s, d2_u32 mode)   // s = d: fill (no source read)
{
    if (!view_ok(s)) return GFX_EINVAL;
    int bh, y;
    void *p = surf(s, &bh, &y);
    if (s != d) before_read(s);
    d2_settexture(g_d, p, (d2_s32)(s->stride / s->fmt), s->bw, bh, mode);
    d2_settexturemapping(g_d, (d2_point)(d->x << 4), (d2_point)(dst_y(d) << 4), s->x << 16, y << 16, 1 << 16, 0, 0, 1 << 16);
    return GFX_OK;
}
static void texop(d2_u8 op) { d2_settextureoperation(g_d, op, op, op, op); }
static void blend(int add)
{
    d2_setblendmode(g_d, d2_bm_one, add ? d2_bm_one : d2_bm_zero);
    d2_setalphablendmode(g_d, d2_bm_one, add ? d2_bm_one : d2_bm_zero);
}
static void params(uint32_t p1, uint32_t p2)            // byte j of p1/p2 -> lane j (B, G, R, A)
{
    d2_settexopparam(g_d, d2_cc_blue, p1 & 255, p2 & 255);
    d2_settexopparam(g_d, d2_cc_green, (p1 >> 8) & 255, (p2 >> 8) & 255);
    d2_settexopparam(g_d, d2_cc_red, (p1 >> 16) & 255, (p2 >> 16) & 255);
    d2_settexopparam(g_d, d2_cc_alpha, p1 >> 24, p2 >> 24);
}
static int box(const gfx_buf_t *d)
{
    d2_s32 e = d2_renderbox(g_d, (d2_point)(d->x << 4), (d2_point)(dst_y(d) << 4), (d2_width)(d->w << 4), (d2_width)(d->h << 4));
    after_write(d);
    return e == D2_OK ? GFX_OK : GFX_EHW;
}
// d = op(s) with blend one/zero (add = 0) or one/one (add = 1)
static int pass(const gfx_buf_t *d, const gfx_buf_t *s, d2_u32 mode, d2_u8 op, int add)
{
    if (d->fmt != GFX_RGBA8888) return GFX_ENOTSUP;     // L8 destinations: gfx_lut only
    int e = dst(d); if (e) return e;
    if ((e = tex(d, s, mode))) return e;
    texop(op);
    blend(add);
    return box(d);
}

// ---------------------------------------------------------------- ops
int gfx_fill(const gfx_buf_t *d, uint32_t value)
{
    if (d->fmt != GFX_RGBA8888) return GFX_ENOTSUP;     // L8 destinations: gfx_lut only
    int e = dst(d); if (e) return e;
    // texop blend with c1 = c2 = v gives v for every texel; the texture is the destination itself
    if ((e = tex(d, d, d2_mode_argb8888))) return e;
    texop(d2_to_blend);
    params(value, value);
    blend(0);
    return box(d);
}

int gfx_copy(const gfx_buf_t *d, const gfx_buf_t *s)
{
    if (s->fmt == GFX_L8 && d->fmt == GFX_L8) {         // I8 (no CLUT) -> A8 framebuffer, exact
        int e = dst(d); if (e) return e;
        if ((e = tex(d, s, d2_mode_i8))) return e;
        texop(d2_to_copy);
        blend(0);
        return box(d);
    }
    if (s->fmt == GFX_L8) return pass(d, s, d2_mode_i8, d2_to_copy, 0);   // (i,i,i,i) broadcast (control)
    // RGB565 texture -> ARGB8888 by bit replication, alpha = expanded blue (65,536 codes exact;
    // 320x240 list 114,530 cycles at 96 MHz); gpu_convert RGB565_UNPACK then drops alpha on the CPU
    if (s->fmt == GFX_RGB565) return d->fmt == GFX_RGBA8888 ? pass(d, s, d2_mode_rgb565, d2_to_copy, 0) : GFX_ENOTSUP;
    return pass(d, s, d2_mode_argb8888, d2_to_copy, 0);
}

// d RGBA8888: lane j = byte j of lut->pal[s]; d L8 (A8 framebuffer): byte 3 (alpha) of lut->pal[s], which
// gfx_lut_build sets to table[s] (I8 + 256-entry CLUT -> A8, exact on the board: micro-test)
int gfx_lut(const gfx_buf_t *d, const gfx_buf_t *s, const gfx_lut_t *lut)
{
    if (s->fmt != GFX_L8) return GFX_EINVAL;
    int e = dst(d); if (e) return e;
    if ((e = tex(d, s, d2_mode_i8 | d2_mode_clut))) return e;
    d2_settexclut(g_d, (d2_color *)lut->pal);
    texop(d2_to_copy);
    blend(0);
    return box(d);
}

int gfx_mac(const gfx_buf_t *d, const gfx_buf_t *s, uint32_t coef)
{
    if (s->fmt != GFX_RGBA8888 || d->fmt != GFX_RGBA8888) return GFX_ENOTSUP;
    int e = dst(d); if (e) return e;
    if ((e = tex(d, s, d2_mode_argb8888))) return e;
    texop(d2_to_multiply);
    params(coef, 0);                                     // d2_to_multiply uses p1 per channel
    blend(1);
    return box(d);
}

int gfx_add(const gfx_buf_t *d, const gfx_buf_t *s) { return pass(d, s, d2_mode_argb8888, d2_to_copy, 1); }

static int invert(const gfx_buf_t *d, const gfx_buf_t *s) { return pass(d, s, d2_mode_argb8888, d2_to_invert, 0); }

// a (-) b into d using scratch t: t = 255 - a; t = sat(t + b); d = 255 - t
static int satsub_into(const gfx_buf_t *d, const gfx_buf_t *a, const gfx_buf_t *b, const gfx_buf_t *t)
{
    gfx_buf_t tv = gfx_view(t, 0, 0, d->w, d->h);
    int e = invert(&tv, a); if (e) return e;
    if ((e = gfx_add(&tv, b))) return e;
    return invert(d, &tv);
}

int gfx_satsub(const gfx_buf_t *d, const gfx_buf_t *a, const gfx_buf_t *b, const gfx_buf_t *t)
{
    return satsub_into(d, a, b, t);
}
int gfx_max(const gfx_buf_t *d, const gfx_buf_t *a, const gfx_buf_t *b, const gfx_buf_t *t)   // sat(b + (a (-) b))
{
    gfx_buf_t tv = gfx_view(t, 0, 0, d->w, d->h);
    int e = satsub_into(&tv, a, b, d); if (e) return e;      // d is scratch here
    if ((e = gfx_copy(d, b))) return e;
    return gfx_add(d, &tv);
}
int gfx_min(const gfx_buf_t *d, const gfx_buf_t *a, const gfx_buf_t *b, const gfx_buf_t *t)   // a (-) (a (-) b)
{
    gfx_buf_t tv = gfx_view(t, 0, 0, d->w, d->h);
    int e = satsub_into(&tv, a, b, d); if (e) return e;      // t = a (-) b
    if ((e = invert(d, a))) return e;                         // d = 255 - a
    if ((e = gfx_add(d, &tv))) return e;                      // d = sat(255 - a + t)
    if ((e = invert(&tv, d))) return e;                       // t = a (-) t
    return gfx_copy(d, &tv);
}

// Texture sampling (src/drw_resample.c on the EK-RA8P1): the 16.16 mapping is evaluated at each destination
// pixel's integer coordinate; bilinear per axis = floor((a (256 - w) + b w) / 256), w = fraction >> 8. Both ops bind
// the framebuffer and the texture at the first row of their views (the engine's 1024-row limit, then applies
// to the view, not to the stacked allocation) and restore texture mode 0 (the list default) afterwards.
// one textured box d <- s with texture mode tm and mapping (u0, v0, du = dv = step) at the view origins
// d(x, y) = s sampled at texture coordinate (u0 + x stepx, v0 + y stepy) (16.16, texture = allocation columns from 0,
// rows from the view's first row; point: index = floor, clamped; d2_tm_filter: bilinear). RGBA8888
// pairs read / write ARGB8888; L8 pairs read an I8 texture without CLUT as (i,i,i,i) and write an A8
// framebuffer (the alpha lane): exact for copy, point and bilinear.
static int sample(const gfx_buf_t *d, const gfx_buf_t *s, int sh, d2_u32 tm, d2_s32 u0, d2_s32 v0, d2_s32 stepx,
                  d2_s32 stepy)
{
    if (!cur) return GFX_ESTATE;
    if (d->fmt != s->fmt || (d->fmt != GFX_RGBA8888 && d->fmt != GFX_L8)) return GFX_ENOTSUP;
    if (d->h > GFX_DAVE_MAX_H || sh > GFX_DAVE_MAX_H || d->x + d->w > GFX_DAVE_MAX_W || s->x + s->w > GFX_DAVE_MAX_W)
        return GFX_ENOTSUP;
    // fractional v steps add (pitch mod 2048) texels per carry: wider pitches would read the wrong rows
    if (((stepy | v0) & 0xFFFF) && s->stride / s->fmt >= 2048) return GFX_ENOTSUP;
    int L8 = d->fmt == GFX_L8;
    before_read(s);
    d2_framebuffer(g_d, (uint8_t *)d->base + (size_t)d->y * d->stride, (d2_s32)(d->stride / d->fmt), d->x + d->w, d->h,
                   L8 ? d2_mode_alpha8 : d2_mode_argb8888);
    d2_cliprect(g_d, d->x, 0, d->x + d->w - 1, d->h - 1);
    d2_settexture(g_d, (uint8_t *)s->base + (size_t)s->y * s->stride, (d2_s32)(s->stride / s->fmt), s->x + s->w, sh,
                  L8 ? d2_mode_i8 : d2_mode_argb8888);
    d2_settexturemode(g_d, tm);
    d2_settexturemapping(g_d, (d2_point)(d->x << 4), 0, u0, v0, stepx, 0, 0, stepy);
    texop(d2_to_copy);
    blend(0);
    d2_s32 e = d2_renderbox(g_d, (d2_point)(d->x << 4), 0, (d2_width)(d->w << 4), (d2_width)(d->h << 4));
    d2_settexturemode(g_d, 0);
    after_write(d);
    return e == D2_OK ? GFX_OK : GFX_EHW;
}

// resample with an explicit 16.16 mapping relative to the source view's origin (the compiler computes it:
// gfxc.codegen.preproc dave_mapping); filter GFX_FILTER_NEAREST (point) or GFX_FILTER_BILINEAR
int gfx_resample_map(const gfx_buf_t *d, const gfx_buf_t *s, int filter, int32_t u0, int32_t v0, int32_t stepx,
                     int32_t stepy)
{
    if (filter != GFX_FILTER_NEAREST && filter != GFX_FILTER_BILINEAR) return GFX_EINVAL;
    if (stepx <= 0 || stepy <= 0) return GFX_EINVAL;
    return sample(d, s, s->h, filter == GFX_FILTER_BILINEAR ? d2_tm_filter : 0, (s->x << 16) + u0, v0, stepx, stepy);
}

// 2:1 bilinear only: texture coordinate 2k + 0.5 per axis = floor((p + q) / 2) per axis (the measured case)
int gfx_resample(const gfx_buf_t *d, const gfx_buf_t *s, int filter)
{
    if (filter != GFX_FILTER_BILINEAR || s->w != 2 * d->w || s->h != 2 * d->h) return GFX_ENOTSUP;
    if (s->fmt != GFX_RGBA8888) return GFX_ENOTSUP;
    return sample(d, s, s->h, d2_tm_filter, (s->x << 16) + 0x8000, 0x8000, 2 << 16, 2 << 16);
}
// exact point decimation d(x, y) = s(r x + px, r y + py), r = 2 or 4: coordinate r k + phase + 0.5 (texel centre)
int gfx_decimate(const gfx_buf_t *d, const gfx_buf_t *s, int r, int px, int py)
{
    if ((r != 2 && r != 4) || px < 0 || py < 0 || px >= r || py >= r) return GFX_EINVAL;
    if (s->w < r * d->w || s->h < r * d->h) return GFX_EINVAL;
    if (s->fmt != GFX_RGBA8888) return GFX_ENOTSUP;
    return sample(d, s, r * d->h, 0, ((s->x + px) << 16) + 0x8000, (py << 16) + 0x8000, r << 16, r << 16);
}

// ---------------------------------------------------------------- constant placement (gfx_hal.h)
// gfxc_const_init copies the weights the compiler placed (DTCM = mem 1, SRAM = mem 2) into the memory left after the
// image's static data: bump allocation from the end of the zeroed DTCM / RAM sections (FSP fsp_gen.ld) to the end of
// the region (memory_regions.ld), keeping GFX_CONST_KEEP_DTCM / _SRAM bytes free. Nothing is ever freed; an op that
// does not fit stays in MRAM (NULL). The D/AVE display lists use the BSP heap (noinit), before these regions.
extern uint8_t gfx_dtcm_free0[] __asm__("__ddsc_DTCM_END");     // fsp_gen.ld .dtcm.endof (after all DTCM data)
extern uint8_t gfx_ram_free0[] __asm__("__ddsc_RAM_END");        // .ram.endof (after .bss and thread stacks)
extern uint8_t DTCM_START[], DTCM_LENGTH[], RAM_START[], RAM_LENGTH[];   // memory_regions.ld (absolute symbols)
#ifndef GFX_CONST_KEEP_DTCM
#define GFX_CONST_KEEP_DTCM 1024u
#endif
#ifndef GFX_CONST_KEEP_SRAM
#define GFX_CONST_KEEP_SRAM 4096u
#endif
static uintptr_t c_next[3], c_end[3];
static uintptr_t c_pin = UINTPTR_MAX;                  // lowest pinned SRAM address (gfx_acc_pin): constants stay below
int gfx_reserve(void) { return GFX_OK; }               // the engine allocates from the BSP heap, not from here
static void const_bounds(void)
{
    if (c_end[2]) return;
    c_next[1] = (uintptr_t)gfx_dtcm_free0;
    c_end[1] = (uintptr_t)DTCM_START + (uintptr_t)DTCM_LENGTH - GFX_CONST_KEEP_DTCM;
    c_next[2] = (uintptr_t)gfx_ram_free0;
    c_end[2] = (uintptr_t)RAM_START + (uintptr_t)RAM_LENGTH - GFX_CONST_KEEP_SRAM;
}
void *gfx_const_alloc(size_t n, int mem)
{
    if (mem != 1 && mem != 2) return NULL;
    const_bounds();
    uintptr_t end = mem == 2 && c_pin < c_end[2] ? c_pin : c_end[mem];
    uintptr_t p = (c_next[mem] + 31u) & ~(uintptr_t)31u;          // cache-line aligned (16 B required)
    if (p > end || end - p < n) return NULL;
    c_next[mem] = p + n;
    return (void *)p;
}
// the generated accumulator arena at a fixed SRAM slave region above the image (gfxc_model.h
// GFXC_ACC_ADDR). Refuses a region that the linked image (.bss, heap, stacks: __ddsc_RAM_END), constants placed
// already, or the end of SRAM overlap; afterwards SRAM constants are placed below the lowest pinned address only.
// Several models may pin overlapping regions: accumulators live within one step, and steps never run concurrently.
int gfx_acc_pin(const void *lo, uint32_t bytes)
{
    uintptr_t a = (uintptr_t)lo;
    const_bounds();
    if (a < (uintptr_t)gfx_ram_free0 || a + bytes > (uintptr_t)RAM_START + (uintptr_t)RAM_LENGTH ||
        c_next[2] > a)
        return GFX_ENOMEM;
    if (a < c_pin) c_pin = a;
    return GFX_OK;
}
