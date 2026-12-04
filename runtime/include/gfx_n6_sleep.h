// gfx_n6_sleep.h - STM32N6 sleeping engine waits (option D): the CPU waits for GPU2D lists and DMA2D transfers in
// Sleep (WFI) instead of polling, and sleeps between frames (gfx_idle_enter). Used only by builds with GFX_N6_SLEEP=1
// (the generated N6 Makefile sets it for plans of the energy objectives, gfxc_model.h GFXC_N6_SLEEP_<PLAN>); every other
// image keeps the polled waits and never includes this file's code paths.
// Measured basis (NUCLEO-N657, 96 MHz): WFI while a GPU2D list runs wakes on the GPU2D completion IRQ, 96/96 lists exact,
// wake cost 6-9 CPU cycles over a spin loop; WFI during a DMA2D transfer wakes on its TC IRQ, exact, 6-8
// cycles; both only with the engine's RCC sleep clock (GPU2DLPEN / DMA2DLPEN) and the sleep clock of the AXISRAM
// bank it reads and writes: with the reset LPEN values the engine wedges until reset. The DWT
// cycle counter keeps counting in Sleep (DWT / wall 1.0000), so the wait bounds stay DWT-timed.
// Sleep clocks (ST practice: the reset RCC LPEN values keep almost every clock off in Sleep and the application enables
// the ones it needs, __HAL_RCC_<x>_CLK_SLEEP_ENABLE): the runtime sets only the bits its engines need at power-on - the
// engine, the bus clocks and AHB3 clocks enabled in Run (RIFSC, the bus firewall, among them), the engine memory
// GFX_N6_LPEN_MEM (default AXISRAM1: the generated arenas and the NemaGFX pool, boards/stm32n6 gfxc_n6.ld) - and never
// clears a bit the application set. This is the "pruned" state of (floor 7.0-8.7 mW below the spin).
// An application that hands the engines buffers in another bank adds it to GFX_N6_LPEN_MEM.
// Wake bound: a wait sleeps until the engine's interrupt; a wedged engine would never send one, so every sleep is also
// ended by SysTick: the application's tick when it runs one (HAL_Init: 1 ms), else the runtime arms SysTick itself
// for the wait (24-bit reload: one wake per ~175 ms at 96 MHz) and stops it again before interrupts are unmasked, so
// the application's SysTick_Handler never runs on the runtime's account. SLEEPDEEP is cleared for the sleep (Stop
// stops every clock, the engines included:) and restored after.
#ifndef GFX_N6_SLEEP_H
#define GFX_N6_SLEEP_H
#include <stdint.h>
#include "stm32n6xx.h"

#ifndef GFX_N6_LPEN_MEM
#define GFX_N6_LPEN_MEM RCC_MEMLPENSR_AXISRAM1LPENS
#endif

// sleep clocks of one engine (ahb5: RCC_AHB5LPENSR_GPU2DLPENS / RCC_AHB5LPENSR_DMA2DLPENS); set-only registers.
// Also every bus clock enabled in Run (BUSLPENR |= BUSENR) and every AHB3 clock enabled in Run (AHB3LPENR |= AHB3ENR,
// RIFSC among them): the measured "pruned" state (n6t2 t_common.inc lpen_tables: lp_pruned bus = reset | enabled, AHB3
// = reset | enabled, AXISRAM1, the engine) keeps them. With the reset BUSLPENR value the
// engines' bus path stops in Sleep and a sleeping engine wait never completes (board run no output from any
// engine image; the same reset bus value also stopped the TIM2 wake of a plain WFI).
static inline void gfx_n6_lpen(uint32_t ahb5)
{
    RCC->BUSLPENSR = RCC->BUSENR;
    RCC->AHB5LPENSR = ahb5;
    RCC->MEMLPENSR = GFX_N6_LPEN_MEM;
    RCC->AHB3LPENSR = RCC->AHB3ENR | RCC_AHB3LPENSR_RIFSCLPENS;
    (void)RCC->AHB5LPENR;
}

typedef struct { uint32_t primask, scr, tick_ctrl, tick_load; uint8_t own_tick; } gfx_n6_sleep_t;

// enter the masked section of a sleeping wait (interrupts masked; Sleep, not Stop)
static inline void gfx_n6_sleep_begin(gfx_n6_sleep_t *s)
{
    s->primask = __get_PRIMASK();
    __disable_irq();
    s->scr = SCB->SCR;
    if (s->scr & SCB_SCR_SLEEPDEEP_Msk) SCB->SCR = s->scr & ~SCB_SCR_SLEEPDEEP_Msk;
    s->tick_ctrl = SysTick->CTRL;
    s->own_tick = (s->tick_ctrl & (SysTick_CTRL_ENABLE_Msk | SysTick_CTRL_TICKINT_Msk))
                  != (SysTick_CTRL_ENABLE_Msk | SysTick_CTRL_TICKINT_Msk);
    if (s->own_tick) s->tick_load = SysTick->LOAD;
}

// one WFI of a sleeping wait (masked on entry and exit): returns on any enabled interrupt request (the masked handlers
// stay pending), with the runtime's own tick armed for the sleep and stopped (its request cleared) after it
static inline void gfx_n6_sleep_wfi(gfx_n6_sleep_t *s)
{
    if (s->own_tick) {
        SysTick->CTRL = 0;
        SysTick->LOAD = 0x00FFFFFFu;
        SysTick->VAL = 0;
        SysTick->CTRL = SysTick_CTRL_CLKSOURCE_Msk | SysTick_CTRL_TICKINT_Msk | SysTick_CTRL_ENABLE_Msk;
    }
    __DSB();
    __WFI();
    if (s->own_tick) {
        SysTick->CTRL = 0;
        SCB->ICSR = SCB_ICSR_PENDSTCLR_Msk;
    }
}

// the unmasked window after a sleep: pending handlers run (GPU2D: nema_hal_n6.c; the application's)
static inline void gfx_n6_sleep_window(void)
{
    __enable_irq();
    __ISB();
    __disable_irq();
}

static inline void gfx_n6_sleep_once(gfx_n6_sleep_t *s)
{
    gfx_n6_sleep_wfi(s);
    gfx_n6_sleep_window();
}

static inline void gfx_n6_sleep_end(const gfx_n6_sleep_t *s)
{
    if (s->own_tick) {
        SysTick->CTRL = 0;
        SysTick->LOAD = s->tick_load;
        SCB->ICSR = SCB_ICSR_PENDSTCLR_Msk;
        SysTick->CTRL = s->tick_ctrl;
    }
    SCB->SCR = s->scr;
    if (!s->primask) __enable_irq();
}

// between frames: one Sleep entry (caller holds PRIMASK and checked its wake condition; returns after a wake)
static inline void gfx_n6_idle_wfi(void)
{
    uint32_t scr = SCB->SCR;
    if (scr & SCB_SCR_SLEEPDEEP_Msk) SCB->SCR = scr & ~SCB_SCR_SLEEPDEEP_Msk;
    __DSB();
    __WFI();
    SCB->SCR = scr;
}
// Low-clock idle between frames (gfx_idle_enter state >= 1, relay): the CPU and the system
// bus go to HSI 64 MHz with every bus divider /1 and PLL1 off, the CPU sleeps (WFI) there, and the wake restores the
// saved configuration (PLL1 on and locked, dividers, CPU on IC1 and the system bus on IC2/IC6/IC11) - the e7b clk_low()
// point (n6t2 e7b_main.c:472, HAL RCC sequence) measured at 299.9 / 301.0 mW whole board (pruned LPEN; 96 / 600 MHz)
// against 310.2 / 340.3 mW for WFI at the run clock. Register-level (no HAL, no tick): the ST HAL RCC_PLL_Config order
// (stm32n6xx_hal_rcc.c: PDIVEN off, PLL1ONC, wait !PLL1RDY; on: PDIVEN, PLL1ONS, wait PLL1RDY), dividers raised before
// a switch to a faster source and lowered after a switch to a slower one (HAL_RCC_ClockConfig). PLL1's own settings
// (PLL1CFGR1..3 M/N/P) are not touched, so the relock gives the same frequency. Taken only when the CPU runs from IC1
// and the system bus from IC2/IC6/IC11; PLL1 stays on when another enabled IC divider uses it (a peripheral kernel
// clock); every wait is bounded by an iteration count (no timer runs at a fixed rate through the switch). What the
// application sees: everything clocked from the CPU / AHB / APB clocks runs at 64 MHz between entry and exit - its
// wake timer (e.g. TIM2 on APB1) counts slower, UART baud rates are wrong until the exit, a HAL SysTick slows - and the
// exit takes the PLL1 lock time (DS14791 Table 59: <= 400 / fPFD = 25 us at fPFD 16 MHz) plus the switch, so the
// application arms its wake timer that much early (GFXC_WAKE_LEAD_US_<plan>). Not used while an engine list runs.
#define GFX_N6_LC_SPIN 200000u               // iteration bound of each RCC wait (>> 25 us at 64 MHz)
typedef struct { uint32_t cfgr1, cfgr2; uint8_t on, pll_off; } gfx_n6_lowclk_t;
extern volatile uint32_t gfx_n6_lc_n, gfx_n6_lc_skip, gfx_n6_lc_pll_kept, gfx_n6_lc_err;

static inline int gfx_n6_lc_wait(volatile uint32_t *r, uint32_t m, uint32_t v)
{
    for (uint32_t i = 0; i < GFX_N6_LC_SPIN; i++) if ((*r & m) == v) return 0;
    return 1;
}
// PLL1 used by an enabled IC divider other than the CPU / system-bus ones (IC1, IC2, IC6, IC11)?
static inline int gfx_n6_pll1_shared(void)
{
    uint32_t en = RCC->DIVENR;
    for (uint32_t i = 0; i < 20u; i++) {
        if (i == 0u || i == 1u || i == 5u || i == 10u || !(en & (1u << i))) continue;
        if (((&RCC->IC1CFGR)[i] & RCC_IC3CFGR_IC3SEL_Msk) == 0u) return 1;   // ICxSEL = 0: PLL1
    }
    return 0;
}
// enter: 0 = on HSI 64 MHz (pll_off says whether PLL1 stopped), 1 = not taken (clock not on IC1 / IC2: nothing changed)
static inline int gfx_n6_lowclk_enter(gfx_n6_lowclk_t *c)
{
    c->on = 0; c->pll_off = 0;
    c->cfgr1 = RCC->CFGR1; c->cfgr2 = RCC->CFGR2;
    if ((c->cfgr1 & RCC_CFGR1_CPUSWS_Msk) != (3u << RCC_CFGR1_CPUSWS_Pos) ||
        (c->cfgr1 & RCC_CFGR1_SYSSWS_Msk) != (3u << RCC_CFGR1_SYSSWS_Pos)) { gfx_n6_lc_skip++; return 1; }
    RCC->CFGR1 = c->cfgr1 & ~(RCC_CFGR1_CPUSW_Msk | RCC_CFGR1_SYSSW_Msk);              // CPU, system bus -> HSI
    if (gfx_n6_lc_wait(&RCC->CFGR1, RCC_CFGR1_CPUSWS_Msk | RCC_CFGR1_SYSSWS_Msk, 0u)) gfx_n6_lc_err |= 1u;
    RCC->CFGR2 = c->cfgr2 & ~(RCC_CFGR2_HPRE_Msk | RCC_CFGR2_PPRE1_Msk | RCC_CFGR2_PPRE2_Msk |
                              RCC_CFGR2_PPRE4_Msk | RCC_CFGR2_PPRE5_Msk);              // AHB, APB1/2/4/5 /1
    c->on = 1;
    if (gfx_n6_pll1_shared()) { gfx_n6_lc_pll_kept++; return 0; }
    RCC->PLL1CFGR3 &= ~RCC_PLL1CFGR3_PLL1PDIVEN_Msk;
    RCC->CCR = RCC_CCR_PLL1ONC_Msk;
    if (gfx_n6_lc_wait(&RCC->SR, RCC_SR_PLL1RDY_Msk, 0u)) gfx_n6_lc_err |= 2u;
    c->pll_off = 1;
    return 0;
}
// exit: PLL1 on and locked, dividers back, CPU and system bus back on their ICs; a PLL1 that does not lock leaves the
// clock on HSI (gfx_n6_lc_err bit 4) rather than switching to a dead source
static inline void gfx_n6_lowclk_exit(const gfx_n6_lowclk_t *c)
{
    if (!c->on) return;
    if (c->pll_off) {
        RCC->PLL1CFGR3 |= RCC_PLL1CFGR3_PLL1PDIVEN_Msk;
        RCC->CSR = RCC_CSR_PLL1ONS_Msk;
        if (gfx_n6_lc_wait(&RCC->SR, RCC_SR_PLL1RDY_Msk, RCC_SR_PLL1RDY_Msk)) { gfx_n6_lc_err |= 4u; return; }
    }
    RCC->CFGR2 = c->cfgr2;                                                              // dividers first (slower)
    RCC->CFGR1 = c->cfgr1;                                                              // then the faster source
    if (gfx_n6_lc_wait(&RCC->CFGR1, RCC_CFGR1_CPUSWS_Msk | RCC_CFGR1_SYSSWS_Msk,
                       c->cfgr1 & (RCC_CFGR1_CPUSWS_Msk | RCC_CFGR1_SYSSWS_Msk))) gfx_n6_lc_err |= 8u;
    gfx_n6_lc_n++;
}
#endif
