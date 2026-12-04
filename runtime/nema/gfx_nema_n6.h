// gfx_nema_n6.h - STM32N6 GPU2D (NeoChrom, NEMA core; ST NemaGFX for cortex_m55) port of gfx_nema.c ().
// Built with -DGFX_NEMA_PORT_N6 by the stm32n6 board program; the Apollo4 build never includes this file.
// Measured basis (NUCLEO-N657X0-Q, development boot): every runtime op of gfx_nema.c equals gfxc/sim/nema.py on the
// default ROP-blender path; NEMA_BLOP_NO_USE_ROPBL is +-1 off, so this port never
// sets it; RGB24 sources are not usable: the compiler keeps RGB888 surfaces off this engine.
// Register access only through the public CMSIS device header (stm32n657xx.h) and the public GPU2D register offsets of
// stm32n6xx_hal_gpu2d.h (CLID 0x148) and the NEMA map (STATUS 0x0FC). The NemaGFX platform layer (nema_hal:
// ring buffer, TSi pool, IRQ 65 handler) belongs to the board program (boards/stm32n6/), not to this file.
#ifndef GFX_NEMA_N6_H
#define GFX_NEMA_N6_H
#include <stdint.h>
#include "stm32n6xx.h"

#define GFX_N6_GPU2D_STATUS 0x0FCu          // NEMA STATUS (0 = idle), read by gfx_cl_wait as on the Apollo4
#define GFX_N6_GPU2D_CLID   0x148u          // last executed command-list id (stm32n6xx_hal_gpu2d.h GPU2D_CLID)
#define GFX_N6_RIF_GPU2D_MASTER 7u          // RIFSC RIMC index of the GPU2D bus master (stm32n6xx_hal_rif.h:71)
#define GFX_N6_RIF_GPU2D_SLAVE_REG 3u       // RIFSC RISC register / bit of the GPU2D slave (as gpu2did.c)
#define GFX_N6_RIF_GPU2D_SLAVE_BIT 3u

// clock on, reset pulse, RIF: GPU2D master CID1 + secure + privileged and the slave secure + privileged (the
// set-up). Idempotent.
static inline void gfx_n6_gpu2d_on(void)
{
    RCC->AHB3ENSR = RCC_AHB3ENSR_RIFSCENS; (void)RCC->AHB3ENR;
    RIFSC->RIMC_ATTRx[GFX_N6_RIF_GPU2D_MASTER] =
        (RIFSC->RIMC_ATTRx[GFX_N6_RIF_GPU2D_MASTER] & ~(RIFSC_RIMC_ATTRx_MCID | RIFSC_RIMC_ATTRx_MSEC | RIFSC_RIMC_ATTRx_MPRIV))
        | (1u << RIFSC_RIMC_ATTRx_MCID_Pos) | RIFSC_RIMC_ATTRx_MSEC | RIFSC_RIMC_ATTRx_MPRIV;
    RIFSC->RISC_SECCFGRx[GFX_N6_RIF_GPU2D_SLAVE_REG] |= 1u << GFX_N6_RIF_GPU2D_SLAVE_BIT;
    RIFSC->RISC_PRIVCFGRx[GFX_N6_RIF_GPU2D_SLAVE_REG] |= 1u << GFX_N6_RIF_GPU2D_SLAVE_BIT;
    RCC->AHB5RSTSR = RCC_AHB5RSTSR_GPU2DRSTS; (void)RCC->AHB5RSTR;
    RCC->AHB5RSTCR = RCC_AHB5RSTCR_GPU2DRSTC; (void)RCC->AHB5RSTR;
    RCC->AHB5ENSR = RCC_AHB5ENSR_GPU2DENS; (void)RCC->AHB5ENR;
}

static inline void gfx_n6_gpu2d_off(void)
{
    RCC->AHB5ENCR = RCC_AHB5ENCR_GPU2DENC; (void)RCC->AHB5ENR;
}

// a list that did not finish: hold the engine in reset and stop its clock (the next gfx_power_on releases both)
static inline void gfx_n6_gpu2d_reset_off(void)
{
    RCC->AHB5RSTSR = RCC_AHB5RSTSR_GPU2DRSTS; (void)RCC->AHB5RSTR;
    gfx_n6_gpu2d_off();
}

// D-cache maintenance around engine access (plan risk 4): whole-cache clean before a submit, clean + invalidate after a
// wait (a plain invalidate would drop dirty CPU lines written while the engine ran: stack, planes packed during a
// gpu_rows list, combine output); nothing to do while the D-cache is off (the images run with it off)
static inline void gfx_n6_dcache_clean(void)
{
    if (SCB->CCR & SCB_CCR_DC_Msk) SCB_CleanDCache();
}
static inline void gfx_n6_dcache_invalidate(void)
{
    if (SCB->CCR & SCB_CCR_DC_Msk) SCB_CleanInvalidateDCache();
}

// DWT cycle counter (armed by the board program; a debugger attach clears DEMCR.TRCENA, so re-arm here)
static inline uint32_t gfx_n6_cycles(void)
{
    if (!(DCB->DEMCR & DCB_DEMCR_TRCENA_Msk) || !(DWT->CTRL & DWT_CTRL_CYCCNTENA_Msk)) {
        DCB->DEMCR |= DCB_DEMCR_TRCENA_Msk;
        DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
    }
    return DWT->CYCCNT;
}
#endif
