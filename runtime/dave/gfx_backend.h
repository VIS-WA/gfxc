// gfx_backend.h (D/AVE 2D, RA8P1) - placement macros (same sections as boards/renesas_ra8p1/)
#ifndef GFX_BACKEND_H
#define GFX_BACKEND_H
#define GFX_BACKEND_NAME "dave"
#define GFX_HAS_CONST_ALLOC 1  // gfx_reserve / gfx_const_alloc (gfx_dave.c: DTCM / SRAM after the image)
#define GFX_GPU_MEM __attribute__((section(".ram"), aligned(32)))    // on-chip SRAM @ 0x22000000, cached
#define GFX_CPU_MEM __attribute__((section(".dtcm"), aligned(32)))   // DTCM @ 0x20000000
// the engine reads a conv list's input planes (texture port DRW0BI) and read-modify-writes its
// accumulators (data port DRW1BI); behind one SRAM slave port (SRAM0..3 = S0BI..S3BI: 0x22000000 / 0x22080000 /
// 0x22100000 / 0x22180000, each with one piece of the ECC area above 0x221A0000) the list runs up to x1.10 slower.
// Generated code that keeps its accumulators behind a port of their own (gfxc_model.h GFXC_ACC_ADDR, above the image)
// pins that region here before placing constants. GFX_ACC_PIN=0 builds keep the accumulator arena a plain array in
// .ram (shared ports, slower lists).
#ifndef GFX_ACC_PIN
#define GFX_ACC_PIN 1
#endif
#include <stdint.h>
int gfx_acc_pin(const void *lo, uint32_t bytes);   // 0, or GFX_ENOMEM when the image / placed constants reach it
// gate depth of the next gfx_power_gate (gfx_dave.c GFX_DAVE_GATE levels; generated code, gfxc.plan.gating)
void gfx_gate_level(int level);
#define GFX_GATE_LEVEL(l) gfx_gate_level(l)
// CPU state during list waits of the next gfx_cl_wait_wfi calls (gfx_dave.c: 0 Sleep, 1 CPU Deep Sleep)
void gfx_wait_level(int level);
#define GFX_WAIT_LEVEL(l) gfx_wait_level(l)
#ifndef GFX_MAX_CL
#define GFX_MAX_CL 64
#endif
#endif
