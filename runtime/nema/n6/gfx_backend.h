// gfx_backend.h (STM32N6 GPU2D) - placement macros for the gfxc runtime built with -DGFX_NEMA_PORT_N6: put
// -I runtime/nema/n6 before -I runtime/nema. Engine-visible buffers (.gpu) go in AXISRAM1, which both engines (GPU2D
// and DMA2D) reach; the CPU arena (.cpu) in DTCM, which no engine reaches. Map both as NOLOAD sections in the linker
// script and zero them before the plan's init. 64 B: LUT palettes sit on 64 B offsets (NEMA palette cache lines).
#ifndef GFX_BACKEND_H
#define GFX_BACKEND_H
#define GFX_BACKEND_NAME "nema_n6"
#define GFX_GPU_MEM __attribute__((section(".gpu"), aligned(64)))
#define GFX_CPU_MEM __attribute__((section(".cpu"), aligned(32)))
#ifndef GFX_MAX_CL
#define GFX_MAX_CL 64
#endif
#endif
