// gfx_backend.h (NEMA pico, Apollo4 Plus) - placement macros
#ifndef GFX_BACKEND_H
#define GFX_BACKEND_H
#define GFX_BACKEND_NAME "nema"
// engine-visible buffers live in SSRAM (some const-colour blits with a TCM destination hang the GPU; s0);
// with -DGFX_ALL_TCM (and the graphics heap in TCM, -DVMEM_TCM) everything stays in TCM instead.
// 64 B: the generated arena's LUT palettes sit on 64 B offsets (boards/apollo4p.yaml limits.lut_align_bytes), and the
// engine's palette cache has 64 B lines (an unaligned palette made the MNIST CNN exact SiLU step 40 % slower)
#ifdef GFX_ALL_TCM
#define GFX_GPU_MEM __attribute__((aligned(64)))
#else
#define GFX_GPU_MEM __attribute__((section(".ssram"), aligned(64)))
#endif
#define GFX_CPU_MEM __attribute__((aligned(32)))          // default .bss = TCM on the Apollo4 Plus
#ifndef GFX_MAX_CL
#define GFX_MAX_CL 64
#endif
#endif
