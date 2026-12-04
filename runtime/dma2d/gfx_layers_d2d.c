// gfx_layers_d2d.c - the DMA2D unit's copy of runtime/src/gfx_layers.c (every export renamed gfx_d2d_*, gfx_lerp_run
// on): the same as compiling gfx_layers.c with -include gfx_d2d_rename.h, as a plain source file for build commands
// that compile many files in one call (gfxc host_build) or by file name (the generated N6 Makefile).
#include "gfx_d2d_rename.h"
#include "../src/gfx_layers.c"
