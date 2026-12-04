// gfx_host_d2d.c - the host twin of the DMA2D unit: runtime/host/gfx_host.c renamed gfx_d2d_* with the DMA2D rule as
// its default (= gcc -include gfx_d2d_rename.h -DGFX_HOST_DEFAULT_RULE=GFX_RULE_DMA2D gfx_host.c), for the host build
// of a multi-engine plan next to the plain gfx_host.c of the primary engine.
#include "gfx_d2d_rename.h"
#define GFX_HOST_DEFAULT_RULE GFX_RULE_DMA2D
#include "../host/gfx_host.c"
