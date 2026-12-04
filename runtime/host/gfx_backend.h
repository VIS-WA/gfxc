// gfx_backend.h (host emulation backend) - placement macros and host-only controls
#ifndef GFX_BACKEND_H
#define GFX_BACKEND_H
#define GFX_BACKEND_NAME "host"
#define GFX_HAS_PPA_LERP 1     // gfx_ppa_lerp (gfx_ppa.h): gfx_lerp_run is available (ESP32-P4 option B)
#define GFX_GPU_MEM __attribute__((aligned(32)))
#define GFX_CPU_MEM __attribute__((aligned(32)))
#ifndef GFX_MAX_CL
#define GFX_MAX_CL 64
#endif

#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// The host backend executes the same op stream bit-exactly in C with a selectable MAC rule.
void gfx_host_set_rule(int rule);              // GFX_RULE_NEMA, GFX_RULE_DAVE or GFX_RULE_PPA (default NEMA)
typedef struct {
    unsigned long ops_recorded, ops_executed, submits, power_on, power_gate, barriers;
    unsigned long px_written;                  // destination pixels written by executed ops
} gfx_host_stats_t;
const gfx_host_stats_t *gfx_host_stats(void);
void gfx_host_reset_stats(void);
// Deferred execution (tests): a submitted list runs only at its wait (the latest time the engine may run it), so a
// CPU write between submit and wait to a buffer the list reads shows up as a wrong result. Default 0: at submit.
void gfx_host_set_defer(int on);
// Recorded op classes per list, in creation order (NEMA list-size model: a "full" MAC re-binds the destination as
// runtime/nema/gfx_nema.c does when the destination view changes; "lean" MACs reuse it)
typedef struct { unsigned long fill, mac_full, mac_lean, lut, other; } gfx_host_cl_ops_t;
int gfx_host_ncl(void);
const gfx_host_cl_ops_t *gfx_host_cl_ops(int i);
// NemaGFX list heap: limit = the image's VMEM bytes (0 = unlimited), per_op = recorded bytes per op class
// (fill, MAC full, MAC lean, LUT, other); with GFX_RULE_NEMA a list that takes the modelled heap past the limit fails
// at gfx_cl_end (GFX_ENOMEM). gfx_host_heap_used: modelled heap of the lists recorded so far (pool + ring + lists).
void gfx_host_set_heap(uint32_t limit, const uint32_t per_op[5]);
uint32_t gfx_host_heap_used(void);
#ifdef __cplusplus
}
#endif
// gate depth per gate as on the D/AVE (generated code for boards with several gate levels); 0 = skip the gate
void gfx_gate_level(int level);
#define GFX_GATE_LEVEL(l) gfx_gate_level(l)
void gfx_wait_level(int level);
#define GFX_WAIT_LEVEL(l) gfx_wait_level(l)
#endif
