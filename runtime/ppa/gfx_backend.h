// gfx_backend.h (ESP32-P4 PPA, ESP-IDF) - placement macros and PPA-specific controls
#ifndef GFX_BACKEND_H
#define GFX_BACKEND_H
#include <stdint.h>
#define GFX_BACKEND_NAME "ppa"
#define GFX_HAS_CONST_ALLOC 1  // gfx_reserve / gfx_const_alloc (gfx_ppa.c; constant placement)
#define GFX_HAS_PPA_LERP 1     // gfx_ppa_lerp (gfx_ppa.h): gfx_lerp_run is available (ESP32-P4 option B)
#define GFX_HAS_PPA_POOL 1     // gfx_ppa_pool_ops: the generated init sizes the descriptor pool
// engine-visible buffers: internal L2MEM (default .bss is internal RAM), cache-line aligned in address (the
// generated code also rounds engine-written buffer sizes up to 128 B: PPA/cache rule, board documentation)
#define GFX_GPU_MEM __attribute__((aligned(128)))
// PSRAM placement (axis on this board: L2MEM vs PSRAM); needs CONFIG_SPIRAM_ALLOW_BSS_SEG_EXTERNAL_MEMORY
#define GFX_PSRAM_MEM __attribute__((section(".ext_ram.bss"), aligned(128)))
#define GFX_CPU_MEM __attribute__((aligned(16)))
#ifndef GFX_MAX_CL
#define GFX_MAX_CL 64
#endif
#ifndef GFX_PPA_RECONNECT_EACH_OP
#define GFX_PPA_RECONNECT_EACH_OP 0     // 1: stop + reset + re-connect the op's 2D-DMA channels before every op
#endif
enum { GFX_PPA_MODEFIX_NONE = 0, GFX_PPA_MODEFIX_DISABLE = 1, GFX_PPA_MODEFIX_TRIGGER_FIRST = 2, GFX_PPA_MODEFIX_RESET = 3 };
#ifndef GFX_PPA_MODEFIX
#define GFX_PPA_MODEFIX GFX_PPA_MODEFIX_RESET     // blend_rst before every blend-engine op: the only remedy
                                                  // with 0/36 bad op transitions on the board (diag2)
#endif
#ifndef GFX_PPA_SHADOW
#define GFX_PPA_SHADOW 1        // skip PPA register writes whose value is unchanged (gfx_ppa.c); diag3
                                //: exact with RESET on a 24-op mixed list, 2 replays; blend ops ~1k cyc cheaper
#endif
// How the CPU waits for the engine (board descriptor engine.wait):
//   GFX_PPA_WAIT_IRQ (default): gfx_cl_submit starts the list's first op and returns; the 2D-DMA RX SUC_EOF interrupt
//     ends each op and its handler starts the next one (registers + DMA + trigger), so between ops the CPU is free;
//     gfx_cl_wait_wfi sleeps in WFI until the last op's interrupt, gfx_cl_wait spins on the done flag.
//   GFX_PPA_WAIT_POLL: gfx_cl_submit runs the whole list, each op busy-polled to its RX SUC_EOF raw bit (no
//     interrupts; the path every profile before used); the waits only invalidate the caches.
// gfx_ppa_wait (runtime variable, initialised from GFX_PPA_WAIT) can be switched between lists.
enum { GFX_PPA_WAIT_POLL = 0, GFX_PPA_WAIT_IRQ = 1 };
#ifndef GFX_PPA_WAIT
#define GFX_PPA_WAIT GFX_PPA_WAIT_IRQ
#endif
#ifndef GFX_PPA_FILLFIX
#define GFX_PPA_FILLFIX 5       // fill remedy (gfx_ppa.c gfx_ppa_fillfix): blend_rst + blend RX re-connect after
                                // every fill; prof_clk: 0 bad of 3,200 lists (1,000 size-changing fill pairs,
                                // 400 random 8-fill lists, 400 random fill / copy lists, POLL and IRQ); none: 186-200 bad
#endif
#ifndef GFX_PPA_TIMEOUT_CYCLES
#define GFX_PPA_TIMEOUT_CYCLES (360u * 1000u * 1000u)   // 1 s at 360 MHz: a polled op that never ends -> GFX_EHW
#endif

#ifdef __cplusplus
extern "C" {
#endif
// CPU cycles spent per phase by the lean (register-level) path, cumulative; the profiler zeroes and reads it
typedef struct {
    uint32_t ops, submits, clut_loads, timeouts;
    uint32_t setup_cycles;          // register + descriptor-address programming, per op
    uint32_t engine_cycles;         // start -> RX SUC_EOF polled (engine + DMA time as seen by the CPU)
    uint32_t clut_cycles;           // 256 CLUT writes when the list switches tables
    uint32_t msync_c2m_cycles;      // source write-back at submit
    uint32_t msync_m2c_cycles;      // destination invalidate at wait
    uint32_t record_cycles;         // gfx_cl_begin -> gfx_cl_end (op recording + descriptor write-back)
    uint32_t lists_recorded;
    // wait mode IRQ: CPU cycles inside the op-chaining interrupt handler (handler entry -> exit, excluding the
    // dispatch before it), handler calls, cycles the waiting CPU spent inside WFI (mcycle keeps counting in WFI,
    // and WFI instructions executed; wait_cycles = gfx_cl_wait* entry -> list done
    uint32_t isr_cycles, isr_count, wfi_cycles, wfi_count, wait_cycles;
    uint32_t fillfix_count;         // blend RX channel re-connects before a fill (gfx_ppa_fillfix)
    uint32_t fill_rb_bad;           // fills whose size / colour registers read back different just before the trigger
} gfx_ppa_stats_t;
extern volatile gfx_ppa_stats_t gfx_ppa_stats;

// One fully parameterised PPA op, run immediately (profiler micro-tests; not recorded in a list). Colour-mode codes are
// the register values (blend: 0 ARGB8888, 1 RGB888, 2 RGB565, 4 L8, 5 L4, 6 A8, 7 A4; SRM: 0 ARGB8888, 1 RGB888,
// 2 RGB565); pbyte is the 2D-DMA code (5 = 4 B/px, 4 = 3, 3 = 2, 1 = 1, 0 = 0.5). Alpha modes as ppa_alpha_update_mode_t
// (0 keep, 1 fix, 2 scale, 3 invert); rotate 0..3 = 0/90/180/270 CCW; scale in 1/16 steps (16 = 1.0).
enum { GFX_PPA_BLEND = 0, GFX_PPA_FILL = 1, GFX_PPA_SRM = 2 };
typedef struct {
    const void *buf;
    uint16_t pic_w, pic_h, x, y;
    uint8_t cm, pbyte;
} gfx_ppa_pic_t;
typedef struct {
    uint8_t engine;
    gfx_ppa_pic_t bg, fg, out;          // SRM: bg = input
    uint16_t w, h;                      // block size (BLEND / fill: in = out; SRM: input block)
    uint8_t bypass;
    uint8_t bg_alpha_mode, bg_alpha_val, fg_alpha_mode, fg_alpha_val;
    uint8_t fg_rgb[3];                  // A8 / A4 foreground colour (r, g, b)
    uint8_t ck_bg_en, ck_fg_en, ck_reverse;
    uint8_t ck_bg[6], ck_fg[6], ck_default[3];   // (r, g, b) low, (r, g, b) high
    uint32_t fill;                      // fill word
    const uint32_t *clut_bg, *clut_fg;  // 256 ARGB entries, loaded before the op when set
    uint16_t scale_x16, scale_y16;
    uint8_t rotate, mirror_x, mirror_y;
} gfx_ppa_raw_t;
int gfx_ppa_raw(const gfx_ppa_raw_t *c);
// descriptor pool of n recorded ops (+ gfx_ppa_raw's slot; 128 B each, one DMA-capable internal block) instead of
// GFX_PPA_MAX_OPS. Before the pool is taken (first gfx_reserve / gfx_power_on) the largest request wins; afterwards a
// larger request re-takes the pool only while no list is recorded (else GFX_ENOMEM). n in 1 .. GFX_PPA_MAX_OPS - 1.
int gfx_ppa_pool_ops(int n);
// 0 (default): a BLEND bypass op starts only the BG TX channel ("directly outputs the background", TRM p.2265).
// 1: also start FG (then stopped and reset after the op). The profiler probes which one the engine needs.
extern int gfx_ppa_bypass_fg;
// 0 (default): write the PPA registers, then start the 2D-DMA, then trigger. 1: IDF order (DMA first; the engine then
// starts with the previous op's configuration); diagnostic image only.
extern int gfx_ppa_order;
// 1: re-connect (stop, reset, configure) the op's channels before every op, as esp_driver_ppa (default
// GFX_PPA_RECONNECT_EACH_OP)
extern int gfx_ppa_reconnect;
extern int gfx_ppa_shadow;          // 1: shadow registers (skip unchanged PPA config writes)
extern int gfx_ppa_modefix;         // GFX_PPA_MODEFIX_*: blend-engine mode latch remedy (diag image sweeps it)
extern int gfx_ppa_wait;            // GFX_PPA_WAIT_IRQ / GFX_PPA_WAIT_POLL (switch only between lists)
// 1 (default): the CPU waiting in gfx_cl_wait* chains the remaining ops itself with interrupts masked (the EOF
// interrupt only wakes it from WFI, no handler dispatch); 0: the interrupt handler chains every op (gfx_ppa.c irq_wait)
extern int gfx_ppa_inline;
int gfx_ppa_irq_ok(void);
extern int gfx_ppa_fill_readback;   // diagnostic: 1 = check fill size / colour registers before each fill trigger
extern int gfx_ppa_fillfix;         // 0 none, 5 flush after every fill (default); 1, 2, 6, 7 diagnostics (gfx_ppa.c)           // 1: the RX EOF handlers are allocated (IRQ mode works; else submits poll)
// Build options: GFX_PPA_RECONNECT_EACH_OP=1 re-connects (stop, reset, configure) the op's 2D-DMA channels before
// every op, as esp_driver_ppa does per transaction; fallback if back-to-back starts on a connected channel misbehave.
#ifdef __cplusplus
}
#endif
#endif
