// gfx_d2d_rename.h - build the gfx runtime a second time as the STM32N6 DMA2D unit (secondary engine unit L1).
// The stm32n6 image links two 2D engines: the GPU2D (NEMA, runtime/nema/gfx_nema.c -DGFX_NEMA_PORT_N6) is the
// primary backend under the plain gfx_* API; the DMA2D (runtime/dma2d/gfx_dma2d.c) links beside it under gfx_d2d_*.
// Force-include this header (it must come before gfx_hal.h) into every file of the unit's copy:
//   board:  gcc ... -include gfx_d2d_rename.h runtime/dma2d/gfx_dma2d.c
//           gcc ... -include gfx_d2d_rename.h runtime/src/gfx_layers.c      (the lerp / LUT layer code, gc-sections)
//   host:   gcc ... -include gfx_d2d_rename.h -DGFX_HOST_DEFAULT_RULE=GFX_RULE_DMA2D runtime/host/gfx_host.c
//           gcc ... -include gfx_d2d_rename.h runtime/src/gfx_layers.c
// Every exported function and global of those files becomes gfx_d2d_<name without gfx_>; types, enums, macros and the
// engine-independent static inlines (gfx_buf, gfx_view, gfx_px, gfx_gate_ok, gfx_mac_term, gfx_ppa_lut565_entry) keep
// their names, so both copies share one gfx_buf_t / gfx_lut_t / gfx_cl_t vocabulary. Code outside the unit calls the
// renamed API through gfx_d2d.h. The identifiers renamed here are runtime/dma2d/rename_symbols.txt (one per line, same
// order): the code emitter applies the same rename (gfx_X -> gfx_d2d_X on whole words) to a unit step's text.
// Not renamed: gfx_cpu_conv / gfx_cpu_dwconv (gfx_cpu_nn.c, linked once), gfx_prof_now (board-provided), the ESP32-P4
// globals of gfx_ppa.h.
#ifndef GFX_D2D_RENAME_H
#define GFX_D2D_RENAME_H
#ifdef GFX_HAL_H
#error "gfx_d2d_rename.h must be included before gfx_hal.h (use -include gfx_d2d_rename.h)"
#endif
#define GFX_D2D_RENAMED 1              // this translation unit is the DMA2D unit's copy
#ifndef GFX_HAS_PPA_LERP
#define GFX_HAS_PPA_LERP 1             // the unit's gfx_layers.c copy has gfx_lerp_run (DMA2D blend = gfx_ppa_lerp)
#endif

// gfx_hal.h: engine, power, lists, LUT tables, ops (gfx_cl_run: static inline that calls the list API)
#define gfx_init                 gfx_d2d_init
#define gfx_rule                 gfx_d2d_rule
#define gfx_power_on             gfx_d2d_power_on
#define gfx_power_gate           gfx_d2d_power_gate
#define gfx_max_rows             gfx_d2d_max_rows
#define gfx_max_cols             gfx_d2d_max_cols
#define gfx_reserve              gfx_d2d_reserve
#define gfx_const_alloc          gfx_d2d_const_alloc
#define gfx_powered              gfx_d2d_powered
#define gfx_mem_power            gfx_d2d_mem_power
#define gfx_mem_restore          gfx_d2d_mem_restore
#define gfx_idle_enter           gfx_d2d_idle_enter
#define gfx_cl_create            gfx_d2d_cl_create
#define gfx_cl_release_all       gfx_d2d_cl_release_all
#define gfx_cl_begin             gfx_d2d_cl_begin
#define gfx_cl_end               gfx_d2d_cl_end
#define gfx_cl_submit            gfx_d2d_cl_submit
#define gfx_cl_wait              gfx_d2d_cl_wait
#define gfx_cl_wait_wfi          gfx_d2d_cl_wait_wfi
#define gfx_cl_run               gfx_d2d_cl_run
#define gfx_cl_prep              gfx_d2d_cl_prep
#define gfx_cl_wait_held         gfx_d2d_cl_wait_held
#define gfx_cl_post              gfx_d2d_cl_post
#define gfx_barrier              gfx_d2d_barrier
#define gfx_lut_build            gfx_d2d_lut_build
#define gfx_lut_build4           gfx_d2d_lut_build4
#define gfx_fill                 gfx_d2d_fill
#define gfx_copy                 gfx_d2d_copy
#define gfx_copy_rb              gfx_d2d_copy_rb
#define gfx_lut                  gfx_d2d_lut
#define gfx_mac                  gfx_d2d_mac
#define gfx_add                  gfx_d2d_add
#define gfx_satsub               gfx_d2d_satsub
#define gfx_max                  gfx_d2d_max
#define gfx_min                  gfx_d2d_min
#define gfx_resample             gfx_d2d_resample
#define gfx_resample_map         gfx_d2d_resample_map
#define gfx_decimate             gfx_d2d_decimate

// gfx_ppa.h: the lerp and the LUT-to-RGB565 byte trick (gfx_ppa_lut565_entry is pure arithmetic: not renamed)
#define gfx_ppa_lerp             gfx_d2d_ppa_lerp
#define gfx_ppa_lut_build565     gfx_d2d_ppa_lut_build565
#define gfx_ppa_lut_unpack       gfx_d2d_ppa_lut_unpack

// gfx_layers.h: every function and global gfx_layers.c defines (a second copy of the file links only if all of them are
// renamed; gc-sections drops the unused ones), and the static inlines that call the list API
#define gfx_conv_plane_words     gfx_d2d_conv_plane_words
#define gfx_conv_acc_words       gfx_d2d_conv_acc_words
#define gfx_conv_init            gfx_d2d_conv_init
#define gfx_conv_inlut_tmp_bytes gfx_d2d_conv_inlut_tmp_bytes
#define gfx_conv_repad           gfx_d2d_conv_repad
#define gfx_conv_init_inlut      gfx_d2d_conv_init_inlut
#define gfx_conv_pack            gfx_d2d_conv_pack
#define gfx_conv_combine         gfx_d2d_conv_combine
#define gfx_conv_combine_scalar  gfx_d2d_conv_combine_scalar
#define gfx_conv_combine_into    gfx_d2d_conv_combine_into
#define gfx_conv_combine_mode    gfx_d2d_conv_combine_mode
#define gfx_combine_use_mve      gfx_d2d_combine_use_mve
#define gfx_conv_start           gfx_d2d_conv_start
#define gfx_conv_wait            gfx_d2d_conv_wait
#define gfx_conv_run             gfx_d2d_conv_run
#define gfx_lut_cpu              gfx_d2d_lut_cpu
#define gfx_eltwise_cpu          gfx_d2d_eltwise_cpu
#define gfx_pad_cpu              gfx_d2d_pad_cpu
#define gfx_eltwise_rec          gfx_d2d_eltwise_rec
#define gfx_maxpool2_rec         gfx_d2d_maxpool2_rec
#define gfx_avgpool2_rec         gfx_d2d_avgpool2_rec
#define gfx_c4_from_nhwc         gfx_d2d_c4_from_nhwc
#define gfx_c4_to_nhwc           gfx_d2d_c4_to_nhwc
#define gfx_maxpool2_cpu         gfx_d2d_maxpool2_cpu
#define gfx_mpool_words          gfx_d2d_mpool_words
#define gfx_mpool_pack           gfx_d2d_mpool_pack
#define gfx_mpool_rec            gfx_d2d_mpool_rec
#define gfx_mpool_unpack         gfx_d2d_mpool_unpack
#define gfx_c3_from_nhwc         gfx_d2d_c3_from_nhwc
#define gfx_c3_to_nhwc           gfx_d2d_c3_to_nhwc
#define gfx_gather_cpu           gfx_d2d_gather_cpu
#define gfx_xor80_cpu            gfx_d2d_xor80_cpu
#define gfx_absdiff_cpu          gfx_d2d_absdiff_cpu
#define gfx_absdiff_rec          gfx_d2d_absdiff_rec
#define gfx_cconv_cpu            gfx_d2d_cconv_cpu
#define gfx_resize_bilinear_cpu  gfx_d2d_resize_bilinear_cpu
#define gfx_biquad_cpu           gfx_d2d_biquad_cpu
#define gfx_rgb565_unpack_cpu    gfx_d2d_rgb565_unpack_cpu
#define gfx_bgra_to_rgb_cpu      gfx_d2d_bgra_to_rgb_cpu
#define gfx_rgb_to_rgbx_cpu      gfx_d2d_rgb_to_rgbx_cpu
#define gfx_rgbx_to_rgb_cpu      gfx_d2d_rgbx_to_rgb_cpu
#define gfx_lerp_phases          gfx_d2d_lerp_phases
#define gfx_lerp_run             gfx_d2d_lerp_run
#define gfx_lerp_combine         gfx_d2d_lerp_combine
#define gfx_layer_prof           gfx_d2d_layer_prof

// runtime/host/gfx_backend.h: the host emulator's own exports (gfx_host.c compiled a second time for the unit)
#define gfx_host_set_rule        gfx_d2d_host_set_rule
#define gfx_host_stats           gfx_d2d_host_stats
#define gfx_host_reset_stats     gfx_d2d_host_reset_stats
#define gfx_host_set_defer       gfx_d2d_host_set_defer
#define gfx_host_ncl             gfx_d2d_host_ncl
#define gfx_host_cl_ops          gfx_d2d_host_cl_ops
#define gfx_host_set_heap        gfx_d2d_host_set_heap
#define gfx_host_heap_used       gfx_d2d_host_heap_used
#define gfx_gate_level           gfx_d2d_gate_level
#define gfx_wait_level           gfx_d2d_wait_level
#define gfx_lerp_direct          gfx_d2d_lerp_direct
#endif
