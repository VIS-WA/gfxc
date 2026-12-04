// gfx_pm_hold.h - ESP32-P4 images that fix the CPU clock with esp_pm_configure (min = max) must also hold an
// ESP_PM_CPU_FREQ_MAX lock for the whole run. Without it every idle-task WFI goes through the esp_pm
// idle hook, which releases the RTOS lock and switches the PM mode (even with min = max): at 90 MHz the board then
// idles ~20 mW above its real WFI floor with ~700-800 current spikes per second, and plain idle windows are useless as a
// power reference. The lock keeps the mode fixed; timing is unchanged (min = max) and WFI is still entered.
#pragma once
#include "sdkconfig.h"
#if CONFIG_PM_ENABLE
#include "esp_pm.h"
static inline int gfx_pm_hold_max(void)
{
    static esp_pm_lock_handle_t h;
    if (!h) {
        if (esp_pm_lock_create(ESP_PM_CPU_FREQ_MAX, 0, "gfx_clk_hold", &h) != ESP_OK) return -1;
        if (esp_pm_lock_acquire(h) != ESP_OK) return -1;   // held until reset: the clock stays as configured
    }
    return 0;
}
#else
static inline int gfx_pm_hold_max(void) { return 0; }
#endif
