/*
 *  SPDX-License-Identifier: LGPL-2.1-or-later
 *
 *  OpenX6X00 Turbo - Eco-Turbo Automatic Power Manager (cpu_power.c)
 *
 *  In idle 2D RX, pins cpufreq statically to 648 MHz (1.04 V, zero governor
 *  sampling jitter), hotplugs Cores 2-3 offline, and enables wlan0 power_save.
 *  Instantly boosts back to 1008 MHz + 4 cores + wlan0 full-power on any dialog,
 *  3D waterfall, 60 Hz waterfall, TX/ATU/SWR, recorder, Ghostbuster sweep, or
 *  knob/key input (with 3.5 s cool-down hysteresis). All sysfs/hotplug writes
 *  run on a background worker thread so the LVGL thread never blocks.
 *
 *  Copyright (c) 2026 Joeri Van Dooren ON6URE / Guru-RF
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CPU_FULL_GOV "performance"
#define CPU_SAVE_GOV "ondemand" /* v0.3.11's Saves power */

/* Every cpufreq policy under cpufreq_dir that v0.3.11's Saves power left behind (CPU_SAVE_GOV with its floor above the
 * kernel's own, cpuinfo_min_freq) back to full speed: CPU_FULL_GOV and the kernel's floor. Any other governor, one set
 * by hand over SSH too, is left as it is. The number of policies put back; -1: no policy found, or one that could not
 * be read or written */
int cpu_power_restore(const char *cpufreq_dir);

/* LVGL thread, at the start: restores cpufreq and starts Eco-Turbo manager (no-op on HOST_BUILD) */
void cpu_power_start(void);

/* Request instant TURBO boost (1008 MHz + 4 cores) for at least hold_ms milliseconds. Any thread. */
void cpu_power_boost(uint32_t hold_ms);

/* Current Eco-Turbo telemetry (any thread). */
bool     cpu_power_is_eco(void);
uint32_t cpu_power_cur_khz(void);
int      cpu_power_online_cpus(void);
void     cpu_power_status_str(char *buf, size_t size);

#ifdef __cplusplus
}
#endif
