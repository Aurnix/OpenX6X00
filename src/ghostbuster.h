/*
 *  SPDX-License-Identifier: LGPL-2.1-or-later
 *
 *  OpenX6X00 Turbo - 1-Tap "Ghostbuster" IMD / Birdie Verifier
 *
 *  Briefly toggles the RF front-end attenuator (~450 ms total) and measures the
 *  exact dB drop of every spectral peak across the active span:
 *    - ~0x ATT drop -> BIRDIE (internal spur / local digital clock)
 *    - ~1x ATT drop -> REAL   (genuine on-air RF signal)
 *    - ~2x ATT drop -> IMD2   (2nd-order front-end intermodulation)
 *    - ~3x ATT drop -> IMD3   (3rd-order front-end overload / intermodulation)
 */

#pragma once

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GHOST_MAX_TAGS 16

typedef enum {
    GHOST_REAL   = 0,
    GHOST_IMD2   = 1,
    GHOST_IMD3   = 2,
    GHOST_BIRDIE = 3,
} ghost_kind_t;

typedef struct {
    int32_t  freq_hz;
    float    snr_db;
    float    drop_db;
    uint8_t  kind;
    char     label[16];
    uint32_t color_hex;
} ghost_tag_t;

/* Start a 1-tap Ghostbuster sweep (LVGL thread). Returns false if busy or not in RX. */
bool ghostbuster_start(void);

/* Clear all painted Ghostbuster waterfall tags. */
void ghostbuster_clear(void);

/* True while an ATT verification sweep is in progress. Any thread. */
bool ghostbuster_is_busy(void);

/* Feed each incoming waterfall dB frame from dsp.cpp (no-op when idle). */
void ghostbuster_push_spectrum(const float *wf_db, uint16_t size, uint32_t span_hz, uint32_t center_freq, bool tx);

/* Monotonic generation counter for spot_marks.c redraw detection. */
uint32_t ghostbuster_tags_gen(void);

/* Copy tags inside [lo_hz, hi_hz] into out[0..max_out-1]; returns count. */
int ghostbuster_snapshot_span(int32_t lo_hz, int32_t hi_hz, ghost_tag_t *out, int max_out);

/* Human-readable summary of the last completed sweep (for cfg_socket / logs). */
void ghostbuster_last_summary(char *buf, int size);

#ifdef __cplusplus
}
#endif
