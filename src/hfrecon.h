/*
 *  SPDX-License-Identifier: LGPL-2.1-or-later
 *
 *  OpenX6X00 Turbo - HF Recon: Autonomous Band-Survey & Waterfall Mod Tags
 *
 *  Drives Signal Lab v3's full Hybrid Physics + INT8 NEON CNN + Stage-2 ACF
 *  pipeline autonomously across a ±48 kHz span, an active amateur band,
 *  SW utility slices, MW broadcast, or continuous Live Watch.
 *
 *  Discovered emissions are stored in a persistent thread-safe RAM tag census
 *  that paints color-coded modulation tags directly onto the main waterfall
 *  (via spot_marks.c) with slow-VFO magnetic snap, and exports timestamped
 *  JSON + CSV SIGINT logs to /mnt/hfrecon/ (or /tmp/hfrecon/).
 */

#pragma once

#include "siglab_dsp.h"

#include <stdbool.h>
#include <stdint.h>
#include <time.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HFRECON_MAX_TAGS  128
#define HFRECON_MAX_CANDS 24

typedef enum {
    HFRECON_SCOPE_SPAN = 0,     /* Current ±48 kHz span */
    HFRECON_SCOPE_BAND,         /* Active amateur band (or ±250 kHz) */
    HFRECON_SCOPE_SW_UTIL,      /* Curated HF utility / military / digital slices */
    HFRECON_SCOPE_MW_BC,        /* 540..1700 kHz MW AM broadcast band */
    HFRECON_SCOPE_WATCH,        /* Continuous live patrol of current ±48 kHz span */
    HFRECON_SCOPE_COUNT,
} hfrecon_scope_t;

typedef enum {
    HFRECON_IDLE = 0,
    HFRECON_TILE_SCAN,          /* Harvesting wideband ±48 kHz emitters in current tile */
    HFRECON_HOP_SETTLE,         /* Waiting for STM32 PLL + audio settle after VFO hop */
    HFRECON_DWELL,              /* Classifying target with Physics + CNN + Stage-2 ACF */
    HFRECON_PAUSED,             /* Operator paused or grabbed VFO / keyed TX */
    HFRECON_DONE,               /* Single-pass survey completed */
} hfrecon_state_t;

typedef struct {
    int32_t      freq_hz;       /* True RF center/carrier frequency (Hz) */
    int32_t      tune_hz;       /* VFO dial frequency that centers signal in RX passband */
    float        snr_db;        /* Peak SNR (dB) */
    float        obw_hz;        /* 99% Occupied Bandwidth (Hz) */
    float        rate_hz;       /* WPM (CW), Baud (FSK/PSK), or PRF (Hz) */
    siglab_mod_t mod;           /* Winning Signal Lab v3 classification */
    int          confidence;    /* 0..99% */
    uint32_t     color_hex;     /* 24-bit RGB waterfall & table badge color */
    char         label[16];     /* Compact waterfall tag ("CW 22w", "FT8", "STANAG", etc.) */
    char         detail[48];    /* Stage-2 proto / cyclic tag / extra forensic note */
    time_t       first_seen;
    time_t       last_seen;
    uint16_t     hits;
    bool         cnn_used;
    bool         s2_locked;
} hfrecon_tag_t;

typedef struct {
    hfrecon_state_t state;
    hfrecon_scope_t scope;
    int             tile_idx;
    int             tile_total;
    int             cand_idx;
    int             cand_total;
    int             progress_pct;
    int             dwell_ms;
    int             dwell_max_ms;
    int32_t         cur_target_hz;
    int32_t         survey_lo_hz;
    int32_t         survey_hi_hz;
    int32_t         orig_freq_hz;
    int             tag_count;
    int             passes;
    bool            wf_tags_on;
    char            status_note[64];
    char            last_export[64];
} hfrecon_status_t;

/* ---- Persistent Waterfall Tag Store (thread-safe, survives dialog close) ---- */

bool     hfrecon_wf_tags_enabled(void);
void     hfrecon_set_wf_tags_enabled(bool on);
uint32_t hfrecon_tags_gen(void);
int      hfrecon_tag_count(void);
void     hfrecon_clear_tags(void);

/* Snapshot tags inside [lo_hz, hi_hz], ordered by SNR descending (for spot_marks.c) */
int hfrecon_snapshot_span(int32_t lo_hz, int32_t hi_hz, hfrecon_tag_t *out, int max_n);

/* Snapshot all tags sorted by frequency ascending (for HF Recon UI table & export) */
int hfrecon_snapshot_all(hfrecon_tag_t *out, int max_n);

/* Color & compact waterfall tag helpers (matches Signal Lab palette) */
uint32_t hfrecon_mod_color_hex(siglab_mod_t m);
void     hfrecon_format_tag(const siglab_report_t *rep, char *label, size_t label_sz,
                            char *detail, size_t detail_sz, float *rate_out);

/* ---- Autonomous Survey Control (called from GUI thread) ---- */

void            hfrecon_set_scope(hfrecon_scope_t scope);
hfrecon_scope_t hfrecon_get_scope(void);
const char     *hfrecon_scope_name(hfrecon_scope_t scope);
const char     *hfrecon_scope_short(hfrecon_scope_t scope);

void hfrecon_start(void);
void hfrecon_stop(bool restore_vfo);
void hfrecon_toggle_pause(void);

/* Called at ~20 Hz from dialog_hfrecon refresh timer while dialog is open */
void hfrecon_tick(const siglab_report_t *rep, bool have_rep);

/* Copy current survey status snapshot */
void hfrecon_get_status(hfrecon_status_t *out);

/* Export timestamped JSON + CSV SIGINT band census to /mnt/hfrecon (or /tmp/hfrecon) */
bool hfrecon_export_log(char *msg_out, size_t msg_sz);

/* Compute the VFO dial frequency that centers rf_hz inside the current RX passband */
int32_t hfrecon_tune_for_rf(int32_t rf_hz, int radio_mode, int32_t filter_from, int32_t filter_to);

#ifdef __cplusplus
}
#endif
