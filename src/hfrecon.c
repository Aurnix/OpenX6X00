/*
 *  SPDX-License-Identifier: LGPL-2.1-or-later
 *
 *  OpenX6X00 Turbo - HF Recon: Autonomous Band-Survey & Waterfall Mod Tags
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "hfrecon.h"

#include "birdie.h"
#include "cfg/cfg_api.h"
#include "cfg/ham_bands.h"
#include "main_screen.h"
#include "radio.h"
#include "radio_types.h"
#include "screen_main.h"
#include "spot_marks.h"

#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

/* Timing constants (ms) */
#define TILE_SCAN_MIN_MS      900   /* wideband emitter harvest when signals present */
#define TILE_SCAN_QUIET_MS   2900   /* wait past 2.4s FT8 slot gap before calling a tile quiet */
#define HOP_SETTLE_MS         360   /* wait for STM32 PLL + audio capture after VFO step */
#define DWELL_MIN_MS         1200   /* minimum classification dwell */
#define DWELL_MAX_MS         2400   /* max dwell before taking best frame */
#define WATCH_RESCAN_MS      2500   /* Live Watch pause between patrol passes */
#define TILE_STEP_HZ        72000   /* 72 kHz tile overlap inside ±48 kHz span */
#define BIRDIE_GUARD_HZ       450   /* skip known calibrated birdies within ±450 Hz */
#define MIN_CAND_SNR_DB      10.5f  /* minimum RF peak SNR to visit */
#define MAX_TILES              32

#define EXPORT_DIR_PRI  "/mnt/hfrecon"
#define EXPORT_DIR_FB   "/tmp/hfrecon"

/* Curated HF utility / military / maritime / aero / digital slices (Hz) */
static const int32_t sw_util_tiles[] = {
    4996000,   /* 4996/5000 kHz Time & utility */
    6840000,   /* 6.8 MHz HF utility / STANAG / FSK */
    7074000,   /* 40m CW / RTTY / FT8 / JS8 */
    8950000,   /* 8.9 MHz MWARA Aero / HFGCS */
    10000000,  /* 10 MHz WWV / WWVH / utility */
    11175000,  /* 11.175 MHz HFGCS / aero */
    14080000,  /* 20m CW / FT8 / FT4 / RTTY / PSK */
    14230000,  /* 20m SSB / SSTV / maritime */
};
#define SW_UTIL_N ((int)(sizeof(sw_util_tiles) / sizeof(sw_util_tiles[0])))

/* ---- Persistent Tag Store ---- */
static pthread_mutex_t g_tag_lock = PTHREAD_MUTEX_INITIALIZER;
static hfrecon_tag_t   g_tags[HFRECON_MAX_TAGS];
static int             g_tag_n    = 0;
static atomic_uint     g_tag_gen  = 1;
static atomic_bool     g_wf_tags  = true;

/* ---- Survey State Machine (GUI thread) ---- */
typedef struct {
    int32_t rf_hz;
    float   snr_db;
    float   bw_hz;
} recon_cand_t;

static struct {
    hfrecon_state_t state;
    hfrecon_scope_t scope;
    int32_t         tiles[MAX_TILES];
    int             tile_n;
    int             tile_idx;
    recon_cand_t    cands[HFRECON_MAX_CANDS];
    int             cand_n;
    int             cand_idx;
    int32_t         orig_freq_hz;
    int32_t         expected_vfo_hz;
    int32_t         cur_target_hz;
    int32_t         survey_lo_hz;
    int32_t         survey_hi_hz;
    uint64_t        phase_t0_ms;
    uint32_t        hop_seq;
    bool            reclass_sent;
    bool            subchan_isol;
    int             passes;
    /* Best locked report observed during current dwell (survives brief QSB fade) */
    bool            have_best;
    float           best_score;
    siglab_report_t best_rep;
    char            status_note[64];
    char            last_export[64];
} g_eng = {
    .state = HFRECON_IDLE,
    .scope = HFRECON_SCOPE_SPAN,
};

static uint64_t mono_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)(ts.tv_nsec / 1000000ULL);
}

static bool is_near_birdie(int32_t rf_hz) {
    int n = birdie_count();
    for (int i = 0; i < n; i++) {
        if (abs(birdie_at(i) - rf_hz) <= BIRDIE_GUARD_HZ)
            return true;
    }
    return false;
}

uint32_t hfrecon_mod_color_hex(siglab_mod_t m) {
    switch (m) {
        case SIGLAB_MOD_CARRIER:    return 0x4FC3F7; /* icy cyan */
        case SIGLAB_MOD_CW:         return 0x00E5FF; /* bright cyan */
        case SIGLAB_MOD_TIME:       return 0x80D8FF; /* sky blue */
        case SIGLAB_MOD_FSK2:       return 0x00E676; /* neon green */
        case SIGLAB_MOD_WEFAX:      return 0x69F0AE; /* mint */
        case SIGLAB_MOD_MFSK:       return 0x76FF03; /* lime */
        case SIGLAB_MOD_BPSK:       return 0xEA80FC; /* magenta */
        case SIGLAB_MOD_QPSK:       return 0xCE93D8; /* lavender */
        case SIGLAB_MOD_SERIAL_PSK: return 0xFF80AB; /* rose */
        case SIGLAB_MOD_AM:         return 0xFFD54F; /* gold */
        case SIGLAB_MOD_NFM:        return 0xFFE082; /* pale gold */
        case SIGLAB_MOD_USB:
        case SIGLAB_MOD_LSB:        return 0xFFB74D; /* warm amber */
        case SIGLAB_MOD_OFDM:       return 0x80CBC4; /* teal */
        case SIGLAB_MOD_FMCW:       return 0xFF5252; /* radar red */
        case SIGLAB_MOD_RFI_COMB:   return 0xFF6E40; /* alert orange */
        case SIGLAB_MOD_RFI_IMP:    return 0xFF7043; /* deep orange */
        case SIGLAB_MOD_NOISE:      return 0x78909C; /* muted slate */
        default:                    return 0xB0BEC5;
    }
}

static bool str_has_ci(const char *hay, const char *needle) {
    if (!hay || !needle || !needle[0]) return false;
    size_t nlen = strlen(needle);
    for (const char *p = hay; *p; p++) {
        size_t i = 0;
        while (i < nlen && p[i]) {
            char a = p[i];
            char b = needle[i];
            if (a >= 'A' && a <= 'Z') a += 'a' - 'A';
            if (b >= 'A' && b <= 'Z') b += 'a' - 'A';
            if (a != b) break;
            i++;
        }
        if (i == nlen) return true;
    }
    return false;
}

void hfrecon_format_tag(const siglab_report_t *rep, char *label, size_t label_sz,
                        char *detail, size_t detail_sz, float *rate_out) {
    const char *s2  = (rep->comint.s2_valid && rep->comint.s2_proto[0]) ? rep->comint.s2_proto : "";
    bool s2_useful  = s2[0] && !str_has_ci(s2, "no periodic") && !str_has_ci(s2, "none");
    const char *cyc = (rep->cyc_tag[0] && strcmp(rep->cyc_tag, "--") != 0) ? rep->cyc_tag : "";
    float rate = 0.0f;

    /* Compact waterfall tag (fits cleanly inside 2-row waterfall strip) */
    switch (rep->mod) {
        case SIGLAB_MOD_CW:
            if (rep->cw_wpm >= 5.0f && rep->cw_wpm <= 65.0f) {
                snprintf(label, label_sz, "CW %.0fw", rep->cw_wpm);
                rate = rep->cw_wpm;
            } else {
                snprintf(label, label_sz, "CW");
            }
            break;
        case SIGLAB_MOD_CARRIER:
            snprintf(label, label_sz, "CARR");
            break;
        case SIGLAB_MOD_TIME:
            snprintf(label, label_sz, "TIME");
            rate = 1.0f;
            break;
        case SIGLAB_MOD_AM:
            snprintf(label, label_sz, "AM");
            break;
        case SIGLAB_MOD_USB:
            snprintf(label, label_sz, "USB");
            break;
        case SIGLAB_MOD_LSB:
            snprintf(label, label_sz, "LSB");
            break;
        case SIGLAB_MOD_NFM:
            snprintf(label, label_sz, "NFM");
            break;
        case SIGLAB_MOD_WEFAX:
            snprintf(label, label_sz, "WEFAX");
            rate = 2.0f;
            break;
        case SIGLAB_MOD_FSK2:
            if (str_has_ci(s2, "SITOR") || str_has_ci(cyc, "SITOR") || str_has_ci(cyc, "NAVTEX"))
                snprintf(label, label_sz, "SITOR");
            else if (str_has_ci(cyc, "45.45") || str_has_ci(s2, "RTTY") || str_has_ci(cyc, "RTTY"))
                snprintf(label, label_sz, "RTTY");
            else if (rep->fsk_shift_hz >= 80.0f)
                snprintf(label, label_sz, "FSK %.0f", rep->fsk_shift_hz);
            else
                snprintf(label, label_sz, "2-FSK");
            rate = s2_useful ? rep->comint.s2_baud_hz : rep->cyc_rate_hz;
            break;
        case SIGLAB_MOD_MFSK:
            if (str_has_ci(s2, "ALE") || str_has_ci(cyc, "ALE"))
                snprintf(label, label_sz, "2G-ALE");
            else if (str_has_ci(cyc, "FT8") || str_has_ci(rep->mod_name, "FT8"))
                snprintf(label, label_sz, "FT8");
            else if (str_has_ci(cyc, "FT4") || str_has_ci(rep->mod_name, "FT4"))
                snprintf(label, label_sz, "FT4");
            else if (str_has_ci(cyc, "WSPR") || str_has_ci(rep->mod_name, "WSPR"))
                snprintf(label, label_sz, "WSPR");
            else if (str_has_ci(cyc, "JT65") || str_has_ci(rep->mod_name, "JT65"))
                snprintf(label, label_sz, "JT65");
            else
                snprintf(label, label_sz, "MFSK");
            rate = s2_useful ? rep->comint.s2_baud_hz : rep->cyc_rate_hz;
            break;
        case SIGLAB_MOD_BPSK:
            if (str_has_ci(cyc, "31"))      snprintf(label, label_sz, "PSK31");
            else if (str_has_ci(cyc, "63")) snprintf(label, label_sz, "PSK63");
            else                            snprintf(label, label_sz, "BPSK");
            rate = s2_useful ? rep->comint.s2_baud_hz : rep->cyc_rate_hz;
            break;
        case SIGLAB_MOD_QPSK:
            snprintf(label, label_sz, "QPSK");
            rate = s2_useful ? rep->comint.s2_baud_hz : rep->cyc_rate_hz;
            break;
        case SIGLAB_MOD_SERIAL_PSK:
            if (str_has_ci(s2, "STANAG") || str_has_ci(cyc, "STANAG"))
                snprintf(label, label_sz, "STANAG");
            else if (str_has_ci(s2, "110A") || str_has_ci(cyc, "110A"))
                snprintf(label, label_sz, "MIL110");
            else if (str_has_ci(s2, "HFDL") || str_has_ci(cyc, "HFDL"))
                snprintf(label, label_sz, "HFDL");
            else
                snprintf(label, label_sz, "S-PSK");
            rate = s2_useful ? rep->comint.s2_baud_hz : rep->hcyc_rate_hz;
            break;
        case SIGLAB_MOD_OFDM:
            if (str_has_ci(rep->mod_name, "FreeDV") || str_has_ci(cyc, "FreeDV"))
                snprintf(label, label_sz, "FreeDV");
            else
                snprintf(label, label_sz, "OFDM");
            break;
        case SIGLAB_MOD_FMCW:
            snprintf(label, label_sz, "OTHR");
            rate = rep->cyc_rate_hz;
            break;
        case SIGLAB_MOD_RFI_COMB:
            snprintf(label, label_sz, "RFI");
            break;
        case SIGLAB_MOD_RFI_IMP:
            snprintf(label, label_sz, "IMP");
            break;
        default:
            snprintf(label, label_sz, "SIG");
            break;
    }

    /* Detailed note for census table & export (skip unhelpful "No periodic frame" placeholder) */
    if (s2_useful) {
        snprintf(detail, detail_sz, "%s", s2);
    } else if (cyc[0]) {
        snprintf(detail, detail_sz, "%s", cyc);
    } else if (rep->mod == SIGLAB_MOD_CW && rep->cw_wpm >= 5.0f) {
        snprintf(detail, detail_sz, "%.0f WPM duty %.0f%%", rep->cw_wpm, rep->cw_duty * 100.0f);
    } else if (rep->mod == SIGLAB_MOD_FSK2 && rep->fsk_shift_hz >= 50.0f) {
        snprintf(detail, detail_sz, "Shift %.0f Hz", rep->fsk_shift_hz);
    } else if (rep->mod == SIGLAB_MOD_AM && (rep->am_pos_pct > 2.0f || rep->am_neg_pct > 2.0f)) {
        snprintf(detail, detail_sz, "AM m=%.0f%%", 0.5f * (rep->am_pos_pct + rep->am_neg_pct));
    } else if (rep->mod == SIGLAB_MOD_FMCW && fabsf(rep->chirp_khz_s) > 1.0f) {
        snprintf(detail, detail_sz, "Chirp %.0f kHz/s", rep->chirp_khz_s);
    } else if (rep->comint.cnn_valid) {
        snprintf(detail, detail_sz, "PHY+CNN (%d%%)", rep->comint.cnn_conf_pct);
    } else if (rep->mod_name[0]) {
        snprintf(detail, detail_sz, "%s", rep->mod_name);
    } else {
        snprintf(detail, detail_sz, "RF %.0f Hz", rep->obw99_hz);
    }

    if (rate_out) *rate_out = rate;
}

int32_t hfrecon_tune_for_rf(int32_t rf_hz, int radio_mode, int32_t filter_from, int32_t filter_to) {
    int32_t pass_mid = 0;
    if (radio_mode >= radio_mode_lsb && radio_mode <= radio_mode_cwr && filter_to > filter_from) {
        pass_mid = (filter_from + filter_to) / 2;
        if (pass_mid < -2000) pass_mid = -2000;
        if (pass_mid >  2000) pass_mid =  2000;
    }
    int32_t tune = rf_hz - pass_mid;
    if (tune < 500000)   tune = 500000;
    if (tune > 54000000) tune = 54000000;
    return tune;
}

/* ---- Tag Store Operations ---- */

bool hfrecon_wf_tags_enabled(void) {
    return atomic_load_explicit(&g_wf_tags, memory_order_relaxed);
}

void hfrecon_set_wf_tags_enabled(bool on) {
    atomic_store_explicit(&g_wf_tags, on, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_tag_gen, 1, memory_order_release);
    spot_marks_refresh();
}

uint32_t hfrecon_tags_gen(void) {
    return atomic_load_explicit(&g_tag_gen, memory_order_acquire);
}

int hfrecon_tag_count(void) {
    pthread_mutex_lock(&g_tag_lock);
    int n = g_tag_n;
    pthread_mutex_unlock(&g_tag_lock);
    return n;
}

void hfrecon_clear_tags(void) {
    pthread_mutex_lock(&g_tag_lock);
    g_tag_n = 0;
    memset(g_tags, 0, sizeof(g_tags));
    pthread_mutex_unlock(&g_tag_lock);
    atomic_fetch_add_explicit(&g_tag_gen, 1, memory_order_release);
    spot_marks_refresh();
}

static void upsert_tag_from_report(int32_t rf_hz, int32_t tune_hz, const siglab_report_t *rep) {
    if (!rep || !rep->valid) return;
    if (rep->mod == SIGLAB_MOD_NOISE && rep->snr_db < 10.0f) return;

    hfrecon_tag_t t;
    memset(&t, 0, sizeof(t));
    t.freq_hz    = rf_hz;
    t.tune_hz    = tune_hz;
    t.snr_db     = rep->snr_db;
    t.obw_hz     = rep->obw99_hz > 10.0f ? rep->obw99_hz : rep->rf_obw99_hz;
    t.mod        = rep->mod;
    t.confidence = rep->confidence;
    t.color_hex  = hfrecon_mod_color_hex(rep->mod);
    t.cnn_used   = rep->comint.cnn_valid;
    t.s2_locked  = rep->comint.s2_valid;
    hfrecon_format_tag(rep, t.label, sizeof(t.label), t.detail, sizeof(t.detail), &t.rate_hz);
    time_t now   = time(NULL);
    t.first_seen = now;
    t.last_seen  = now;
    t.hits       = 1;

    pthread_mutex_lock(&g_tag_lock);

    /* Merge with an existing tag at essentially the same frequency */
    int match = -1;
    int32_t best_df = 0x7fffffff;
    for (int i = 0; i < g_tag_n; i++) {
        int32_t df = abs(g_tags[i].freq_hz - rf_hz);
        int32_t gate = (int32_t)fmaxf(550.0f, 0.40f * (g_tags[i].obw_hz + t.obw_hz));
        if (gate > 2200) gate = 2200;
        if (df <= gate && df < best_df) {
            best_df = df;
            match = i;
        }
    }

    if (match >= 0) {
        hfrecon_tag_t *e = &g_tags[match];
        t.first_seen = e->first_seen;
        t.hits       = e->hits < 65000 ? e->hits + 1 : e->hits;
        /* Keep higher-confidence digital/specific classification when a transient pass is weaker */
        bool keep_existing = (t.mod == SIGLAB_MOD_UNKNOWN && e->mod != SIGLAB_MOD_UNKNOWN && e->confidence >= t.confidence) ||
                             (e->confidence >= t.confidence + 10 && e->mod != SIGLAB_MOD_UNKNOWN && e->mod != SIGLAB_MOD_NOISE);
        if (keep_existing) {
            e->last_seen = now;
            e->hits      = t.hits;
            e->snr_db    = 0.5f * e->snr_db + 0.5f * t.snr_db;
        } else {
            *e = t;
        }
    } else {
        if (g_tag_n >= HFRECON_MAX_TAGS) {
            /* Evict oldest lowest-hit entry */
            int victim = 0;
            for (int i = 1; i < g_tag_n; i++) {
                if (g_tags[i].last_seen < g_tags[victim].last_seen) victim = i;
            }
            g_tags[victim] = t;
        } else {
            g_tags[g_tag_n++] = t;
        }
    }

    pthread_mutex_unlock(&g_tag_lock);
    atomic_fetch_add_explicit(&g_tag_gen, 1, memory_order_release);
    spot_marks_refresh();
}

static int cmp_tag_freq(const void *a, const void *b) {
    const hfrecon_tag_t *ta = (const hfrecon_tag_t *)a;
    const hfrecon_tag_t *tb = (const hfrecon_tag_t *)b;
    return (ta->freq_hz > tb->freq_hz) - (ta->freq_hz < tb->freq_hz);
}

static int cmp_tag_snr_desc(const void *a, const void *b) {
    const hfrecon_tag_t *ta = (const hfrecon_tag_t *)a;
    const hfrecon_tag_t *tb = (const hfrecon_tag_t *)b;
    if (tb->snr_db > ta->snr_db) return 1;
    if (tb->snr_db < ta->snr_db) return -1;
    return (ta->freq_hz > tb->freq_hz) - (ta->freq_hz < tb->freq_hz);
}

int hfrecon_snapshot_span(int32_t lo_hz, int32_t hi_hz, hfrecon_tag_t *out, int max_n) {
    if (!out || max_n <= 0 || hi_hz <= lo_hz) return 0;
    hfrecon_tag_t tmp[HFRECON_MAX_TAGS];
    int n = 0;

    pthread_mutex_lock(&g_tag_lock);
    for (int i = 0; i < g_tag_n; i++) {
        if (g_tags[i].freq_hz >= lo_hz && g_tags[i].freq_hz <= hi_hz) {
            tmp[n++] = g_tags[i];
        }
    }
    pthread_mutex_unlock(&g_tag_lock);

    if (n > 1) qsort(tmp, (size_t)n, sizeof(tmp[0]), cmp_tag_snr_desc);
    if (n > max_n) n = max_n;
    if (n > 0) memcpy(out, tmp, (size_t)n * sizeof(out[0]));
    return n;
}

int hfrecon_snapshot_all(hfrecon_tag_t *out, int max_n) {
    if (!out || max_n <= 0) return 0;
    pthread_mutex_lock(&g_tag_lock);
    int n = g_tag_n < max_n ? g_tag_n : max_n;
    if (n > 0) memcpy(out, g_tags, (size_t)n * sizeof(out[0]));
    pthread_mutex_unlock(&g_tag_lock);

    if (n > 1) qsort(out, (size_t)n, sizeof(out[0]), cmp_tag_freq);
    return n;
}

/* ---- Scope & Survey Planning ---- */

void hfrecon_set_scope(hfrecon_scope_t scope) {
    if (scope >= HFRECON_SCOPE_COUNT) scope = HFRECON_SCOPE_SPAN;
    g_eng.scope = scope;
}

hfrecon_scope_t hfrecon_get_scope(void) {
    return g_eng.scope;
}

const char *hfrecon_scope_name(hfrecon_scope_t scope) {
    switch (scope) {
        case HFRECON_SCOPE_SPAN:    return "Current Span (±48 kHz)";
        case HFRECON_SCOPE_BAND:    return "Active Amateur Band";
        case HFRECON_SCOPE_SW_UTIL: return "SW Utility (5-14 MHz)";
        case HFRECON_SCOPE_MW_BC:   return "MW Broadcast (540-1700k)";
        case HFRECON_SCOPE_WATCH:   return "Live Watch (±48 kHz)";
        default:                    return "Span";
    }
}

const char *hfrecon_scope_short(hfrecon_scope_t scope) {
    switch (scope) {
        case HFRECON_SCOPE_SPAN:    return "±48k";
        case HFRECON_SCOPE_BAND:    return "Band";
        case HFRECON_SCOPE_SW_UTIL: return "SW Util";
        case HFRECON_SCOPE_MW_BC:   return "MW BC";
        case HFRECON_SCOPE_WATCH:   return "Watch";
        default:                    return "±48k";
    }
}

static void plan_tiles(int32_t cur_freq) {
    g_eng.tile_n   = 0;
    g_eng.tile_idx = 0;

    if (g_eng.scope == HFRECON_SCOPE_SPAN || g_eng.scope == HFRECON_SCOPE_WATCH) {
        g_eng.tiles[0]     = cur_freq;
        g_eng.tile_n       = 1;
        g_eng.survey_lo_hz = cur_freq - 48000;
        g_eng.survey_hi_hz = cur_freq + 48000;
        return;
    }

    if (g_eng.scope == HFRECON_SCOPE_SW_UTIL) {
        for (int i = 0; i < SW_UTIL_N && g_eng.tile_n < MAX_TILES; i++) {
            if (radio_check_freq(sw_util_tiles[i]))
                g_eng.tiles[g_eng.tile_n++] = sw_util_tiles[i];
        }
        g_eng.survey_lo_hz = sw_util_tiles[0] - 48000;
        g_eng.survey_hi_hz = sw_util_tiles[SW_UTIL_N - 1] + 48000;
        return;
    }

    int32_t lo = 0, hi = 0;
    if (g_eng.scope == HFRECON_SCOPE_MW_BC) {
        lo = 540000;
        hi = 1700000;
    } else {
        /* Active Amateur Band, or ±250 kHz around VFO if out-of-band */
        if (!ham_band_of(cur_freq, &lo, &hi)) {
            lo = cur_freq - 250000;
            hi = cur_freq + 250000;
        }
        /* Cap very wide bands (10m/6m) to 1.5 MHz around current VFO so survey finishes promptly */
        if (hi - lo > 1500000) {
            lo = cur_freq - 500000;
            hi = cur_freq + 1000000;
        }
    }
    if (lo < 500000)   lo = 500000;
    if (hi > 54000000) hi = 54000000;

    g_eng.survey_lo_hz = lo;
    g_eng.survey_hi_hz = hi;

    if (hi - lo <= 96000) {
        g_eng.tiles[0] = (lo + hi) / 2;
        g_eng.tile_n   = 1;
        return;
    }

    int32_t c = lo + 40000;
    while (c <= hi - 30000 && g_eng.tile_n < MAX_TILES) {
        if (radio_check_freq(c))
            g_eng.tiles[g_eng.tile_n++] = c;
        c += TILE_STEP_HZ;
    }
    if (g_eng.tile_n == 0) {
        g_eng.tiles[0] = cur_freq;
        g_eng.tile_n   = 1;
    }
}

static void tune_vfo(int32_t hz) {
    if (hz < 500000)   hz = 500000;
    if (hz > 54000000) hz = 54000000;
    g_eng.expected_vfo_hz = hz;
    main_screen_set_freq(hz);
    siglab_set_cursor_hz(0);
}

static int cmp_cand_freq(const void *a, const void *b) {
    const recon_cand_t *ca = (const recon_cand_t *)a;
    const recon_cand_t *cb = (const recon_cand_t *)b;
    return (ca->rf_hz > cb->rf_hz) - (ca->rf_hz < cb->rf_hz);
}

static void harvest_candidates(const siglab_report_t *rep, bool reset_list) {
    if (reset_list) {
        g_eng.cand_n   = 0;
        g_eng.cand_idx = 0;
    }
    if (!rep || !rep->valid) return;

    int32_t center = (int32_t)rep->center_hz;
    int32_t edge   = (rep->span_hz >= 8000) ? (int32_t)((int64_t)rep->span_hz * 43 / 100) : 42000;

    /* 1. Pull from Signal Lab v3's persistent 12-emitter tracker */
    for (int i = 0; i < rep->emit_n && g_eng.cand_n < HFRECON_MAX_CANDS; i++) {
        const siglab_emit_t *em = &rep->emits[i];
        if (!em->active || em->snr_db < MIN_CAND_SNR_DB) continue;
        if (abs(em->center_hz) > edge) continue;
        int32_t rf = center + em->center_hz;
        if (rf < g_eng.survey_lo_hz - 4000 || rf > g_eng.survey_hi_hz + 4000) continue;
        if (is_near_birdie(rf)) continue;

        bool dup = false;
        for (int j = 0; j < g_eng.cand_n; j++) {
            if (abs(g_eng.cands[j].rf_hz - rf) < 900) {
                if (em->snr_db > g_eng.cands[j].snr_db) {
                    g_eng.cands[j].rf_hz  = rf;
                    g_eng.cands[j].snr_db = em->snr_db;
                }
                dup = true;
                break;
            }
        }
        if (!dup) {
            g_eng.cands[g_eng.cand_n++] = (recon_cand_t){rf, em->snr_db, em->bw_hz};
        }
    }

    /* 2. Supplement with Top-8 span peaks (catches brand-new short bursts) */
    for (int i = 0; i < rep->peak_n && g_eng.cand_n < HFRECON_MAX_CANDS; i++) {
        const siglab_peak_t *pk = &rep->peaks[i];
        if (pk->snr_db < MIN_CAND_SNR_DB + 1.5f) continue;
        if (abs(pk->offset_hz) > edge) continue;
        int32_t rf = center + pk->offset_hz;
        if (rf < g_eng.survey_lo_hz - 4000 || rf > g_eng.survey_hi_hz + 4000) continue;
        if (is_near_birdie(rf)) continue;

        bool dup = false;
        for (int j = 0; j < g_eng.cand_n; j++) {
            if (abs(g_eng.cands[j].rf_hz - rf) < 1100) { dup = true; break; }
        }
        if (!dup) {
            g_eng.cands[g_eng.cand_n++] = (recon_cand_t){rf, pk->snr_db, 1000.0f};
        }
    }

    /* Sort left-to-right by frequency for minimal PLL step distance */
    if (g_eng.cand_n > 1)
        qsort(g_eng.cands, (size_t)g_eng.cand_n, sizeof(g_eng.cands[0]), cmp_cand_freq);
}

static void begin_tile(int idx, uint64_t now) {
    g_eng.tile_idx    = idx;
    g_eng.cand_n      = 0;
    g_eng.cand_idx    = 0;
    g_eng.state       = HFRECON_TILE_SCAN;
    g_eng.phase_t0_ms = now;
    g_eng.cur_target_hz = g_eng.tiles[idx];
    tune_vfo(g_eng.tiles[idx]);
    siglab_clear_peak_hold();
    snprintf(g_eng.status_note, sizeof(g_eng.status_note),
             "Scanning tile %d/%d @ %.1f kHz", idx + 1, g_eng.tile_n, g_eng.tiles[idx] * 1e-3);
}

static void begin_candidate(int idx, const siglab_report_t *rep, uint64_t now) {
    g_eng.cand_idx      = idx;
    g_eng.cur_target_hz = g_eng.cands[idx].rf_hz;
    g_eng.state         = HFRECON_HOP_SETTLE;
    g_eng.phase_t0_ms   = now;
    g_eng.reclass_sent  = false;
    g_eng.subchan_isol  = false;
    g_eng.have_best     = false;
    g_eng.best_score    = -1e9f;
    g_eng.hop_seq       = rep ? rep->seq : 0;
    siglab_set_subchan_mode(false);

    int     rmode = rep ? rep->radio_mode     : radio_mode_usb;
    int32_t f_lo  = rep ? rep->filter_from_hz : 100;
    int32_t f_hi  = rep ? rep->filter_to_hz   : 2800;
    int32_t dial  = hfrecon_tune_for_rf(g_eng.cur_target_hz, rmode, f_lo, f_hi);
    tune_vfo(dial);

    snprintf(g_eng.status_note, sizeof(g_eng.status_note),
             "Target %d/%d @ %.2f kHz", idx + 1, g_eng.cand_n, g_eng.cur_target_hz * 1e-3);
}

static void advance_after_candidate(const siglab_report_t *rep, uint64_t now) {
    if (g_eng.cand_idx + 1 < g_eng.cand_n) {
        begin_candidate(g_eng.cand_idx + 1, rep, now);
        return;
    }
    /* Tile finished — move to next tile or finish pass */
    if (g_eng.tile_idx + 1 < g_eng.tile_n) {
        begin_tile(g_eng.tile_idx + 1, now);
        return;
    }
    g_eng.passes++;
    if (g_eng.scope == HFRECON_SCOPE_WATCH) {
        /* Continuous Live Watch: return to tile 0 and patrol again */
        begin_tile(0, now);
        snprintf(g_eng.status_note, sizeof(g_eng.status_note),
                 "Live Watch pass %d (%d tag%s)", g_eng.passes,
                 hfrecon_tag_count(), hfrecon_tag_count() == 1 ? "" : "s");
        return;
    }
    /* Single-pass survey complete — restore starting VFO */
    g_eng.state = HFRECON_DONE;
    siglab_set_subchan_mode(false);
    tune_vfo(g_eng.orig_freq_hz);
    int n = hfrecon_tag_count();
    snprintf(g_eng.status_note, sizeof(g_eng.status_note),
             "Done: %d emitter%s tagged on waterfall", n, n == 1 ? "" : "s");
}

void hfrecon_start(void) {
    int32_t cur_f = cparam_i_get(cfg_fg_freq);
    g_eng.orig_freq_hz = cur_f;
    g_eng.passes       = 0;
    plan_tiles(cur_f);
    if (g_eng.tile_n <= 0) {
        g_eng.state = HFRECON_IDLE;
        snprintf(g_eng.status_note, sizeof(g_eng.status_note), "No valid tiles in scope");
        return;
    }
    /* Ensure waterfall tags are visible when user runs a survey */
    if (!hfrecon_wf_tags_enabled())
        hfrecon_set_wf_tags_enabled(true);
    siglab_set_hold(false);
    siglab_set_bw(SIGLAB_BW_AUTO);
    begin_tile(0, mono_ms());
}

void hfrecon_stop(bool restore_vfo) {
    bool was_running = (g_eng.state == HFRECON_TILE_SCAN ||
                        g_eng.state == HFRECON_HOP_SETTLE ||
                        g_eng.state == HFRECON_DWELL ||
                        g_eng.state == HFRECON_PAUSED);
    g_eng.state = HFRECON_IDLE;
    siglab_set_subchan_mode(false);
    if (was_running && restore_vfo && g_eng.orig_freq_hz >= 500000) {
        tune_vfo(g_eng.orig_freq_hz);
    }
    snprintf(g_eng.status_note, sizeof(g_eng.status_note), "Stopped");
}

void hfrecon_toggle_pause(void) {
    if (g_eng.state == HFRECON_TILE_SCAN ||
        g_eng.state == HFRECON_HOP_SETTLE ||
        g_eng.state == HFRECON_DWELL) {
        g_eng.state = HFRECON_PAUSED;
        snprintf(g_eng.status_note, sizeof(g_eng.status_note), "Paused by operator");
    } else if (g_eng.state == HFRECON_PAUSED) {
        uint64_t now = mono_ms();
        if (g_eng.cand_idx < g_eng.cand_n) {
            g_eng.state         = HFRECON_HOP_SETTLE;
            g_eng.phase_t0_ms   = now;
            g_eng.reclass_sent  = false;
            g_eng.have_best     = false;
            g_eng.best_score    = -1e9f;
            tune_vfo(g_eng.expected_vfo_hz);
        } else {
            begin_tile(g_eng.tile_idx, now);
        }
        snprintf(g_eng.status_note, sizeof(g_eng.status_note), "Resumed");
    }
}

void hfrecon_tick(const siglab_report_t *rep, bool have_rep) {
    if (g_eng.state != HFRECON_TILE_SCAN &&
        g_eng.state != HFRECON_HOP_SETTLE &&
        g_eng.state != HFRECON_DWELL) {
        return;
    }

    /* Safety guard 1: never hop VFO while transmitting or running ATU */
    if (radio_get_state() != RADIO_RX) {
        g_eng.state = HFRECON_PAUSED;
        snprintf(g_eng.status_note, sizeof(g_eng.status_note), "Paused: TX/ATU active");
        return;
    }

    /* Safety guard 2: if operator grabbed main VFO knob, yield immediately */
    int32_t live_f = cparam_i_get(cfg_fg_freq);
    if (abs(live_f - g_eng.expected_vfo_hz) > 700) {
        g_eng.state = HFRECON_PAUSED;
        snprintf(g_eng.status_note, sizeof(g_eng.status_note), "Paused: VFO moved");
        return;
    }

    uint64_t now     = mono_ms();
    uint64_t elapsed = now - g_eng.phase_t0_ms;

    if (g_eng.state == HFRECON_TILE_SCAN) {
        /* Continuously accumulate emitters across the tile scan window so brief bursts
         * and FT8 15-second slot gaps never cause a false-empty tile! */
        if (have_rep && elapsed >= 250) {
            harvest_candidates(rep, false);
        }
        uint64_t min_wait = (g_eng.scope == HFRECON_SCOPE_WATCH && g_eng.passes > 0)
                            ? WATCH_RESCAN_MS : TILE_SCAN_MIN_MS;
        if (elapsed < min_wait) return;
        if (g_eng.cand_n == 0 && elapsed < TILE_SCAN_QUIET_MS) return;

        if (g_eng.cand_n > 0) {
            begin_candidate(0, have_rep ? rep : NULL, now);
        } else {
            /* Quiet tile — step directly to next tile */
            if (g_eng.tile_idx + 1 < g_eng.tile_n) {
                begin_tile(g_eng.tile_idx + 1, now);
            } else if (g_eng.scope == HFRECON_SCOPE_WATCH) {
                g_eng.passes++;
                g_eng.phase_t0_ms = now;
                snprintf(g_eng.status_note, sizeof(g_eng.status_note),
                         "Live Watch: quiet span (pass %d)", g_eng.passes);
            } else {
                g_eng.passes++;
                g_eng.state = HFRECON_DONE;
                siglab_set_subchan_mode(false);
                tune_vfo(g_eng.orig_freq_hz);
                int n = hfrecon_tag_count();
                if (n > 0) {
                    snprintf(g_eng.status_note, sizeof(g_eng.status_note),
                             "Done: %d emitter%s tagged", n, n == 1 ? "" : "s");
                } else {
                    snprintf(g_eng.status_note, sizeof(g_eng.status_note),
                             "Done: no signals above %.0f dB", MIN_CAND_SNR_DB);
                }
            }
        }
        return;
    }

    if (g_eng.state == HFRECON_HOP_SETTLE) {
        if (elapsed < HOP_SETTLE_MS) return;
        if (!g_eng.reclass_sent) {
            siglab_request_reclassify();
            g_eng.reclass_sent = true;
            g_eng.state        = HFRECON_DWELL;
            g_eng.phase_t0_ms  = now;
        }
        return;
    }

    if (g_eng.state == HFRECON_DWELL) {
        bool freq_ok = have_rep && rep->valid &&
                       (rep->center_hz == 0 ||
                        abs((int32_t)rep->center_hz - g_eng.expected_vfo_hz) <= 1200);
        if (freq_ok && rep->seq != g_eng.hop_seq) {
            /* Two-stage Wide -> Narrow Sub-Channel Isolation:
             * When an SSB/DIG passband holds multiple simultaneous narrowband signals
             * (e.g., 10+ FT8/FT4/JS8 signals on 3.573/7.074/14.074 MHz), Wide mode sees
             * them merged as Gaussian multi-carrier OFDM! Automatically engage Signal Lab's
             * valley-stopped narrow DDC isolator to lock onto one individual emission. */
            if (!g_eng.subchan_isol && elapsed >= 650 && rep->audio_locked) {
                bool ssb_dig = (rep->radio_mode >= radio_mode_lsb &&
                                rep->radio_mode <= radio_mode_usb_dig);
                bool crowded_multi = ssb_dig && (
                    (rep->mod == SIGLAB_MOD_OFDM && rep->ofdm_cp_snr < 2.8f) ||
                    (rep->comint.cnn_valid && rep->comint.cnn_top_mod == SIGLAB_MOD_MFSK && rep->obw99_hz > 180.0f) ||
                    (rep->fine_tone_count >= 5 && rep->obw99_hz > 250.0f && rep->ofdm_cp_snr < 2.8f)
                );
                if (crowded_multi) {
                    g_eng.subchan_isol = true;
                    g_eng.phase_t0_ms  = now;
                    g_eng.have_best    = false;
                    g_eng.best_score   = -1e9f;
                    g_eng.hop_seq      = rep->seq;
                    siglab_set_subchan_mode(true);
                    siglab_request_reclassify();
                    snprintf(g_eng.status_note, sizeof(g_eng.status_note),
                             "Isolating sub-ch %d/%d @ %.2f kHz",
                             g_eng.cand_idx + 1, g_eng.cand_n, g_eng.cur_target_hz * 1e-3);
                    return;
                }
            }

            /* After switching Wide -> Narrow SubCh, let audio & CNN settle 450 ms before scoring */
            if (g_eng.subchan_isol && elapsed < 450) {
                return;
            }

            bool s2_real = rep->comint.s2_valid &&
                           rep->comint.s2_proto[0] &&
                           !str_has_ci(rep->comint.s2_proto, "no periodic") &&
                           !str_has_ci(rep->comint.s2_proto, "none");

            /* Score frame quality so transient QSB fades don't overwrite a clean lock */
            float score = (float)rep->confidence
                        + (rep->audio_locked     ? 22.0f : 0.0f)
                        + (rep->comint.cnn_valid ? 16.0f : 0.0f)
                        + (s2_real               ? 28.0f : 0.0f)
                        - (rep->mod == SIGLAB_MOD_NOISE   ? 80.0f : 0.0f)
                        - (rep->mod == SIGLAB_MOD_UNKNOWN ? 25.0f : 0.0f);
            if (!g_eng.have_best || score >= g_eng.best_score) {
                g_eng.have_best  = true;
                g_eng.best_score = score;
                g_eng.best_rep   = *rep;
            }

            /* Early exit once full Physics + CNN (or genuine Stage-2 frame) lock is rock-solid */
            bool early_lock = (elapsed >= DWELL_MIN_MS) && rep->audio_locked &&
                              rep->mod != SIGLAB_MOD_NOISE &&
                              rep->mod != SIGLAB_MOD_UNKNOWN &&
                              (s2_real ||
                               (rep->comint.cnn_valid && rep->confidence >= 76) ||
                               rep->confidence >= 90);
            if (early_lock) {
                upsert_tag_from_report(g_eng.cur_target_hz, g_eng.expected_vfo_hz, &g_eng.best_rep);
                advance_after_candidate(rep, now);
                return;
            }
        }

        if (elapsed >= DWELL_MAX_MS) {
            if (g_eng.have_best) {
                upsert_tag_from_report(g_eng.cur_target_hz, g_eng.expected_vfo_hz, &g_eng.best_rep);
            } else if (have_rep && rep->valid) {
                upsert_tag_from_report(g_eng.cur_target_hz, g_eng.expected_vfo_hz, rep);
            }
            advance_after_candidate(have_rep ? rep : NULL, now);
        }
    }
}

void hfrecon_get_status(hfrecon_status_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->state         = g_eng.state;
    out->scope         = g_eng.scope;
    out->tile_idx      = g_eng.tile_idx;
    out->tile_total    = g_eng.tile_n;
    out->cand_idx      = g_eng.cand_idx;
    out->cand_total    = g_eng.cand_n;
    out->cur_target_hz = g_eng.cur_target_hz;
    out->survey_lo_hz  = g_eng.survey_lo_hz;
    out->survey_hi_hz  = g_eng.survey_hi_hz;
    out->orig_freq_hz  = g_eng.orig_freq_hz;
    out->tag_count     = hfrecon_tag_count();
    out->passes        = g_eng.passes;
    out->wf_tags_on    = hfrecon_wf_tags_enabled();
    out->dwell_max_ms  = DWELL_MAX_MS;

    if (g_eng.state == HFRECON_DWELL) {
        uint64_t el = mono_ms() - g_eng.phase_t0_ms;
        out->dwell_ms = el > DWELL_MAX_MS ? DWELL_MAX_MS : (int)el;
    }

    if (g_eng.state == HFRECON_DONE) {
        out->progress_pct = 100;
    } else if (g_eng.tile_n > 0 &&
               (g_eng.state == HFRECON_TILE_SCAN ||
                g_eng.state == HFRECON_HOP_SETTLE ||
                g_eng.state == HFRECON_DWELL ||
                g_eng.state == HFRECON_PAUSED)) {
        float tile_frac = (g_eng.cand_n > 0)
                        ? ((float)g_eng.cand_idx / (float)g_eng.cand_n)
                        : 0.10f;
        float total_frac = ((float)g_eng.tile_idx + tile_frac) / (float)g_eng.tile_n;
        int pct = (int)lrintf(total_frac * 100.0f);
        if (pct < 1)   pct = 1;
        if (pct > 99)  pct = 99;
        out->progress_pct = pct;
    }

    snprintf(out->status_note, sizeof(out->status_note), "%s", g_eng.status_note);
    snprintf(out->last_export, sizeof(out->last_export), "%s", g_eng.last_export);
}

/* ---- SIGINT Census Export (JSON + CSV) ---- */

static void json_escape(FILE *f, const char *s) {
    fputc('"', f);
    for (const char *p = s; p && *p; p++) {
        if (*p == '"' || *p == '\\') { fputc('\\', f); fputc(*p, f); }
        else if ((unsigned char)*p >= 0x20) { fputc(*p, f); }
    }
    fputc('"', f);
}

bool hfrecon_export_log(char *msg_out, size_t msg_sz) {
    hfrecon_tag_t tags[HFRECON_MAX_TAGS];
    int n = hfrecon_snapshot_all(tags, HFRECON_MAX_TAGS);
    if (n <= 0) {
        snprintf(g_eng.last_export, sizeof(g_eng.last_export), "No tags to export");
        if (msg_out && msg_sz) snprintf(msg_out, msg_sz, "%s", g_eng.last_export);
        return false;
    }

    const char *dir = EXPORT_DIR_PRI;
    if (mkdir(dir, 0755) != 0 && errno != EEXIST) {
        dir = EXPORT_DIR_FB;
        mkdir(dir, 0755);
    }

    time_t now = time(NULL);
    struct tm tm;
    gmtime_r(&now, &tm);
    char stamp[24];
    strftime(stamp, sizeof(stamp), "%Y%m%d_%H%M%S", &tm);

    char jpath[160], cpath[160];
    snprintf(jpath, sizeof(jpath), "%s/recon_%s.json", dir, stamp);
    snprintf(cpath, sizeof(cpath), "%s/recon_%s.csv",  dir, stamp);

    FILE *jf = fopen(jpath, "w");
    if (!jf && strcmp(dir, EXPORT_DIR_FB) != 0) {
        dir = EXPORT_DIR_FB;
        mkdir(dir, 0755);
        snprintf(jpath, sizeof(jpath), "%s/recon_%s.json", dir, stamp);
        snprintf(cpath, sizeof(cpath), "%s/recon_%s.csv",  dir, stamp);
        jf = fopen(jpath, "w");
    }
    if (!jf) {
        snprintf(g_eng.last_export, sizeof(g_eng.last_export), "Export failed (I/O)");
        if (msg_out && msg_sz) snprintf(msg_out, msg_sz, "%s", g_eng.last_export);
        return false;
    }

    fprintf(jf, "{\n  \"utc\": \"%s\",\n  \"scope\": \"%s\",\n  \"count\": %d,\n  \"emitters\": [\n",
            stamp, hfrecon_scope_short(g_eng.scope), n);
    for (int i = 0; i < n; i++) {
        const hfrecon_tag_t *t = &tags[i];
        fprintf(jf, "    {\"freq_hz\": %d, \"tune_hz\": %d, \"mod\": ",
                t->freq_hz, t->tune_hz);
        json_escape(jf, siglab_mod_short_name(t->mod));
        fprintf(jf, ", \"tag\": ");
        json_escape(jf, t->label);
        fprintf(jf, ", \"conf_pct\": %d, \"snr_db\": %.1f, \"obw_hz\": %.0f, \"rate\": %.1f, "
                    "\"cnn\": %s, \"s2\": %s, \"hits\": %u, \"detail\": ",
                t->confidence, t->snr_db, t->obw_hz, t->rate_hz,
                t->cnn_used ? "true" : "false", t->s2_locked ? "true" : "false",
                (unsigned)t->hits);
        json_escape(jf, t->detail);
        fprintf(jf, "}%s\n", (i + 1 < n) ? "," : "");
    }
    fprintf(jf, "  ]\n}\n");
    fclose(jf);

    FILE *cf = fopen(cpath, "w");
    if (cf) {
        fprintf(cf, "utc,freq_hz,tune_hz,mod,tag,conf_pct,snr_db,obw_hz,rate,cnn,s2,hits,detail\n");
        for (int i = 0; i < n; i++) {
            const hfrecon_tag_t *t = &tags[i];
            fprintf(cf, "%s,%d,%d,%s,%s,%d,%.1f,%.0f,%.1f,%d,%d,%u,\"%s\"\n",
                    stamp, t->freq_hz, t->tune_hz, siglab_mod_short_name(t->mod),
                    t->label, t->confidence, t->snr_db, t->obw_hz, t->rate_hz,
                    t->cnn_used ? 1 : 0, t->s2_locked ? 1 : 0, (unsigned)t->hits, t->detail);
        }
        fclose(cf);
    }

    snprintf(g_eng.last_export, sizeof(g_eng.last_export), "Saved %d: recon_%s.json",
             n, stamp + 9); /* HHMMSS fits cleanly on one line */
    if (msg_out && msg_sz) snprintf(msg_out, msg_sz, "%s", g_eng.last_export);
    return true;
}
