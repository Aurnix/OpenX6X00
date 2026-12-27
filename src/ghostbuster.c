/*
 *  SPDX-License-Identifier: LGPL-2.1-or-later
 *
 *  OpenX6X00 Turbo - 1-Tap "Ghostbuster" IMD / Birdie Verifier
 */

#include "ghostbuster.h"

#include "birdie.h"
#include "cfg/cfg_api.h"
#include "cpu_power.h"
#include "dsp.h"
#include "msg_box.h"
#include "radio.h"
#include "scheduler.h"
#include "spot_marks.h"
#include "util.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    GB_IDLE   = 0,
    GB_BASE   = 1,
    GB_SETTLE = 2,
    GB_FLIP   = 3,
};

#define GB_BASE_FRAMES   3
#define GB_SETTLE_FRAMES 3
#define GB_FLIP_FRAMES   3
#define GB_TIMEOUT_MS    2000

#define GB_COLOR_REAL   0x38FF7A
#define GB_COLOR_IMD2   0xFF9800
#define GB_COLOR_IMD3   0xFF40FF
#define GB_COLOR_BIRDIE 0xFF3850

static pthread_mutex_t gb_mux = PTHREAD_MUTEX_INITIALIZER;
static int             gb_state = GB_IDLE;
static int             gb_orig_att = 0;
static float           gb_nom_att = 15.0f;
static uint64_t        gb_start_ms = 0;
static uint32_t        gb_center_freq = 0;
static uint32_t        gb_span_hz = 0;
static uint16_t        gb_nfft = 0;
static int             gb_frames = 0;
static float           gb_base_acc[WATERFALL_NFFT];
static float           gb_flip_acc[WATERFALL_NFFT];

static ghost_tag_t     gb_tags[GHOST_MAX_TAGS];
static int             gb_tags_n = 0;
static uint32_t        gb_gen = 0;
static char            gb_summary[128] = "Ghost: idle";

static float est_percentile_db(const float *db, int n, float pct) {
    /* 0.5 dB histogram over [-160, 0] dB (320 bins) */
    uint16_t hist[321] = {0};
    for (int i = 0; i < n; i++) {
        int b = (int)((db[i] + 160.0f) * 2.0f);
        if (b < 0) b = 0;
        if (b > 320) b = 320;
        hist[b]++;
    }
    int target = (int)(n * pct);
    int acc = 0;
    for (int b = 0; b <= 320; b++) {
        acc += hist[b];
        if (acc >= target) return -160.0f + b * 0.5f;
    }
    return -120.0f;
}

static int cmp_float_asc(const void *a, const void *b) {
    float fa = *(const float *)a, fb = *(const float *)b;
    return (fa > fb) - (fa < fb);
}

typedef struct {
    int   bin;
    float p_hi;
    float p_lo;
    float drop;
    bool  capped;
} gb_cand_t;

static int cmp_cand_desc(const void *a, const void *b) {
    float pa = ((const gb_cand_t *)a)->p_hi;
    float pb = ((const gb_cand_t *)b)->p_hi;
    return (pb > pa) - (pb < pa);
}

static bool near_known_birdie(int32_t freq_hz) {
    int n = birdie_count();
    for (int i = 0; i < n; i++) {
        if (abs(birdie_at(i) - freq_hz) <= 350) return true;
    }
    return false;
}

static void gb_notify_lvgl(void *arg) {
    (void)arg;
    char msg[128];
    pthread_mutex_lock(&gb_mux);
    snprintf(msg, sizeof(msg), "%s", gb_summary);
    pthread_mutex_unlock(&gb_mux);
    spot_marks_refresh();
    msg_update_text_fmt("%s", msg);
}

static void gb_finish_and_classify(const float *base_db, const float *flip_db,
                                   uint16_t n, uint32_t span_hz, uint32_t center_freq,
                                   int orig_att, float nom_att) {
    /* hi_db = ATT OFF, lo_db = ATT ON */
    const float *hi_db = orig_att ? flip_db : base_db;
    const float *lo_db = orig_att ? base_db : flip_db;

    float floor_hi = est_percentile_db(hi_db, n, 0.40f);
    float floor_lo = est_percentile_db(lo_db, n, 0.40f);
    float hz_per_bin = (float)span_hz / (float)n;
    int   sep_bins = (int)(1200.0f / hz_per_bin);
    if (sep_bins < 4) sep_bins = 4;

    /* Find local maxima >= 7.5 dB above floor_hi */
    gb_cand_t cands[128];
    int nc = 0;
    for (int k = 4; k < (int)n - 4 && nc < 128; k++) {
        float v = hi_db[k];
        if (v - floor_hi < 7.5f) continue;
        bool peak = true;
        for (int j = -4; j <= 4; j++) {
            if (j != 0 && hi_db[k + j] > v) {
                peak = false;
                break;
            }
        }
        if (!peak) continue;
        float p_hi = v;
        float p_lo = lo_db[k];
        if (lo_db[k - 1] > p_lo) p_lo = lo_db[k - 1];
        if (lo_db[k + 1] > p_lo) p_lo = lo_db[k + 1];

        cands[nc].bin    = k;
        cands[nc].p_hi   = p_hi;
        cands[nc].p_lo   = p_lo;
        cands[nc].drop   = p_hi - p_lo;
        cands[nc].capped = (p_lo - floor_lo) < 2.5f;
        nc++;
    }

    qsort(cands, (size_t)nc, sizeof(cands[0]), cmp_cand_desc);

    /* Non-maximum suppression within sep_bins */
    gb_cand_t sel[GHOST_MAX_TAGS];
    int ns = 0;
    for (int i = 0; i < nc && ns < GHOST_MAX_TAGS; i++) {
        bool clash = false;
        for (int j = 0; j < ns; j++) {
            if (abs(cands[i].bin - sel[j].bin) < sep_bins) {
                clash = true;
                break;
            }
        }
        if (!clash) sel[ns++] = cands[i];
    }

    /* Self-calibrate effective ATT step from uncapped 1x-like drops near nom_att */
    float drops[GHOST_MAX_TAGS];
    int nd = 0;
    for (int i = 0; i < ns; i++) {
        if (!sel[i].capped && sel[i].drop >= nom_att - 5.0f && sel[i].drop <= nom_att + 5.0f) {
            drops[nd++] = sel[i].drop;
        }
    }
    float att_db = nom_att;
    if (nd >= 2) {
        qsort(drops, (size_t)nd, sizeof(float), cmp_float_asc);
        att_db = drops[nd / 2];
    } else if (nd == 1) {
        att_db = 0.5f * drops[0] + 0.5f * nom_att;
    }
    if (att_db < nom_att - 3.0f) att_db = nom_att - 3.0f;
    if (att_db > nom_att + 3.0f) att_db = nom_att + 3.0f;

    ghost_tag_t out[GHOST_MAX_TAGS];
    int no = 0;
    int cnt_real = 0, cnt_imd2 = 0, cnt_imd3 = 0, cnt_birdie = 0;

    for (int i = 0; i < ns; i++) {
        float   drop = sel[i].drop;
        float   snr  = sel[i].p_hi - floor_hi;
        int32_t f_hz = (int32_t)center_freq + (int32_t)lroundf(((float)sel[i].bin - 0.5f * (float)n) * hz_per_bin);
        bool    known_b = near_known_birdie(f_hz);
        uint8_t kind;
        const char *lbl;
        uint32_t col;

        if (drop < 0.35f * att_db) {
            kind = GHOST_BIRDIE;
            lbl  = known_b ? "BIRDIE*" : "BIRDIE";
            col  = GB_COLOR_BIRDIE;
            cnt_birdie++;
        } else if ((!sel[i].capped && drop >= 2.25f * att_db) ||
                   (sel[i].capped && snr >= 2.35f * att_db && drop >= 2.00f * att_db)) {
            kind = GHOST_IMD3;
            lbl  = "IMD3";
            col  = GB_COLOR_IMD3;
            cnt_imd3++;
        } else if ((!sel[i].capped && drop >= 1.50f * att_db) ||
                   (sel[i].capped && snr >= 1.65f * att_db && drop >= 1.45f * att_db)) {
            kind = GHOST_IMD2;
            lbl  = "IMD2";
            col  = GB_COLOR_IMD2;
            cnt_imd2++;
        } else if (drop >= 0.45f * att_db) {
            kind = GHOST_REAL;
            lbl  = "REAL";
            col  = GB_COLOR_REAL;
            cnt_real++;
        } else {
            continue;
        }

        out[no].freq_hz   = f_hz;
        out[no].snr_db    = snr;
        out[no].drop_db   = drop;
        out[no].kind      = kind;
        out[no].color_hex = col;
        snprintf(out[no].label, sizeof(out[no].label), "%s", lbl);
        no++;

        fprintf(stderr, "ghost: %9d Hz  snr=%+5.1f dB  drop=%+5.1f dB%s  -> %s\n",
                f_hz, snr, drop, sel[i].capped ? " (cap)" : "", lbl);
    }

    char summary[128];
    if (no == 0) {
        snprintf(summary, sizeof(summary), "Ghost: no peaks >7.5 dB (floor %.0f dB, ATT ~%.0f dB)",
                 floor_hi, att_db);
    } else {
        int pos = snprintf(summary, sizeof(summary), "Ghost (ATT %.0fdB):", att_db);
        if (cnt_real)   pos += snprintf(summary + pos, sizeof(summary) - pos, " %d REAL", cnt_real);
        if (cnt_imd2)   pos += snprintf(summary + pos, sizeof(summary) - pos, " %d IMD2", cnt_imd2);
        if (cnt_imd3)   pos += snprintf(summary + pos, sizeof(summary) - pos, " %d IMD3", cnt_imd3);
        if (cnt_birdie) pos += snprintf(summary + pos, sizeof(summary) - pos, " %d BIRDIE", cnt_birdie);
    }
    fprintf(stderr, "ghost: %s (floor_hi=%.1f floor_lo=%.1f, %d/%d peaks)\n",
            summary, floor_hi, floor_lo, no, ns);

    pthread_mutex_lock(&gb_mux);
    memcpy(gb_tags, out, (size_t)no * sizeof(out[0]));
    gb_tags_n = no;
    gb_gen++;
    snprintf(gb_summary, sizeof(gb_summary), "%s", summary);
    pthread_mutex_unlock(&gb_mux);

    scheduler_put(gb_notify_lvgl, NULL, 0);
}

bool ghostbuster_start(void) {
    if (radio_get_state() != RADIO_RX) {
        msg_schedule_text_fmt("Ghost: RX only");
        return false;
    }

    int orig_att = cparam_i_get(cfg_cur_att) ? 1 : 0;
    float nom_att = (float)param_i_get(cfg_smeter_att);
    if (nom_att < 10.0f) nom_att = 10.0f;
    if (nom_att > 18.0f) nom_att = 18.0f;

    pthread_mutex_lock(&gb_mux);
    if (gb_state != GB_IDLE) {
        pthread_mutex_unlock(&gb_mux);
        return false;
    }
    gb_orig_att    = orig_att;
    gb_nom_att     = nom_att;
    gb_start_ms    = get_time();
    gb_center_freq = 0;
    gb_span_hz     = 0;
    gb_nfft        = 0;
    gb_frames      = 0;
    memset(gb_base_acc, 0, sizeof(gb_base_acc));
    memset(gb_flip_acc, 0, sizeof(gb_flip_acc));
    __atomic_store_n(&gb_state, GB_BASE, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&gb_mux);

    cpu_power_boost(3000);
    fprintf(stderr, "ghost: sweep started (orig_att=%d, nom_att=%.1f dB)\n", orig_att, nom_att);
    return true;
}

void ghostbuster_clear(void) {
    pthread_mutex_lock(&gb_mux);
    gb_tags_n = 0;
    gb_gen++;
    snprintf(gb_summary, sizeof(gb_summary), "Ghost: cleared");
    pthread_mutex_unlock(&gb_mux);
    spot_marks_refresh();
}

bool ghostbuster_is_busy(void) {
    return __atomic_load_n(&gb_state, __ATOMIC_ACQUIRE) != GB_IDLE;
}

void ghostbuster_push_spectrum(const float *wf_db, uint16_t size, uint32_t span_hz, uint32_t center_freq, bool tx) {
    if (__atomic_load_n(&gb_state, __ATOMIC_ACQUIRE) == GB_IDLE) return;
    if (!wf_db || size == 0 || size > WATERFALL_NFFT || span_hz == 0) return;

    bool need_flip = false;
    int  flip_val  = 0;
    bool need_restore = false;
    bool do_classify  = false;
    bool aborted      = false;

    static float base_copy[WATERFALL_NFFT];
    static float flip_copy[WATERFALL_NFFT];
    uint16_t n_copy = 0;
    uint32_t span_copy = 0, center_copy = 0;
    int orig_copy = 0;
    float nom_copy = 15.0f;

    pthread_mutex_lock(&gb_mux);
    if (gb_state == GB_IDLE) {
        pthread_mutex_unlock(&gb_mux);
        return;
    }

    uint64_t now = get_time();
    bool freq_jumped = (gb_center_freq != 0 && abs((int32_t)center_freq - (int32_t)gb_center_freq) > 5000);
    if (tx || freq_jumped || (now - gb_start_ms) > GB_TIMEOUT_MS) {
        if (gb_state == GB_SETTLE || gb_state == GB_FLIP) need_restore = true;
        __atomic_store_n(&gb_state, GB_IDLE, __ATOMIC_RELEASE);
        snprintf(gb_summary, sizeof(gb_summary), "Ghost: aborted (%s)",
                 tx ? "TX" : (freq_jumped ? "retuned" : "timeout"));
        aborted = true;
    } else if (gb_state == GB_BASE) {
        if (gb_frames == 0) {
            gb_center_freq = center_freq;
            gb_span_hz     = span_hz;
            gb_nfft        = size;
        }
        if (size == gb_nfft) {
            for (uint16_t i = 0; i < size; i++) gb_base_acc[i] += wf_db[i];
            gb_frames++;
            if (gb_frames >= GB_BASE_FRAMES) {
                float inv = 1.0f / (float)gb_frames;
                for (uint16_t i = 0; i < size; i++) gb_base_acc[i] *= inv;
                gb_frames = 0;
                __atomic_store_n(&gb_state, GB_SETTLE, __ATOMIC_RELEASE);
                need_flip = true;
                flip_val  = !gb_orig_att;
            }
        }
    } else if (gb_state == GB_SETTLE) {
        gb_frames++;
        if (gb_frames >= GB_SETTLE_FRAMES) {
            gb_frames = 0;
            __atomic_store_n(&gb_state, GB_FLIP, __ATOMIC_RELEASE);
        }
    } else if (gb_state == GB_FLIP) {
        if (size == gb_nfft) {
            for (uint16_t i = 0; i < size; i++) gb_flip_acc[i] += wf_db[i];
            gb_frames++;
            if (gb_frames >= GB_FLIP_FRAMES) {
                float inv = 1.0f / (float)gb_frames;
                for (uint16_t i = 0; i < size; i++) {
                    base_copy[i] = gb_base_acc[i];
                    flip_copy[i] = gb_flip_acc[i] * inv;
                }
                n_copy      = gb_nfft;
                span_copy   = gb_span_hz;
                center_copy = gb_center_freq;
                orig_copy   = gb_orig_att;
                nom_copy    = gb_nom_att;
                need_restore = true;
                do_classify  = true;
                __atomic_store_n(&gb_state, GB_IDLE, __ATOMIC_RELEASE);
            }
        }
    }
    pthread_mutex_unlock(&gb_mux);

    /* Never hold gb_mux while calling into radio_lock() */
    if (need_flip) {
        radio_set_att_temp(flip_val);
    }
    if (need_restore) {
        radio_set_att_temp(-1);
    }
    if (do_classify) {
        gb_finish_and_classify(base_copy, flip_copy, n_copy, span_copy, center_copy, orig_copy, nom_copy);
    } else if (aborted) {
        scheduler_put(gb_notify_lvgl, NULL, 0);
    }
}

uint32_t ghostbuster_tags_gen(void) {
    uint32_t g;
    pthread_mutex_lock(&gb_mux);
    g = gb_gen;
    pthread_mutex_unlock(&gb_mux);
    return g;
}

int ghostbuster_snapshot_span(int32_t lo_hz, int32_t hi_hz, ghost_tag_t *out, int max_out) {
    if (!out || max_out <= 0) return 0;
    int n = 0;
    pthread_mutex_lock(&gb_mux);
    for (int i = 0; i < gb_tags_n && n < max_out; i++) {
        if (gb_tags[i].freq_hz >= lo_hz && gb_tags[i].freq_hz <= hi_hz) {
            out[n++] = gb_tags[i];
        }
    }
    pthread_mutex_unlock(&gb_mux);
    return n;
}

void ghostbuster_last_summary(char *buf, int size) {
    if (!buf || size <= 0) return;
    pthread_mutex_lock(&gb_mux);
    snprintf(buf, (size_t)size, "%s", gb_summary);
    pthread_mutex_unlock(&gb_mux);
}
