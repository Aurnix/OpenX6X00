/*
 *  SPDX-License-Identifier: LGPL-2.1-or-later
 *
 *  OpenX6X00 Turbo - SigLab v3 Pocket COMINT Background Engine (Core 2/3 Worker)
 *
 *  Off-hot-path low-priority pthread providing:
 *    - Lock-free 65536-sample SPSC complex baseband ring (~5.94 s @ 11025 Hz)
 *    - Energy-gated burst detector with 32768-sample burst hold snapshot
 *    - 15-tap Blind CMA adaptive equalizer (2 passes, R2=1.0, mu=0.006)
 *    - Stage-2 blind Gardner/PSK/FSK demodulator + bitstream autocorrelation R_b(L)
 *    - Hybrid 2D-STFT INT8 NEON CNN inference (~0.5 s cadence when active)
 *    - On-demand 2D Cyclostationary SCF (FAM) deep scan heatmap (48x64)
 *    - On-radio 5 s CF32 IQ + JSON metadata capture (/mnt/siglab_captures -> /tmp fallback)
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "siglab_comint.h"
#include "siglab_cnn.h"

#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#ifdef __linux__
#include <sched.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define COMINT_FS           11025.0f
#define COMINT_RING_N       65536u
#define COMINT_RING_MASK    (COMINT_RING_N - 1u)
#define COMINT_HIST_N       65536u
#define COMINT_HIST_MASK    (COMINT_HIST_N - 1u)
#define COMINT_BURST_CAP    32768
#define COMINT_BURST_BLK    512
#define COMINT_CAP_MAX      55125     /* 5.0 s @ 11025 Hz */
#define COMINT_SCF_MAX      22050     /* 2.0 s @ 11025 Hz */
#define COMINT_DEMOD_MAX    55125     /* up to 5.0 s so 45.45/100/125 baud get full frame history */
#define COMINT_CMA_TAPS     15
#define COMINT_CMA_MAX      4096
#define COMINT_SYM_MAX      4096
#define COMINT_ACF_MAX_LAG  260
#define COMINT_TICK_MS      250

#define COMINT_CAP_DIR_PRI  "/mnt/siglab_captures"
#define COMINT_CAP_DIR_FB   "/tmp/siglab_captures"

static inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static const char *comint_mod_name(siglab_mod_t m) {
    switch (m) {
        case SIGLAB_MOD_NOISE:      return "Noise";
        case SIGLAB_MOD_CARRIER:    return "Carrier";
        case SIGLAB_MOD_CW:         return "CW Morse";
        case SIGLAB_MOD_TIME:       return "Time Sig";
        case SIGLAB_MOD_AM:         return "AM";
        case SIGLAB_MOD_USB:        return "USB Voice";
        case SIGLAB_MOD_LSB:        return "LSB Voice";
        case SIGLAB_MOD_NFM:        return "NFM / FM";
        case SIGLAB_MOD_FSK2:       return "2-FSK/RTTY";
        case SIGLAB_MOD_WEFAX:      return "WEFAX";
        case SIGLAB_MOD_MFSK:       return "M-FSK";
        case SIGLAB_MOD_BPSK:       return "BPSK";
        case SIGLAB_MOD_QPSK:       return "QPSK";
        case SIGLAB_MOD_SERIAL_PSK: return "Serial PSK";
        case SIGLAB_MOD_OFDM:       return "OFDM/Wide";
        case SIGLAB_MOD_FMCW:       return "FMCW/OTHR";
        case SIGLAB_MOD_RFI_COMB:   return "RFI Comb";
        case SIGLAB_MOD_RFI_IMP:    return "Impuls RFI";
        default:                    return "Unknown";
    }
}

/* ============================================================================
 * Lock-free SPSC ring buffer & atomic stage-1 metadata
 * ============================================================================ */
static float       g_ring_re[COMINT_RING_N];
static float       g_ring_im[COMINT_RING_N];
static atomic_uint g_ring_w = ATOMIC_VAR_INIT(0);
static atomic_uint g_ring_r = ATOMIC_VAR_INIT(0);

static _Atomic float    g_meta_centroid_hz  = ATOMIC_VAR_INIT(0.0f);
static _Atomic float    g_meta_obw_hz       = ATOMIC_VAR_INIT(0.0f);
static _Atomic float    g_meta_cyc_rate_hz  = ATOMIC_VAR_INIT(0.0f);
static _Atomic float    g_meta_cyc_snr_db   = ATOMIC_VAR_INIT(0.0f);
static _Atomic float    g_meta_hcyc_rate_hz = ATOMIC_VAR_INIT(0.0f);
static _Atomic float    g_meta_hcyc_snr_db  = ATOMIC_VAR_INIT(0.0f);
static _Atomic int      g_meta_stage1_mod   = ATOMIC_VAR_INIT((int)SIGLAB_MOD_UNKNOWN);
static _Atomic uint32_t g_meta_center_rf_hz = ATOMIC_VAR_INIT(0u);
static _Atomic int      g_meta_radio_mode   = ATOMIC_VAR_INIT(0);

/* Reset handoff state */
static atomic_bool g_reset_pending = ATOMIC_VAR_INIT(false);
static atomic_uint g_reset_mark_w  = ATOMIC_VAR_INIT(0);

/* ============================================================================
 * Worker control, report snapshot & processing buffers (guarded by g_proc_lock)
 * ============================================================================ */
static pthread_t       g_worker;
static pthread_mutex_t g_ctrl_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_cond;
static pthread_once_t  g_cond_once = PTHREAD_ONCE_INIT;
static bool            g_running   = false;
static bool            g_stop_req  = false;
static bool            g_scf_req   = false;
static bool            g_scf_high  = false;
static bool            g_cap_req   = false;

static pthread_mutex_t g_proc_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_rep_lock  = PTHREAD_MUTEX_INITIALIZER;
static siglab_comint_rep_t g_rep;

static bool            g_cnn_inited = false;
static bool            g_cnn_ready  = false;
static bool            g_cnn_ext    = false;

/* Worker-owned rolling history (latest up to 65536 complex samples) */
static float    g_hist_re[COMINT_HIST_N];
static float    g_hist_im[COMINT_HIST_N];
static uint32_t g_hist_pos   = 0;
static uint32_t g_hist_count = 0;

/* Energy-gated burst state */
static float    g_blk_re[COMINT_BURST_BLK];
static float    g_blk_im[COMINT_BURST_BLK];
static int      g_blk_fill = 0;
static bool     g_noise_init = false;
static float    g_p_noise = 1e-10f;
static bool     g_burst_active = false;
static bool     g_burst_held   = false;
static float    g_burst_dur_ms = 0.0f;
static float    g_burst_snr_db = 0.0f;
static float    g_cur_peak_snr = 0.0f;
static uint32_t g_burst_count  = 0;
static float    g_cur_re[COMINT_BURST_CAP];
static float    g_cur_im[COMINT_BURST_CAP];
static int      g_cur_len = 0;
static float    g_snap_re[COMINT_BURST_CAP];
static float    g_snap_im[COMINT_BURST_CAP];
static int      g_snap_len = 0;

/* Scratch buffers (worker/sync only, guarded by g_proc_lock) */
static float    g_work_re[COMINT_CAP_MAX];
static float    g_work_im[COMINT_CAP_MAX];
static float    g_res_re[COMINT_CMA_MAX];
static float    g_res_im[COMINT_CMA_MAX];
static float    g_cma_out_re[COMINT_CMA_MAX];
static float    g_cma_out_im[COMINT_CMA_MAX];

typedef struct {
    float    centroid_hz;
    float    obw_hz;
    float    cyc_rate_hz;
    float    cyc_snr_db;
    float    hcyc_rate_hz;
    float    hcyc_snr_db;
    siglab_mod_t stage1_mod;
    uint32_t center_rf_hz;
    int      radio_mode;
} comint_meta_t;

static void init_cond_once(void) {
    pthread_condattr_t attr;
    pthread_condattr_init(&attr);
    pthread_condattr_setclock(&attr, CLOCK_MONOTONIC);
    pthread_cond_init(&g_cond, &attr);
    pthread_condattr_destroy(&attr);
}

static comint_meta_t read_meta(void) {
    comint_meta_t m;
    m.centroid_hz  = atomic_load_explicit(&g_meta_centroid_hz, memory_order_relaxed);
    m.obw_hz       = atomic_load_explicit(&g_meta_obw_hz, memory_order_relaxed);
    m.cyc_rate_hz  = atomic_load_explicit(&g_meta_cyc_rate_hz, memory_order_relaxed);
    m.cyc_snr_db   = atomic_load_explicit(&g_meta_cyc_snr_db, memory_order_relaxed);
    m.hcyc_rate_hz = atomic_load_explicit(&g_meta_hcyc_rate_hz, memory_order_relaxed);
    m.hcyc_snr_db  = atomic_load_explicit(&g_meta_hcyc_snr_db, memory_order_relaxed);
    m.stage1_mod   = (siglab_mod_t)atomic_load_explicit(&g_meta_stage1_mod, memory_order_relaxed);
    m.center_rf_hz = atomic_load_explicit(&g_meta_center_rf_hz, memory_order_relaxed);
    m.radio_mode   = atomic_load_explicit(&g_meta_radio_mode, memory_order_relaxed);
    return m;
}

static void reset_worker_state_locked(void) {
    g_hist_pos     = 0;
    g_hist_count   = 0;
    g_blk_fill     = 0;
    g_noise_init   = false;
    g_p_noise      = 1e-10f;
    g_burst_active = false;
    g_burst_held   = false;
    g_burst_dur_ms = 0.0f;
    g_burst_snr_db = 0.0f;
    g_cur_peak_snr = 0.0f;
    g_burst_count  = 0;
    g_cur_len      = 0;
    g_snap_len     = 0;
}

static void copy_latest_hist(int want, float *dst_re, float *dst_im, int *got_out) {
    if (want <= 0 || g_hist_count == 0) {
        *got_out = 0;
        return;
    }
    int n = (int)((uint32_t)want < g_hist_count ? (uint32_t)want : g_hist_count);
    uint32_t start = (g_hist_pos - (uint32_t)n) & COMINT_HIST_MASK;
    for (int i = 0; i < n; i++) {
        uint32_t idx = (start + (uint32_t)i) & COMINT_HIST_MASK;
        dst_re[i] = g_hist_re[idx];
        dst_im[i] = g_hist_im[idx];
    }
    *got_out = n;
}

static void ensure_cnn_init_locked(void) {
    if (!g_cnn_inited) {
        g_cnn_ready  = siglab_cnn_init("/mnt/siglab_cnn.bin", &g_cnn_ext);
        g_cnn_inited = true;
    }
}

/* ============================================================================
 * Burst detector (per-512-sample RMS power against running min noise floor)
 * ============================================================================ */
static void process_burst_block(const float *re, const float *im) {
    float sum_p = 0.0f;
    for (int i = 0; i < COMINT_BURST_BLK; i++) {
        sum_p += re[i] * re[i] + im[i] * im[i];
    }
    float p = sum_p / (float)COMINT_BURST_BLK;
    if (p < 1e-12f) p = 1e-12f;

    if (!g_noise_init) {
        g_p_noise    = p;
        g_noise_init = true;
    } else if (p < g_p_noise) {
        g_p_noise = (p < g_p_noise * 0.25f) ? p : (0.7f * g_p_noise + 0.3f * p);
    } else {
        g_p_noise *= 1.002f;
    }
    if (g_p_noise < 1e-12f) g_p_noise = 1e-12f;

    float snr_db = 10.0f * log10f(p / g_p_noise);
    bool  active = (snr_db >= 6.0f);

    if (active) {
        if (!g_burst_active) {
            g_burst_active = true;
            g_burst_held   = false;
            g_burst_count++;
            g_cur_len      = 0;
            g_cur_peak_snr = snr_db;
        } else if (snr_db > g_cur_peak_snr) {
            g_cur_peak_snr = snr_db;
        }

        int space = COMINT_BURST_CAP - g_cur_len;
        if (space >= COMINT_BURST_BLK) {
            memcpy(g_cur_re + g_cur_len, re, sizeof(float) * COMINT_BURST_BLK);
            memcpy(g_cur_im + g_cur_len, im, sizeof(float) * COMINT_BURST_BLK);
            g_cur_len += COMINT_BURST_BLK;
        } else {
            /* Keep most recent COMINT_BURST_CAP samples while staying active */
            int keep = COMINT_BURST_CAP - COMINT_BURST_BLK;
            memmove(g_cur_re, g_cur_re + (g_cur_len - keep), sizeof(float) * (size_t)keep);
            memmove(g_cur_im, g_cur_im + (g_cur_len - keep), sizeof(float) * (size_t)keep);
            memcpy(g_cur_re + keep, re, sizeof(float) * COMINT_BURST_BLK);
            memcpy(g_cur_im + keep, im, sizeof(float) * COMINT_BURST_BLK);
            g_cur_len = COMINT_BURST_CAP;
        }
        g_burst_dur_ms = (float)g_cur_len * (1000.0f / COMINT_FS);
        g_burst_snr_db = g_cur_peak_snr;
    } else if (g_burst_active) {
        g_burst_active = false;
        if (g_cur_len >= COMINT_BURST_BLK) {
            memcpy(g_snap_re, g_cur_re, sizeof(float) * (size_t)g_cur_len);
            memcpy(g_snap_im, g_cur_im, sizeof(float) * (size_t)g_cur_len);
            g_snap_len   = g_cur_len;
            g_burst_held = true;
            /* Preserve duration and peak SNR of completed burst */
        }
    }
}

static void drain_ring_locked(void) {
    if (atomic_load_explicit(&g_reset_pending, memory_order_acquire)) {
        uint32_t mark = atomic_load_explicit(&g_reset_mark_w, memory_order_relaxed);
        uint32_t r    = atomic_load_explicit(&g_ring_r, memory_order_relaxed);
        uint32_t w    = atomic_load_explicit(&g_ring_w, memory_order_acquire);
        if ((int32_t)(mark - r) > 0 && (int32_t)(w - mark) >= 0) {
            atomic_store_explicit(&g_ring_r, mark, memory_order_release);
        }
        reset_worker_state_locked();
        atomic_store_explicit(&g_reset_pending, false, memory_order_release);
    }

    uint32_t r = atomic_load_explicit(&g_ring_r, memory_order_relaxed);
    uint32_t w = atomic_load_explicit(&g_ring_w, memory_order_acquire);
    uint32_t avail = w - r;
    if (avail == 0) return;
    if (avail > COMINT_RING_N) {
        r = w - COMINT_RING_N;
        avail = COMINT_RING_N;
    }

    for (uint32_t i = 0; i < avail; i++) {
        uint32_t ri = (r + i) & COMINT_RING_MASK;
        float vr = g_ring_re[ri];
        float vi = g_ring_im[ri];

        g_hist_re[g_hist_pos] = vr;
        g_hist_im[g_hist_pos] = vi;
        g_hist_pos = (g_hist_pos + 1u) & COMINT_HIST_MASK;
        if (g_hist_count < COMINT_HIST_N) g_hist_count++;

        g_blk_re[g_blk_fill] = vr;
        g_blk_im[g_blk_fill] = vi;
        g_blk_fill++;
        if (g_blk_fill >= COMINT_BURST_BLK) {
            process_burst_block(g_blk_re, g_blk_im);
            g_blk_fill = 0;
        }
    }

    atomic_store_explicit(&g_ring_r, r + avail, memory_order_release);
}

/* ============================================================================
 * Small helpers: linear resampling, radix-2 FFT, quickselect median
 * ============================================================================ */
static int resample_linear(const float *sr, const float *si, int n, float step,
                           float *dr, float *di, int max_out) {
    if (n < 4 || max_out < 4 || step < 0.25f) return 0;
    int est = (int)((float)(n - 2) / step);
    if (est < 1) return 0;
    float start_pos = 0.0f;
    if (est > max_out) {
        /* Take tail of input so latest signal is analyzed */
        start_pos = (float)(n - 2) - (float)max_out * step;
        if (start_pos < 0.0f) start_pos = 0.0f;
        est = max_out;
    }
    int out = 0;
    float pos = start_pos;
    while (out < est) {
        int i0 = (int)pos;
        if (i0 + 1 >= n) break;
        float frac = pos - (float)i0;
        dr[out] = sr[i0] + frac * (sr[i0 + 1] - sr[i0]);
        di[out] = si[i0] + frac * (si[i0 + 1] - si[i0]);
        out++;
        pos += step;
    }
    return out;
}

static float quickselect_f(float *arr, int lo, int hi, int k) {
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        if (arr[mid] < arr[lo]) { float t = arr[lo]; arr[lo] = arr[mid]; arr[mid] = t; }
        if (arr[hi]  < arr[lo]) { float t = arr[lo]; arr[lo] = arr[hi];  arr[hi]  = t; }
        if (arr[mid] < arr[hi]) { float t = arr[mid]; arr[mid] = arr[hi]; arr[hi] = t; }
        float pivot = arr[hi];
        int i = lo, j = hi - 1;
        for (;;) {
            while (i <= j && arr[i] < pivot) i++;
            while (j >= i && arr[j] > pivot) j--;
            if (i >= j) break;
            float t = arr[i]; arr[i] = arr[j]; arr[j] = t;
            i++;
            j--;
        }
        float t = arr[i]; arr[i] = arr[hi]; arr[hi] = t;
        if (i == k) return arr[i];
        if (i < k) lo = i + 1;
        else       hi = i - 1;
    }
    return arr[lo];
}

static void fft_radix2(float *re, float *im, int n) {
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (int len = 2; len <= n; len <<= 1) {
        float ang = -2.0f * (float)M_PI / (float)len;
        float wlen_r = cosf(ang);
        float wlen_i = sinf(ang);
        int half = len >> 1;
        for (int i = 0; i < n; i += len) {
            float wr = 1.0f;
            float wi = 0.0f;
            for (int j = 0; j < half; j++) {
                int u = i + j;
                int v = u + half;
                float tr = wr * re[v] - wi * im[v];
                float ti = wr * im[v] + wi * re[v];
                re[v] = re[u] - tr;
                im[v] = im[u] - ti;
                re[u] += tr;
                im[u] += ti;
                float nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
        }
    }
}

/* ============================================================================
 * Baud-rate selector (hcyc -> cyc -> candidate transition/eye sharpness scan)
 * ============================================================================ */
static float match_std_baud(float rate_hz, const float *stds, int n_std, float rel_tol) {
    for (int i = 0; i < n_std; i++) {
        if (fabsf(rate_hz - stds[i]) <= stds[i] * rel_tol) {
            return stds[i];
        }
    }
    return 0.0f;
}

static float score_baud_candidate(const float *re, const float *im, int n, float baud_hz, bool use_fm) {
    float step = COMINT_FS / (2.0f * baud_hz);
    if (step < 1.0f || (float)n / step < 64.0f) return -1.0f;

    int m = resample_linear(re, im, n, step, g_res_re, g_res_im, 2048);
    if (m < 64) return -1.0f;

    /* At 2 samples/symbol, symbol-rate energy appears at Fs_2sps/2 -> (-1)^k modulation.
     * Sum magnitudes in 128-sample blocks so minor clock drift does not cancel. */
    float blk_score = 0.0f;
    int   n_blk     = 0;
    for (int start = 0; start + 128 <= m; start += 128) {
        float acc_alt = 0.0f;
        float acc_tot = 0.0f;
        float prev_val = 0.0f;
        float mean_v = 0.0f;
        float vals[128];
        for (int k = 0; k < 128; k++) {
            int idx = start + k;
            float v;
            if (use_fm && idx > 0) {
                float pr = g_res_re[idx] * g_res_re[idx - 1] + g_res_im[idx] * g_res_im[idx - 1];
                float pi = g_res_im[idx] * g_res_re[idx - 1] - g_res_re[idx] * g_res_im[idx - 1];
                float dphi = atan2f(pi, pr);
                v = fabsf(dphi - prev_val);
                prev_val = dphi;
            } else {
                v = g_res_re[idx] * g_res_re[idx] + g_res_im[idx] * g_res_im[idx];
            }
            vals[k] = v;
            mean_v += v;
        }
        mean_v /= 128.0f;
        for (int k = 0; k < 128; k++) {
            float c = vals[k] - mean_v;
            acc_alt += (k & 1) ? -c : c;
            acc_tot += fabsf(c);
        }
        if (acc_tot > 1e-6f) {
            blk_score += fabsf(acc_alt) / acc_tot;
            n_blk++;
        }
    }
    return (n_blk > 0) ? (blk_score / (float)n_blk) : 0.0f;
}

static float select_baud_rate(const float *re, const float *im, int n, const comint_meta_t *meta) {
    static const float hi_rates[]  = { 2400.0f, 1800.0f, 1200.0f, 300.0f };
    static const float lo_rates[]  = { 300.0f, 125.0f, 100.0f, 50.0f, 45.45f };
    static const float all_rates[] = { 2400.0f, 1800.0f, 1200.0f, 300.0f, 125.0f, 100.0f, 50.0f, 45.45f };

    if (meta->hcyc_snr_db >= 9.0f && meta->hcyc_rate_hz >= 250.0f) {
        float m = match_std_baud(meta->hcyc_rate_hz, hi_rates, 4, 0.06f);
        if (m > 0.0f) return m;
    }
    if (meta->cyc_snr_db >= 10.0f && meta->cyc_rate_hz >= 20.0f) {
        float m = match_std_baud(meta->cyc_rate_hz, lo_rates, 5, 0.08f);
        if (m > 0.0f) return m;
    }

    bool use_fm = (meta->stage1_mod == SIGLAB_MOD_FSK2 ||
                   meta->stage1_mod == SIGLAB_MOD_MFSK ||
                   meta->stage1_mod == SIGLAB_MOD_WEFAX);

    float best_baud  = 1200.0f;
    float best_score = -1.0f;
    for (int i = 0; i < 8; i++) {
        float sc = score_baud_candidate(re, im, n, all_rates[i], use_fm);
        if (sc > best_score) {
            best_score = sc;
            best_baud  = all_rates[i];
        }
    }
    return best_baud;
}

/* ============================================================================
 * 15-tap Blind CMA Adaptive Equalizer (2 passes, R2=1.0, mu=0.006)
 * ============================================================================ */
static bool run_blind_cma(const float *sr, const float *si, int n,
                          float baud_hz, float obw_hz,
                          siglab_comint_rep_t *rep,
                          int *out_len_res, float *out_step) {
    float step = 1.0f;
    if (baud_hz >= 40.0f && baud_hz <= 2600.0f) {
        step = COMINT_FS / (4.0f * baud_hz);
        if (step < 1.0f) step = 1.0f;
    } else if (obw_hz > 100.0f) {
        float decim = floorf(COMINT_FS / (2.0f * obw_hz));
        step = clampf(decim, 1.0f, 16.0f);
    }

    int m = resample_linear(sr, si, n, step, g_res_re, g_res_im, COMINT_CMA_MAX);
    if (m < 64) {
        rep->cma_valid = false;
        *out_len_res = 0;
        *out_step = step;
        return false;
    }

    /* Normalize to unit RMS power so R2 = 1.0 is properly scaled */
    double psum = 0.0;
    for (int k = 0; k < m; k++) {
        psum += (double)g_res_re[k] * g_res_re[k] + (double)g_res_im[k] * g_res_im[k];
    }
    float mean_p = (float)(psum / (double)m);
    if (mean_p < 1e-10f || !isfinite(mean_p)) {
        rep->cma_valid = false;
        *out_len_res = 0;
        *out_step = step;
        return false;
    }
    float inv_rms = 1.0f / sqrtf(mean_p);
    for (int k = 0; k < m; k++) {
        g_res_re[k] *= inv_rms;
        g_res_im[k] *= inv_rms;
    }

    /* Pre-CMA constant-modulus EVM % */
    double evm_pre_acc = 0.0;
    int    valid_n = m - (COMINT_CMA_TAPS - 1);
    for (int k = COMINT_CMA_TAPS - 1; k < m; k++) {
        float mag = sqrtf(g_res_re[k] * g_res_re[k] + g_res_im[k] * g_res_im[k]);
        float e = mag - 1.0f;
        evm_pre_acc += (double)e * e;
    }
    float evm_pre = sqrtf((float)(evm_pre_acc / (double)valid_n)) * 100.0f;

    float wr[COMINT_CMA_TAPS];
    float wi[COMINT_CMA_TAPS];
    memset(wr, 0, sizeof(wr));
    memset(wi, 0, sizeof(wi));
    wr[COMINT_CMA_TAPS / 2] = 1.0f;

    const float R2 = 1.0f;
    const float mu = 0.006f;

    for (int pass = 0; pass < 2; pass++) {
        for (int k = COMINT_CMA_TAPS - 1; k < m; k++) {
            float yr = 0.0f;
            float yi = 0.0f;
            for (int j = 0; j < COMINT_CMA_TAPS; j++) {
                float xr = g_res_re[k - j];
                float xi = g_res_im[k - j];
                yr += wr[j] * xr - wi[j] * xi;
                yi += wr[j] * xi + wi[j] * xr;
            }
            float y2 = yr * yr + yi * yi;
            if (!isfinite(y2)) {
                memset(wr, 0, sizeof(wr));
                memset(wi, 0, sizeof(wi));
                wr[COMINT_CMA_TAPS / 2] = 1.0f;
                yr = g_res_re[k - COMINT_CMA_TAPS / 2];
                yi = g_res_im[k - COMINT_CMA_TAPS / 2];
                y2 = yr * yr + yi * yi;
            }
            if (pass == 1) {
                g_cma_out_re[k] = yr;
                g_cma_out_im[k] = yi;
            }
            float err = clampf(y2 - R2, -4.0f, 4.0f);
            float g = mu * err;
            for (int j = 0; j < COMINT_CMA_TAPS; j++) {
                float xr = g_res_re[k - j];
                float xi = g_res_im[k - j];
                wr[j] = clampf(wr[j] - g * (yr * xr + yi * xi), -4.0f, 4.0f);
                wi[j] = clampf(wi[j] - g * (yi * xr - yr * xi), -4.0f, 4.0f);
            }
        }
    }

    /* Post-CMA EVM over converged second half of pass 2 */
    int eval_start = COMINT_CMA_TAPS - 1 + valid_n / 2;
    int eval_n = m - eval_start;
    if (eval_n < 16) {
        eval_start = COMINT_CMA_TAPS - 1;
        eval_n = valid_n;
    }
    double evm_post_acc = 0.0;
    float  max_amp = 1e-4f;
    for (int k = eval_start; k < m; k++) {
        float mag = sqrtf(g_cma_out_re[k] * g_cma_out_re[k] + g_cma_out_im[k] * g_cma_out_im[k]);
        float e = mag - 1.0f;
        evm_post_acc += (double)e * e;
        if (mag > max_amp) max_amp = mag;
    }
    float evm_post = sqrtf((float)(evm_post_acc / (double)eval_n)) * 100.0f;
    float gain_db  = 20.0f * log10f(fmaxf(evm_pre, 0.5f) / fmaxf(evm_post, 0.5f));

    rep->cma_valid   = true;
    rep->cma_evm_pct = clampf(evm_post, 0.0f, 200.0f);
    rep->cma_gain_db = clampf(gain_db, -30.0f, 40.0f);

    float inv_max = (max_amp > 0.0f) ? (0.95f / max_amp) : 1.0f;
    for (int i = 0; i < SIGLAB_CMA_PTS; i++) {
        int idx = eval_start + (i * (eval_n - 1)) / (SIGLAB_CMA_PTS - 1);
        rep->cma_re[i] = clampf(g_cma_out_re[idx] * inv_max, -1.0f, 1.0f);
        rep->cma_im[i] = clampf(g_cma_out_im[idx] * inv_max, -1.0f, 1.0f);
    }

    *out_len_res = m;
    *out_step = step;
    return true;
}

/* ============================================================================
 * Stage-2 Blind Gardner Demodulator + Bitstream Autocorrelation R_b(L)
 * ============================================================================ */
static int gardner_extract(const float *sr, const float *si, int n,
                           float fs_in, float baud_hz,
                           float *sym_re, float *sym_im, int max_sym) {
    float sps = fs_in / baud_hz;
    if (n < 32 || sps < 1.5f || max_sym < 32) return 0;

    float pos = 2.0f * sps;
    float half_sps = 0.5f * sps;
    float prev_r = 0.0f, prev_i = 0.0f;
    int count = 0;
    int warm = 0;

    while ((int)(pos + half_sps + 2.0f) < n && count < max_sym) {
        /* On-time sample y(k) */
        int i0 = (int)pos;
        float f0 = pos - (float)i0;
        float cur_r = sr[i0] + f0 * (sr[i0 + 1] - sr[i0]);
        float cur_i = si[i0] + f0 * (si[i0 + 1] - si[i0]);

        /* Midpoint sample y(k - 1/2) */
        float mp = pos - half_sps;
        if (mp < 0.0f) mp = 0.0f;
        int im0 = (int)mp;
        float fm0 = mp - (float)im0;
        float mid_r = sr[im0] + fm0 * (sr[im0 + 1] - sr[im0]);
        float mid_i = si[im0] + fm0 * (si[im0 + 1] - si[im0]);

        if (warm > 0) {
            /* Gardner TED: Re((y[k] - y[k-1]) * conj(y[k-1/2])) */
            float dr = cur_r - prev_r;
            float di = cur_i - prev_i;
            float err = dr * mid_r + di * mid_i;
            float mag2 = cur_r * cur_r + cur_i * cur_i + 1e-4f;
            float adj = clampf(0.02f * (err / mag2) * sps, -0.15f * sps, 0.15f * sps);
            pos += sps - adj;
            sym_re[count] = cur_r;
            sym_im[count] = cur_i;
            count++;
        } else {
            pos += sps;
            warm++;
        }
        prev_r = cur_r;
        prev_i = cur_i;
    }
    return count;
}

static void compute_acf_and_label(const float *sym, int n_sym, float baud_hz,
                                  float *acf_raw_out, int *best_lag_out, float *best_r_out,
                                  bool *detected_out) {
    memset(acf_raw_out, 0, sizeof(float) * (COMINT_ACF_MAX_LAG + 1));
    *best_lag_out = 0;
    *best_r_out   = 0.0f;
    *detected_out = false;

    if (n_sym < 64) return;

    int max_lag = COMINT_ACF_MAX_LAG;
    if (max_lag > n_sym - 16) max_lag = n_sym - 16;
    if (max_lag < 16) return;

    double mean = 0.0;
    for (int i = 0; i < n_sym; i++) mean += (double)sym[i];
    mean /= (double)n_sym;

    float csym[COMINT_SYM_MAX];
    for (int i = 0; i < n_sym; i++) csym[i] = sym[i] - (float)mean;

    float vals[COMINT_ACF_MAX_LAG + 1];
    int   n_vals = 0;
    int   best_L = 0;
    float best_r = -1.0f;

    for (int L = 4; L <= max_lag; L++) {
        double num = 0.0;
        double e0  = 0.0;
        double e1  = 0.0;
        int lim = n_sym - L;
        for (int i = 0; i < lim; i++) {
            float a = csym[i];
            float b = csym[i + L];
            num += (double)a * b;
            e0  += (double)a * a;
            e1  += (double)b * b;
        }
        float r = (e0 > 1e-8 && e1 > 1e-8) ? (float)(num / sqrt(e0 * e1)) : 0.0f;
        acf_raw_out[L] = r;
        vals[n_vals++] = r;
        if (r > best_r) {
            best_r = r;
            best_L = L;
        }
    }

    if (n_vals < 12) return;

    float tmp[COMINT_ACF_MAX_LAG + 1];
    memcpy(tmp, vals, sizeof(float) * (size_t)n_vals);
    float med = quickselect_f(tmp, 0, n_vals - 1, n_vals / 2);

    for (int i = 0; i < n_vals; i++) tmp[i] = fabsf(vals[i] - med);
    float mad   = quickselect_f(tmp, 0, n_vals - 1, n_vals / 2);
    float sigma = fmaxf(1.4826f * mad, 1.0f / sqrtf((float)n_sym));
    /* Cap threshold so strongly repeating frames with few independent bits/period
     * (e.g., 14-bit SITOR-B or 45-sym HFDL probe) cannot push thr > 1.0. */
    float thr   = fminf(med + 4.0f * sigma, 0.72f);

    bool detected = (best_r >= thr && best_r >= 0.22f);
    /* Prefer the fundamental period (smallest strong local peak) over 2L/3L harmonics */
    if (detected) {
        float fund_thr = fmaxf(thr, best_r * 0.85f);
        for (int L = 4; L <= max_lag; L++) {
            float r = acf_raw_out[L];
            if (r < fund_thr) continue;
            float rl = (L > 4) ? acf_raw_out[L - 1] : -1.0f;
            float rr = (L < max_lag) ? acf_raw_out[L + 1] : -1.0f;
            if (r >= rl && r >= rr) {
                best_L = L;
                best_r = r;
                break;
            }
        }
    }

    *best_lag_out = best_L;
    *best_r_out   = clampf(best_r, 0.0f, 1.0f);
    *detected_out = detected;
    (void)baud_hz;
}

static void slice_psk_diff(const float *sr, const float *si, int n, float *sym_out, int *out_n) {
    if (n < 8) {
        *out_n = 0;
        return;
    }
    int m = n - 1;
    double c2_r = 0.0, c2_i = 0.0;
    float dr[COMINT_SYM_MAX];
    float di[COMINT_SYM_MAX];
    for (int i = 0; i < m; i++) {
        float x = sr[i + 1] * sr[i] + si[i + 1] * si[i];
        float y = si[i + 1] * sr[i] - sr[i + 1] * si[i];
        dr[i] = x;
        di[i] = y;
        /* z^2 cancels BPSK 180-deg flip to recover residual CFO angle */
        c2_r += (double)(x * x - y * y);
        c2_i += (double)(2.0f * x * y);
    }
    float theta = 0.5f * atan2f((float)c2_i, (float)c2_r);
    float cr = cosf(theta);
    float ci = sinf(theta);
    for (int i = 0; i < m; i++) {
        float rot_r = dr[i] * cr + di[i] * ci;
        sym_out[i] = (rot_r >= 0.0f) ? 1.0f : -1.0f;
    }
    *out_n = m;
}

/* Extract FSK symbol bits directly from full-rate instantaneous frequency
 * (avoids 2*pi phase-wrap aliasing when shift/(2*baud) is near an integer,
 * e.g., 2G-ALE 125 baud / 500 Hz or wide-shift RTTY). */
static int extract_fsk_bits(const float *sr, const float *si, int n,
                            float fs_in, float baud_hz,
                            float *sym_out, int max_sym) {
    float sps = fs_in / baud_hz;
    if (n < 64 || sps < 1.5f || max_sym < 32) return 0;

    static float fbuf[COMINT_DEMOD_MAX];
    int m = (n - 1 < COMINT_DEMOD_MAX) ? (n - 1) : COMINT_DEMOD_MAX;
    double mean_f = 0.0;
    for (int i = 0; i < m; i++) {
        float x = sr[i + 1] * sr[i] + si[i + 1] * si[i];
        float y = si[i + 1] * sr[i] - sr[i + 1] * si[i];
        float df = atan2f(y, x);
        fbuf[i] = df;
        mean_f += (double)df;
    }
    float mf = (float)(mean_f / (double)m);
    for (int i = 0; i < m; i++) fbuf[i] -= mf;

    /* Mild boxcar integrate-and-dump smoothing (~sps/4) to suppress FM noise */
    int bw = (int)(sps * 0.25f);
    if (bw < 1) bw = 1;
    if (bw > 32) bw = 32;

    static float sbuf[COMINT_DEMOD_MAX];
    if (bw > 1) {
        double acc = 0.0;
        float inv_bw = 1.0f / (float)bw;
        for (int i = 0; i < m; i++) {
            acc += (double)fbuf[i];
            if (i >= bw) acc -= (double)fbuf[i - bw];
            sbuf[i] = (float)acc * inv_bw;
        }
    } else {
        memcpy(sbuf, fbuf, sizeof(float) * (size_t)m);
    }

    /* Real Gardner TED on smoothed inst-freq */
    float pos = 2.0f * sps + (float)(bw / 2);
    float half_sps = 0.5f * sps;
    float prev = 0.0f;
    float peak_e = 1e-4f;
    for (int i = 0; i < m; i++) {
        float a = fabsf(sbuf[i]);
        if (a > peak_e) peak_e = a;
    }
    float norm2 = peak_e * peak_e + 1e-6f;

    int count = 0;
    int warm = 0;
    while ((int)(pos + half_sps + 2.0f) < m && count < max_sym) {
        int i0 = (int)pos;
        float f0 = pos - (float)i0;
        float cur = sbuf[i0] + f0 * (sbuf[i0 + 1] - sbuf[i0]);

        float mp = pos - half_sps;
        if (mp < 0.0f) mp = 0.0f;
        int im0 = (int)mp;
        float fm0 = mp - (float)im0;
        float mid = sbuf[im0] + fm0 * (sbuf[im0 + 1] - sbuf[im0]);

        if (warm > 0) {
            float err = (cur - prev) * mid;
            float adj = clampf(0.05f * (err / norm2) * sps, -0.15f * sps, 0.15f * sps);
            pos += sps - adj;
            sym_out[count++] = (cur >= 0.0f) ? 1.0f : -1.0f;
        } else {
            pos += sps;
            warm++;
        }
        prev = cur;
    }
    return count;
}

static void label_s2_proto(char out[36], float baud_hz, int best_L, float best_r, bool detected) {
    if (!detected) {
        snprintf(out, 36, "No periodic frame");
        return;
    }
    if (fabsf(baud_hz - 2400.0f) <= 120.0f) {
        if (best_L >= 254 && best_L <= 258) {
            snprintf(out, 36, "STANAG 4285 (256-sym)");
            return;
        }
        if ((best_L >= 47 && best_L <= 49) || (best_L >= 39 && best_L <= 41)) {
            snprintf(out, 36, "MIL-110A (%d-sym probe)", best_L);
            return;
        }
    }
    if (fabsf(baud_hz - 1800.0f) <= 90.0f) {
        if ((best_L >= 14 && best_L <= 16) ||
            (best_L >= 44 && best_L <= 46) ||
            (best_L >= 208 && best_L <= 212)) {
            snprintf(out, 36, "HFDL (%d-sym probe)", best_L);
            return;
        }
    }
    if (fabsf(baud_hz - 100.0f) <= 6.0f) {
        if (best_L == 7 || best_L == 14 || best_L == 21) {
            snprintf(out, 36, "SITOR-B / NAVTEX (7b FEC)");
            return;
        }
    }
    if (fabsf(baud_hz - 125.0f) <= 7.0f) {
        if ((best_L >= 23 && best_L <= 25) || (best_L >= 47 && best_L <= 49)) {
            snprintf(out, 36, "2G-ALE (24b Golay)");
            return;
        }
    }
    if (fabsf(baud_hz - 45.45f) <= 3.0f || fabsf(baud_hz - 50.0f) <= 3.0f) {
        if (best_L >= 14 && best_L <= 16) {
            snprintf(out, 36, "RTTY Baudot (7.5-bit)");
            return;
        }
    }
    if (best_r >= 0.22f) {
        snprintf(out, 36, "Frame L=%d (r=%.2f)", best_L, best_r);
        return;
    }
    snprintf(out, 36, "No periodic frame");
}

static void run_stage2_demod(const float *sr, const float *si, int n,
                             float fs_in, float baud_hz, siglab_mod_t stage1_mod,
                             siglab_comint_rep_t *rep) {
    float sym_re[COMINT_SYM_MAX];
    float sym_im[COMINT_SYM_MAX];
    float bits_psk[COMINT_SYM_MAX];
    float bits_fsk[COMINT_SYM_MAX];
    int n_psk = 0, n_fsk = 0;

    float acf_psk[COMINT_ACF_MAX_LAG + 1];
    float acf_fsk[COMINT_ACF_MAX_LAG + 1];
    int   lag_psk = 0, lag_fsk = 0;
    float r_psk = 0.0f, r_fsk = 0.0f;
    bool  det_psk = false, det_fsk = false;

    bool want_psk = (stage1_mod == SIGLAB_MOD_BPSK ||
                     stage1_mod == SIGLAB_MOD_QPSK ||
                     stage1_mod == SIGLAB_MOD_SERIAL_PSK);
    bool want_fsk = (stage1_mod == SIGLAB_MOD_FSK2 ||
                     stage1_mod == SIGLAB_MOD_MFSK ||
                     stage1_mod == SIGLAB_MOD_WEFAX);

    const float *acf_win = acf_psk;
    int   best_L   = 0;
    float best_r   = 0.0f;
    bool  detected = false;
    int   bits_n   = 0;

    if (!want_fsk) {
        int n_sym = gardner_extract(sr, si, n, fs_in, baud_hz, sym_re, sym_im, COMINT_SYM_MAX);
        if (n_sym >= 64) {
            int skip = (n_sym >= 320) ? 16 : 0;
            slice_psk_diff(sym_re + skip, sym_im + skip, n_sym - skip, bits_psk, &n_psk);
            compute_acf_and_label(bits_psk, n_psk, baud_hz, acf_psk, &lag_psk, &r_psk, &det_psk);
        }
    }
    if (!want_psk) {
        int raw_fsk = extract_fsk_bits(sr, si, n, fs_in, baud_hz, bits_fsk, COMINT_SYM_MAX);
        if (raw_fsk >= 64) {
            int skip = (raw_fsk >= 320) ? 16 : 0;
            n_fsk = raw_fsk - skip;
            compute_acf_and_label(bits_fsk + skip, n_fsk, baud_hz, acf_fsk, &lag_fsk, &r_fsk, &det_fsk);
        }
    }

    if (n_psk < 64 && n_fsk < 64) {
        rep->s2_valid = false;
        rep->s2_baud_hz = baud_hz;
        rep->s2_bits_n = 0;
        rep->s2_frame_lag = 0;
        rep->s2_frame_corr = 0.0f;
        snprintf(rep->s2_proto, sizeof(rep->s2_proto), "No periodic frame");
        memset(rep->s2_acf, 0, sizeof(rep->s2_acf));
        return;
    }

    if (want_psk) {
        acf_win = acf_psk; best_L = lag_psk; best_r = r_psk; detected = det_psk; bits_n = n_psk;
    } else if (want_fsk) {
        acf_win = acf_fsk; best_L = lag_fsk; best_r = r_fsk; detected = det_fsk; bits_n = n_fsk;
    } else if (r_fsk > r_psk) {
        acf_win = acf_fsk; best_L = lag_fsk; best_r = r_fsk; detected = det_fsk; bits_n = n_fsk;
    } else {
        acf_win = acf_psk; best_L = lag_psk; best_r = r_psk; detected = det_psk; bits_n = n_psk;
    }

    rep->s2_valid      = true;
    rep->s2_baud_hz    = baud_hz;
    rep->s2_bits_n     = bits_n;
    rep->s2_frame_lag  = detected ? best_L : 0;
    rep->s2_frame_corr = clampf(best_r, 0.0f, 1.0f);
    label_s2_proto(rep->s2_proto, baud_hz, best_L, best_r, detected);

    for (int i = 0; i < SIGLAB_ACF_PTS; i++) {
        int L0 = 4 + 2 * i;
        int L1 = L0 + 1;
        float v = fmaxf(acf_win[L0], acf_win[L1]);
        rep->s2_acf[i] = clampf(v, 0.0f, 1.0f);
    }
}

/* ============================================================================
 * On-demand 2D Cyclostationary SCF (FAM) Deep Scan heatmap (48 x 64)
 * ============================================================================ */
static void compute_fam_scf(const float *sr, const float *si, int n,
                            bool high_rate, siglab_comint_rep_t *rep) {
    double t0 = now_ms();

    int   Np     = high_rate ? 32 : 64;     /* channelizer FFT length */
    int   hop    = high_rate ? 2  : 16;     /* decimation factor L */
    int   P      = 256;                     /* smoothing FFT length over blocks */
    int   max_dk = high_rate ? 9  : 2;      /* max |k1 - k2| covering target alpha span */
    float a_min  = high_rate ? 100.0f : 2.0f;
    float a_max  = high_rate ? 2500.0f : 250.0f;
    float f_half = COMINT_FS * 0.25f;       /* display ±2756.25 Hz across 64 cols */

    float fs_sub = COMINT_FS / (float)hop;
    float df     = COMINT_FS / (float)Np;
    float da     = fs_sub / (float)P;
    int   seg_len = (P - 1) * hop + Np;

    if (n < 512) {
        rep->scf_valid = false;
        rep->scf_running = false;
        rep->scf_high_rate = high_rate;
        memset(rep->scf_map, 0, sizeof(rep->scf_map));
        rep->scf_ms = (float)(now_ms() - t0);
        return;
    }

    float win[64];
    for (int i = 0; i < Np; i++) {
        win[i] = 0.5f * (1.0f - cosf(2.0f * (float)M_PI * (float)i / (float)(Np - 1)));
    }

    /* Up to 3 (low-rate) or 4 (high-rate) non-overlapping segments averaged incoherently */
    int max_segs = high_rate ? 4 : 3;
    int seg_starts[4];
    int n_segs = 0;
    if (n <= seg_len) {
        seg_starts[0] = 0;
        n_segs = 1;
    } else {
        int avail = n - seg_len;
        if (max_segs == 1) {
            seg_starts[0] = avail;
            n_segs = 1;
        } else {
            for (int s = 0; s < max_segs; s++) {
                int st = (s * avail) / (max_segs - 1);
                if (n_segs == 0 || st != seg_starts[n_segs - 1]) {
                    seg_starts[n_segs++] = st;
                }
            }
        }
    }

    static float chan_re[256][64];
    static float chan_im[256][64];
    static float scf_acc[SIGLAB_SCF_ABINS][SIGLAB_SCF_FBINS];
    static float scf_seg[SIGLAB_SCF_ABINS][SIGLAB_SCF_FBINS];
    memset(scf_acc, 0, sizeof(scf_acc));

    float fbuf_r[64];
    float fbuf_i[64];
    float prod_r[256];
    float prod_i[256];

    /* Half-window passband cutoff in fine-alpha bins */
    int q_lim = (P * hop) / (2 * Np);
    if (q_lim < 1) q_lim = 1;
    if (q_lim > P / 2) q_lim = P / 2;

    for (int s = 0; s < n_segs; s++) {
        int base = seg_starts[s];
        memset(scf_seg, 0, sizeof(scf_seg));

        /* Step 1: Channelize & complex-demodulate */
        for (int p = 0; p < P; p++) {
            int pos = base + p * hop;
            for (int i = 0; i < Np; i++) {
                int idx = pos + i;
                if (idx < n) {
                    fbuf_r[i] = sr[idx] * win[i];
                    fbuf_i[i] = si[idx] * win[i];
                } else {
                    fbuf_r[i] = 0.0f;
                    fbuf_i[i] = 0.0f;
                }
            }
            fft_radix2(fbuf_r, fbuf_i, Np);
            for (int k = 0; k < Np; k++) {
                /* Downconvert channel k to DC: exp(-j * 2*pi*k*p*hop / Np) */
                float ang = -2.0f * (float)M_PI * (float)((k * p * hop) & (Np - 1)) / (float)Np;
                float cr = cosf(ang);
                float ci = sinf(ang);
                chan_re[p][k] = fbuf_r[k] * cr - fbuf_i[k] * ci;
                chan_im[p][k] = fbuf_r[k] * ci + fbuf_i[k] * cr;
            }
        }

        /* Step 2: Cross-channel correlation + P-point FFT over p */
        for (int s1 = -Np / 2; s1 < Np / 2; s1++) {
            int k1 = (s1 + Np) & (Np - 1);
            float f1 = (float)s1 * df;
            for (int dk = 0; dk <= max_dk; dk++) {
                int s2 = s1 - dk;
                if (s2 < -Np / 2) continue;
                int k2 = (s2 + Np) & (Np - 1);
                float f2 = (float)s2 * df;
                float f_mid = 0.5f * (f1 + f2);
                if (f_mid < -f_half || f_mid > f_half) continue;

                int f_col = (int)lrintf((f_mid + f_half) * (float)(SIGLAB_SCF_FBINS - 1) / (2.0f * f_half));
                if (f_col < 0) f_col = 0;
                if (f_col >= SIGLAB_SCF_FBINS) f_col = SIGLAB_SCF_FBINS - 1;

                float a_coarse = f1 - f2;
                if (a_coarse - (float)q_lim * da > a_max) continue;

                for (int p = 0; p < P; p++) {
                    float xr = chan_re[p][k1];
                    float xi = chan_im[p][k1];
                    float yr = chan_re[p][k2];
                    float yi = chan_im[p][k2];
                    prod_r[p] = xr * yr + xi * yi;
                    prod_i[p] = xi * yr - xr * yi;
                }
                fft_radix2(prod_r, prod_i, P);

                for (int q = -q_lim; q <= q_lim; q++) {
                    float alpha = a_coarse + (float)q * da;
                    if (alpha < 0.0f || alpha > a_max) continue;
                    int qi = (q + P) & (P - 1);
                    float mag = sqrtf(prod_r[qi] * prod_r[qi] + prod_i[qi] * prod_i[qi]);
                    int a_row = (int)lrintf(alpha * (float)(SIGLAB_SCF_ABINS - 1) / a_max);
                    if (a_row < 0) a_row = 0;
                    if (a_row >= SIGLAB_SCF_ABINS) a_row = SIGLAB_SCF_ABINS - 1;
                    if (mag > scf_seg[a_row][f_col]) scf_seg[a_row][f_col] = mag;
                }
            }
        }

        for (int a = 0; a < SIGLAB_SCF_ABINS; a++) {
            for (int f = 0; f < SIGLAB_SCF_FBINS; f++) {
                scf_acc[a][f] += scf_seg[a][f];
            }
        }
    }

    float inv_segs = 1.0f / (float)n_segs;
    float scf_db[SIGLAB_SCF_ABINS][SIGLAB_SCF_FBINS];
    float vals[SIGLAB_SCF_ABINS * SIGLAB_SCF_FBINS];
    int   n_vals = 0;

    int   pk_a_row = 0;
    int   pk_f_col = 0;
    float max_db   = -1e30f;

    for (int a = 0; a < SIGLAB_SCF_ABINS; a++) {
        float alpha_hz = (float)a * a_max / (float)(SIGLAB_SCF_ABINS - 1);
        bool  skip_dc  = (alpha_hz < a_min);
        for (int f = 0; f < SIGLAB_SCF_FBINS; f++) {
            float mag = scf_acc[a][f] * inv_segs;
            float db  = 20.0f * log10f(mag + 1e-12f);
            scf_db[a][f] = db;
            if (!skip_dc && mag > 0.0f) {
                vals[n_vals++] = db;
                if (db > max_db) {
                    max_db   = db;
                    pk_a_row = a;
                    pk_f_col = f;
                }
            }
        }
    }

    float med_db = (n_vals > 0) ? quickselect_f(vals, 0, n_vals - 1, n_vals / 2) : -120.0f;
    if (max_db < med_db) max_db = med_db;
    float snr_db = max_db - med_db;
    if (snr_db < 0.0f || !isfinite(snr_db)) snr_db = 0.0f;

    float lo = med_db;
    float hi = fmaxf(med_db + 12.0f, max_db);
    float inv_rng = 255.0f / (hi - lo);

    for (int a = 0; a < SIGLAB_SCF_ABINS; a++) {
        for (int f = 0; f < SIGLAB_SCF_FBINS; f++) {
            float v = (scf_db[a][f] - lo) * inv_rng;
            rep->scf_map[a][f] = (uint8_t)lrintf(clampf(v, 0.0f, 255.0f));
        }
    }

    rep->scf_running     = false;
    rep->scf_valid       = true;
    rep->scf_high_rate   = high_rate;
    rep->scf_peak_f_hz   = -f_half + (float)pk_f_col * (2.0f * f_half) / (float)(SIGLAB_SCF_FBINS - 1);
    rep->scf_peak_a_hz   = (float)pk_a_row * a_max / (float)(SIGLAB_SCF_ABINS - 1);
    rep->scf_peak_snr_db = snr_db;
    rep->scf_ms          = (float)(now_ms() - t0);
}

/* ============================================================================
 * On-radio 5 s IQ + JSON metadata capture
 * ============================================================================ */
static void save_iq_capture_locked(const comint_meta_t *meta, siglab_comint_rep_t *rep) {
    int n_cap = 0;
    copy_latest_hist(COMINT_CAP_MAX, g_work_re, g_work_im, &n_cap);
    if (n_cap <= 0) {
        snprintf(rep->cap_status, sizeof(rep->cap_status), "No IQ samples buffered");
        return;
    }

    time_t now = time(NULL);
    struct tm tmv;
    gmtime_r(&now, &tmv);
    char ts_str[24];
    strftime(ts_str, sizeof(ts_str), "%Y%m%d_%H%M%S", &tmv);

    unsigned int freq_khz = meta->center_rf_hz / 1000u;
    char fname_cf32[64];
    char fname_json[64];
    snprintf(fname_cf32, sizeof(fname_cf32), "siglab_%s_%ukHz.cf32", ts_str, freq_khz);
    snprintf(fname_json, sizeof(fname_json), "siglab_%s_%ukHz.json", ts_str, freq_khz);

    const char *dirs[2] = { COMINT_CAP_DIR_PRI, COMINT_CAP_DIR_FB };
    const char *used_dir = NULL;
    FILE *fp = NULL;
    char path_cf32[160];

    for (int i = 0; i < 2; i++) {
        (void)mkdir(dirs[i], 0755);
        snprintf(path_cf32, sizeof(path_cf32), "%s/%s", dirs[i], fname_cf32);
        fp = fopen(path_cf32, "wb");
        if (fp) {
            used_dir = dirs[i];
            break;
        }
    }

    if (!fp || !used_dir) {
        snprintf(rep->cap_status, sizeof(rep->cap_status), "Save failed: %s", strerror(errno));
        return;
    }

    /* Write interleaved float32 (re, im) */
    float pair_buf[512];
    int written = 0;
    while (written < n_cap) {
        int chunk = n_cap - written;
        if (chunk > 256) chunk = 256;
        for (int i = 0; i < chunk; i++) {
            pair_buf[2 * i]     = g_work_re[written + i];
            pair_buf[2 * i + 1] = g_work_im[written + i];
        }
        if (fwrite(pair_buf, sizeof(float) * 2u, (size_t)chunk, fp) != (size_t)chunk) {
            fclose(fp);
            snprintf(rep->cap_status, sizeof(rep->cap_status), "Write error on cf32");
            return;
        }
        written += chunk;
    }
    fclose(fp);

    float dur_s = (float)n_cap / COMINT_FS;

    char path_json[160];
    snprintf(path_json, sizeof(path_json), "%s/%s", used_dir, fname_json);
    FILE *jf = fopen(path_json, "w");
    if (jf) {
        fprintf(jf,
                "{\n"
                "  \"file\": \"%s\",\n"
                "  \"format\": \"cf32\",\n"
                "  \"sample_rate_hz\": 11025,\n"
                "  \"samples\": %d,\n"
                "  \"duration_s\": %.3f,\n"
                "  \"timestamp_utc\": \"%s\",\n"
                "  \"center_rf_hz\": %u,\n"
                "  \"radio_mode\": %d,\n"
                "  \"centroid_hz\": %.2f,\n"
                "  \"obw_hz\": %.2f,\n"
                "  \"stage1_mod\": %d,\n"
                "  \"stage1_name\": \"%s\",\n"
                "  \"burst_count\": %u,\n"
                "  \"burst_dur_ms\": %.1f,\n"
                "  \"burst_snr_db\": %.2f,\n"
                "  \"cma_evm_pct\": %.2f,\n"
                "  \"cma_gain_db\": %.2f,\n"
                "  \"s2_baud_hz\": %.2f,\n"
                "  \"s2_frame_lag\": %d,\n"
                "  \"s2_frame_corr\": %.3f,\n"
                "  \"s2_proto\": \"%s\",\n"
                "  \"cnn_valid\": %s,\n"
                "  \"cnn_top_mod\": %d,\n"
                "  \"cnn_conf_pct\": %d,\n"
                "  \"scf_peak_f_hz\": %.2f,\n"
                "  \"scf_peak_a_hz\": %.2f,\n"
                "  \"scf_peak_snr_db\": %.2f\n"
                "}\n",
                fname_cf32, n_cap, dur_s, ts_str,
                meta->center_rf_hz, meta->radio_mode,
                meta->centroid_hz, meta->obw_hz,
                (int)meta->stage1_mod, comint_mod_name(meta->stage1_mod),
                rep->burst_count, rep->burst_dur_ms, rep->burst_snr_db,
                rep->cma_evm_pct, rep->cma_gain_db,
                rep->s2_baud_hz, rep->s2_frame_lag, rep->s2_frame_corr, rep->s2_proto,
                rep->cnn_valid ? "true" : "false",
                (int)rep->cnn_top_mod, rep->cnn_conf_pct,
                rep->scf_peak_f_hz, rep->scf_peak_a_hz, rep->scf_peak_snr_db);
        fclose(jf);
    }

    snprintf(rep->cap_status, sizeof(rep->cap_status), "Saved %.1fs (%ukHz.cf32)", dur_s, freq_khz);
}

/* ============================================================================
 * Core analysis pass (runs under g_proc_lock)
 * ============================================================================ */
static void run_analysis_locked(bool run_cnn) {
    drain_ring_locked();
    ensure_cnn_init_locked();

    comint_meta_t meta = read_meta();
    siglab_comint_rep_t next;
    pthread_mutex_lock(&g_rep_lock);
    next = g_rep;
    pthread_mutex_unlock(&g_rep_lock);

    next.burst_active = g_burst_active;
    next.burst_held   = g_burst_held;
    next.burst_dur_ms = g_burst_dur_ms;
    next.burst_snr_db = g_burst_snr_db;
    next.burst_count  = g_burst_count;

    /* Select analysis slice for CMA + Stage-2 */
    const float *src_re = NULL;
    const float *src_im = NULL;
    int src_n = 0;

    if (g_burst_active && g_cur_len >= 1024) {
        src_re = g_cur_re;
        src_im = g_cur_im;
        src_n  = g_cur_len;
        if (src_n > COMINT_DEMOD_MAX) {
            src_re += src_n - COMINT_DEMOD_MAX;
            src_im += src_n - COMINT_DEMOD_MAX;
            src_n   = COMINT_DEMOD_MAX;
        }
    } else if (g_burst_held && g_snap_len >= 1024) {
        src_re = g_snap_re;
        src_im = g_snap_im;
        src_n  = g_snap_len;
        if (src_n > COMINT_DEMOD_MAX) {
            src_re += src_n - COMINT_DEMOD_MAX;
            src_im += src_n - COMINT_DEMOD_MAX;
            src_n   = COMINT_DEMOD_MAX;
        }
    } else if (g_hist_count >= 1024) {
        copy_latest_hist(COMINT_DEMOD_MAX, g_work_re, g_work_im, &src_n);
        src_re = g_work_re;
        src_im = g_work_im;
    }

    bool sig_present = false;
    if (src_n >= 512) {
        double psum = 0.0;
        for (int i = 0; i < src_n; i++) {
            psum += (double)src_re[i] * src_re[i] + (double)src_im[i] * src_im[i];
        }
        sig_present = (sqrt(psum / (double)src_n) > 1e-5);
    }

    next.subchan_fc_hz  = meta.centroid_hz;
    next.subchan_bw_hz  = meta.obw_hz;
    next.subchan_locked = (sig_present && meta.obw_hz > 20.0f && meta.obw_hz < 2800.0f);

    if (sig_present && src_n >= 512) {
        float baud_hz = select_baud_rate(src_re, src_im, src_n, &meta);

        int cma_n = 0;
        float cma_step = 1.0f;
        bool cma_ok = run_blind_cma(src_re, src_im, src_n, baud_hz, meta.obw_hz,
                                    &next, &cma_n, &cma_step);

        bool use_cma_for_s2 = cma_ok && cma_n >= 256 &&
                              (meta.stage1_mod == SIGLAB_MOD_BPSK ||
                               meta.stage1_mod == SIGLAB_MOD_QPSK ||
                               meta.stage1_mod == SIGLAB_MOD_SERIAL_PSK) &&
                              next.cma_gain_db > 0.25f;
        if (use_cma_for_s2) {
            int off = COMINT_CMA_TAPS - 1;
            run_stage2_demod(g_cma_out_re + off, g_cma_out_im + off, cma_n - off,
                             COMINT_FS / cma_step, baud_hz, meta.stage1_mod, &next);
        } else {
            run_stage2_demod(src_re, src_im, src_n,
                             COMINT_FS, baud_hz, meta.stage1_mod, &next);
        }
    }

    if (run_cnn && g_cnn_ready && g_hist_count >= 512) {
        int cnn_n = 0;
        copy_latest_hist(SIGLAB_CNN_SAMPLES, g_work_re, g_work_im, &cnn_n);
        if (cnn_n >= 512) {
            uint8_t tile[SIGLAB_STFT_T][SIGLAB_STFT_F];
            float probs[SIGLAB_CNN_CLASSES];
            double t0 = now_ms();
            siglab_cnn_build_stft(g_work_re, g_work_im, cnn_n, tile);
            bool ok = siglab_cnn_infer(tile, probs, NULL);
            double dt = now_ms() - t0;
            if (ok) {
                int best_c = 0;
                float best_p = probs[0];
                for (int c = 1; c < SIGLAB_CNN_CLASSES; c++) {
                    if (probs[c] > best_p) {
                        best_p = probs[c];
                        best_c = c;
                    }
                }
                next.cnn_valid      = true;
                next.cnn_loaded_ext = g_cnn_ext;
                next.cnn_top_mod    = (siglab_mod_t)best_c;
                next.cnn_conf_pct   = (int)lrintf(clampf(best_p * 100.0f, 0.0f, 100.0f));
                next.cnn_ms         = (float)dt;
                memcpy(next.cnn_probs, probs, sizeof(probs));
            }
        }
    } else if (!g_cnn_ready) {
        next.cnn_valid      = false;
        next.cnn_loaded_ext = false;
    }

    pthread_mutex_lock(&g_rep_lock);
    /* Preserve concurrent flags set by GUI threads */
    bool scf_run_keep = g_rep.scf_running;
    g_rep = next;
    g_rep.scf_running = scf_run_keep;
    pthread_mutex_unlock(&g_rep_lock);
}

static void run_scf_locked(bool high_rate) {
    drain_ring_locked();

    int n = 0;
    const float *sr = g_work_re;
    const float *si = g_work_im;
    if (g_hist_count >= 1024) {
        copy_latest_hist(COMINT_SCF_MAX, g_work_re, g_work_im, &n);
    } else if (g_burst_held && g_snap_len >= 512) {
        sr = g_snap_re;
        si = g_snap_im;
        n  = g_snap_len;
    }

    siglab_comint_rep_t tmp;
    pthread_mutex_lock(&g_rep_lock);
    tmp = g_rep;
    pthread_mutex_unlock(&g_rep_lock);

    compute_fam_scf(sr, si, n, high_rate, &tmp);

    pthread_mutex_lock(&g_rep_lock);
    g_rep.scf_running     = false;
    g_rep.scf_valid       = tmp.scf_valid;
    g_rep.scf_high_rate   = tmp.scf_high_rate;
    g_rep.scf_peak_f_hz   = tmp.scf_peak_f_hz;
    g_rep.scf_peak_a_hz   = tmp.scf_peak_a_hz;
    g_rep.scf_peak_snr_db = tmp.scf_peak_snr_db;
    g_rep.scf_ms          = tmp.scf_ms;
    memcpy(g_rep.scf_map, tmp.scf_map, sizeof(g_rep.scf_map));
    pthread_mutex_unlock(&g_rep_lock);
}

/* ============================================================================
 * Worker pthread (Core 2-3 pinned, low priority)
 * ============================================================================ */
static void *comint_worker_main(void *arg) {
    (void)arg;

#ifdef __linux__
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(2, &cpuset);
    CPU_SET(3, &cpuset);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(cpuset), &cpuset);
    (void)pthread_setname_np(pthread_self(), "siglab_comint");
    struct sched_param sp;
    memset(&sp, 0, sizeof(sp));
    (void)pthread_setschedparam(pthread_self(), SCHED_BATCH, &sp);
#endif

    uint32_t tick = 0;

    for (;;) {
        bool do_stop = false;
        bool do_scf  = false;
        bool scf_hi  = false;
        bool do_cap  = false;

        pthread_mutex_lock(&g_ctrl_lock);
        if (!g_stop_req && !g_scf_req && !g_cap_req) {
            struct timespec ts;
            clock_gettime(CLOCK_MONOTONIC, &ts);
            ts.tv_nsec += (long)COMINT_TICK_MS * 1000000L;
            if (ts.tv_nsec >= 1000000000L) {
                ts.tv_sec += 1;
                ts.tv_nsec -= 1000000000L;
            }
            (void)pthread_cond_timedwait(&g_cond, &g_ctrl_lock, &ts);
        }
        do_stop = g_stop_req;
        if (g_scf_req) {
            do_scf = true;
            scf_hi = g_scf_high;
            g_scf_req = false;
        }
        if (g_cap_req) {
            do_cap = true;
            g_cap_req = false;
        }
        pthread_mutex_unlock(&g_ctrl_lock);

        if (do_stop) break;

        pthread_mutex_lock(&g_proc_lock);
        if (do_cap) {
            drain_ring_locked();
            comint_meta_t meta = read_meta();
            siglab_comint_rep_t snap;
            pthread_mutex_lock(&g_rep_lock);
            snap = g_rep;
            pthread_mutex_unlock(&g_rep_lock);

            save_iq_capture_locked(&meta, &snap);

            pthread_mutex_lock(&g_rep_lock);
            memcpy(g_rep.cap_status, snap.cap_status, sizeof(g_rep.cap_status));
            pthread_mutex_unlock(&g_rep_lock);
        }
        if (do_scf) {
            run_scf_locked(scf_hi);
        } else {
            tick++;
            bool run_cnn = ((tick & 1u) == 0u) &&
                           (g_burst_active || g_burst_held || g_hist_count >= 2048);
            run_analysis_locked(run_cnn);
        }
        pthread_mutex_unlock(&g_proc_lock);
    }

    return NULL;
}

/* ============================================================================
 * Public API
 * ============================================================================ */
void siglab_comint_start(void) {
    pthread_once(&g_cond_once, init_cond_once);

    pthread_mutex_lock(&g_proc_lock);
    ensure_cnn_init_locked();
    pthread_mutex_unlock(&g_proc_lock);

    pthread_mutex_lock(&g_ctrl_lock);
    if (g_running) {
        pthread_mutex_unlock(&g_ctrl_lock);
        return;
    }
    g_stop_req = false;
    g_scf_req  = false;
    g_cap_req  = false;
    if (pthread_create(&g_worker, NULL, comint_worker_main, NULL) == 0) {
        g_running = true;
    }
    pthread_mutex_unlock(&g_ctrl_lock);
}

void siglab_comint_stop(void) {
    pthread_once(&g_cond_once, init_cond_once);

    pthread_mutex_lock(&g_ctrl_lock);
    if (!g_running) {
        pthread_mutex_unlock(&g_ctrl_lock);
        return;
    }
    g_stop_req = true;
    pthread_cond_signal(&g_cond);
    pthread_t th = g_worker;
    g_running = false;
    pthread_mutex_unlock(&g_ctrl_lock);

    pthread_join(th, NULL);
}

void siglab_comint_reset(void) {
    pthread_once(&g_cond_once, init_cond_once);

    pthread_mutex_lock(&g_ctrl_lock);
    bool running = g_running;
    pthread_mutex_unlock(&g_ctrl_lock);

    if (!running) {
        pthread_mutex_lock(&g_proc_lock);
        uint32_t w = atomic_load_explicit(&g_ring_w, memory_order_acquire);
        atomic_store_explicit(&g_ring_r, w, memory_order_release);
        reset_worker_state_locked();
        pthread_mutex_unlock(&g_proc_lock);
    } else {
        uint32_t w = atomic_load_explicit(&g_ring_w, memory_order_acquire);
        atomic_store_explicit(&g_reset_mark_w, w, memory_order_relaxed);
        atomic_store_explicit(&g_reset_pending, true, memory_order_release);
    }

    pthread_mutex_lock(&g_rep_lock);
    bool loaded_ext = g_cnn_ext;
    memset(&g_rep, 0, sizeof(g_rep));
    g_rep.cnn_loaded_ext = loaded_ext;
    pthread_mutex_unlock(&g_rep_lock);
}

void siglab_comint_push_bb(const float *re, const float *im, int n,
                           float centroid_hz, float obw_hz, float cyc_rate_hz,
                           float cyc_snr_db, float hcyc_rate_hz, float hcyc_snr_db,
                           siglab_mod_t stage1_mod, uint32_t center_rf_hz, int radio_mode) {
    if (!re || !im || n <= 0) return;

    atomic_store_explicit(&g_meta_centroid_hz,  centroid_hz,       memory_order_relaxed);
    atomic_store_explicit(&g_meta_obw_hz,       obw_hz,            memory_order_relaxed);
    atomic_store_explicit(&g_meta_cyc_rate_hz,  cyc_rate_hz,       memory_order_relaxed);
    atomic_store_explicit(&g_meta_cyc_snr_db,   cyc_snr_db,        memory_order_relaxed);
    atomic_store_explicit(&g_meta_hcyc_rate_hz, hcyc_rate_hz,      memory_order_relaxed);
    atomic_store_explicit(&g_meta_hcyc_snr_db,  hcyc_snr_db,       memory_order_relaxed);
    atomic_store_explicit(&g_meta_stage1_mod,   (int)stage1_mod,   memory_order_relaxed);
    atomic_store_explicit(&g_meta_center_rf_hz, center_rf_hz,      memory_order_relaxed);
    atomic_store_explicit(&g_meta_radio_mode,   radio_mode,        memory_order_relaxed);

    uint32_t w = atomic_load_explicit(&g_ring_w, memory_order_relaxed);
    uint32_t r = atomic_load_explicit(&g_ring_r, memory_order_acquire);
    uint32_t used = w - r;
    if (used >= COMINT_RING_N - 1u) return;

    uint32_t space = (COMINT_RING_N - 1u) - used;
    uint32_t cnt = (uint32_t)n;
    int src_off = 0;
    if (cnt > space) {
        /* Keep newest samples if ring is nearly full */
        src_off = (int)(cnt - space);
        cnt = space;
    }

    for (uint32_t i = 0; i < cnt; i++) {
        uint32_t wi = (w + i) & COMINT_RING_MASK;
        g_ring_re[wi] = re[src_off + (int)i];
        g_ring_im[wi] = im[src_off + (int)i];
    }

    atomic_store_explicit(&g_ring_w, w + cnt, memory_order_release);
}

void siglab_comint_get_report(siglab_comint_rep_t *out) {
    if (!out) return;
    pthread_mutex_lock(&g_rep_lock);
    *out = g_rep;
    pthread_mutex_unlock(&g_rep_lock);
}

void siglab_comint_trigger_scf(bool high_rate) {
    pthread_once(&g_cond_once, init_cond_once);

    pthread_mutex_lock(&g_rep_lock);
    g_rep.scf_running   = true;
    g_rep.scf_high_rate = high_rate;
    pthread_mutex_unlock(&g_rep_lock);

    pthread_mutex_lock(&g_ctrl_lock);
    g_scf_req  = true;
    g_scf_high = high_rate;
    pthread_cond_signal(&g_cond);
    pthread_mutex_unlock(&g_ctrl_lock);
}

void siglab_comint_request_capture(void) {
    pthread_once(&g_cond_once, init_cond_once);

    pthread_mutex_lock(&g_ctrl_lock);
    g_cap_req = true;
    pthread_cond_signal(&g_cond);
    pthread_mutex_unlock(&g_ctrl_lock);
}

void siglab_comint_run_sync(siglab_comint_rep_t *out) {
    pthread_mutex_lock(&g_proc_lock);
    run_analysis_locked(true);
    pthread_mutex_unlock(&g_proc_lock);

    if (out) {
        siglab_comint_get_report(out);
    }
}

void siglab_comint_run_scf_sync(bool high_rate, siglab_comint_rep_t *out) {
    pthread_mutex_lock(&g_proc_lock);
    run_scf_locked(high_rate);
    pthread_mutex_unlock(&g_proc_lock);

    if (out) {
        siglab_comint_get_report(out);
    }
}
