/*
 *  SPDX-License-Identifier: LGPL-2.1-or-later
 *
 *  OpenX6X00 Turbo - RFI Hunter DSP Engine
 *  Submarine DEMON/Lofargram (0.67 Hz/bin) + Draggable Harmonic Comb + ITU-R SM.1753 APD
 */

#include "rfihunt_dsp.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef HAVE_FFTW3F
#include <fftw3.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define AUD_FS         11025.0f
#define DEMON_DECIM    8          /* 11025 / 8 = 1378.125 Hz -> Nyquist 689 Hz */
#define DEMON_FS       (AUD_FS / (float)DEMON_DECIM)
#define DEMON_NFFT     2048       /* 0.6729 Hz/bin */
#define DEMON_HOP      128        /* ~10.8 Lofargram rows/sec */
#define HILB_TAPS      31
#define RF_NFFT_MAX    1024

static atomic_bool  g_active    = false;
static atomic_bool  g_hold      = false;
static atomic_bool  g_demon_500 = false; /* false = 0..250 Hz, true = 0..500 Hz */
static atomic_bool  g_clear_req = false;
static atomic_bool  g_auto_comb = false;

static pthread_mutex_t g_ctrl_mux = PTHREAD_MUTEX_INITIALIZER;
static float           g_comb_step_hz   = 10000.0f;
static float           g_comb_anchor_hz = 0.0f;

static pthread_mutex_t g_rep_mux = PTHREAD_MUTEX_INITIALIZER;
static rfi_report_t    g_rep;

/* Lofargram ring (newest row at top when copied) */
static pthread_mutex_t g_lofar_mux = PTHREAD_MUTEX_INITIALIZER;
static uint8_t         g_lofar_buf[RFI_LOFAR_ROWS][RFI_DEMON_BINS];
static int             g_lofar_head = 0;

/* Audio DEMON state (audio thread) */
static float g_hilb_c[HILB_TAPS];
static float g_hilb_d[HILB_TAPS];
static int   g_hilb_pos = 0;
static float g_decim_acc = 0.0f;
static int   g_decim_cnt = 0;
static float g_demon_ring[DEMON_NFFT];
static int   g_demon_pos = 0;
static int   g_demon_filled = 0;
static int   g_demon_since = 0;
static float g_demon_dc = 0.0f;
static float g_demon_win[DEMON_NFFT];
static float g_demon_psd[DEMON_NFFT / 2];
static bool  g_demon_init = false;

#ifdef HAVE_FFTW3F
static float         *g_demon_in   = NULL;
static fftwf_complex *g_demon_out  = NULL;
static fftwf_plan     g_demon_plan = NULL;
#endif
static bool g_plans_ready = false;

static pthread_mutex_t g_demon_mux = PTHREAD_MUTEX_INITIALIZER;
static struct {
    bool     valid;
    float    max_hz;
    float    peak_hz;
    float    peak_snr_db;
    int      harm_count;
    float    hum_60, hum_120, hum_180, hum_50, hum_100;
    float    demon_db[RFI_DEMON_BINS];
    uint32_t lofar_seq;
} g_demon;

/* IQ APD state (IQ thread) */
static float g_apd_hist[RFI_APD_BINS]; /* exponentially decayed exceedance counts */
static float g_apd_total = 0.0f;
static float g_iq_rms_ema = 0.0f;
static float g_iq_avg_ema = 0.0f;
static bool  g_apd_init   = false;
static struct {
    bool  valid;
    float vd_db;
    float crest_db;
    float excess_01_db;
    float prob[RFI_APD_BINS];
} g_apd;

/* Wideband RF state (IQ thread) */
static float    g_rf_ema[RF_NFFT_MAX];
static float    g_rf_hold[RF_NFFT_MAX];
static bool     g_rf_init = false;
static uint32_t g_rf_last_center = 0;
static uint32_t g_rf_last_span   = 0;

/* ---- Helpers ---- */

static float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static int cmp_float_asc(const void *a, const void *b) {
    float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

static void init_plans(void) {
    if (g_plans_ready) return;
    int half = HILB_TAPS / 2;
    for (int i = 0; i < HILB_TAPS; i++) {
        int k = i - half;
        if (k != 0 && (k & 1)) {
            float w = 0.54f - 0.46f * cosf(2.0f * (float)M_PI * (float)i / (float)(HILB_TAPS - 1));
            g_hilb_c[i] = w * (2.0f / ((float)M_PI * (float)k));
        } else {
            g_hilb_c[i] = 0.0f;
        }
    }
    for (int i = 0; i < DEMON_NFFT; i++) {
        g_demon_win[i] = 0.5f * (1.0f - cosf(2.0f * (float)M_PI * (float)i / (float)(DEMON_NFFT - 1)));
    }
#ifdef HAVE_FFTW3F
    g_demon_in   = fftwf_alloc_real(DEMON_NFFT);
    g_demon_out  = fftwf_alloc_complex(DEMON_NFFT / 2 + 1);
    if (g_demon_in && g_demon_out)
        g_demon_plan = fftwf_plan_dft_r2c_1d(DEMON_NFFT, g_demon_in, g_demon_out, FFTW_ESTIMATE);
#endif
    g_plans_ready = true;
}

static void reset_all(void) {
    memset(g_hilb_d, 0, sizeof(g_hilb_d));
    g_hilb_pos = 0;
    g_decim_acc = 0.0f;
    g_decim_cnt = 0;
    memset(g_demon_ring, 0, sizeof(g_demon_ring));
    g_demon_pos = 0;
    g_demon_filled = 0;
    g_demon_since = 0;
    g_demon_dc = 0.0f;
    g_demon_init = false;

    memset(g_apd_hist, 0, sizeof(g_apd_hist));
    g_apd_total = 0.0f;
    g_iq_rms_ema = 0.0f;
    g_iq_avg_ema = 0.0f;
    g_apd_init = false;
    memset(&g_apd, 0, sizeof(g_apd));

    g_rf_init = false;
    g_rf_last_center = 0;
    g_rf_last_span = 0;

    pthread_mutex_lock(&g_lofar_mux);
    memset(g_lofar_buf, 0, sizeof(g_lofar_buf));
    g_lofar_head = 0;
    pthread_mutex_unlock(&g_lofar_mux);

    pthread_mutex_lock(&g_demon_mux);
    memset(&g_demon, 0, sizeof(g_demon));
    pthread_mutex_unlock(&g_demon_mux);

    pthread_mutex_lock(&g_rep_mux);
    memset(&g_rep, 0, sizeof(g_rep));
    g_rep.demon_max_hz = atomic_load_explicit(&g_demon_500, memory_order_relaxed) ? 500.0f : 250.0f;
    pthread_mutex_unlock(&g_rep_mux);
}

/* ---- Lifecycle & controls ---- */

void rfihunt_open(void) {
    init_plans();
    reset_all();
    atomic_store_explicit(&g_hold, false, memory_order_relaxed);
    atomic_store_explicit(&g_clear_req, false, memory_order_relaxed);
    atomic_store_explicit(&g_auto_comb, false, memory_order_relaxed);
    atomic_store_explicit(&g_active, true, memory_order_release);
}

void rfihunt_close(void) {
    atomic_store_explicit(&g_active, false, memory_order_release);
}

bool rfihunt_is_active(void) {
    return atomic_load_explicit(&g_active, memory_order_relaxed);
}

void rfihunt_set_comb_step(float step_hz) {
    step_hz = clampf(step_hz, 1000.0f, 40000.0f);
    pthread_mutex_lock(&g_ctrl_mux);
    g_comb_step_hz = step_hz;
    pthread_mutex_unlock(&g_ctrl_mux);
}

float rfihunt_get_comb_step(void) {
    pthread_mutex_lock(&g_ctrl_mux);
    float v = g_comb_step_hz;
    pthread_mutex_unlock(&g_ctrl_mux);
    return v;
}

void rfihunt_set_comb_anchor(float anchor_hz) {
    anchor_hz = clampf(anchor_hz, -45000.0f, 45000.0f);
    pthread_mutex_lock(&g_ctrl_mux);
    g_comb_anchor_hz = anchor_hz;
    pthread_mutex_unlock(&g_ctrl_mux);
}

float rfihunt_get_comb_anchor(void) {
    pthread_mutex_lock(&g_ctrl_mux);
    float v = g_comb_anchor_hz;
    pthread_mutex_unlock(&g_ctrl_mux);
    return v;
}

void rfihunt_auto_comb(void) {
    atomic_store_explicit(&g_auto_comb, true, memory_order_relaxed);
}

void rfihunt_set_demon_500(bool wide_500) {
    atomic_store_explicit(&g_demon_500, wide_500, memory_order_relaxed);
    /* Clear Lofargram so x-axis scale stays consistent across rows */
    pthread_mutex_lock(&g_lofar_mux);
    memset(g_lofar_buf, 0, sizeof(g_lofar_buf));
    g_lofar_head = 0;
    pthread_mutex_unlock(&g_lofar_mux);
}

bool rfihunt_get_demon_500(void) {
    return atomic_load_explicit(&g_demon_500, memory_order_relaxed);
}

void rfihunt_set_hold(bool hold) {
    atomic_store_explicit(&g_hold, hold, memory_order_relaxed);
}

bool rfihunt_get_hold(void) {
    return atomic_load_explicit(&g_hold, memory_order_relaxed);
}

void rfihunt_clear_history(void) {
    atomic_store_explicit(&g_clear_req, true, memory_order_relaxed);
    pthread_mutex_lock(&g_lofar_mux);
    memset(g_lofar_buf, 0, sizeof(g_lofar_buf));
    g_lofar_head = 0;
    pthread_mutex_unlock(&g_lofar_mux);
}

bool rfihunt_get_report(rfi_report_t *out) {
    if (!out) return false;
    pthread_mutex_lock(&g_rep_mux);
    *out = g_rep;
    pthread_mutex_unlock(&g_rep_mux);
    return out->valid;
}

void rfihunt_copy_lofar(uint8_t dst[RFI_LOFAR_ROWS][RFI_DEMON_BINS]) {
    pthread_mutex_lock(&g_lofar_mux);
    /* Row 0 = newest, row RFI_LOFAR_ROWS-1 = oldest */
    for (int r = 0; r < RFI_LOFAR_ROWS; r++) {
        int src_r = (g_lofar_head - r + RFI_LOFAR_ROWS) % RFI_LOFAR_ROWS;
        memcpy(dst[r], g_lofar_buf[src_r], RFI_DEMON_BINS);
    }
    pthread_mutex_unlock(&g_lofar_mux);
}

/* ---- Pillar 1: Submarine DEMON Envelope FFT + Lofargram ---- */

static float snr_at_hz(const float *psd, int half, float bin_hz, float target_hz, float floor_db) {
    int k0 = (int)lrintf(target_hz / bin_hz);
    float best = -99.0f;
    for (int d = -2; d <= 2; d++) {
        int k = k0 + d;
        if (k >= 2 && k < half) {
            float db = 10.0f * log10f(psd[k] + 1e-20f) - floor_db;
            if (db > best) best = db;
        }
    }
    return best < 0.0f ? 0.0f : best;
}

static void run_demon_fft(void) {
#ifndef HAVE_FFTW3F
    return;
#else
    if (!g_demon_plan || g_demon_filled < DEMON_NFFT / 2) return;

    float mean = 0.0f;
    for (int i = 0; i < DEMON_NFFT; i++) mean += g_demon_ring[i];
    mean /= (float)DEMON_NFFT;

    for (int i = 0; i < DEMON_NFFT; i++) {
        int idx = (g_demon_pos + i) & (DEMON_NFFT - 1);
        g_demon_in[i] = (g_demon_ring[idx] - mean) * g_demon_win[i];
    }
    fftwf_execute(g_demon_plan);

    int   half   = DEMON_NFFT / 2;
    float bin_hz = DEMON_FS / (float)DEMON_NFFT; /* 0.6729 Hz/bin */
    float alpha  = g_demon_init ? 0.35f : 1.0f;

    for (int k = 0; k < half; k++) {
        float re = g_demon_out[k][0], im = g_demon_out[k][1];
        float p  = re * re + im * im;
        g_demon_psd[k] = g_demon_init ? (g_demon_psd[k] * (1.0f - alpha) + p * alpha) : p;
    }
    g_demon_init = true;

    bool  wide500 = atomic_load_explicit(&g_demon_500, memory_order_relaxed);
    float max_hz  = wide500 ? 500.0f : 250.0f;
    int   b_lo    = 5; /* ~3.4 Hz */
    int   b_hi    = (int)floorf(max_hz / bin_hz);
    if (b_hi >= half) b_hi = half - 1;

    /* Median background floor */
    float sorted[1024];
    int   sn = 0;
    for (int k = b_lo; k <= b_hi && sn < 1024; k++) {
        sorted[sn++] = 10.0f * log10f(g_demon_psd[k] + 1e-20f);
    }
    qsort(sorted, (size_t)sn, sizeof(float), cmp_float_asc);
    float floor_db = sorted[sn / 2];

    /* Dominant DEMON peak */
    int   best_k = b_lo;
    float best_v = -1e9f;
    for (int k = b_lo; k <= b_hi; k++) {
        float db = 10.0f * log10f(g_demon_psd[k] + 1e-20f);
        if (db > best_v) {
            best_v = db;
            best_k = k;
        }
    }
    float frac = 0.0f;
    if (best_k > b_lo && best_k < b_hi) {
        float y0 = 10.0f * log10f(g_demon_psd[best_k - 1] + 1e-20f);
        float y1 = best_v;
        float y2 = 10.0f * log10f(g_demon_psd[best_k + 1] + 1e-20f);
        float den = y0 - 2.0f * y1 + y2;
        if (fabsf(den) > 1e-5f) frac = clampf(0.5f * (y0 - y2) / den, -0.5f, 0.5f);
    }
    float peak_hz  = ((float)best_k + frac) * bin_hz;
    float peak_snr = best_v - floor_db;

    /* Count integer harmonics of peak_hz (2x..6x) above +5 dB */
    int harm_n = (peak_snr >= 6.0f) ? 1 : 0;
    if (harm_n && peak_hz >= 10.0f) {
        for (int m = 2; m <= 6; m++) {
            float fh = peak_hz * (float)m;
            if (fh > 600.0f) break;
            if (snr_at_hz(g_demon_psd, half, bin_hz, fh, floor_db) >= 5.0f) harm_n++;
        }
    }

    float h60  = snr_at_hz(g_demon_psd, half, bin_hz, 60.0f,  floor_db);
    float h120 = snr_at_hz(g_demon_psd, half, bin_hz, 120.0f, floor_db);
    float h180 = snr_at_hz(g_demon_psd, half, bin_hz, 180.0f, floor_db);
    float h50  = snr_at_hz(g_demon_psd, half, bin_hz, 50.0f,  floor_db);
    float h100 = snr_at_hz(g_demon_psd, half, bin_hz, 100.0f, floor_db);

    /* Resample 0..max_hz -> RFI_DEMON_BINS (256) peak-preserving + push to Lofargram */
    float   disp[RFI_DEMON_BINS];
    uint8_t row[RFI_DEMON_BINS];
    for (int i = 0; i < RFI_DEMON_BINS; i++) {
        float f0 = ((float)i       / (float)RFI_DEMON_BINS) * max_hz;
        float f1 = ((float)(i + 1) / (float)RFI_DEMON_BINS) * max_hz;
        int   k0 = (int)floorf(f0 / bin_hz);
        int   k1 = (int)ceilf(f1 / bin_hz);
        if (k0 < 3) k0 = 3;
        if (k1 >= half) k1 = half - 1;
        float m = 0.0f;
        for (int k = k0; k <= k1; k++) {
            float s = 10.0f * log10f(g_demon_psd[k] + 1e-20f) - floor_db;
            if (s > m) m = s;
        }
        if (i < 3) m = 0.0f; /* mask DC < 3 Hz */
        disp[i] = clampf(m, 0.0f, 32.0f);
        /* Map 0..24 dB SNR -> 0..255 Lofargram intensity */
        float norm = clampf(m / 24.0f, 0.0f, 1.0f);
        row[i] = (uint8_t)lrintf(norm * 255.0f);
    }

    pthread_mutex_lock(&g_lofar_mux);
    g_lofar_head = (g_lofar_head + 1) % RFI_LOFAR_ROWS;
    memcpy(g_lofar_buf[g_lofar_head], row, RFI_DEMON_BINS);
    pthread_mutex_unlock(&g_lofar_mux);

    pthread_mutex_lock(&g_demon_mux);
    g_demon.valid       = true;
    g_demon.max_hz      = max_hz;
    g_demon.peak_hz     = peak_hz;
    g_demon.peak_snr_db = peak_snr;
    g_demon.harm_count  = harm_n;
    g_demon.hum_60      = h60;
    g_demon.hum_120     = h120;
    g_demon.hum_180     = h180;
    g_demon.hum_50      = h50;
    g_demon.hum_100     = h100;
    memcpy(g_demon.demon_db, disp, sizeof(disp));
    g_demon.lofar_seq++;
    pthread_mutex_unlock(&g_demon_mux);
#endif
}

void rfihunt_push_audio(unsigned int n, float *samples) {
    if (!rfihunt_is_active() || atomic_load_explicit(&g_hold, memory_order_relaxed) || !samples || n == 0)
        return;
    if (!g_plans_ready) return;

    int half = HILB_TAPS / 2;
    for (unsigned int i = 0; i < n; i++) {
        float x = samples[i];
        g_hilb_d[g_hilb_pos] = x;
        int   mid = (g_hilb_pos - half + HILB_TAPS) % HILB_TAPS;
        float re  = g_hilb_d[mid];
        float im  = 0.0f;
        for (int t = 0; t < HILB_TAPS; t += 2) {
            int k = t - half;
            if (k == 0) continue;
            int idx = (g_hilb_pos - t + HILB_TAPS) % HILB_TAPS;
            im += g_hilb_d[idx] * g_hilb_c[t];
        }
        g_hilb_pos = (g_hilb_pos + 1) % HILB_TAPS;

        float env = sqrtf(re * re + im * im + 1e-12f);
        g_decim_acc += env;
        g_decim_cnt++;
        if (g_decim_cnt >= DEMON_DECIM) {
            float d = g_decim_acc * (1.0f / (float)DEMON_DECIM);
            g_decim_acc = 0.0f;
            g_decim_cnt = 0;
            g_demon_dc += (d - g_demon_dc) * 0.005f;
            g_demon_ring[g_demon_pos] = d - g_demon_dc;
            g_demon_pos = (g_demon_pos + 1) & (DEMON_NFFT - 1);
            if (g_demon_filled < DEMON_NFFT) g_demon_filled++;
            g_demon_since++;
        }
    }
    if (g_demon_since >= DEMON_HOP) {
        g_demon_since = 0;
        run_demon_fft();
    }
}

/* ---- Pillar 3: ITU-R SM.1753 APD & Vd Impulsive Noise Ratio ---- */

void rfihunt_push_iq(const float *iq_interleaved, uint16_t n_complex, uint32_t span_hz, uint32_t center_hz, bool tx) {
    (void)span_hz; (void)center_hz; (void)tx;
    if (!rfihunt_is_active() || atomic_load_explicit(&g_hold, memory_order_relaxed) || !iq_interleaved || n_complex < 64)
        return;

    int N = n_complex > 512 ? 512 : (int)n_complex;
    float sum_e = 0.0f, sum_e2 = 0.0f;
    float env[512];
    for (int i = 0; i < N; i++) {
        float x = iq_interleaved[2 * i];
        float y = iq_interleaved[2 * i + 1];
        float e2 = x * x + y * y;
        float e  = sqrtf(e2 + 1e-24f);
        env[i] = e;
        sum_e  += e;
        sum_e2 += e2;
    }
    float avg_e = sum_e / (float)N;
    float rms_e = sqrtf(sum_e2 / (float)N + 1e-24f);
    if (rms_e < 1e-10f) return;

    float k_ema = g_apd_init ? 0.12f : 1.0f;
    g_iq_rms_ema = g_apd_init ? (g_iq_rms_ema + (rms_e - g_iq_rms_ema) * k_ema) : rms_e;
    g_iq_avg_ema = g_apd_init ? (g_iq_avg_ema + (avg_e - g_iq_avg_ema) * k_ema) : avg_e;

    /* Exponential decay on histogram (~2 s rolling window at 28 pkt/s -> decay 0.96/pkt) */
    float decay = g_apd_init ? 0.95f : 0.0f;
    for (int b = 0; b < RFI_APD_BINS; b++) g_apd_hist[b] *= decay;
    g_apd_total = g_apd_total * decay + (float)N;

    float ref_rms = g_iq_rms_ema > 1e-10f ? g_iq_rms_ema : rms_e;
    float db_step = (RFI_APD_MAX_DB - RFI_APD_MIN_DB) / (float)(RFI_APD_BINS - 1);

    /* Accumulate PDF into bins, then reverse-prefix-sum into CCDF (exceedance probability) */
    float pkt_bins[RFI_APD_BINS];
    memset(pkt_bins, 0, sizeof(pkt_bins));
    for (int i = 0; i < N; i++) {
        float rel_db = 20.0f * log10f(env[i] / ref_rms + 1e-12f);
        int   b      = (int)floorf((rel_db - RFI_APD_MIN_DB) / db_step);
        if (b < 0) b = 0;
        if (b >= RFI_APD_BINS) b = RFI_APD_BINS - 1;
        pkt_bins[b] += 1.0f;
    }
    for (int b = 0; b < RFI_APD_BINS; b++) g_apd_hist[b] += pkt_bins[b];
    g_apd_init = true;

    /* Compute exceedance CCDF P(|z| > thr_b) */
    float ccdf = 0.0f;
    float inv_tot = 1.0f / (g_apd_total > 1.0f ? g_apd_total : 1.0f);
    float db_01 = RFI_APD_MIN_DB; /* amplitude at P = 0.001 (0.1%) */
    bool  got_01 = false;
    for (int b = RFI_APD_BINS - 1; b >= 0; b--) {
        ccdf += g_apd_hist[b] * inv_tot;
        float p = clampf(ccdf, 0.0f, 1.0f);
        g_apd.prob[b] = p;
        if (!got_01 && p >= 0.001f) {
            db_01 = RFI_APD_MIN_DB + (float)b * db_step;
            got_01 = true;
        }
    }

    /* Theoretical Rayleigh 0.1% point: P = exp(-10^(dB/10)) = 0.001 => dB = 10*log10(ln(1000)) = 8.393 dB */
    float vd = (g_iq_avg_ema > 1e-12f) ? 20.0f * log10f(g_iq_rms_ema / g_iq_avg_ema) : 1.05f;
    g_apd.vd_db        = clampf(vd, 0.0f, 25.0f);
    g_apd.crest_db     = db_01;
    g_apd.excess_01_db = db_01 - 8.393f;
    g_apd.valid        = true;
}

/* ---- Pillar 2: Wideband RF Comb Ruler + Auto-Comb + Culprit Diagnosis ---- */

static int score_comb(const float *smooth_db, int N, float bin_hz, float noise_db,
                      float anchor_hz, float step_hz, int *out_total) {
    float half_span = (float)N * bin_hz * 0.46f;
    int   hits = 0, total = 0;
    int   k_min = (int)ceilf((-half_span - anchor_hz) / step_hz);
    int   k_max = (int)floorf((half_span - anchor_hz) / step_hz);
    if (k_max - k_min > 80) {
        if (out_total) *out_total = 0;
        return 0;
    }
    for (int k = k_min; k <= k_max; k++) {
        float f = anchor_hz + (float)k * step_hz;
        int   b = (int)lrintf(f / bin_hz + (float)N * 0.5f);
        if (b < 3 || b >= N - 3) continue;
        total++;
        /* Check ±2 bins (~±200 Hz) for a real spur >= +6.0 dB over noise floor */
        float peak = -200.0f;
        for (int d = -2; d <= 2; d++) {
            if (smooth_db[b + d] > peak) peak = smooth_db[b + d];
        }
        if (peak >= noise_db + 6.0f) hits++;
    }
    if (out_total) *out_total = total;
    return hits;
}

static void diagnose_culprit(rfi_report_t *r) {
    /* Arcing index: combines 60/180 Hz odd mains harmonics + ITU Vd impulsiveness */
    float odd_mains = 0.5f * (r->hum_60_db + r->hum_180_db);
    float vd_exc    = r->apd_valid ? (r->vd_db - 1.05f) : 0.0f;
    if (vd_exc < 0.0f) vd_exc = 0.0f;
    r->arc_index = odd_mains * 0.35f + vd_exc * 1.4f;

    /* Quietness Score 0..100 */
    float penalty = 0.0f;
    if (r->noise_db > -115.0f) penalty += (r->noise_db - (-115.0f)) * 1.2f; /* high noise floor */
    penalty += vd_exc * 9.0f;                                                /* impulsiveness */
    if (r->hum_120_db > 6.0f) penalty += (r->hum_120_db - 6.0f) * 1.4f;
    if (r->hum_60_db  > 6.0f) penalty += (r->hum_60_db  - 6.0f) * 1.4f;
    if (r->comb_hits >= 4)    penalty += (float)r->comb_hits * 3.0f;
    r->quiet_score = (int)lrintf(clampf(100.0f - penalty, 0.0f, 100.0f));

    /* Priority diagnosis */
    if (r->comb_hits >= 4 && r->comb_total >= 4 && (float)r->comb_hits / (float)r->comb_total >= 0.45f) {
        r->culprit = RFI_CULPRIT_SMPS_COMB;
        snprintf(r->culprit_name, sizeof(r->culprit_name), "SMPS / SWITCHING COMB");
        snprintf(r->culprit_detail, sizeof(r->culprit_detail), "%d/%d teeth @ %.2f kHz | Wall-wart / Inverter / PoE",
                 r->comb_hits, r->comb_total, r->comb_step_hz * 1e-3f);
    } else if (r->apd_valid && (r->vd_db >= 4.2f || (r->vd_db >= 2.6f && r->hum_60_db >= 8.0f && r->hum_180_db >= 6.0f))) {
        r->culprit = (r->hum_60_db >= 7.0f) ? RFI_CULPRIT_MAINS_60_ARC : RFI_CULPRIT_IMPULSIVE;
        if (r->culprit == RFI_CULPRIT_MAINS_60_ARC) {
            snprintf(r->culprit_name, sizeof(r->culprit_name), "POWER-LINE ARC / CORONA");
            snprintf(r->culprit_detail, sizeof(r->culprit_detail), "Vd %.1f dB | 60Hz +%.0fdB 180Hz +%.0fdB | ArcIdx %.1f",
                     r->vd_db, r->hum_60_db, r->hum_180_db, r->arc_index);
        } else {
            snprintf(r->culprit_name, sizeof(r->culprit_name), "IMPULSIVE / FENCE / IGN");
            snprintf(r->culprit_detail, sizeof(r->culprit_detail), "Vd %.1f dB | APD 0.1%% %+.1f dB over Rayleigh",
                     r->vd_db, r->apd_excess_01_db);
        }
    } else if (r->demon_valid && r->hum_120_db >= 9.0f) {
        r->culprit = RFI_CULPRIT_RECTIFIER_120;
        snprintf(r->culprit_name, sizeof(r->culprit_name), "120 Hz RECTIFIER / SMPS");
        snprintf(r->culprit_detail, sizeof(r->culprit_detail), "120Hz +%.0f dB (60Hz +%.0f dB) | Bridge PSU / LED driver",
                 r->hum_120_db, r->hum_60_db);
    } else if (r->demon_valid && (r->hum_100_db >= 9.0f || r->hum_50_db >= 9.0f)) {
        r->culprit = RFI_CULPRIT_MAINS_50_100;
        snprintf(r->culprit_name, sizeof(r->culprit_name), "50/100 Hz MAINS HUM");
        snprintf(r->culprit_detail, sizeof(r->culprit_detail), "50Hz +%.0f dB | 100Hz +%.0f dB | Rectifier / Mains",
                 r->hum_50_db, r->hum_100_db);
    } else if (r->demon_valid && r->demon_peak_snr_db >= 9.0f) {
        r->culprit = RFI_CULPRIT_MOD_HUM;
        snprintf(r->culprit_name, sizeof(r->culprit_name), "PERIODIC ENV %.1f Hz", r->demon_peak_hz);
        snprintf(r->culprit_detail, sizeof(r->culprit_detail), "DEMON +%.0f dB (%dx harm) | Dimmer / Motor / Digital",
                 r->demon_peak_snr_db, r->demon_harm_count);
    } else {
        r->culprit = RFI_CULPRIT_CLEAN;
        snprintf(r->culprit_name, sizeof(r->culprit_name), "CLEAN THERMAL / GAUSSIAN");
        snprintf(r->culprit_detail, sizeof(r->culprit_detail), "Vd %.2f dB (ideal 1.05) | Floor %.0f dBm | Low RFI",
                 r->apd_valid ? r->vd_db : 1.05f, r->noise_db);
    }
}

void rfihunt_push_spectrum(const float *lin_psd, const float *db_psd, uint16_t n_bins, uint32_t span_hz,
                           uint32_t center_hz, bool tx) {
    (void)tx;
    if (!rfihunt_is_active() || atomic_load_explicit(&g_hold, memory_order_relaxed) || !lin_psd || !db_psd || n_bins < 128 || !span_hz)
        return;

    int  N = n_bins > RF_NFFT_MAX ? RF_NFFT_MAX : (int)n_bins;
    bool clr = atomic_exchange_explicit(&g_clear_req, false, memory_order_relaxed);
    if (center_hz != g_rf_last_center || span_hz != g_rf_last_span) {
        g_rf_init = false;
        g_rf_last_center = center_hz;
        g_rf_last_span   = span_hz;
        clr = true;
    }

    float alpha = g_rf_init ? 0.25f : 1.0f;
    for (int i = 0; i < N; i++) {
        float p = lin_psd[i] > 1e-24f ? lin_psd[i] : 1e-24f;
        g_rf_ema[i] = g_rf_init ? (g_rf_ema[i] * (1.0f - alpha) + p * alpha) : p;
        if (!g_rf_init || clr || db_psd[i] > g_rf_hold[i]) g_rf_hold[i] = db_psd[i];
        else                                               g_rf_hold[i] -= 0.03f;
    }
    g_rf_init = true;

    float cal_off = db_psd[N / 2] - 10.0f * log10f(lin_psd[N / 2] > 1e-24f ? lin_psd[N / 2] : 1e-24f);
    float smooth_db[RF_NFFT_MAX];
    float sorted_db[RF_NFFT_MAX];
    float peak_db = -200.0f;
    for (int i = 0; i < N; i++) {
        smooth_db[i] = 10.0f * log10f(g_rf_ema[i]) + cal_off;
        sorted_db[i] = smooth_db[i];
        if (smooth_db[i] > peak_db) peak_db = smooth_db[i];
    }
    qsort(sorted_db, (size_t)N, sizeof(float), cmp_float_asc);
    float noise_db = sorted_db[N / 4];
    float bin_hz   = (float)span_hz / (float)N;

    /* Optional Auto-Comb search across top peaks in ±46% span */
    if (atomic_exchange_explicit(&g_auto_comb, false, memory_order_relaxed)) {
        float p_off[24];
        int   pn = 0;
        int   margin = N / 25;
        for (int i = margin; i < N - margin && pn < 24; i++) {
            float v = smooth_db[i];
            if (v < noise_db + 6.5f) continue;
            if (v >= smooth_db[i - 1] && v >= smooth_db[i + 1] &&
                v >= smooth_db[i - 2] && v >= smooth_db[i + 2]) {
                float off = ((float)i - (float)N * 0.5f) * bin_hz;
                if (pn > 0 && fabsf(off - p_off[pn - 1]) < 900.0f) continue;
                p_off[pn++] = off;
            }
        }
        int   best_hits = 0;
        float best_anc  = 0.0f;
        float best_step = rfihunt_get_comb_step();
        for (int i = 0; i < pn; i++) {
            for (int j = i + 1; j < pn; j++) {
                float st = fabsf(p_off[j] - p_off[i]);
                if (st < 1500.0f || st > 35000.0f) continue;
                int tot = 0;
                int h = score_comb(smooth_db, N, bin_hz, noise_db, p_off[i], st, &tot);
                if (h > best_hits || (h == best_hits && st < best_step)) {
                    best_hits = h;
                    best_anc  = p_off[i];
                    best_step = st;
                }
            }
        }
        if (best_hits >= 2) {
            rfihunt_set_comb_anchor(best_anc);
            rfihunt_set_comb_step(best_step);
        }
    }

    float anc  = rfihunt_get_comb_anchor();
    float step = rfihunt_get_comb_step();
    int   comb_tot  = 0;
    int   comb_hits = score_comb(smooth_db, N, bin_hz, noise_db, anc, step, &comb_tot);

    /* Build report */
    rfi_report_t rep;
    memset(&rep, 0, sizeof(rep));
    rep.valid          = true;
    rep.center_hz      = center_hz;
    rep.span_hz        = span_hz;
    rep.noise_db       = noise_db;
    rep.peak_db        = peak_db;
    rep.comb_anchor_hz = anc;
    rep.comb_step_hz   = step;
    rep.comb_hits      = comb_hits;
    rep.comb_total     = comb_tot;

    /* Decimate 1024 -> 512 display bins */
    for (int i = 0; i < RFI_RF_BINS; i++) {
        int k0 = (i * N) / RFI_RF_BINS;
        int k1 = ((i + 1) * N) / RFI_RF_BINS - 1;
        if (k1 < k0) k1 = k0;
        if (k1 >= N) k1 = N - 1;
        float m = smooth_db[k0], h = g_rf_hold[k0];
        for (int k = k0 + 1; k <= k1; k++) {
            if (smooth_db[k] > m) m = smooth_db[k];
            if (g_rf_hold[k] > h) h = g_rf_hold[k];
        }
        rep.rf_db[i]      = m;
        rep.rf_hold_db[i] = h;
    }

    /* Merge DEMON */
    pthread_mutex_lock(&g_demon_mux);
    rep.demon_valid       = g_demon.valid;
    rep.demon_max_hz      = g_demon.valid ? g_demon.max_hz : (rfihunt_get_demon_500() ? 500.0f : 250.0f);
    rep.demon_peak_hz     = g_demon.peak_hz;
    rep.demon_peak_snr_db = g_demon.peak_snr_db;
    rep.demon_harm_count  = g_demon.harm_count;
    rep.hum_60_db         = g_demon.hum_60;
    rep.hum_120_db        = g_demon.hum_120;
    rep.hum_180_db        = g_demon.hum_180;
    rep.hum_50_db         = g_demon.hum_50;
    rep.hum_100_db        = g_demon.hum_100;
    rep.lofar_seq         = g_demon.lofar_seq;
    memcpy(rep.demon_db, g_demon.demon_db, sizeof(rep.demon_db));
    pthread_mutex_unlock(&g_demon_mux);

    /* Merge APD */
    rep.apd_valid        = g_apd.valid;
    rep.vd_db            = g_apd.vd_db;
    rep.crest_iq_db      = g_apd.crest_db;
    rep.apd_excess_01_db = g_apd.excess_01_db;
    memcpy(rep.apd_prob, g_apd.prob, sizeof(rep.apd_prob));

    diagnose_culprit(&rep);

    pthread_mutex_lock(&g_rep_mux);
    rep.seq = g_rep.seq + 1;
    g_rep = rep;
    pthread_mutex_unlock(&g_rep_mux);
}
