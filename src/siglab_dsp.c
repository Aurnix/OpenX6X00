/*
 *  SPDX-License-Identifier: LGPL-2.1-or-later
 *
 *  OpenX6X00 Turbo - SigLab DSP Engine
 *  Wideband 100 kHz IQ Forensics + Continuous 11.025 kHz Cyclostationary Envelope FFT
 */

#include "siglab_dsp.h"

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

#define AUD_FS           11025.0f   /* AUDIO_CAPTURE_RATE (44100) / AUDIO_DECIM (4) */
#define AUD_NFFT         2048       /* 5.383 Hz/bin */
#define CYC_DECIM        10         /* 11025 / 10 = 1102.5 Hz cyclic sample rate */
#define CYC_FS           (AUD_FS / (float)CYC_DECIM)
#define CYC_NFFT         2048       /* 0.5383 Hz/bin, 0..551.25 Hz */
#define CYC_HOP          160        /* ~6.9 cyclic FFTs/sec */
#define AUD_HOP          512        /* ~21.5 audio FFTs/sec */
#define HILBERT_TAPS     31         /* odd length, group delay = 15 samples */
#define RF_NFFT_MAX      1024

static atomic_bool     g_active = false;
static atomic_bool     g_hold   = false;
static atomic_int      g_cursor_hz = 0;
static atomic_int      g_bw_mode   = SIGLAB_BW_AUTO;
static atomic_bool     g_clear_hold = false;

static pthread_mutex_t g_rep_mux = PTHREAD_MUTEX_INITIALIZER;
static siglab_report_t g_rep;
static int             g_snap_idx = 0;

/* Wideband RF state (DSP IQ thread only) */
static float    g_rf_ema[RF_NFFT_MAX];
static float    g_rf_hold[RF_NFFT_MAX];
static bool     g_rf_init = false;
static uint32_t g_rf_last_center = 0;
static uint32_t g_rf_last_span   = 0;

/* Instantaneous IQ baseband metrics (smoothed on DSP IQ thread) */
static struct {
    bool  valid;
    float env_sigma;
    float env_kurt;
    float am_pos_pct;
    float am_neg_pct;
    float freq_sigma_hz;
    float chirp_khz_s;
    float iq_re[SIGLAB_IQ_PTS];
    float iq_im[SIGLAB_IQ_PTS];
    float env_trace[SIGLAB_TRACE_PTS];
    float freq_trace[SIGLAB_TRACE_PTS];
} g_iq;

/* Continuous audio engine state (audio thread -> shared atomic/mutex snapshot) */
static pthread_mutex_t g_aud_mux = PTHREAD_MUTEX_INITIALIZER;
static struct {
    bool  valid;
    float cyc_rate_hz;
    float cyc_snr_db;
    char  cyc_tag[24];
    float fsk_shift_hz;
    int   tone_count;
    bool  imd_valid;
    float imd_f1_hz;
    float imd_f2_hz;
    float imd3_lo_dbc;
    float imd3_hi_dbc;
    float imd3_worst_dbc;
    float cyc_db[SIGLAB_CYC_BINS];
    float aud_db[SIGLAB_AUD_BINS];
} g_aud;

/* Audio-thread working buffers (allocated once on open, freed on close or kept static) */
static float g_hilb_coeff[HILBERT_TAPS];
static float g_hilb_delay[HILBERT_TAPS];
static int   g_hilb_pos = 0;
static float g_aud_ring[AUD_NFFT];
static int   g_aud_pos = 0;
static int   g_aud_since = 0;
static float g_aud_win[AUD_NFFT];
static float g_aud_psd_ema[AUD_NFFT / 2];
static bool  g_aud_psd_init = false;

static float g_cyc_decim_acc = 0.0f;
static int   g_cyc_decim_cnt = 0;
static float g_cyc_ring[CYC_NFFT];
static int   g_cyc_pos = 0;
static int   g_cyc_filled = 0;
static int   g_cyc_since = 0;
static float g_cyc_win[CYC_NFFT];
static float g_cyc_psd_ema[CYC_NFFT / 2];
static bool  g_cyc_psd_init = false;
static float g_cyc_dc_ema = 0.0f;

#ifdef HAVE_FFTW3F
static float         *g_aud_in   = NULL;
static fftwf_complex *g_aud_out  = NULL;
static fftwf_plan     g_aud_plan = NULL;
static float         *g_cyc_in   = NULL;
static fftwf_complex *g_cyc_out  = NULL;
static fftwf_plan     g_cyc_plan = NULL;
#endif
static bool g_plans_ready = false;

/* ---- Helpers ---- */

static float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static int cmp_float_asc(const void *a, const void *b) {
    float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

static void init_windows_and_plans(void) {
    if (g_plans_ready) return;

    /* 31-tap windowed Hilbert transformer (impulse response h[k] = 2/(pi*k) for odd k) */
    int half = HILBERT_TAPS / 2;
    for (int i = 0; i < HILBERT_TAPS; i++) {
        int k = i - half;
        if (k != 0 && (k & 1)) {
            float w = 0.54f - 0.46f * cosf(2.0f * (float)M_PI * (float)i / (float)(HILBERT_TAPS - 1));
            g_hilb_coeff[i] = w * (2.0f / ((float)M_PI * (float)k));
        } else {
            g_hilb_coeff[i] = 0.0f;
        }
    }
    for (int i = 0; i < AUD_NFFT; i++) {
        g_aud_win[i] = 0.5f * (1.0f - cosf(2.0f * (float)M_PI * (float)i / (float)(AUD_NFFT - 1)));
    }
    for (int i = 0; i < CYC_NFFT; i++) {
        g_cyc_win[i] = 0.5f * (1.0f - cosf(2.0f * (float)M_PI * (float)i / (float)(CYC_NFFT - 1)));
    }

#ifdef HAVE_FFTW3F
    g_aud_in   = fftwf_alloc_real(AUD_NFFT);
    g_aud_out  = fftwf_alloc_complex(AUD_NFFT / 2 + 1);
    g_cyc_in   = fftwf_alloc_real(CYC_NFFT);
    g_cyc_out  = fftwf_alloc_complex(CYC_NFFT / 2 + 1);
    if (g_aud_in && g_aud_out)
        g_aud_plan = fftwf_plan_dft_r2c_1d(AUD_NFFT, g_aud_in, g_aud_out, FFTW_ESTIMATE);
    if (g_cyc_in && g_cyc_out)
        g_cyc_plan = fftwf_plan_dft_r2c_1d(CYC_NFFT, g_cyc_in, g_cyc_out, FFTW_ESTIMATE);
#endif
    g_plans_ready = true;
}

static void reset_buffers(void) {
    g_rf_init = false;
    g_rf_last_center = 0;
    g_rf_last_span = 0;
    memset(&g_iq, 0, sizeof(g_iq));

    memset(g_hilb_delay, 0, sizeof(g_hilb_delay));
    g_hilb_pos = 0;
    memset(g_aud_ring, 0, sizeof(g_aud_ring));
    g_aud_pos = 0;
    g_aud_since = 0;
    g_aud_psd_init = false;

    g_cyc_decim_acc = 0.0f;
    g_cyc_decim_cnt = 0;
    memset(g_cyc_ring, 0, sizeof(g_cyc_ring));
    g_cyc_pos = 0;
    g_cyc_filled = 0;
    g_cyc_since = 0;
    g_cyc_psd_init = false;
    g_cyc_dc_ema = 0.0f;

    pthread_mutex_lock(&g_aud_mux);
    memset(&g_aud, 0, sizeof(g_aud));
    pthread_mutex_unlock(&g_aud_mux);

    pthread_mutex_lock(&g_rep_mux);
    memset(&g_rep, 0, sizeof(g_rep));
    g_rep.cyc_max_hz = (float)SIGLAB_CYC_BINS * (CYC_FS / (float)CYC_NFFT) * 2.0f;
    g_rep.aud_max_hz = (float)SIGLAB_AUD_BINS * (AUD_FS / (float)AUD_NFFT) * 2.0f;
    pthread_mutex_unlock(&g_rep_mux);
}

/* ---- Lifecycle & controls ---- */

void siglab_open(void) {
    init_windows_and_plans();
    reset_buffers();
    atomic_store_explicit(&g_hold, false, memory_order_relaxed);
    atomic_store_explicit(&g_cursor_hz, 0, memory_order_relaxed);
    atomic_store_explicit(&g_clear_hold, false, memory_order_relaxed);
    g_snap_idx = 0;
    atomic_store_explicit(&g_active, true, memory_order_release);
}

void siglab_close(void) {
    atomic_store_explicit(&g_active, false, memory_order_release);
}

bool siglab_is_active(void) {
    return atomic_load_explicit(&g_active, memory_order_relaxed);
}

void siglab_set_cursor_hz(int32_t offset_hz) {
    int32_t lim = 46000;
    if (offset_hz < -lim) offset_hz = -lim;
    if (offset_hz > lim)  offset_hz = lim;
    atomic_store_explicit(&g_cursor_hz, offset_hz, memory_order_relaxed);
}

int32_t siglab_get_cursor_hz(void) {
    return atomic_load_explicit(&g_cursor_hz, memory_order_relaxed);
}

void siglab_set_bw(siglab_bw_t bw) {
    if ((int)bw < 0 || bw >= SIGLAB_BW_COUNT) bw = SIGLAB_BW_AUTO;
    atomic_store_explicit(&g_bw_mode, (int)bw, memory_order_relaxed);
}

siglab_bw_t siglab_get_bw(void) {
    return (siglab_bw_t)atomic_load_explicit(&g_bw_mode, memory_order_relaxed);
}

const char *siglab_bw_name(siglab_bw_t bw) {
    switch (bw) {
        case SIGLAB_BW_AUTO: return "Auto";
        case SIGLAB_BW_1K:   return "1 kHz";
        case SIGLAB_BW_3K:   return "3 kHz";
        case SIGLAB_BW_6K:   return "6 kHz";
        case SIGLAB_BW_12K:  return "12 kHz";
        case SIGLAB_BW_24K:  return "24 kHz";
        default:             return "Auto";
    }
}

void siglab_clear_peak_hold(void) {
    atomic_store_explicit(&g_clear_hold, true, memory_order_relaxed);
}

void siglab_set_hold(bool hold) {
    atomic_store_explicit(&g_hold, hold, memory_order_relaxed);
}

bool siglab_get_hold(void) {
    return atomic_load_explicit(&g_hold, memory_order_relaxed);
}

int32_t siglab_snap_next_peak(void) {
    int32_t target = 0;
    pthread_mutex_lock(&g_rep_mux);
    if (g_rep.peak_n > 0) {
        if (g_snap_idx >= g_rep.peak_n) g_snap_idx = 0;
        target = g_rep.peaks[g_snap_idx].offset_hz;
        g_snap_idx = (g_snap_idx + 1) % g_rep.peak_n;
    }
    pthread_mutex_unlock(&g_rep_mux);
    siglab_set_cursor_hz(target);
    return target;
}

bool siglab_get_report(siglab_report_t *out) {
    if (!out) return false;
    pthread_mutex_lock(&g_rep_mux);
    *out = g_rep;
    pthread_mutex_unlock(&g_rep_mux);
    return out->valid;
}

/* ---- Known baud / PRF table ---- */

static void match_cyclic_tag(float rate_hz, float snr_db, char *out, size_t cap) {
    if (snr_db < 5.5f || rate_hz < 2.0f) {
        snprintf(out, cap, "None");
        return;
    }
    static const struct {
        float       hz;
        float       tol;
        const char *tag;
    } tbl[] = {
        {6.25f,   0.65f, "FT8 6.25 Bd"},
        {15.625f, 0.70f, "JS8 15.6 Bd"},
        {20.83f,  0.80f, "FT4 20.8 Bd"},
        {31.25f,  0.90f, "PSK31 31.25"},
        {45.45f,  1.10f, "RTTY 45.45"},
        {50.0f,   0.90f, "50 Hz Hum/PRF"},
        {60.0f,   0.90f, "60 Hz Hum/PRF"},
        {62.5f,   1.10f, "PSK63 62.5"},
        {75.0f,   1.40f, "RTTY-75 / 75Bd"},
        {100.0f,  1.60f, "DSC/SITOR 100"},
        {120.0f,  1.60f, "120 Hz Rect"},
        {125.0f,  1.80f, "2G-ALE 125 Bd"},
        {150.0f,  2.00f, "150 Hz PRF"},
        {200.0f,  2.50f, "200 Bd / PRF"},
    };
    for (size_t i = 0; i < sizeof(tbl) / sizeof(tbl[0]); i++) {
        if (fabsf(rate_hz - tbl[i].hz) <= tbl[i].tol) {
            snprintf(out, cap, "%s", tbl[i].tag);
            return;
        }
    }
    snprintf(out, cap, "%.1f Hz", rate_hz);
}

/* ---- Engine B: Continuous Audio Cyclostationary & High-Res Passband FFT ---- */

static void run_cyclic_fft(void) {
#ifndef HAVE_FFTW3F
    return;
#else
    if (!g_cyc_plan || g_cyc_filled < CYC_NFFT / 2) return;

    /* Copy ring into FFT input with Hann window (zero-mean) */
    float mean = 0.0f;
    for (int i = 0; i < CYC_NFFT; i++) mean += g_cyc_ring[i];
    mean /= (float)CYC_NFFT;

    for (int i = 0; i < CYC_NFFT; i++) {
        int idx = (g_cyc_pos + i) & (CYC_NFFT - 1);
        g_cyc_in[i] = (g_cyc_ring[idx] - mean) * g_cyc_win[i];
    }
    fftwf_execute(g_cyc_plan);

    int   half = CYC_NFFT / 2;
    float alpha = g_cyc_psd_init ? 0.35f : 1.0f;
    for (int k = 0; k < half; k++) {
        float re = g_cyc_out[k][0], im = g_cyc_out[k][1];
        float p  = re * re + im * im;
        g_cyc_psd_ema[k] = g_cyc_psd_init ? (g_cyc_psd_ema[k] * (1.0f - alpha) + p * alpha) : p;
    }
    g_cyc_psd_init = true;

    /* Search 4 Hz .. 275 Hz (bins 8..511, 0.5383 Hz/bin) */
    float bin_hz = CYC_FS / (float)CYC_NFFT;
    int   b_lo   = 8;     /* ~4.3 Hz */
    int   b_hi   = 511;   /* ~275 Hz */

    float vals[512];
    int   vn = 0;
    for (int k = b_lo; k <= b_hi; k++) {
        vals[vn++] = 10.0f * log10f(g_cyc_psd_ema[k] + 1e-20f);
    }
    qsort(vals, (size_t)vn, sizeof(float), cmp_float_asc);
    float floor_db = vals[vn / 2]; /* median background of cyclic spectrum */

    int   best_k = b_lo;
    float best_p = -1e9f;
    for (int k = b_lo; k <= b_hi; k++) {
        float db = 10.0f * log10f(g_cyc_psd_ema[k] + 1e-20f);
        if (db > best_p) {
            best_p = db;
            best_k = k;
        }
    }

    /* Parabolic sub-bin interpolation */
    float frac = 0.0f;
    if (best_k > b_lo && best_k < b_hi) {
        float y0 = 10.0f * log10f(g_cyc_psd_ema[best_k - 1] + 1e-20f);
        float y1 = best_p;
        float y2 = 10.0f * log10f(g_cyc_psd_ema[best_k + 1] + 1e-20f);
        float den = y0 - 2.0f * y1 + y2;
        if (fabsf(den) > 1e-5f) frac = clampf(0.5f * (y0 - y2) / den, -0.5f, 0.5f);
    }
    float best_hz  = ((float)best_k + frac) * bin_hz;
    float best_snr = best_p - floor_db;

    /* Decimate 512 bins (0..275 Hz) into SIGLAB_CYC_BINS (256) by max-hold per pair */
    float cyc_disp[SIGLAB_CYC_BINS];
    for (int i = 0; i < SIGLAB_CYC_BINS; i++) {
        int k0 = i * 2;
        float p0 = 10.0f * log10f(g_cyc_psd_ema[k0] + 1e-20f) - floor_db;
        float p1 = 10.0f * log10f(g_cyc_psd_ema[k0 + 1] + 1e-20f) - floor_db;
        float m  = p0 > p1 ? p0 : p1;
        if (i < 4) m = 0.0f; /* mask DC leakage < 4 Hz */
        cyc_disp[i] = clampf(m, 0.0f, 35.0f);
    }

    char tag[24];
    match_cyclic_tag(best_hz, best_snr, tag, sizeof(tag));

    pthread_mutex_lock(&g_aud_mux);
    g_aud.valid       = true;
    g_aud.cyc_rate_hz = best_hz;
    g_aud.cyc_snr_db  = best_snr;
    memcpy(g_aud.cyc_tag, tag, sizeof(g_aud.cyc_tag));
    memcpy(g_aud.cyc_db, cyc_disp, sizeof(g_aud.cyc_db));
    pthread_mutex_unlock(&g_aud_mux);
#endif
}

static void run_audio_fft(void) {
#ifndef HAVE_FFTW3F
    return;
#else
    if (!g_aud_plan) return;

    for (int i = 0; i < AUD_NFFT; i++) {
        int idx = (g_aud_pos + i) & (AUD_NFFT - 1);
        g_aud_in[i] = g_aud_ring[idx] * g_aud_win[i];
    }
    fftwf_execute(g_aud_plan);

    int   half   = AUD_NFFT / 2;
    float alpha  = g_aud_psd_init ? 0.30f : 1.0f;
    float bin_hz = AUD_FS / (float)AUD_NFFT; /* 5.3833 Hz/bin */

    for (int k = 0; k < half; k++) {
        float re = g_aud_out[k][0], im = g_aud_out[k][1];
        float p  = re * re + im * im;
        g_aud_psd_ema[k] = g_aud_psd_init ? (g_aud_psd_ema[k] * (1.0f - alpha) + p * alpha) : p;
    }
    g_aud_psd_init = true;

    /* Passband 150..3400 Hz -> bins 28..632 */
    int b0 = 28, b1 = 632;
    float db_buf[640];
    float sorted[640];
    int   sn = 0;
    for (int k = b0; k <= b1; k++) {
        float d = 10.0f * log10f(g_aud_psd_ema[k] + 1e-20f);
        db_buf[k - b0] = d;
        sorted[sn++] = d;
    }
    qsort(sorted, (size_t)sn, sizeof(float), cmp_float_asc);
    float noise_db = sorted[sn / 4];

    /* Find local spectral peaks > 10 dB above audio noise floor (min spacing 45 Hz = 8 bins) */
    typedef struct { int k; float db; float hz; } apeak_t;
    apeak_t peaks[16];
    int     np = 0;
    for (int k = b0 + 2; k <= b1 - 2; k++) {
        float v = db_buf[k - b0];
        if (v < noise_db + 10.0f) continue;
        if (v >= db_buf[k - 1 - b0] && v >= db_buf[k + 1 - b0] &&
            v >= db_buf[k - 2 - b0] && v >= db_buf[k + 2 - b0]) {
            /* Merge with previous peak if within 8 bins (~43 Hz) */
            if (np > 0 && k - peaks[np - 1].k < 8) {
                if (v > peaks[np - 1].db) {
                    peaks[np - 1].k  = k;
                    peaks[np - 1].db = v;
                    peaks[np - 1].hz = k * bin_hz;
                }
            } else if (np < 16) {
                peaks[np].k  = k;
                peaks[np].db = v;
                peaks[np].hz = k * bin_hz;
                np++;
            }
        }
    }

    /* Sort peaks descending by amplitude */
    for (int i = 0; i < np; i++) {
        for (int j = i + 1; j < np; j++) {
            if (peaks[j].db > peaks[i].db) {
                apeak_t t = peaks[i]; peaks[i] = peaks[j]; peaks[j] = t;
            }
        }
    }

    /* FSK shift & Two-Tone IMD3 detection from top 2 peaks */
    float fsk_shift = 0.0f;
    bool  imd_ok    = false;
    float imd_f1 = 0, imd_f2 = 0, imd_lo = -99.0f, imd_hi = -99.0f, imd_worst = -99.0f;

    if (np >= 2) {
        float diff = fabsf(peaks[0].hz - peaks[1].hz);
        float amp_delta = fabsf(peaks[0].db - peaks[1].db);
        if (amp_delta <= 8.0f && diff >= 80.0f && diff <= 1100.0f) {
            fsk_shift = diff;
        }
        /* Two-tone IMD3 check: two strong tones within 6 dB, spaced 250..1400 Hz, SNR >= 18 dB */
        if (amp_delta <= 6.0f && diff >= 250.0f && diff <= 1400.0f &&
            (peaks[0].db - noise_db) >= 18.0f) {
            float f1 = peaks[0].hz < peaks[1].hz ? peaks[0].hz : peaks[1].hz;
            float f2 = peaks[0].hz < peaks[1].hz ? peaks[1].hz : peaks[0].hz;
            float ref_db = 0.5f * (peaks[0].db + peaks[1].db);
            float f_lo = 2.0f * f1 - f2;
            float f_hi = 2.0f * f2 - f1;
            if (f_lo >= 160.0f && f_hi <= 3350.0f) {
                int klo = (int)lrintf(f_lo / bin_hz);
                int khi = (int)lrintf(f_hi / bin_hz);
                float plo = -120.0f, phi = -120.0f;
                for (int d = -2; d <= 2; d++) {
                    if (klo + d >= b0 && klo + d <= b1) {
                        float v = db_buf[klo + d - b0];
                        if (v > plo) plo = v;
                    }
                    if (khi + d >= b0 && khi + d <= b1) {
                        float v = db_buf[khi + d - b0];
                        if (v > phi) phi = v;
                    }
                }
                imd_ok    = true;
                imd_f1    = f1;
                imd_f2    = f2;
                imd_lo    = plo - ref_db;
                imd_hi    = phi - ref_db;
                imd_worst = imd_lo > imd_hi ? imd_lo : imd_hi;
            }
        }
    }

    /* Decimate 576 bins (100..3200 Hz, skipping DC < 100 Hz) -> SIGLAB_AUD_BINS (320) */
    float aud_disp[SIGLAB_AUD_BINS];
    for (int i = 0; i < SIGLAB_AUD_BINS; i++) {
        int k0 = 19 + (i * 575) / SIGLAB_AUD_BINS;
        int k1 = 19 + ((i + 1) * 575) / SIGLAB_AUD_BINS;
        if (k1 >= half) k1 = half - 1;
        float best_d = -6.0f;
        for (int k = k0; k <= k1; k++) {
            float d = 10.0f * log10f(g_aud_psd_ema[k] + 1e-20f) - noise_db;
            if (d > best_d) best_d = d;
        }
        aud_disp[i] = clampf(best_d, -6.0f, 54.0f);
    }

    pthread_mutex_lock(&g_aud_mux);
    g_aud.valid          = true;
    g_aud.fsk_shift_hz   = fsk_shift;
    g_aud.tone_count     = np;
    g_aud.imd_valid      = imd_ok;
    g_aud.imd_f1_hz      = imd_f1;
    g_aud.imd_f2_hz      = imd_f2;
    g_aud.imd3_lo_dbc    = imd_lo;
    g_aud.imd3_hi_dbc    = imd_hi;
    g_aud.imd3_worst_dbc = imd_worst;
    memcpy(g_aud.aud_db, aud_disp, sizeof(g_aud.aud_db));
    pthread_mutex_unlock(&g_aud_mux);
#endif
}

void siglab_push_audio(unsigned int n, float *samples) {
    if (!siglab_is_active() || atomic_load_explicit(&g_hold, memory_order_relaxed) || !samples || n == 0)
        return;
    if (!g_plans_ready) return;

    int half = HILBERT_TAPS / 2;
    for (unsigned int i = 0; i < n; i++) {
        float x = samples[i];

        /* Audio ring buffer for high-res passband FFT */
        g_aud_ring[g_aud_pos] = x;
        g_aud_pos = (g_aud_pos + 1) & (AUD_NFFT - 1);
        g_aud_since++;

        /* 31-tap Hilbert FIR -> analytic signal (re = delayed x, im = Hilbert(x)) */
        g_hilb_delay[g_hilb_pos] = x;
        int mid = (g_hilb_pos - half + HILBERT_TAPS) % HILBERT_TAPS;
        float re = g_hilb_delay[mid];
        float im = 0.0f;
        /* Only odd offsets from mid are non-zero (16 MACs) */
        for (int t = 0; t < HILBERT_TAPS; t += 2) {
            int k = t - half;
            if (k == 0) continue;
            /* t even => k = t-15 is odd! */
            int idx = (g_hilb_pos - t + HILBERT_TAPS) % HILBERT_TAPS;
            im += g_hilb_delay[idx] * g_hilb_coeff[t];
        }
        g_hilb_pos = (g_hilb_pos + 1) % HILBERT_TAPS;

        /* Instantaneous analytic envelope squared (magnitude-squared reveals baud/PRF cyclostationarity) */
        float env = sqrtf(re * re + im * im + 1e-12f);
        g_cyc_decim_acc += env;
        g_cyc_decim_cnt++;
        if (g_cyc_decim_cnt >= CYC_DECIM) {
            float d = g_cyc_decim_acc * (1.0f / (float)CYC_DECIM);
            g_cyc_decim_acc = 0.0f;
            g_cyc_decim_cnt = 0;

            g_cyc_dc_ema += (d - g_cyc_dc_ema) * 0.005f;
            g_cyc_ring[g_cyc_pos] = d - g_cyc_dc_ema;
            g_cyc_pos = (g_cyc_pos + 1) & (CYC_NFFT - 1);
            if (g_cyc_filled < CYC_NFFT) g_cyc_filled++;
            g_cyc_since++;
        }
    }

    if (g_aud_since >= AUD_HOP) {
        g_aud_since = 0;
        run_audio_fft();
    }
    if (g_cyc_since >= CYC_HOP) {
        g_cyc_since = 0;
        run_cyclic_fft();
    }
}

/* ---- Engine A1: Raw Complex IQ Baseband Downconversion & Instantaneous Stats ---- */

void siglab_push_iq(const float *iq_interleaved, uint16_t n_complex, uint32_t span_hz, uint32_t center_hz, bool tx) {
    (void)center_hz;
    if (!siglab_is_active() || atomic_load_explicit(&g_hold, memory_order_relaxed) || !iq_interleaved || n_complex < 64 || !span_hz)
        return;
    (void)tx;

    float fs        = (float)span_hz;
    float cursor_hz = (float)atomic_load_explicit(&g_cursor_hz, memory_order_relaxed);
    siglab_bw_t bwm = (siglab_bw_t)atomic_load_explicit(&g_bw_mode, memory_order_relaxed);
    float cutoff_hz = 2500.0f;
    switch (bwm) {
        case SIGLAB_BW_1K:   cutoff_hz = 600.0f;   break;
        case SIGLAB_BW_3K:   cutoff_hz = 1700.0f;  break;
        case SIGLAB_BW_6K:   cutoff_hz = 3200.0f;  break;
        case SIGLAB_BW_12K:  cutoff_hz = 6200.0f;  break;
        case SIGLAB_BW_24K:  cutoff_hz = 12000.0f; break;
        default:             cutoff_hz = 2600.0f;  break;
    }

    /* Mix cursor_hz to DC using fast recursive complex oscillator + 2-stage 1-pole complex LPF */
    float w  = -2.0f * (float)M_PI * cursor_hz / fs;
    float cr = cosf(w), ci = sinf(w);
    float nr = 1.0f,    ni = 0.0f;

    float lp_a = 1.0f - expf(-2.0f * (float)M_PI * cutoff_hz / fs);
    lp_a = clampf(lp_a, 0.01f, 0.95f);

    float s1r = 0.0f, s1i = 0.0f;
    float s2r = 0.0f, s2i = 0.0f;

    float zr[512], zi[512], amp[512], inst_f[512];
    int   N = n_complex > 512 ? 512 : (int)n_complex;
    int   skip = 32; /* let 2-pole LPF settle */

    float sum_a = 0.0f, max_a = 1e-9f, min_a = 1e9f;
    int   cnt = 0;

    for (int i = 0; i < N; i++) {
        float x = iq_interleaved[2 * i];
        float y = iq_interleaved[2 * i + 1];

        /* Multiply by NCO */
        float mr = x * nr - y * ni;
        float mi = x * ni + y * nr;

        /* Advance NCO with periodic renormalization */
        float tnr = nr * cr - ni * ci;
        float tni = nr * ci + ni * cr;
        nr = tnr; ni = tni;
        if ((i & 31) == 31) {
            float inv = 1.0f / sqrtf(nr * nr + ni * ni + 1e-18f);
            nr *= inv; ni *= inv;
        }

        /* 2-stage cascade complex LPF */
        s1r += (mr - s1r) * lp_a;
        s1i += (mi - s1i) * lp_a;
        s2r += (s1r - s2r) * lp_a;
        s2i += (s1i - s2i) * lp_a;

        zr[i] = s2r;
        zi[i] = s2i;

        if (i >= skip) {
            float a = sqrtf(s2r * s2r + s2i * s2i + 1e-18f);
            amp[cnt] = a;
            sum_a += a;
            if (a > max_a) max_a = a;
            if (a < min_a) min_a = a;

            /* Instantaneous frequency via conjugate product: arg(z[i] * conj(z[i-1])) */
            float pr = s2r * zr[i - 1] + s2i * zi[i - 1];
            float pi = s2i * zr[i - 1] - s2r * zi[i - 1];
            inst_f[cnt] = atan2f(pi, pr) * (fs / (2.0f * (float)M_PI));
            cnt++;
        }
    }

    if (cnt < 32) return;

    float mean_a = sum_a / (float)cnt;
    if (mean_a < 1e-9f) mean_a = 1e-9f;

    /* Normalized amplitude variance (sigma_aa) & kurtosis (mu_42^a) */
    float m2 = 0.0f, m4 = 0.0f;
    float f_sum = 0.0f, f_sq = 0.0f;
    /* Linear regression for chirp slope df/dt */
    float t_mean = 0.5f * (float)(cnt - 1);
    float s_tt = 0.0f, s_tf = 0.0f;

    for (int i = 0; i < cnt; i++) {
        float an = amp[i] / mean_a - 1.0f;
        float an2 = an * an;
        m2 += an2;
        m4 += an2 * an2;

        float fi = inst_f[i];
        f_sum += fi;
        f_sq  += fi * fi;
    }
    float f_mean = f_sum / (float)cnt;
    float s_ff   = 0.0f;
    for (int i = 0; i < cnt; i++) {
        float dt = (float)i - t_mean;
        float df = inst_f[i] - f_mean;
        s_tt += dt * dt;
        s_tf += dt * df;
        s_ff += df * df;
    }

    float env_sigma  = sqrtf(m2 / (float)cnt);
    float env_kurt   = (m2 > 1e-9f) ? ((m4 / (float)cnt) / ((m2 / (float)cnt) * (m2 / (float)cnt))) : 3.0f;
    float am_pos     = clampf((max_a - mean_a) / mean_a * 100.0f, 0.0f, 150.0f);
    float am_neg     = clampf((mean_a - min_a) / mean_a * 100.0f, 0.0f, 100.0f);
    float f_var      = f_sq / (float)cnt - f_mean * f_mean;
    float freq_sigma = sqrtf(f_var > 0.0f ? f_var : 0.0f);
    /* Only report linear chirp slope if linear fit R^2 > 0.35 (rejects noisy broadband false positives) */
    float chirp_r2    = (s_tt > 1.0f && s_ff > 1.0f) ? ((s_tf * s_tf) / (s_tt * s_ff)) : 0.0f;
    float chirp_khz_s = (chirp_r2 > 0.35f) ? ((s_tf / s_tt) * fs * 1e-3f) : 0.0f;

    /* Smooth metrics */
    float k = g_iq.valid ? 0.20f : 1.0f;
    g_iq.env_sigma     = g_iq.valid ? (g_iq.env_sigma     + (env_sigma   - g_iq.env_sigma)     * k) : env_sigma;
    g_iq.env_kurt      = g_iq.valid ? (g_iq.env_kurt      + (env_kurt    - g_iq.env_kurt)      * k) : env_kurt;
    g_iq.am_pos_pct    = g_iq.valid ? (g_iq.am_pos_pct    + (am_pos      - g_iq.am_pos_pct)    * k) : am_pos;
    g_iq.am_neg_pct    = g_iq.valid ? (g_iq.am_neg_pct    + (am_neg      - g_iq.am_neg_pct)    * k) : am_neg;
    g_iq.freq_sigma_hz = g_iq.valid ? (g_iq.freq_sigma_hz + (freq_sigma  - g_iq.freq_sigma_hz) * k) : freq_sigma;
    g_iq.chirp_khz_s   = g_iq.valid ? (g_iq.chirp_khz_s   + (chirp_khz_s - g_iq.chirp_khz_s)   * k) : chirp_khz_s;

    /* Normalize I/Q scatter & time traces for display */
    float norm_inv = 1.0f / (max_a > 1e-9f ? max_a : 1.0f);
    for (int i = 0; i < SIGLAB_IQ_PTS; i++) {
        int idx = skip + (i * cnt) / SIGLAB_IQ_PTS;
        if (idx >= N) idx = N - 1;
        g_iq.iq_re[i] = clampf(zr[idx] * norm_inv, -1.0f, 1.0f);
        g_iq.iq_im[i] = clampf(zi[idx] * norm_inv, -1.0f, 1.0f);
    }
    float f_scale = cutoff_hz > 500.0f ? cutoff_hz : 500.0f;
    for (int i = 0; i < SIGLAB_TRACE_PTS; i++) {
        int idx = (i * cnt) / SIGLAB_TRACE_PTS;
        if (idx >= cnt) idx = cnt - 1;
        g_iq.env_trace[i]  = clampf(amp[idx] * norm_inv, 0.0f, 1.0f);
        g_iq.freq_trace[i] = clampf((inst_f[idx] - f_mean) / f_scale, -1.0f, 1.0f);
    }
    g_iq.valid = true;
}

/* ---- Engine C: Blind Modulation Classifier (Fusion of RF + IQ + Cyclic Audio) ---- */

static void classify_signal(siglab_report_t *r) {
    if (r->snr_db < 5.5f) {
        r->mod = SIGLAB_MOD_NOISE;
        r->confidence = 95;
        snprintf(r->mod_name, sizeof(r->mod_name), "NOISE / NO SIGNAL");
        snprintf(r->mod_detail, sizeof(r->mod_detail), "SNR %.1f dB | Floor %.0f dBm | Tune or Snap to peak",
                 r->snr_db, r->noise_db);
        return;
    }

    bool cursor_near_vfo = abs(r->cursor_hz) <= 1800 && r->audio_valid;
    float obw   = r->obw99_hz;
    float sym   = r->sym_p;     /* -1 = USB, +1 = LSB, 0 = symmetric */
    float flat  = r->flatness;
    float esig  = r->env_sigma;
    float cyc_r = cursor_near_vfo ? r->cyc_rate_hz : 0.0f;
    float cyc_s = cursor_near_vfo ? r->cyc_snr_db  : 0.0f;
    float shift = cursor_near_vfo ? r->fsk_shift_hz : 0.0f;
    int   tones = cursor_near_vfo ? r->tone_count : 0;

    /* 1. Harmonic RFI Comb (only if narrow spur inside a clear comb) */
    if (r->comb_count >= 4 && obw < 450.0f && esig < 0.25f) {
        r->mod = SIGLAB_MOD_RFI_COMB;
        r->confidence = r->comb_count >= 6 ? 92 : 78;
        snprintf(r->mod_name, sizeof(r->mod_name), "SMPS / RFI COMB");
        snprintf(r->mod_detail, sizeof(r->mod_detail), "%dx harmonics @ %.2f kHz step | OBW %.0f Hz",
                 r->comb_count, r->comb_step_hz * 1e-3f, obw);
        return;
    }

    /* 2. FMCW / OTHR Radar (wide boxy + strong chirp slope or 20-100 Hz PRF on wide signal) */
    if (obw >= 4500.0f && (fabsf(r->chirp_khz_s) > 35.0f || (cyc_s > 9.0f && cyc_r >= 10.0f && cyc_r <= 120.0f && flat > 0.40f))) {
        r->mod = SIGLAB_MOD_FMCW;
        r->confidence = fabsf(r->chirp_khz_s) > 60.0f ? 90 : 76;
        snprintf(r->mod_name, sizeof(r->mod_name), "FMCW / OTHR RADAR");
        snprintf(r->mod_detail, sizeof(r->mod_detail), "OBW %.1f kHz | Chirp %.0f kHz/s | PRF %.1f Hz",
                 obw * 1e-3f, r->chirp_khz_s, cyc_r);
        return;
    }

    /* 3. Narrow Carrier / CW (< 420 Hz OBW) */
    if (obw < 420.0f && r->bw6_hz < 280.0f) {
        if (esig > 0.22f || (cyc_s > 6.5f && cyc_r >= 5.0f && cyc_r <= 38.0f)) {
            r->mod = SIGLAB_MOD_CW;
            r->cw_wpm = (cyc_s > 6.0f && cyc_r >= 4.0f && cyc_r <= 40.0f) ? (cyc_r * 1.2f) : 0.0f;
            r->confidence = (cyc_s > 7.0f || esig > 0.32f) ? 90 : 76;
            if (r->cw_wpm >= 8.0f && r->cw_wpm <= 50.0f)
                snprintf(r->mod_name, sizeof(r->mod_name), "CW MORSE (~%.0f WPM)", r->cw_wpm);
            else
                snprintf(r->mod_name, sizeof(r->mod_name), "CW / KEYED CARRIER");
            snprintf(r->mod_detail, sizeof(r->mod_detail), "OBW %.0f Hz | EnvSig %.2f | Cyc %.1f Hz",
                     obw, esig, cyc_r);
        } else {
            r->mod = SIGLAB_MOD_CARRIER;
            r->confidence = 94;
            snprintf(r->mod_name, sizeof(r->mod_name), "UNMOD CARRIER / BEACON");
            snprintf(r->mod_detail, sizeof(r->mod_detail), "OBW %.0f Hz | Crest %.1f dB | Flat %.2f",
                     obw, r->crest_db, flat);
        }
        return;
    }

    /* 4. PSK31 / PSK63 (narrow symmetric + exact cyclic 31.25 or 62.5 Hz) */
    if (cursor_near_vfo && cyc_s >= 7.0f && obw < 900.0f &&
        (fabsf(cyc_r - 31.25f) <= 1.2f || fabsf(cyc_r - 62.5f) <= 1.5f)) {
        bool p63 = fabsf(cyc_r - 62.5f) <= 1.5f;
        r->mod = SIGLAB_MOD_PSK;
        r->confidence = 91;
        snprintf(r->mod_name, sizeof(r->mod_name), p63 ? "BPSK63 / PSK" : "BPSK31 / PSK");
        snprintf(r->mod_detail, sizeof(r->mod_detail), "Cyclic %.2f Bd (+%.0f dB) | OBW %.0f Hz | Sym %+.2f",
                 cyc_r, cyc_s, obw, sym);
        return;
    }

    /* 5. 2-FSK / RTTY / DSC / SITOR (bimodal shift + cyclic match or narrow FSK) */
    if ((shift >= 120.0f && shift <= 950.0f && obw <= 1800.0f) ||
        (cursor_near_vfo && cyc_s >= 6.5f && obw <= 1500.0f &&
         (fabsf(cyc_r - 45.45f) <= 1.3f || fabsf(cyc_r - 75.0f) <= 1.5f || fabsf(cyc_r - 100.0f) <= 1.8f))) {
        r->mod = SIGLAB_MOD_FSK2;
        if (fabsf(cyc_r - 45.45f) <= 1.3f && fabsf(shift - 170.0f) <= 35.0f) {
            r->confidence = 95;
            snprintf(r->mod_name, sizeof(r->mod_name), "RTTY 45.45 Bd / 170");
        } else if (fabsf(cyc_r - 100.0f) <= 1.8f && fabsf(shift - 170.0f) <= 35.0f) {
            r->confidence = 92;
            snprintf(r->mod_name, sizeof(r->mod_name), "DSC / SITOR-B 100 Bd");
        } else {
            r->confidence = shift > 0.0f ? 84 : 74;
            snprintf(r->mod_name, sizeof(r->mod_name), "2-FSK / RTTY");
        }
        snprintf(r->mod_detail, sizeof(r->mod_detail), "Shift %.0f Hz | Baud %.1f Hz | OBW %.0f Hz",
                 shift, cyc_r, obw);
        return;
    }

    /* 6. M-FSK / FT8 / FT4 / 2G-ALE / Olivia */
    if (cursor_near_vfo && cyc_s >= 6.5f &&
        (fabsf(cyc_r - 6.25f) <= 0.7f || fabsf(cyc_r - 20.83f) <= 0.9f || fabsf(cyc_r - 125.0f) <= 2.0f)) {
        r->mod = SIGLAB_MOD_MFSK;
        r->confidence = 89;
        if (fabsf(cyc_r - 6.25f) <= 0.7f)
            snprintf(r->mod_name, sizeof(r->mod_name), "FT8 / 8-GFSK (6.25 Bd)");
        else if (fabsf(cyc_r - 20.83f) <= 0.9f)
            snprintf(r->mod_name, sizeof(r->mod_name), "FT4 / 4-GFSK (20.8 Bd)");
        else
            snprintf(r->mod_name, sizeof(r->mod_name), "2G-ALE / 8-FSK (125 Bd)");
        snprintf(r->mod_detail, sizeof(r->mod_detail), "Cyc %.2f Hz (+%.0f dB) | %d tones | OBW %.0f Hz",
                 cyc_r, cyc_s, tones, obw);
        return;
    }
    if (tones >= 4 && obw >= 250.0f && obw <= 2800.0f && flat >= 0.25f) {
        r->mod = SIGLAB_MOD_MFSK;
        r->confidence = 75;
        snprintf(r->mod_name, sizeof(r->mod_name), "M-FSK / MULTI-TONE");
        snprintf(r->mod_detail, sizeof(r->mod_detail), "%d tones | OBW %.0f Hz | Flat %.2f | Cyc %.1f Hz",
                 tones, obw, flat, cyc_r);
        return;
    }

    /* 7. AM Broadcast / Carrier + Symmetric Sidebands (OBW >= 3.5 kHz, strong center crest, symmetric) */
    if (obw >= 3200.0f && fabsf(sym) < 0.35f && r->crest_db >= 10.5f) {
        r->mod = SIGLAB_MOD_AM;
        r->confidence = (obw >= 4800.0f && fabsf(sym) < 0.22f) ? 94 : 82;
        snprintf(r->mod_name, sizeof(r->mod_name), "AM (m+%.0f%% / m-%.0f%%)", r->am_pos_pct, r->am_neg_pct);
        snprintf(r->mod_detail, sizeof(r->mod_detail), "OBW %.1f kHz | Sym %+.2f | Carrier Crest %.1f dB",
                 obw * 1e-3f, sym, r->crest_db);
        return;
    }

    /* 8. Single Sideband Voice (USB / LSB) via spectral asymmetry & voice bandwidth */
    if (obw >= 1100.0f && obw <= 4600.0f && fabsf(sym) >= 0.30f) {
        bool is_usb = (sym < 0.0f);
        r->mod = is_usb ? SIGLAB_MOD_USB : SIGLAB_MOD_LSB;
        r->confidence = (fabsf(sym) >= 0.55f && obw >= 1600.0f && obw <= 3400.0f) ? 90 : 76;
        bool splatter = (obw > 3300.0f || r->acpr_low_dbc > -20.0f || r->acpr_hi_dbc > -20.0f);
        snprintf(r->mod_name, sizeof(r->mod_name), "%s%s",
                 is_usb ? "USB VOICE" : "LSB VOICE", splatter ? " [WIDE!]" : "");
        snprintf(r->mod_detail, sizeof(r->mod_detail), "OBW %.2f kHz | Sym %+.2f | ACPR %.0f/%.0f dBc",
                 obw * 1e-3f, sym, r->acpr_low_dbc, r->acpr_hi_dbc);
        return;
    }

    /* 9. Wideband flat-top digital (OFDM, STANAG, DRM, FT8 sub-band pileup) */
    if (obw >= 1800.0f && flat >= 0.38f) {
        r->mod = SIGLAB_MOD_WIDE_DIG;
        r->confidence = 78;
        snprintf(r->mod_name, sizeof(r->mod_name), "WIDE DIGITAL / OFDM");
        snprintf(r->mod_detail, sizeof(r->mod_detail), "OBW %.2f kHz | Flat %.2f | Cyc %.1f Hz",
                 obw * 1e-3f, flat, cyc_r);
        return;
    }

    /* 10. Fallback: SSB/Voice or Generic Modulated */
    if (obw >= 1200.0f && obw <= 3600.0f && esig >= 0.25f) {
        r->mod = (sym <= 0.0f) ? SIGLAB_MOD_USB : SIGLAB_MOD_LSB;
        r->confidence = 65;
        snprintf(r->mod_name, sizeof(r->mod_name), sym <= 0.0f ? "SSB / VOICE (USB?)" : "SSB / VOICE (LSB?)");
        snprintf(r->mod_detail, sizeof(r->mod_detail), "OBW %.2f kHz | EnvSig %.2f | Sym %+.2f",
                 obw * 1e-3f, esig, sym);
        return;
    }

    r->mod = SIGLAB_MOD_UNKNOWN;
    r->confidence = 50;
    snprintf(r->mod_name, sizeof(r->mod_name), "MODULATED SIGNAL");
    snprintf(r->mod_detail, sizeof(r->mod_detail), "OBW %.2f kHz | Flat %.2f | EnvSig %.2f | Cyc %.1f Hz",
             obw * 1e-3f, flat, esig, cyc_r);
}

/* ---- Engine A2: Wideband 1024-pt RF Spectrum Forensics ---- */

void siglab_push_spectrum(const float *lin_psd, const float *db_psd, uint16_t n_bins, uint32_t span_hz,
                          uint32_t center_hz, bool tx) {
    if (!siglab_is_active() || atomic_load_explicit(&g_hold, memory_order_relaxed) || !lin_psd || !db_psd || n_bins < 128 || !span_hz)
        return;

    int N = n_bins > RF_NFFT_MAX ? RF_NFFT_MAX : (int)n_bins;
    bool clear_hold = atomic_exchange_explicit(&g_clear_hold, false, memory_order_relaxed);
    if (center_hz != g_rf_last_center || span_hz != g_rf_last_span) {
        g_rf_init = false;
        g_rf_last_center = center_hz;
        g_rf_last_span   = span_hz;
        clear_hold = true;
    }

    float alpha = g_rf_init ? 0.25f : 1.0f;
    for (int i = 0; i < N; i++) {
        /* Smooth linear power for accurate OBW / ACPR / symmetry integration */
        float p = lin_psd[i] > 1e-24f ? lin_psd[i] : 1e-24f;
        g_rf_ema[i] = g_rf_init ? (g_rf_ema[i] * (1.0f - alpha) + p * alpha) : p;
        if (!g_rf_init || clear_hold || db_psd[i] > g_rf_hold[i]) {
            g_rf_hold[i] = db_psd[i];
        } else {
            g_rf_hold[i] -= 0.04f; /* slow peak-hold decay (~1.2 dB/s) */
        }
    }
    g_rf_init = true;

    /* Convert smoothed linear PSD to dB (preserving display calibration offset from db_psd) */
    float cal_off = db_psd[N / 2] - 10.0f * log10f(lin_psd[N / 2] > 1e-24f ? lin_psd[N / 2] : 1e-24f);
    float smooth_db[RF_NFFT_MAX];
    float sorted_db[RF_NFFT_MAX];
    for (int i = 0; i < N; i++) {
        smooth_db[i] = 10.0f * log10f(g_rf_ema[i]) + cal_off;
        sorted_db[i] = smooth_db[i];
    }
    qsort(sorted_db, (size_t)N, sizeof(float), cmp_float_asc);
    float noise_db  = sorted_db[N / 4]; /* 25th percentile noise floor */
    float noise_lin = powf(10.0f, (noise_db - cal_off) * 0.1f);

    float bin_hz = (float)span_hz / (float)N;

    /* 1. Find top-8 distinct peaks across ±46% of span (min separation 1.2 kHz) */
    siglab_peak_t peaks[SIGLAB_MAX_PEAKS];
    int           pn = 0;
    int           min_sep = (int)ceilf(1200.0f / bin_hz);
    int           margin  = N / 25;
    for (int i = margin; i < N - margin; i++) {
        float v = smooth_db[i];
        if (v < noise_db + 7.5f) continue;
        if (v >= smooth_db[i - 1] && v >= smooth_db[i + 1] &&
            v >= smooth_db[i - 2] && v >= smooth_db[i + 2]) {
            int32_t off_hz = (int32_t)lrintf(((float)i - (float)N * 0.5f) * bin_hz);
            bool merged = false;
            for (int j = 0; j < pn; j++) {
                if (abs(off_hz - peaks[j].offset_hz) < (int32_t)(min_sep * bin_hz)) {
                    if (v > peaks[j].power_db) {
                        peaks[j].offset_hz = off_hz;
                        peaks[j].power_db  = v;
                        peaks[j].snr_db    = v - noise_db;
                    }
                    merged = true;
                    break;
                }
            }
            if (!merged) {
                if (pn < SIGLAB_MAX_PEAKS) {
                    peaks[pn].offset_hz = off_hz;
                    peaks[pn].power_db  = v;
                    peaks[pn].snr_db    = v - noise_db;
                    pn++;
                } else {
                    int w = 0;
                    for (int j = 1; j < pn; j++)
                        if (peaks[j].power_db < peaks[w].power_db) w = j;
                    if (v > peaks[w].power_db) {
                        peaks[w].offset_hz = off_hz;
                        peaks[w].power_db  = v;
                        peaks[w].snr_db    = v - noise_db;
                    }
                }
            }
        }
    }
    for (int i = 0; i < pn; i++) {
        for (int j = i + 1; j < pn; j++) {
            if (peaks[j].power_db > peaks[i].power_db) {
                siglab_peak_t t = peaks[i]; peaks[i] = peaks[j]; peaks[j] = t;
            }
        }
    }

    /* 2. Target ROI around cursor_hz */
    int32_t cur_hz = atomic_load_explicit(&g_cursor_hz, memory_order_relaxed);
    int     cbin   = (int)lrintf((float)cur_hz / bin_hz + (float)N * 0.5f);
    if (cbin < 4) cbin = 4;
    if (cbin > N - 5) cbin = N - 5;

    siglab_bw_t bwm = (siglab_bw_t)atomic_load_explicit(&g_bw_mode, memory_order_relaxed);
    float roi_bw_hz = 6000.0f;
    switch (bwm) {
        case SIGLAB_BW_1K:   roi_bw_hz = 1000.0f;  break;
        case SIGLAB_BW_3K:   roi_bw_hz = 3000.0f;  break;
        case SIGLAB_BW_6K:   roi_bw_hz = 6000.0f;  break;
        case SIGLAB_BW_12K:  roi_bw_hz = 12000.0f; break;
        case SIGLAB_BW_24K:  roi_bw_hz = 24000.0f; break;
        default:             roi_bw_hz = 8000.0f;  break; /* Auto initial window */
    }
    int half_bins = (int)ceilf((roi_bw_hz * 0.5f) / bin_hz);
    if (half_bins < 4) half_bins = 4;
    int b_lo = cbin - half_bins; if (b_lo < 2) b_lo = 2;
    int b_hi = cbin + half_bins; if (b_hi > N - 3) b_hi = N - 3;

    /* Find refined peak inside ROI */
    int   pbin = cbin;
    float pmax = -200.0f;
    for (int i = b_lo; i <= b_hi; i++) {
        if (smooth_db[i] > pmax) {
            pmax = smooth_db[i];
            pbin = i;
        }
    }
    /* Parabolic interpolation for peak offset */
    float pfrac = 0.0f;
    if (pbin > 1 && pbin < N - 2) {
        float y0 = smooth_db[pbin - 1], y1 = smooth_db[pbin], y2 = smooth_db[pbin + 1];
        float den = y0 - 2.0f * y1 + y2;
        if (fabsf(den) > 1e-5f) pfrac = clampf(0.5f * (y0 - y2) / den, -0.5f, 0.5f);
    }
    int32_t peak_off_hz = (int32_t)lrintf((((float)pbin + pfrac) - (float)N * 0.5f) * bin_hz);
    float   snr_db      = pmax - noise_db;

    /* Auto-expand/shrink ROI tightly around contiguous signal above noise + 3 dB */
    if (bwm == SIGLAB_BW_AUTO && snr_db >= 5.5f) {
        float thr = noise_db + 3.5f;
        int sl = pbin, sr = pbin;
        int gap = 0;
        while (sl > 2 && (pbin - sl) * bin_hz < 12000.0f) {
            if (smooth_db[sl - 1] >= thr) { sl--; gap = 0; }
            else if (++gap <= 3) { sl--; }
            else { sl += gap - 1; break; }
        }
        gap = 0;
        while (sr < N - 3 && (sr - pbin) * bin_hz < 12000.0f) {
            if (smooth_db[sr + 1] >= thr) { sr++; gap = 0; }
            else if (++gap <= 3) { sr++; }
            else { sr -= gap - 1; break; }
        }
        int pad = 3;
        b_lo = sl - pad; if (b_lo < 2) b_lo = 2;
        b_hi = sr + pad; if (b_hi > N - 3) b_hi = N - 3;
        roi_bw_hz = (float)(b_hi - b_lo + 1) * bin_hz;
        if (roi_bw_hz < 600.0f) roi_bw_hz = 600.0f;
    }

    /* 3. ITU-R 99% OBW, -6 dB / -26 dB BW, Spectral Flatness, Crest Factor */
    float sig_lin[RF_NFFT_MAX];
    float total_p = 0.0f;
    float sum_log = 0.0f;
    int   nb      = b_hi - b_lo + 1;
    float lin_max = 0.0f;

    for (int i = b_lo; i <= b_hi; i++) {
        float excess = g_rf_ema[i] - noise_lin * 1.15f;
        if (excess < 0.0f) excess = 0.0f;
        sig_lin[i - b_lo] = excess;
        total_p += excess;
        if (g_rf_ema[i] > lin_max) lin_max = g_rf_ema[i];
        sum_log += logf(g_rf_ema[i] + 1e-24f);
    }

    float obw99_hz = 0.0f, bw6_hz = 0.0f, bw26_hz = 0.0f;
    if (total_p > 0.0f) {
        float acc = 0.0f;
        int   i005 = b_lo, i995 = b_hi;
        bool  got0 = false;
        for (int i = b_lo; i <= b_hi; i++) {
            acc += sig_lin[i - b_lo];
            if (!got0 && acc >= 0.005f * total_p) { i005 = i; got0 = true; }
            if (acc >= 0.995f * total_p) { i995 = i; break; }
        }
        obw99_hz = (float)(i995 - i005 + 1) * bin_hz;
    }

    /* -6 dB and -26 dB bandwidths */
    int l6 = pbin, r6 = pbin, l26 = pbin, r26 = pbin;
    for (int i = b_lo; i <= pbin; i++) {
        if (smooth_db[i] >= pmax - 6.0f) { l6 = i; break; }
    }
    for (int i = b_hi; i >= pbin; i--) {
        if (smooth_db[i] >= pmax - 6.0f) { r6 = i; break; }
    }
    float thr26 = pmax - 26.0f;
    if (thr26 < noise_db + 2.0f) thr26 = noise_db + 2.0f;
    for (int i = b_lo; i <= pbin; i++) {
        if (smooth_db[i] >= thr26) { l26 = i; break; }
    }
    for (int i = b_hi; i >= pbin; i--) {
        if (smooth_db[i] >= thr26) { r26 = i; break; }
    }
    bw6_hz  = (float)(r6 - l6 + 1) * bin_hz;
    bw26_hz = (float)(r26 - l26 + 1) * bin_hz;

    /* Spectral flatness (geometric mean / arithmetic mean in active channel) */
    float arith = 0.0f;
    for (int i = b_lo; i <= b_hi; i++) arith += g_rf_ema[i];
    arith /= (float)(nb > 0 ? nb : 1);
    float geom     = expf(sum_log / (float)(nb > 0 ? nb : 1));
    float flatness = clampf(arith > 1e-24f ? (geom / arith) : 1.0f, 0.0f, 1.0f);
    float crest_db = (arith > 1e-24f) ? 10.0f * log10f(lin_max / arith) : 0.0f;

    /* 4. Spectral Symmetry P around cursor (or peak when far from VFO) */
    int sym_center = (abs(cur_hz) <= 400) ? cbin : pbin;
    int sym_w      = (int)ceilf((obw99_hz > 800.0f ? obw99_hz : 2800.0f) / bin_hz);
    if (sym_w > N / 8) sym_w = N / 8;
    float pl = 0.0f, pu = 0.0f;
    for (int d = 2; d <= sym_w; d++) {
        if (sym_center - d >= 0) {
            float e = g_rf_ema[sym_center - d] - noise_lin;
            if (e > 0.0f) pl += e;
        }
        if (sym_center + d < N) {
            float e = g_rf_ema[sym_center + d] - noise_lin;
            if (e > 0.0f) pu += e;
        }
    }
    float sym_p = (pl + pu > 1e-20f) ? ((pl - pu) / (pl + pu)) : 0.0f;

    /* 5. ACPR (Adjacent Channel Power Ratio): compare main [b_lo..b_hi] vs lower/upper adjacent equal-width bands */
    int ch_w = b_hi - b_lo + 1;
    if (ch_w < 6) ch_w = 6;
    float p_main = 0.0f, p_adj_l = 0.0f, p_adj_u = 0.0f;
    for (int i = b_lo; i <= b_hi; i++) p_main += g_rf_ema[i];
    int al0 = b_lo - ch_w; if (al0 < 0) al0 = 0;
    int al1 = b_lo - 1;
    int au0 = b_hi + 1;
    int au1 = b_hi + ch_w; if (au1 >= N) au1 = N - 1;
    for (int i = al0; i <= al1; i++) p_adj_l += g_rf_ema[i];
    for (int i = au0; i <= au1; i++) p_adj_u += g_rf_ema[i];
    /* Scale if clipped at edge */
    if (al1 >= al0 && (al1 - al0 + 1) < ch_w) p_adj_l *= (float)ch_w / (float)(al1 - al0 + 1);
    if (au1 >= au0 && (au1 - au0 + 1) < ch_w) p_adj_u *= (float)ch_w / (float)(au1 - au0 + 1);
    float acpr_l = (p_main > 1e-24f && p_adj_l > 1e-24f) ? 10.0f * log10f(p_adj_l / p_main) : -60.0f;
    float acpr_u = (p_main > 1e-24f && p_adj_u > 1e-24f) ? 10.0f * log10f(p_adj_u / p_main) : -60.0f;

    /* 6. Harmonic / RFI Comb Matcher across peaks */
    int   best_comb_n = 0;
    float best_comb_step = 0.0f;
    if (pn >= 3) {
        /* Test spacings between pairs of detected peaks */
        for (int i = 0; i < pn; i++) {
            for (int j = i + 1; j < pn; j++) {
                float step = fabsf((float)(peaks[i].offset_hz - peaks[j].offset_hz));
                if (step < 1500.0f || step > 25000.0f) continue;
                int hits = 0;
                for (int k = 0; k < pn; k++) {
                    float d = fabsf((float)(peaks[k].offset_hz - peaks[i].offset_hz));
                    float mult = roundf(d / step);
                    if (fabsf(d - mult * step) <= 220.0f) hits++;
                }
                if (hits > best_comb_n || (hits == best_comb_n && step < best_comb_step)) {
                    best_comb_n = hits;
                    best_comb_step = step;
                }
            }
        }
    }

    /* 7. Build complete double-buffered report */
    siglab_report_t rep;
    memset(&rep, 0, sizeof(rep));
    rep.valid       = true;
    rep.tx          = tx;
    rep.center_hz   = center_hz;
    rep.span_hz     = span_hz;
    rep.cursor_hz   = cur_hz;
    rep.peak_off_hz = peak_off_hz;
    rep.noise_db    = noise_db;
    rep.peak_db     = pmax;
    rep.snr_db      = snr_db;
    rep.roi_bw_hz   = roi_bw_hz;

    rep.obw99_hz     = obw99_hz;
    rep.bw6_hz       = bw6_hz;
    rep.bw26_hz      = bw26_hz;
    rep.acpr_low_dbc = clampf(acpr_l, -70.0f, 10.0f);
    rep.acpr_hi_dbc  = clampf(acpr_u, -70.0f, 10.0f);
    rep.sym_p        = clampf(sym_p, -1.0f, 1.0f);
    rep.flatness     = flatness;
    rep.crest_db     = crest_db;

    rep.comb_count   = best_comb_n >= 3 ? best_comb_n : 0;
    rep.comb_step_hz = best_comb_step;
    rep.peak_n       = pn;
    for (int i = 0; i < pn; i++) rep.peaks[i] = peaks[i];

    /* Copy IQ instantaneous stats */
    if (g_iq.valid) {
        rep.env_sigma     = g_iq.env_sigma;
        rep.env_kurt      = g_iq.env_kurt;
        rep.am_pos_pct    = g_iq.am_pos_pct;
        rep.am_neg_pct    = g_iq.am_neg_pct;
        rep.freq_sigma_hz = g_iq.freq_sigma_hz;
        rep.chirp_khz_s   = g_iq.chirp_khz_s;
        memcpy(rep.iq_re, g_iq.iq_re, sizeof(rep.iq_re));
        memcpy(rep.iq_im, g_iq.iq_im, sizeof(rep.iq_im));
        memcpy(rep.env_trace, g_iq.env_trace, sizeof(rep.env_trace));
        memcpy(rep.freq_trace, g_iq.freq_trace, sizeof(rep.freq_trace));
    }

    /* Copy latest continuous audio cyclic + passband snapshot */
    pthread_mutex_lock(&g_aud_mux);
    rep.audio_valid    = g_aud.valid;
    rep.cyc_rate_hz    = g_aud.cyc_rate_hz;
    rep.cyc_snr_db     = g_aud.cyc_snr_db;
    memcpy(rep.cyc_tag, g_aud.cyc_tag, sizeof(rep.cyc_tag));
    rep.fsk_shift_hz   = g_aud.fsk_shift_hz;
    rep.tone_count     = g_aud.tone_count;
    rep.imd_valid      = g_aud.imd_valid;
    rep.imd_f1_hz      = g_aud.imd_f1_hz;
    rep.imd_f2_hz      = g_aud.imd_f2_hz;
    rep.imd3_lo_dbc    = g_aud.imd3_lo_dbc;
    rep.imd3_hi_dbc    = g_aud.imd3_hi_dbc;
    rep.imd3_worst_dbc = g_aud.imd3_worst_dbc;
    memcpy(rep.cyc_db, g_aud.cyc_db, sizeof(rep.cyc_db));
    memcpy(rep.aud_db, g_aud.aud_db, sizeof(rep.aud_db));
    pthread_mutex_unlock(&g_aud_mux);

    rep.cyc_max_hz = (float)SIGLAB_CYC_BINS * (CYC_FS / (float)CYC_NFFT) * 2.0f;
    rep.aud_max_hz = (float)SIGLAB_AUD_BINS * (AUD_FS / (float)AUD_NFFT) * 2.0f;

    /* Decimate 1024-pt RF spectrum -> 512 display bins (peak-preserve per pair!) */
    for (int i = 0; i < SIGLAB_RF_BINS; i++) {
        int k0 = (i * N) / SIGLAB_RF_BINS;
        int k1 = ((i + 1) * N) / SIGLAB_RF_BINS - 1;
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

    classify_signal(&rep);

    pthread_mutex_lock(&g_rep_mux);
    rep.seq = g_rep.seq + 1;
    g_rep = rep;
    pthread_mutex_unlock(&g_rep_mux);
}
