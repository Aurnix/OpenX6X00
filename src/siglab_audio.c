/*
 *  SPDX-License-Identifier: LGPL-2.1-or-later
 *
 *  OpenX6X00 Turbo - SigLab v2 Continuous Analytic Audio Forensics Engine (11.025 kHz)
 *  Extracts: 4096-pt passband FFT (2.69 Hz/bin), spectral flux, tone-grid autocorrelation,
 *  IMD3, triple cyclic FFTs (low-rate env + df_i/dt transition energy 0.7-275 Hz,
 *  high-rate env + df_i/dt 250-2900 Hz), EMA-averaged in-band z^1/z^2/z^4 carrier recovery
 *  & cumulants (|C20|, |C40|, C42), power-weighted inst-freq PDF modality,
 *  OFDM CP autocorrelation (periodic-train rejected), speech pitch, CW bimodal dit-WPM.
 */

#include "siglab_internal.h"
#include "siglab_comint.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef HAVE_FFTW3F
#include <fftw3.h>
#else
#include <liquid/liquid.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define AUD_FS          11025.0f
#define AUD_NFFT        4096        /* 2.69165 Hz/bin */
#define AUD_HOP         512         /* ~21.5 Hz update */
#define AUD_HALF        (AUD_NFFT / 2)
#define AUD_BIN_HZ      (AUD_FS / (float)AUD_NFFT)

#define HILB_TAPS       63
#define HILB_HALF       31
#define HILB_RING       64          /* power-of-2 ring -> branchless & HILB_MASK */
#define HILB_MASK       (HILB_RING - 1)

#define CYC_DECIM       16          /* 11025 / 16 = 689.0625 Hz */
#define CYC_FS          (AUD_FS / (float)CYC_DECIM)
#define CYC_NFFT        2048        /* 0.33646 Hz/bin, 2.97 s window */
#define CYC_HOP         128         /* ~5.38 Hz update */
#define CYC_BIN_HZ      (CYC_FS / (float)CYC_NFFT)
#define CYC_MAX_HZ      275.0f

#define HCYC_NFFT       2048        /* 5.383 Hz/bin up to 5512 Hz */
#define HCYC_HOP        1024        /* ~10.8 Hz update */

#define BB_NFFT         1024        /* complex z^1/z^2/z^4 FFT */
#define BB_RING         2048
#define BB_HOP          512         /* ~21.5 Hz -> fast EMA convergence of z^2/z^4 */
#define BB_DEC4_RING    512         /* 2756.25 Hz for OFDM CP autocorrelation */

typedef struct {
    float b0, b1, b2, a1, a2;
    float z1r, z2r, z1i, z2i;
} cpx_biquad_t;

static pthread_mutex_t   g_aud_lock      = PTHREAD_MUTEX_INITIALIZER;
static atomic_bool       g_inited        = ATOMIC_VAR_INIT(false);
static atomic_bool       g_aud_reset_req = ATOMIC_VAR_INIT(false);
static atomic_int        g_aud_pb_lo     = ATOMIC_VAR_INIT(120);
static atomic_int        g_aud_pb_hi     = ATOMIC_VAR_INIT(3200);
static atomic_bool       g_subchan_narrow = ATOMIC_VAR_INIT(false);
static atomic_uint_least32_t g_meta_rf_hz = ATOMIC_VAR_INIT(0);
static atomic_int        g_meta_rmode    = ATOMIC_VAR_INIT(2);
static atomic_int        g_meta_mod      = ATOMIC_VAR_INIT(SIGLAB_MOD_NOISE);
static siglab_aud_snap_t g_snap;

/* Audio-thread-private shadow scalars (zero cross-thread races with siglab_audio_reset) */
static float g_priv_obw       = 0.0f;
static float g_priv_flux      = 0.0f;
static bool  g_priv_valid     = false;
static float g_priv_cyc_rate  = 0.0f;
static float g_priv_cyc_snr   = 0.0f;
static bool  g_priv_cyc_ff    = false;
static float g_priv_hcyc_rate = 0.0f;
static float g_priv_hcyc_snr  = 0.0f;
static bool  g_z_last_dec     = false;
static float g_comint_buf_re[512];
static float g_comint_buf_im[512];
static int   g_comint_buf_n   = 0;

/* Windows & Hilbert coefficients */
static float g_hilb_coeff[HILB_TAPS];
static float g_win4096[AUD_NFFT];
static float g_win2048[CYC_NFFT];
static float g_win1024[BB_NFFT];

/* Audio thread state */
static float g_hilb_buf[HILB_RING];
static int   g_hilb_pos = 0;

static float g_aud_ring[AUD_NFFT];
static int   g_aud_pos    = 0;
static int   g_aud_filled = 0;
static int   g_aud_hop    = 0;
static float g_aud_psd_ema[AUD_HALF];
static float g_aud_prev_norm[AUD_HALF];
static bool  g_aud_ema_init = false;

static float g_env_ring[HCYC_NFFT];
static float g_dfi_ring[HCYC_NFFT];
static int   g_env_pos    = 0;
static int   g_env_filled = 0;
static int   g_env_hop    = 0;
static float g_hcyc_ema[HCYC_NFFT / 2];
static float g_hdfi_ema[HCYC_NFFT / 2];
static bool  g_hcyc_init  = false;

static float g_cyc_env_raw[CYC_NFFT];
static float g_cyc_dfi_raw[CYC_NFFT];
static int   g_cyc_pos    = 0;
static int   g_cyc_filled = 0;
static int   g_cyc_hop    = 0;
static float g_cyc_env_acc = 0.0f;
static int   g_cyc_dec_cnt = 0;
static float g_cyc_psd_ema[CYC_NFFT / 2];
static float g_fcyc_psd_ema[CYC_NFFT / 2];
static bool  g_cyc_ema_init = false;

/* Continuous baseband state */
static float        g_bb_fc_hz     = 1200.0f;
static bool         g_bb_fc_locked = false;
static float        g_bb_lpf_hz    = 1400.0f;
static float        g_bb_nco_r     = 1.0f;
static float        g_bb_nco_i     = 0.0f;
static int          g_bb_nco_cnt   = 0;
static cpx_biquad_t g_bb_lpf;
static float        g_bb_re[BB_RING];
static float        g_bb_im[BB_RING];
static int          g_bb_pos       = 0;
static int          g_bb_filled    = 0;
static int          g_bb_hop       = 0;
static float        g_bb_prev_r    = 1.0f, g_bb_prev_i = 0.0f;
static float        g_bb_prev_fi   = 0.0f;
static float        g_bb_rms_ema   = 0.01f;

/* Averaged z^1/z^2/z^4 power spectra (averages out random QPSK/FSK symbol variance!) */
static float        g_z1_psd_ema[BB_NFFT];
static float        g_z2_psd_ema[BB_NFFT];
static float        g_z4_psd_ema[BB_NFFT];
static bool         g_z_ema_init   = false;

static float        g_dec4_ar = 0.0f, g_dec4_ai = 0.0f;
static int          g_dec4_cnt = 0;

/* 1024-pt decimated baseband ring (2756.25 Hz -> 2.69 Hz/bin, 371 ms for sharp z^2/z^4 + OFDM CP!) */
static float        g_zdec_re[BB_NFFT];
static float        g_zdec_im[BB_NFFT];
static int          g_zdec_pos = 0, g_zdec_filled = 0;

static float        g_cyc_fi_acc = 0.0f;
static float        g_cyc_fi_prev = 0.0f;
static float        g_cyc_fi_smooth = 0.0f;
static float        g_cyc_fi_slow   = 0.0f;
static float        g_cyc_fslow_ring[CYC_NFFT];

static float        g_fhist_acc[SIGLAB_FHIST_BINS];
static float        g_fhist_span = 400.0f;
static bool         g_fhist_init = false;

#ifdef HAVE_FFTW3F
static float         *g_r4096_in  = NULL;
static fftwf_complex *g_r4096_out = NULL;
static fftwf_plan     g_r4096_plan = NULL;

static float         *g_r2048_in  = NULL;
static fftwf_complex *g_r2048_out = NULL;
static fftwf_plan     g_r2048_plan = NULL;

static fftwf_complex *g_c1024_in  = NULL;
static fftwf_complex *g_c1024_out = NULL;
static fftwf_plan     g_c1024_plan = NULL;
#else
static float _Complex g_l4096_in[AUD_NFFT], g_l4096_out[AUD_NFFT];
static fftplan        g_l4096_plan = NULL;
static float _Complex g_l2048_in[CYC_NFFT], g_l2048_out[CYC_NFFT];
static fftplan        g_l2048_plan = NULL;
static float _Complex g_l1024_in[BB_NFFT], g_l1024_out[BB_NFFT];
static fftplan        g_l1024_plan = NULL;
#endif

static float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

/* O(N) in-place Hoare quickselect (zero qsort callback overhead on Cortex-A7; bit-exact order statistic) */
static float select_kth_f32(float *a, int n, int k) {
    if (n <= 0) return 0.0f;
    if (k < 0) k = 0;
    if (k >= n) k = n - 1;
    int lo = 0, hi = n - 1;
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        float pivot = a[mid];
        int i = lo, j = hi;
        while (i <= j) {
            while (a[i] < pivot) i++;
            while (a[j] > pivot) j--;
            if (i <= j) {
                float t = a[i]; a[i] = a[j]; a[j] = t;
                i++; j--;
            }
        }
        if (k <= j) hi = j;
        else if (k >= i) lo = i;
        else break;
    }
    return a[k];
}

static float bessel_i0(float x) {
    float sum = 1.0f, term = 1.0f, half = 0.5f * x;
    for (int k = 1; k <= 16; k++) {
        term *= (half / (float)k);
        sum += term * term;
    }
    return sum;
}

static void biquad_set_lpf(cpx_biquad_t *q, float fc_hz, float fs_hz) {
    float f = clampf(fc_hz, 80.0f, 0.42f * fs_hz);
    float w0 = 2.0f * (float)M_PI * f / fs_hz;
    float cw = cosf(w0), sw = sinf(w0);
    float alpha = sw / 1.41421356f;
    float a0 = 1.0f + alpha;
    q->b0 = ((1.0f - cw) * 0.5f) / a0;
    q->b1 = (1.0f - cw) / a0;
    q->b2 = q->b0;
    q->a1 = (-2.0f * cw) / a0;
    q->a2 = (1.0f - alpha) / a0;
}

static inline void biquad_step(cpx_biquad_t *q, float xr, float xi, float *yr, float *yi) {
    float or_ = q->b0 * xr + q->z1r;
    q->z1r    = q->b1 * xr - q->a1 * or_ + q->z2r;
    q->z2r    = q->b2 * xr - q->a2 * or_;

    float oi_ = q->b0 * xi + q->z1i;
    q->z1i    = q->b1 * xi - q->a1 * oi_ + q->z2i;
    q->z2i    = q->b2 * xi - q->a2 * oi_;

    *yr = or_;
    *yi = oi_;
}

static void tag_cyclic_rate(float hz, float snr, float h_hz, float h_snr, char *out, size_t n) {
    if (h_snr >= 7.0f) {
        if (fabsf(h_hz - 2400.0f) <= 45.0f) { snprintf(out, n, "STANAG 2400"); return; }
        if (fabsf(h_hz - 1800.0f) <= 40.0f) { snprintf(out, n, "HFDL 1800");   return; }
        if (fabsf(h_hz - 1200.0f) <= 35.0f) { snprintf(out, n, "PSK 1200");    return; }
        if (fabsf(h_hz - 300.0f)  <= 16.0f) { snprintf(out, n, "PKT 300 Bd");  return; }
    }
    if (snr < 5.5f || hz < 0.8f) { snprintf(out, n, "--"); return; }
    static const struct { float f; float tol; const char *tag; } tab[] = {
        {   1.000f, 0.22f, "WWV 1 Hz"    },
        {   1.465f, 0.25f, "WSPR 1.46"   },
        {   2.000f, 0.25f, "WEFAX 2 Hz"  },
        {   2.692f, 0.30f, "JT65 2.69"   },
        {   6.250f, 0.45f, "FT8 6.25"    },
        {  15.625f, 0.60f, "JS8 15.6"    },
        {  20.833f, 0.70f, "FT4 20.8"    },
        {  31.250f, 0.75f, "PSK31"       },
        {  45.450f, 0.90f, "RTTY 45.45"  },
        {  50.000f, 0.80f, "50 Hz/Bd"    },
        {  60.000f, 0.90f, "HUM 60 Hz"   },
        {  62.500f, 1.00f, "PSK63"       },
        {  75.000f, 1.20f, "RTTY 75"     },
        { 100.000f, 1.40f, "DSC/100 Bd"  },
        { 120.000f, 1.50f, "HUM 120 Hz"  },
        { 125.000f, 1.60f, "ALE/125 Bd"  },
        { 180.000f, 2.00f, "HUM 180 Hz"  },
        { 240.000f, 2.50f, "HUM 240 Hz"  },
    };
    for (size_t i = 0; i < sizeof(tab) / sizeof(tab[0]); i++) {
        if (fabsf(hz - tab[i].f) <= tab[i].tol) {
            snprintf(out, n, "%s", tab[i].tag);
            return;
        }
    }
    snprintf(out, n, "%.1f Hz", hz);
}

void siglab_audio_init(void) {
    if (atomic_load_explicit(&g_inited, memory_order_acquire)) return;

    float i0b = bessel_i0(6.0f);
    for (int i = 0; i < HILB_TAPS; i++) {
        int k = i - HILB_HALF;
        if ((k & 1) != 0) {
            float u = (float)(2 * i) / (float)(HILB_TAPS - 1) - 1.0f;
            float w = bessel_i0(6.0f * sqrtf(fmaxf(0.0f, 1.0f - u * u))) / i0b;
            g_hilb_coeff[i] = w * (2.0f / ((float)M_PI * (float)k));
        } else {
            g_hilb_coeff[i] = 0.0f;
        }
    }
    for (int i = 0; i < AUD_NFFT; i++)
        g_win4096[i] = 0.5f - 0.5f * cosf(2.0f * (float)M_PI * (float)i / (float)(AUD_NFFT - 1));
    for (int i = 0; i < CYC_NFFT; i++)
        g_win2048[i] = 0.5f - 0.5f * cosf(2.0f * (float)M_PI * (float)i / (float)(CYC_NFFT - 1));
    for (int i = 0; i < BB_NFFT; i++)
        g_win1024[i] = 0.5f - 0.5f * cosf(2.0f * (float)M_PI * (float)i / (float)(BB_NFFT - 1));

#ifdef HAVE_FFTW3F
    g_r4096_in   = (float *)fftwf_malloc(sizeof(float) * AUD_NFFT);
    g_r4096_out  = (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * (AUD_HALF + 1));
    g_r4096_plan = fftwf_plan_dft_r2c_1d(AUD_NFFT, g_r4096_in, g_r4096_out, FFTW_ESTIMATE);

    g_r2048_in   = (float *)fftwf_malloc(sizeof(float) * CYC_NFFT);
    g_r2048_out  = (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * (CYC_NFFT / 2 + 1));
    g_r2048_plan = fftwf_plan_dft_r2c_1d(CYC_NFFT, g_r2048_in, g_r2048_out, FFTW_ESTIMATE);

    g_c1024_in   = (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * BB_NFFT);
    g_c1024_out  = (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * BB_NFFT);
    g_c1024_plan = fftwf_plan_dft_1d(BB_NFFT, g_c1024_in, g_c1024_out, FFTW_FORWARD, FFTW_ESTIMATE);
#else
    g_l4096_plan = fft_create_plan(AUD_NFFT, g_l4096_in, g_l4096_out, LIQUID_FFT_FORWARD, 0);
    g_l2048_plan = fft_create_plan(CYC_NFFT, g_l2048_in, g_l2048_out, LIQUID_FFT_FORWARD, 0);
    g_l1024_plan = fft_create_plan(BB_NFFT,  g_l1024_in, g_l1024_out, LIQUID_FFT_FORWARD, 0);
#endif
    biquad_set_lpf(&g_bb_lpf, g_bb_lpf_hz, AUD_FS);
    atomic_store_explicit(&g_inited, true, memory_order_release);
}

static void audio_reset_internal(void) {
    memset(g_hilb_buf, 0, sizeof(g_hilb_buf));
    g_hilb_pos = 0;

    g_priv_obw      = 0.0f;
    g_priv_flux     = 0.0f;
    g_priv_valid    = false;
    g_priv_cyc_rate  = 0.0f;
    g_priv_cyc_snr   = 0.0f;
    g_priv_cyc_ff    = false;
    g_priv_hcyc_rate = 0.0f;
    g_priv_hcyc_snr  = 0.0f;
    g_z_last_dec     = false;
    g_comint_buf_n   = 0;

    memset(g_aud_ring, 0, sizeof(g_aud_ring));
    g_aud_pos = g_aud_filled = g_aud_hop = 0;
    g_aud_ema_init = false;

    memset(g_env_ring, 0, sizeof(g_env_ring));
    memset(g_dfi_ring, 0, sizeof(g_dfi_ring));
    g_env_pos = g_env_filled = g_env_hop = 0;
    g_hcyc_init = false;

    memset(g_cyc_env_raw, 0, sizeof(g_cyc_env_raw));
    memset(g_cyc_dfi_raw, 0, sizeof(g_cyc_dfi_raw));
    g_cyc_pos = g_cyc_filled = g_cyc_hop = 0;
    g_cyc_env_acc = 0.0f;
    g_cyc_dec_cnt = 0;
    g_cyc_ema_init = false;

    g_bb_fc_hz = 1200.0f;
    g_bb_fc_locked = false;
    g_bb_lpf_hz = 1400.0f;
    g_bb_nco_r = 1.0f;
    g_bb_nco_i = 0.0f;
    g_bb_nco_cnt = 0;
    memset(&g_bb_lpf, 0, sizeof(g_bb_lpf));
    biquad_set_lpf(&g_bb_lpf, g_bb_lpf_hz, AUD_FS);
    g_bb_pos = g_bb_filled = g_bb_hop = 0;
    g_bb_prev_r = 1.0f; g_bb_prev_i = 0.0f;
    g_bb_prev_fi = 0.0f;
    g_bb_rms_ema = 0.01f;
    g_z_ema_init = false;

    g_dec4_ar = g_dec4_ai = 0.0f;
    g_dec4_cnt = 0;
    g_zdec_pos = g_zdec_filled = 0;
    g_cyc_fi_acc = g_cyc_fi_prev = g_cyc_fi_smooth = g_cyc_fi_slow = 0.0f;
    memset(g_cyc_fslow_ring, 0, sizeof(g_cyc_fslow_ring));

    memset(g_fhist_acc, 0, sizeof(g_fhist_acc));
    g_fhist_span = 400.0f;
    g_fhist_init = false;
}

void siglab_audio_set_passband(int32_t lo_hz, int32_t hi_hz) {
    if (lo_hz < (int32_t)SIGLAB_AUD_MIN_HZ) lo_hz = (int32_t)SIGLAB_AUD_MIN_HZ;
    if (lo_hz > 2600) lo_hz = 2600;
    if (hi_hz > (int32_t)SIGLAB_AUD_MAX_HZ) hi_hz = (int32_t)SIGLAB_AUD_MAX_HZ;
    if (hi_hz < lo_hz + 160) hi_hz = lo_hz + 160;
    if (hi_hz > (int32_t)SIGLAB_AUD_MAX_HZ) hi_hz = (int32_t)SIGLAB_AUD_MAX_HZ;
    atomic_store_explicit(&g_aud_pb_lo, lo_hz, memory_order_relaxed);
    atomic_store_explicit(&g_aud_pb_hi, hi_hz, memory_order_relaxed);
}

void siglab_audio_set_subchan_mode(bool narrow_isolate) {
    atomic_store_explicit(&g_subchan_narrow, narrow_isolate, memory_order_relaxed);
}

void siglab_audio_set_rf_meta(uint32_t center_rf_hz, int radio_mode, siglab_mod_t stage1_mod) {
    atomic_store_explicit(&g_meta_rf_hz, center_rf_hz, memory_order_relaxed);
    atomic_store_explicit(&g_meta_rmode, radio_mode, memory_order_relaxed);
    atomic_store_explicit(&g_meta_mod,   (int)stage1_mod, memory_order_relaxed);
}

void siglab_audio_reset(void) {
    pthread_mutex_lock(&g_aud_lock);
    memset(&g_snap, 0, sizeof(g_snap));
    g_snap.fhist_span_hz = 400.0f;
    snprintf(g_snap.cyc_tag, sizeof(g_snap.cyc_tag), "--");
    pthread_mutex_unlock(&g_aud_lock);
    /* Defer internal ring/filter reset to the audio thread so retunes never race siglab_audio_push() */
    atomic_store_explicit(&g_aud_reset_req, true, memory_order_release);
}

static void run_r2048_mag2(const float *ring, int pos, float *mag2_out) {
    float mean = 0.0f;
    for (int i = 0; i < CYC_NFFT; i++) mean += ring[i];
    mean /= (float)CYC_NFFT;

#ifdef HAVE_FFTW3F
    for (int i = 0; i < CYC_NFFT; i++)
        g_r2048_in[i] = (ring[(pos + i) & (CYC_NFFT - 1)] - mean) * g_win2048[i];
    fftwf_execute(g_r2048_plan);
    for (int k = 0; k < CYC_NFFT / 2; k++) {
        float re = g_r2048_out[k][0], im = g_r2048_out[k][1];
        mag2_out[k] = re * re + im * im;
    }
#else
    for (int i = 0; i < CYC_NFFT; i++)
        g_l2048_in[i] = (ring[(pos + i) & (CYC_NFFT - 1)] - mean) * g_win2048[i];
    fft_execute(g_l2048_plan);
    for (int k = 0; k < CYC_NFFT / 2; k++) {
        float re = crealf(g_l2048_out[k]), im = cimagf(g_l2048_out[k]);
        mag2_out[k] = re * re + im * im;
    }
#endif
}

static int extract_cyc_peaks(const float *psd_ema, float bin_hz, int b_lo, int b_hi,
                             bool from_freq, siglab_cyc_pk_t *top_out, int max_top,
                             float *disp_db) {
    float sorted[1024];
    int n_sort = 0;
    for (int k = b_lo; k <= b_hi && n_sort < 1024; k++)
        sorted[n_sort++] = psd_ema[k];
    float med = fmaxf(select_kth_f32(sorted, n_sort, n_sort / 2), 1e-18f);

    if (disp_db) {
        for (int i = 0; i < SIGLAB_CYC_BINS; i++) {
            int k0 = b_lo + (i * (b_hi - b_lo)) / SIGLAB_CYC_BINS;
            int k1 = b_lo + ((i + 1) * (b_hi - b_lo)) / SIGLAB_CYC_BINS;
            if (k1 <= k0) k1 = k0 + 1;
            if (k1 > b_hi) k1 = b_hi;
            float mx = psd_ema[k0];
            for (int k = k0 + 1; k <= k1; k++) if (psd_ema[k] > mx) mx = psd_ema[k];
            disp_db[i] = clampf(10.0f * log10f(mx / med + 1e-9f), -4.0f, 36.0f);
        }
    }

    int found = 0;
    bool used[1024];
    memset(used, 0, sizeof(used));
    for (int t = 0; t < max_top; t++) {
        int best_k = -1;
        float best_v = 0.0f;
        /* Start at b_lo + 1 (when b_lo=2 -> k=3 = 1.01 Hz is INCLUDED!) */
        for (int k = b_lo + 1; k < b_hi; k++) {
            if (used[k]) continue;
            float v = psd_ema[k];
            if (v > best_v && v >= psd_ema[k - 1] && v >= psd_ema[k + 1]) {
                best_v = v;
                best_k = k;
            }
        }
        if (best_k < 0) break;
        float snr = 10.0f * log10f(best_v / med + 1e-9f);
        if (snr < 4.5f) break;

        float a = logf(psd_ema[best_k - 1] + 1e-18f);
        float b = logf(psd_ema[best_k]     + 1e-18f);
        float c = logf(psd_ema[best_k + 1] + 1e-18f);
        float d = a - 2.0f * b + c;
        float delta = (fabsf(d) > 1e-9f) ? clampf(0.5f * (a - c) / d, -0.5f, 0.5f) : 0.0f;
        top_out[found].hz        = ((float)best_k + delta) * bin_hz;
        top_out[found].snr_db    = snr;
        top_out[found].from_freq = from_freq;
        found++;

        int mask_lo = best_k - 2; if (mask_lo < 0) mask_lo = 0;
        int mask_hi = best_k + 2; if (mask_hi >= 1024) mask_hi = 1023;
        for (int m = mask_lo; m <= mask_hi; m++) used[m] = true;
    }
    return found;
}

static void analyze_cw_keying(int n_samp, float *key_score_out, float *duty_out, float *wpm_out) {
    if (n_samp < 256) { *key_score_out = 0.0f; *duty_out = 0.0f; *wpm_out = 0.0f; return; }
    if (n_samp > CYC_NFFT) n_samp = CYC_NFFT;
    float env[CYC_NFFT], sorted[CYC_NFFT];
    int start = (g_cyc_pos - n_samp) & (CYC_NFFT - 1);
    for (int i = 0; i < n_samp; i++) {
        float a = sqrtf(fmaxf(g_cyc_env_raw[(start + i) & (CYC_NFFT - 1)], 0.0f));
        env[i] = a;
        sorted[i] = a;
    }
    float e10 = select_kth_f32(sorted, n_samp, (n_samp * 10) / 100);
    float e90 = select_kth_f32(sorted, n_samp, (n_samp * 90) / 100);
    if (e90 < 1e-5f) { *key_score_out = 0.0f; *duty_out = 0.0f; *wpm_out = 0.0f; return; }

    float contrast = (e90 - e10) / (e90 + 1e-9f);
    float lo_band  = e10 + 0.30f * (e90 - e10);
    float hi_band  = e10 + 0.70f * (e90 - e10);
    float thresh   = e10 + 0.48f * (e90 - e10);

    int mid_cnt = 0, on_cnt = 0;
    float pulses_ms[128];
    int   n_pulses = 0, run_len = 0;
    bool  was_on = false;
    float ms_per_s = 1000.0f / CYC_FS;

    for (int i = 0; i < n_samp; i++) {
        float a = env[i];
        if (a > lo_band && a < hi_band) mid_cnt++;
        bool on = (a >= thresh);
        if (on) on_cnt++;
        if (on) {
            run_len++;
            was_on = true;
        } else if (was_on) {
            float dur = (float)run_len * ms_per_s;
            if (dur >= 18.0f && dur <= 480.0f && n_pulses < 128)
                pulses_ms[n_pulses++] = dur;
            run_len = 0;
            was_on = false;
        }
    }

    float duty = (float)on_cnt / (float)n_samp;
    float mid_frac = (float)mid_cnt / (float)n_samp;
    float sharp = clampf((0.32f - mid_frac) / 0.24f, 0.0f, 1.0f);
    float contr = clampf((contrast - 0.38f) / 0.42f, 0.0f, 1.0f);
    float d_ok  = (duty >= 0.14f && duty <= 0.78f) ? 1.0f : 0.25f;
    float p_ok  = clampf((float)n_pulses / 5.0f, 0.0f, 1.0f);

    float wpm = 0.0f;
    if (n_pulses >= 3) {
        float dit_ms = select_kth_f32(pulses_ms, n_pulses, n_pulses / 4);
        if (dit_ms >= 20.0f && dit_ms <= 220.0f)
            wpm = clampf(1200.0f / dit_ms, 5.5f, 60.0f);
    }

    *key_score_out = sharp * contr * d_ok * p_ok;
    *duty_out      = duty;
    *wpm_out       = wpm;
}

/* Local-neighborhood bin probe for slow sub-4Hz rates: compares peak against immediate
 * neighbors (k-5..k-2, k+2..k+5) so 1/f random-bit humps NEVER false-trigger WSPR/JT65/WWV! */
static float probe_cyc_bin(const float *psd, float hz, float bin_hz) {
    int k = (int)lrintf(hz / bin_hz);
    if (k < 2 || k >= CYC_NFFT / 2 - 7) return 0.0f;
    float v = psd[k];
    if (k > 2 && psd[k - 1] > v && psd[k - 1] >= psd[k - 2]) { k = k - 1; v = psd[k]; }
    else if (psd[k + 1] > v && psd[k + 1] >= psd[k + 2])     { k = k + 1; v = psd[k]; }
    if (fabsf((float)k * bin_hz - hz) > fmaxf(0.38f, 1.15f * bin_hz)) return 0.0f;
    if (v < psd[k - 1] || v < psd[k + 1]) return 0.0f;

    float nb[12];
    int nn = 0;
    for (int d = -6; d <= 6; d++) {
        if (abs(d) < 2) continue;
        int j = k + d;
        if (j >= 2 && j < CYC_NFFT / 2 - 1) nb[nn++] = psd[j];
    }
    if (nn < 3) return 0.0f;
    float loc_med = fmaxf(select_kth_f32(nb, nn, nn / 2), 1e-18f);
    return clampf(10.0f * log10f(v / loc_med + 1e-9f), 0.0f, 40.0f);
}

/* Engine B1: Low-rate dual cyclic FFT (0.7..275 Hz, 0.336 Hz/bin) — Env + df_i/dt Transition Energy! */
static void run_low_cyclic(void) {
    float env_m2[CYC_NFFT / 2];
    float dfi_m2[CYC_NFFT / 2];
    run_r2048_mag2(g_cyc_env_raw, g_cyc_pos, env_m2);
    run_r2048_mag2(g_cyc_dfi_raw, g_cyc_pos, dfi_m2);

    float a = g_cyc_ema_init ? 0.35f : 1.0f;
    for (int k = 0; k < CYC_NFFT / 2; k++) {
        g_cyc_psd_ema[k]  = g_cyc_ema_init ? (g_cyc_psd_ema[k]  * (1.0f - a) + env_m2[k] * a) : env_m2[k];
        g_fcyc_psd_ema[k] = g_cyc_ema_init ? (g_fcyc_psd_ema[k] * (1.0f - a) + dfi_m2[k] * a) : dfi_m2[k];
    }
    g_cyc_ema_init = true;

    int b_lo = 2; /* k=3 is 1.01 Hz -> catches WWV 1 Hz ticks! */
    int b_hi = (int)(CYC_MAX_HZ / CYC_BIN_HZ);
    if (b_hi > CYC_NFFT / 2 - 2) b_hi = CYC_NFFT / 2 - 2;

    float disp_env[SIGLAB_CYC_BINS], disp_fi[SIGLAB_CYC_BINS];
    siglab_cyc_pk_t epk[SIGLAB_CYC_TOP], fpk[SIGLAB_CYC_TOP];
    int ne = extract_cyc_peaks(g_cyc_psd_ema,  CYC_BIN_HZ, b_lo, b_hi, false, epk, SIGLAB_CYC_TOP, disp_env);
    int nf = extract_cyc_peaks(g_fcyc_psd_ema, CYC_BIN_HZ, b_lo, b_hi, true,  fpk, SIGLAB_CYC_TOP, disp_fi);

    /* WWV / CHU 1.00 Hz tick comb probe: 8-tooth comb (1..8 Hz) catches both narrow 5-15 ms WWV
     * ticks at low SNR (10 dB) and wide 300 ms CHU bursts while strictly rejecting non-comb AM! */
    float p_1hz = 0.0f;
    {
        float sum_r = 0.0f;
        int   hits5 = 0, hits8 = 0;
        for (int m = 1; m <= 8; m++) {
            int k = (int)lrintf((float)m / CYC_BIN_HZ);
            float pk_v = g_cyc_psd_ema[k];
            float vl   = g_cyc_psd_ema[k - 1];
            float vr   = g_cyc_psd_ema[k + 1];
            float val  = 0.5f * (vl + vr) + 1e-18f;
            float r_db = 10.0f * log10f(pk_v / val + 1e-9f);
            if (pk_v > vl && pk_v > vr && r_db >= 2.0f) {
                if (m <= 5) hits5++;
                hits8++;
                sum_r += r_db;
            }
        }
        if (hits5 >= 3 || hits8 >= 4) {
            p_1hz = clampf(sum_r * 0.38f, 0.0f, 35.0f);
        }
    }
    /* Local-baseline probes for WSPR, WEFAX, JT65, FT8, FT4 so harmonics never crowd them out! */
    float p_wspr = fmaxf(probe_cyc_bin(g_cyc_psd_ema,  1.465f, CYC_BIN_HZ),
                         probe_cyc_bin(g_fcyc_psd_ema, 1.465f, CYC_BIN_HZ));
    float p_2hz  = fmaxf(probe_cyc_bin(g_cyc_psd_ema,  2.000f, CYC_BIN_HZ),
                         probe_cyc_bin(g_fcyc_psd_ema, 2.000f, CYC_BIN_HZ));
    /* WEFAX 120 LPM 2.00 Hz scan-line comb in |df_i/dt| (2/4/6/8 Hz = k=6,12,18,24):
     * catches real white-heavy weather maps where 1500 Hz black ink is sparse (fm=1)! */
    {
        float sum_r = 0.0f;
        int   hits  = 0;
        for (int m = 1; m <= 4; m++) {
            int k = 6 * m;
            float pk_v = g_fcyc_psd_ema[k];
            float vl   = g_fcyc_psd_ema[k - 1];
            float vr   = g_fcyc_psd_ema[k + 1];
            float val  = 0.5f * (vl + vr) + 1e-18f;
            float r_db = 10.0f * log10f(pk_v / val + 1e-9f);
            if (pk_v > vl && pk_v > vr && r_db >= 2.2f) {
                hits++;
                sum_r += r_db;
            }
        }
        if (hits >= 3) {
            float p_2hz_comb = clampf(sum_r * 0.55f, 0.0f, 35.0f);
            if (p_2hz_comb > p_2hz) p_2hz = p_2hz_comb;
        }
    }
    float p_jt65 = fmaxf(probe_cyc_bin(g_cyc_psd_ema,  2.692f, CYC_BIN_HZ),
                         probe_cyc_bin(g_fcyc_psd_ema, 2.692f, CYC_BIN_HZ));
    float p_ft8  = fmaxf(probe_cyc_bin(g_cyc_psd_ema,  6.250f, CYC_BIN_HZ),
                         probe_cyc_bin(g_fcyc_psd_ema, 6.250f, CYC_BIN_HZ));
    float p_ft4  = fmaxf(probe_cyc_bin(g_cyc_psd_ema, 20.833f, CYC_BIN_HZ),
                         probe_cyc_bin(g_fcyc_psd_ema, 20.833f, CYC_BIN_HZ));

    /* Ultra-smoothed 4 Hz BW inst-freq std over LATEST 1400 samples (2.03 s, outlier-trimmed!):
     * Unmod Carrier < 0.20 Hz vs WSPR 4-FSK ~0.65-2.5 Hz! */
    float fs_buf[1400];
    int fn = 1400;
    int fbase = (g_cyc_pos - fn) & (CYC_NFFT - 1);
    for (int i = 0; i < fn; i++) fs_buf[i] = g_cyc_fslow_ring[(fbase + i) & (CYC_NFFT - 1)];
    /* Trimmed IQR-based std (10th..90th pct) via quickselect -> 100% immune to any NCO startup glitch! */
    int f_lo = fn / 10, f_hi = (fn * 9) / 10;
    (void)select_kth_f32(fs_buf, fn, f_lo);
    (void)select_kth_f32(fs_buf + f_lo, fn - f_lo, f_hi - f_lo);
    float f_med = select_kth_f32(fs_buf + f_lo, f_hi - f_lo, (f_hi - f_lo) / 2);
    float fsv = 0.0f;
    for (int i = f_lo; i < f_hi; i++) { float d = fs_buf[i] - f_med; fsv += d * d; }
    float wspr_fi_std = sqrtf(fmaxf(fsv / (float)(f_hi - f_lo), 0.0f));

    float cw_key = 0.0f, cw_duty = 0.0f, cw_wpm = 0.0f;
    analyze_cw_keying(CYC_NFFT, &cw_key, &cw_duty, &cw_wpm);

    float win_hz = 0.0f, win_snr = 0.0f;
    bool  win_ff = false;
    if (ne > 0) { win_hz = epk[0].hz; win_snr = epk[0].snr_db; win_ff = false; }
    if (nf > 0 && fpk[0].snr_db > win_snr + 1.0f) {
        win_hz = fpk[0].hz; win_snr = fpk[0].snr_db; win_ff = true;
    }

    g_priv_cyc_rate = win_hz;
    g_priv_cyc_snr  = win_snr;
    g_priv_cyc_ff   = win_ff;

    pthread_mutex_lock(&g_aud_lock);
    g_snap.cyc_rate_hz   = win_hz;
    g_snap.cyc_snr_db    = win_snr;
    g_snap.cyc_from_freq = win_ff;
    g_snap.fcyc_rate_hz  = (nf > 0) ? fpk[0].hz : 0.0f;
    g_snap.fcyc_snr_db   = (nf > 0) ? fpk[0].snr_db : 0.0f;
    g_snap.cyc_top_n     = 0;
    for (int i = 0; i < ne && g_snap.cyc_top_n < SIGLAB_CYC_TOP * 2; i++)
        g_snap.cyc_top[g_snap.cyc_top_n++] = epk[i];
    for (int i = 0; i < nf && g_snap.cyc_top_n < SIGLAB_CYC_TOP * 2; i++)
        g_snap.cyc_top[g_snap.cyc_top_n++] = fpk[i];
    g_snap.snr_1hz     = p_1hz;
    g_snap.snr_wspr    = p_wspr;
    g_snap.snr_2hz     = p_2hz;
    g_snap.snr_jt65    = p_jt65;
    g_snap.snr_ft8     = p_ft8;
    g_snap.snr_ft4     = p_ft4;
    g_snap.wspr_fi_std = wspr_fi_std;
    memcpy(g_snap.cyc_db,  disp_env, sizeof(disp_env));
    memcpy(g_snap.fcyc_db, disp_fi,  sizeof(disp_fi));
    g_snap.cw_key_score = cw_key;
    g_snap.cw_duty      = cw_duty;
    g_snap.cw_wpm       = cw_wpm;
    tag_cyclic_rate(win_hz, win_snr, g_snap.hcyc_rate_hz, g_snap.hcyc_snr_db,
                    g_snap.cyc_tag, sizeof(g_snap.cyc_tag));
    pthread_mutex_unlock(&g_aud_lock);
}

/* Engine B2: High-rate dual cyclic FFT (250..2900 Hz, 5.38 Hz/bin) — Env + df_i/dt! */
static void run_high_cyclic(void) {
    float em2[HCYC_NFFT / 2], fm2[HCYC_NFFT / 2];
    run_r2048_mag2(g_env_ring, g_env_pos, em2);
    run_r2048_mag2(g_dfi_ring, g_env_pos, fm2);
    float a = g_hcyc_init ? 0.30f : 1.0f;
    for (int k = 0; k < HCYC_NFFT / 2; k++) {
        g_hcyc_ema[k] = g_hcyc_init ? (g_hcyc_ema[k] * (1.0f - a) + em2[k] * a) : em2[k];
        g_hdfi_ema[k] = g_hcyc_init ? (g_hdfi_ema[k] * (1.0f - a) + fm2[k] * a) : fm2[k];
    }
    g_hcyc_init = true;

    float bin_hz = AUD_FS / (float)HCYC_NFFT;
    int b_lo = (int)(250.0f / bin_hz);
    int b_hi = (int)(2900.0f / bin_hz);
    siglab_cyc_pk_t hpk[1], fpk[1];
    int nh = extract_cyc_peaks(g_hcyc_ema, bin_hz, b_lo, b_hi, false, hpk, 1, NULL);
    int nf = extract_cyc_peaks(g_hdfi_ema, bin_hz, b_lo, b_hi, true,  fpk, 1, NULL);

    float hz = (nh > 0) ? hpk[0].hz : 0.0f;
    float sn = (nh > 0) ? hpk[0].snr_db : 0.0f;
    if (nf > 0 && fpk[0].snr_db > sn + 1.0f) { hz = fpk[0].hz; sn = fpk[0].snr_db; }

    /* Local-baseline probes at wideband serial-PSK symbol clocks (2400/1800/1200 Hz) so
     * low-frequency 1/f envelope rolloff near 250 Hz never shadows MIL-110A / STANAG / HFDL!
     * (Skip overriding a clean 300 Hz HF Packet peak, and omit 600 Hz which is 2x300 / 5x120 Hz.) */
    if (fabsf(hz - 300.0f) > 18.0f || sn < 10.0f) {
        static const float serial_rates[] = {2400.0f, 1800.0f, 1200.0f};
        float best_sr_hz = 0.0f, best_sr_snr = 0.0f;
        for (int i = 0; i < 3; i++) {
            float sr = serial_rates[i];
            float p_e = probe_cyc_bin(g_hcyc_ema, sr, bin_hz);
            float p_f = probe_cyc_bin(g_hdfi_ema, sr, bin_hz);
            float p   = fmaxf(p_e, p_f);
            if (p > best_sr_snr) { best_sr_snr = p; best_sr_hz = sr; }
        }
        if (best_sr_snr >= 9.0f) {
            hz = best_sr_hz;
            sn = best_sr_snr;
        }
    }

    g_priv_hcyc_rate = hz;
    g_priv_hcyc_snr  = sn;

    pthread_mutex_lock(&g_aud_lock);
    g_snap.hcyc_rate_hz = hz;
    g_snap.hcyc_snr_db  = sn;
    tag_cyclic_rate(g_snap.cyc_rate_hz, g_snap.cyc_snr_db, hz, sn,
                    g_snap.cyc_tag, sizeof(g_snap.cyc_tag));
    pthread_mutex_unlock(&g_aud_lock);
}

/* Engine B3: 4096-pt High-Res Passband Audio FFT (2.69 Hz/bin) */
static void run_audio_fft(void) {
#ifdef HAVE_FFTW3F
    for (int i = 0; i < AUD_NFFT; i++)
        g_r4096_in[i] = g_aud_ring[(g_aud_pos + i) & (AUD_NFFT - 1)] * g_win4096[i];
    fftwf_execute(g_r4096_plan);
    float mag2[AUD_HALF];
    for (int k = 0; k < AUD_HALF; k++) {
        float re = g_r4096_out[k][0], im = g_r4096_out[k][1];
        mag2[k] = re * re + im * im;
    }
#else
    for (int i = 0; i < AUD_NFFT; i++)
        g_l4096_in[i] = g_aud_ring[(g_aud_pos + i) & (AUD_NFFT - 1)] * g_win4096[i];
    fft_execute(g_l4096_plan);
    float mag2[AUD_HALF];
    for (int k = 0; k < AUD_HALF; k++) {
        float re = crealf(g_l4096_out[k]), im = cimagf(g_l4096_out[k]);
        mag2[k] = re * re + im * im;
    }
#endif

    int b0 = (int)(SIGLAB_AUD_MIN_HZ / AUD_BIN_HZ);
    int b1 = (int)(SIGLAB_AUD_MAX_HZ / AUD_BIN_HZ);
    if (b1 >= AUD_HALF - 1) b1 = AUD_HALF - 2;
    int nb = b1 - b0 + 1;

    /* Measure noise floor strictly inside the active RX filter passband so narrow CW/SSB
     * filter stopbands (-50 dB) never fake a low noise floor, and use 18th percentile so
     * wide flat 2.4 kHz signals (STANAG / VARA) don't lift the floor into the signal top! */
    int pb_lo_hz = atomic_load_explicit(&g_aud_pb_lo, memory_order_relaxed);
    int pb_hi_hz = atomic_load_explicit(&g_aud_pb_hi, memory_order_relaxed);
    int pb_pad   = (pb_hi_hz - pb_lo_hz > 700) ? 45 : 15;
    int nb0      = (int)((float)(pb_lo_hz + pb_pad) / AUD_BIN_HZ);
    int nb1      = (int)((float)(pb_hi_hz - pb_pad) / AUD_BIN_HZ);
    if (nb0 < b0) nb0 = b0;
    if (nb1 > b1) nb1 = b1;
    if (nb1 - nb0 < 24) { nb0 = b0; nb1 = b1; }
    int n_pb = nb1 - nb0 + 1;

    /* Spectral flux (instantaneous frame vs previous frame inside passband) */
    float sum_now = 1e-18f;
    for (int k = nb0; k <= nb1; k++) sum_now += mag2[k];
    float flux_now = 0.0f;
    if (g_aud_ema_init) {
        for (int k = nb0; k <= nb1; k++) {
            float pn = mag2[k] / sum_now;
            flux_now += fabsf(pn - g_aud_prev_norm[k]);
            g_aud_prev_norm[k] = pn;
        }
        flux_now *= 0.5f;
    } else {
        for (int k = b0; k <= b1; k++) g_aud_prev_norm[k] = mag2[k] / sum_now;
    }

    float a = g_aud_ema_init ? 0.28f : 1.0f;
    for (int k = 0; k < AUD_HALF; k++)
        g_aud_psd_ema[k] = g_aud_ema_init ? (g_aud_psd_ema[k] * (1.0f - a) + mag2[k] * a) : mag2[k];
    g_aud_ema_init = true;

    float db_arr[AUD_HALF];
    float sorted[AUD_HALF];
    for (int k = b0; k <= b1; k++) {
        float d = 10.0f * log10f(g_aud_psd_ema[k] + 1e-18f);
        db_arr[k] = d;
        if (k >= nb0 && k <= nb1) sorted[k - nb0] = d;
    }
    /* 18th percentile inside active passband (+7.0 dB excess threshold ~= +6.0 dB above p35) */
    float noise_db  = select_kth_f32(sorted, n_pb, (n_pb * 18) / 100);
    float noise_lin = powf(10.0f, noise_db * 0.1f);
    float ex_thr    = noise_lin * 5.0f;

    float tot_ex = 0.0f, weighted_f = 0.0f, pk_lin = 1e-18f;
    int   pk_k = nb0;
    for (int k = nb0; k <= nb1; k++) {
        float p = g_aud_psd_ema[k];
        if (p > pk_lin) { pk_lin = p; pk_k = k; }
        float ex = p - ex_thr;
        if (ex > 0.0f) {
            tot_ex += ex;
            weighted_f += ex * ((float)k * AUD_BIN_HZ);
        }
    }
    float pk_db = 10.0f * log10f(pk_lin + 1e-18f);
    float centroid = (tot_ex > 1e-15f) ? (weighted_f / tot_ex) : ((float)pk_k * AUD_BIN_HZ);

    int obw_l = pk_k, obw_r = pk_k;
    float obw99 = 0.0f;
    if (tot_ex > 1e-15f) {
        float acc = 0.0f;
        for (int k = nb0; k <= nb1; k++) {
            float ex = g_aud_psd_ema[k] - ex_thr;
            if (ex > 0.0f) acc += ex;
            if (acc >= 0.005f * tot_ex) { obw_l = k; break; }
        }
        acc = 0.0f;
        for (int k = nb1; k >= nb0; k--) {
            float ex = g_aud_psd_ema[k] - ex_thr;
            if (ex > 0.0f) acc += ex;
            if (acc >= 0.005f * tot_ex) { obw_r = k; break; }
        }
        if (obw_r < obw_l) obw_r = obw_l;
        obw99 = (float)(obw_r - obw_l + 1) * AUD_BIN_HZ;
    }

    int l6 = pk_k, r6 = pk_k, l26 = pk_k, r26 = pk_k;
    for (int k = obw_l; k <= pk_k; k++) { if (db_arr[k] >= pk_db - 6.0f)  { l6  = k; break; } }
    for (int k = obw_r; k >= pk_k; k--) { if (db_arr[k] >= pk_db - 6.0f)  { r6  = k; break; } }
    for (int k = obw_l; k <= pk_k; k++) { if (db_arr[k] >= pk_db - 26.0f) { l26 = k; break; } }
    for (int k = obw_r; k >= pk_k; k--) { if (db_arr[k] >= pk_db - 26.0f) { r26 = k; break; } }
    float bw6  = (float)(r6  - l6  + 1) * AUD_BIN_HZ;
    float bw26 = (float)(r26 - l26 + 1) * AUD_BIN_HZ;

    float log_sum = 0.0f, lin_sum = 0.0f;
    int   m_cnt = 0;
    for (int k = obw_l; k <= obw_r; k++) {
        float p = fmaxf(g_aud_psd_ema[k], 1e-18f);
        log_sum += logf(p);
        lin_sum += p;
        m_cnt++;
    }
    float flat = 0.0f, crest = 0.0f;
    if (m_cnt >= 3 && lin_sum > 1e-18f) {
        float am = lin_sum / (float)m_cnt;
        flat  = clampf(expf(log_sum / (float)m_cnt) / am, 0.0f, 1.0f);
        crest = 10.0f * log10f(pk_lin / am + 1e-9f);
    }

    /* Update continuous baseband NCO & LPF smoothly (snap immediately on first valid frame!)
     * In Narrow Sub-Channelizer mode, snap tightly to the strongest local peak (±250 Hz OBW)
     * so a single 50 Hz FT8 or 170 Hz RTTY emission is isolated out of a crowded 2.8 kHz passband! */
    bool subchan = atomic_load_explicit(&g_subchan_narrow, memory_order_relaxed);
    if (pk_db - noise_db >= 7.0f) {
        float tgt_fc = clampf(centroid, 250.0f, 2800.0f);
        float target_lpf = clampf(0.65f * fmaxf(obw99, 160.0f), 140.0f, 1800.0f);
        if (subchan) {
            /* Valley-stopped narrowband island isolator: walk outward from pk_k and stop at
             * the first spectral valley (-15 dB below pk or below noise threshold), bridging
             * at most 4 bins (~10.8 Hz) so FT8's 6.25 Hz tones stay grouped (~50-75 Hz)
             * without ever merging adjacent FT8 stations sitting 50+ Hz away! */
            float pk_hz  = (float)pk_k * AUD_BIN_HZ;
            float pk_lin = g_aud_psd_ema[pk_k];
            float iso_thr = fmaxf(ex_thr, pk_lin * 0.0316f); /* -15 dB below island peak */
            int max_walk  = (int)(220.0f / AUD_BIN_HZ);
            int bridge    = 4; /* ~10.8 Hz: crosses 6.25 Hz FT8 tone gaps, stops at inter-station gaps */
            int sl = pk_k, sr = pk_k;

            while (sl > nb0 && (pk_k - sl) < max_walk) {
                if (g_aud_psd_ema[sl - 1] > iso_thr) {
                    sl--;
                } else {
                    int jump = 0;
                    for (int d = 2; d <= bridge && sl - d >= nb0 && (pk_k - (sl - d)) < max_walk; d++) {
                        if (g_aud_psd_ema[sl - d] > iso_thr) { jump = d; break; }
                    }
                    if (jump) sl -= jump;
                    else break;
                }
            }
            while (sr < nb1 && (sr - pk_k) < max_walk) {
                if (g_aud_psd_ema[sr + 1] > iso_thr) {
                    sr++;
                } else {
                    int jump = 0;
                    for (int d = 2; d <= bridge && sr + d <= nb1 && ((sr + d) - pk_k) < max_walk; d++) {
                        if (g_aud_psd_ema[sr + d] > iso_thr) { jump = d; break; }
                    }
                    if (jump) sr += jump;
                    else break;
                }
            }

            float s_ex = 0.0f, s_wf = 0.0f;
            for (int k = sl; k <= sr; k++) {
                float ex = g_aud_psd_ema[k] - ex_thr;
                if (ex > 0.0f) {
                    s_ex += ex;
                    s_wf += ex * ((float)k * AUD_BIN_HZ);
                }
            }
            tgt_fc = clampf((s_ex > 1e-15f) ? (s_wf / s_ex) : pk_hz, 200.0f, 3000.0f);
            float local_obw = (float)(sr - sl + 1) * AUD_BIN_HZ;
            target_lpf = clampf(0.75f * fmaxf(local_obw, 60.0f), 55.0f, 260.0f);
            obw99 = fminf(obw99, fmaxf(local_obw, 25.0f));
            centroid = tgt_fc;
        }
        if (!g_bb_fc_locked) {
            g_bb_fc_hz = tgt_fc;
            g_bb_fc_locked = true;
            g_z_ema_init = false;
        } else if (fabsf(tgt_fc - g_bb_fc_hz) > 25.0f) {
            g_bb_fc_hz = g_bb_fc_hz * 0.65f + tgt_fc * 0.35f;
            if (fabsf(tgt_fc - g_bb_fc_hz) > 200.0f) g_z_ema_init = false;
        }
        if (fabsf(target_lpf - g_bb_lpf_hz) > 35.0f) {
            g_bb_lpf_hz = target_lpf;
            biquad_set_lpf(&g_bb_lpf, g_bb_lpf_hz, AUD_FS);
        }
    }

    /* Fine tone count (min sep 2 bins = 5.4 Hz) inside active passband */
    int fine_tones = 0, last_fk = -10;
    for (int k = nb0 + 1; k < nb1; k++) {
        if (db_arr[k] >= noise_db + 9.5f && db_arr[k] >= db_arr[k - 1] && db_arr[k] >= db_arr[k + 1]) {
            if (k - last_fk >= 2) { fine_tones++; last_fk = k; }
        }
    }

    /* Wide tone finder (min sep 24 bins = 65 Hz) for 2-FSK shift & IMD3 */
    struct { int k; float db; } wpk[16];
    int nw = 0;
    for (int k = nb0 + 2; k < nb1 - 1; k++) {
        if (db_arr[k] < noise_db + 10.0f) continue;
        if (db_arr[k] >= db_arr[k - 1] && db_arr[k] >= db_arr[k + 1] &&
            db_arr[k] >= db_arr[k - 2] && db_arr[k] >= db_arr[k + 2]) {
            if (nw > 0 && (k - wpk[nw - 1].k) < 24) {
                if (db_arr[k] > wpk[nw - 1].db) { wpk[nw - 1].k = k; wpk[nw - 1].db = db_arr[k]; }
            } else if (nw < 16) {
                wpk[nw].k = k; wpk[nw].db = db_arr[k]; nw++;
            }
        }
    }
    for (int i = 0; i < nw; i++)
        for (int j = i + 1; j < nw; j++)
            if (wpk[j].db > wpk[i].db) {
                int tk = wpk[i].k; float td = wpk[i].db;
                wpk[i].k = wpk[j].k; wpk[i].db = wpk[j].db;
                wpk[j].k = tk; wpk[j].db = td;
            }

    float fsk_shift = 0.0f;
    bool  imd_valid = false;
    float imd_f1 = 0.0f, imd_f2 = 0.0f, imd3_lo = -60.0f, imd3_hi = -60.0f, imd3_w = -60.0f;
    if (nw >= 2 && (wpk[0].db - wpk[1].db) < 10.0f) {
        int k_lo = wpk[0].k < wpk[1].k ? wpk[0].k : wpk[1].k;
        int k_hi = wpk[0].k > wpk[1].k ? wpk[0].k : wpk[1].k;
        float df = (float)(k_hi - k_lo) * AUD_BIN_HZ;
        if (df >= 70.0f && df <= 1200.0f) fsk_shift = df;
        /* True steady Two-Tone IMD3 test has low spectral flux & no FSK switching (vetoes RTTY/Packet/WEFAX!) */
        float flux_est = g_priv_valid ? (g_priv_flux * 0.72f + flux_now * 0.28f) : flux_now;
        bool  clean_2tone = (flux_est < 0.10f) &&
                            (nw == 2 || (wpk[1].db - wpk[2].db) >= 12.0f) &&
                            !(g_priv_cyc_snr >= 14.0f && g_priv_cyc_rate >= 25.0f && g_priv_cyc_ff);
        if (clean_2tone && df >= 140.0f && df <= 1600.0f &&
            (wpk[0].db - noise_db) >= 20.0f && (wpk[0].db - wpk[1].db) <= 5.0f) {
            int k3l = 2 * k_lo - k_hi;
            int k3h = 2 * k_hi - k_lo;
            if (k3l > nb0 + 3 && k3h < nb1 - 3) {
                float p3l = db_arr[k3l], p3h = db_arr[k3h];
                for (int d = -2; d <= 2; d++) {
                    if (db_arr[k3l + d] > p3l) p3l = db_arr[k3l + d];
                    if (db_arr[k3h + d] > p3h) p3h = db_arr[k3h + d];
                }
                float ref = 0.5f * (wpk[0].db + wpk[1].db);
                imd_valid = true;
                imd_f1 = (float)k_lo * AUD_BIN_HZ;
                imd_f2 = (float)k_hi * AUD_BIN_HZ;
                imd3_lo = p3l - ref;
                imd3_hi = p3h - ref;
                imd3_w  = fmaxf(imd3_lo, imd3_hi);
            }
        }
    }

    /* Spectral autocorrelation of excess dB PSD -> exact multi-tone spacing */
    float ts_hz = 0.0f, ts_r = 0.0f, ts_2x = 0.0f;
    int span_b = obw_r - obw_l + 1;
    if (span_b >= 8 && (pk_db - noise_db) >= 7.0f) {
        float ex[AUD_HALF];
        float e0 = 0.0f;
        for (int i = 0; i < span_b; i++) {
            float v = fmaxf(0.0f, db_arr[obw_l + i] - (noise_db + 4.5f));
            ex[i] = v;
            e0 += v * v;
        }
        if (e0 > 1.0f) {
            int max_lag = span_b / 2;
            if (max_lag > 320) max_lag = 320;
            float ac[324];
            ac[0] = 1.0f;
            for (int L = 1; L <= max_lag; L++) {
                float s = 0.0f;
                for (int i = 0; i < span_b - L; i++) s += ex[i] * ex[i + L];
                ac[L] = s / e0;
            }
            int L_start = 2;
            while (L_start < max_lag - 1 && ac[L_start] < ac[L_start - 1]) L_start++;
            int best_L = -1;
            float best_r = 0.0f;
            for (int L = L_start; L < max_lag; L++) {
                if (ac[L] > best_r && ac[L] >= ac[L - 1] && ac[L] >= ac[L + 1]) {
                    best_r = ac[L];
                    best_L = L;
                }
            }
            if (best_L >= 2 && best_r >= 0.22f) {
                float d = ac[best_L - 1] - 2.0f * ac[best_L] + ac[best_L + 1];
                float dl = (fabsf(d) > 1e-6f) ? clampf(0.5f * (ac[best_L - 1] - ac[best_L + 1]) / d, -0.5f, 0.5f) : 0.0f;
                ts_hz = ((float)best_L + dl) * AUD_BIN_HZ;
                ts_r  = best_r;
                if (best_L * 2 <= max_lag) ts_2x = ac[best_L * 2];
            }
        }
    }

    /* Speech vocal pitch autocorrelation (lags 28..138 -> 80..394 Hz) */
    float pitch_corr = 0.0f;
    {
        float x[512];
        float p0 = 1e-12f;
        int base = (g_aud_pos - 512) & (AUD_NFFT - 1);
        for (int i = 0; i < 512; i++) {
            float v = g_aud_ring[(base + i) & (AUD_NFFT - 1)];
            x[i] = v;
            p0 += v * v;
        }
        float best_p = 0.0f;
        for (int L = 28; L <= 138; L += 2) {
            float s = 0.0f;
            for (int i = L; i < 512; i++) s += x[i] * x[i - L];
            float r = s / p0;
            if (r > best_p) best_p = r;
        }
        pitch_corr = clampf(best_p, 0.0f, 1.0f);
    }

    float disp_aud[SIGLAB_AUD_BINS];
    for (int i = 0; i < SIGLAB_AUD_BINS; i++) {
        int k0 = b0 + (i * nb) / SIGLAB_AUD_BINS;
        int k1 = b0 + ((i + 1) * nb) / SIGLAB_AUD_BINS;
        if (k1 <= k0) k1 = k0 + 1;
        if (k1 > b1) k1 = b1;
        float mx = db_arr[k0];
        for (int k = k0 + 1; k <= k1; k++) if (db_arr[k] > mx) mx = db_arr[k];
        disp_aud[i] = clampf(mx - noise_db, -6.0f, 66.0f);
    }

    g_priv_flux  = g_priv_valid ? (g_priv_flux * 0.78f + flux_now * 0.22f) : flux_now;
    g_priv_obw   = obw99;
    g_priv_valid = true;

    pthread_mutex_lock(&g_aud_lock);
    g_snap.valid           = true;
    g_snap.obw99_hz        = obw99;
    g_snap.bw6_hz          = bw6;
    g_snap.bw26_hz         = bw26;
    g_snap.centroid_hz     = centroid;
    g_snap.flatness        = flat;
    g_snap.crest_db        = crest;
    g_snap.spec_flux       = g_priv_flux;
    g_snap.fsk_shift_hz    = fsk_shift;
    g_snap.tone_count      = nw;
    g_snap.fine_tone_count = fine_tones;
    g_snap.tone_spacing_hz = ts_hz;
    g_snap.tone_spacing_r  = ts_r;
    g_snap.tone_spacing_2x = ts_2x;
    g_snap.imd_valid       = imd_valid;
    g_snap.imd_f1_hz       = imd_f1;
    g_snap.imd_f2_hz       = imd_f2;
    g_snap.imd3_lo_dbc     = imd3_lo;
    g_snap.imd3_hi_dbc     = imd3_hi;
    g_snap.imd3_worst_dbc  = imd3_w;
    g_snap.pitch_corr      = g_snap.pitch_corr * 0.80f + pitch_corr * 0.20f;
    memcpy(g_snap.aud_db, disp_aud, sizeof(disp_aud));
    pthread_mutex_unlock(&g_aud_lock);
}

/* LPF-stopband-immune carrier-line detector on EMA-averaged complex power spectrum!
 * Returns:
 *   coh_out    = sqrt(pk3_power / total_power)  (0..1: ~0.95 pure tone, ~0.5-0.85 PSK carrier line, <0.25 spread)
 *   snr_db_out = 10*log10(pk_power / avg_inband_nonpeak_power) (immune to stopband zeros!)
 * When mask_sym_clock is true (z^2 / z^4), also masks symmetric discrete baud-clock sideband pairs
 * (pk + d, pk - d) so a clean BPSK/QPSK signal's own +-R clock lines never collapse n_eff! */
static void c1024_ema_stats(float *psd_ema, bool init, bool mask_sym_clock,
                            float *snr_db_out, float *coh_out, float *pk_k_out) {
#ifdef HAVE_FFTW3F
    fftwf_execute(g_c1024_plan);
    float a = init ? 0.22f : 1.0f;
    for (int k = 0; k < BB_NFFT; k++) {
        float re = g_c1024_out[k][0], im = g_c1024_out[k][1];
        float v = re * re + im * im;
        psd_ema[k] = init ? (psd_ema[k] * (1.0f - a) + v * a) : v;
    }
#else
    fft_execute(g_l1024_plan);
    float a = init ? 0.22f : 1.0f;
    for (int k = 0; k < BB_NFFT; k++) {
        float re = crealf(g_l1024_out[k]), im = cimagf(g_l1024_out[k]);
        float v = re * re + im * im;
        psd_ema[k] = init ? (psd_ema[k] * (1.0f - a) + v * a) : v;
    }
#endif

    int pk = 0;
    float pkv = 0.0f, tot = 1e-18f;
    for (int k = 0; k < BB_NFFT; k++) {
        float v = psd_ema[k];
        tot += v;
        if (v > pkv) { pkv = v; pk = k; }
    }
    /* Sum peak ± 1 bin (Hann mainlobe) for coherence */
    float p_m1 = psd_ema[(pk - 1) & (BB_NFFT - 1)];
    float p_p1 = psd_ema[(pk + 1) & (BB_NFFT - 1)];
    float pk3  = p_m1 + pkv + p_p1;
    float coh  = clampf(sqrtf(pk3 / tot), 0.0f, 1.0f);

    /* Measure background strictly outside pk ± 2 bins (and optional symmetric ±R clock sidebands) */
    uint8_t masked[BB_NFFT];
    memset(masked, 0, sizeof(masked));
    for (int o = -2; o <= 2; o++)
        masked[(pk + o) & (BB_NFFT - 1)] = 1;

    if (mask_sym_clock) {
        for (int pass = 0; pass < 2; pass++) {
            int   best_d    = -1;
            float best_pair = 0.0f;
            for (int d = 4; d < BB_NFFT / 2 - 2; d++) {
                int kp = (pk + d) & (BB_NFFT - 1);
                int km = (pk - d) & (BB_NFFT - 1);
                if (masked[kp] || masked[km]) continue;
                float vp = psd_ema[kp], vm = psd_ema[km];
                if (vp >= psd_ema[(kp - 1) & (BB_NFFT - 1)] && vp >= psd_ema[(kp + 1) & (BB_NFFT - 1)] &&
                    vm >= psd_ema[(km - 1) & (BB_NFFT - 1)] && vm >= psd_ema[(km + 1) & (BB_NFFT - 1)]) {
                    float lo = vp < vm ? vp : vm;
                    float hi = vp > vm ? vp : vm;
                    if (hi <= 4.0f * lo && lo > best_pair) {
                        best_pair = lo;
                        best_d    = d;
                    }
                }
            }
            if (best_d >= 4) {
                for (int o = -2; o <= 2; o++) {
                    masked[(pk + best_d + o) & (BB_NFFT - 1)] = 1;
                    masked[(pk - best_d + o) & (BB_NFFT - 1)] = 1;
                }
            }
        }
    }

    float rem = 1e-18f, rem2 = 1e-36f;
    for (int k = 0; k < BB_NFFT; k++) {
        if (masked[k]) continue;
        float v = psd_ema[k];
        rem  += v;
        rem2 += v * v;
    }
    float n_eff  = clampf((rem * rem) / rem2, 4.0f, (float)BB_NFFT);
    float bg_avg = rem / n_eff;
    float snr_db = clampf(10.0f * log10f(pkv / (bg_avg + 1e-18f) + 1e-6f), 0.0f, 45.0f);

    /* 3-point log-parabolic sub-bin interpolation for crisp constellation derotation */
    float lp_m = logf(fmaxf(p_m1, 1e-24f));
    float lp_0 = logf(fmaxf(pkv,  1e-24f));
    float lp_p = logf(fmaxf(p_p1, 1e-24f));
    float den  = lp_m - 2.0f * lp_0 + lp_p;
    float frac = (fabsf(den) > 1e-6f) ? clampf(0.5f * (lp_m - lp_p) / den, -0.5f, 0.5f) : 0.0f;
    float signed_k = (float)((pk > BB_NFFT / 2) ? (pk - BB_NFFT) : pk) + frac;

    *snr_db_out = snr_db;
    *coh_out    = coh;
    *pk_k_out   = signed_k;
}

/* Engine B4: Baseband Forensics */
static void run_bb_forensics(void) {
    float br[BB_NFFT], bi[BB_NFFT];
    int base = (g_bb_pos - BB_NFFT) & (BB_RING - 1);
    float pwr = 0.0f;
    for (int i = 0; i < BB_NFFT; i++) {
        float r = g_bb_re[(base + i) & (BB_RING - 1)];
        float m = g_bb_im[(base + i) & (BB_RING - 1)];
        br[i] = r; bi[i] = m;
        pwr += r * r + m * m;
    }
    pwr /= (float)BB_NFFT;
    if (pwr < 1e-10f) return;

    float inv_rms = 1.0f / sqrtf(pwr);
    float m4_sum = 0.0f, amp_sum = 0.0f, amp2_sum = 0.0f;
    for (int i = 0; i < BB_NFFT; i++) {
        br[i] *= inv_rms;
        bi[i] *= inv_rms;
        float r2 = br[i] * br[i] + bi[i] * bi[i];
        amp_sum  += sqrtf(r2);
        amp2_sum += r2;
        float rc = r2 > 14.0f ? 14.0f : r2;
        m4_sum   += rc * rc;
    }
    float mean_a   = amp_sum / (float)BB_NFFT;
    float env_sig  = sqrtf(fmaxf(0.0f, amp2_sum / (float)BB_NFFT - mean_a * mean_a)) / fmaxf(mean_a, 1e-5f);
    float kurt_env = m4_sum / (float)BB_NFFT;

    float obw_cur = g_priv_obw;

    /* z^1 / z^2 / z^4 carrier recovery on 4x-decimated baseband (2756.25 Hz -> 2.69 Hz/bin, 371 ms!)
     * Hysteresis on OBW + EMA reset on grid switch prevents blending 2.69 vs 10.77 Hz/bin spectra! */
    float zr[BB_NFFT], zi[BB_NFFT];
    bool  obw_narrow = g_z_last_dec ? (obw_cur < 750.0f) : (obw_cur < 600.0f);
    bool  use_zdec   = (g_zdec_filled >= BB_NFFT && obw_narrow);
    if (use_zdec != g_z_last_dec) {
        g_z_ema_init = false;
        g_z_last_dec = use_zdec;
    }
    float z_fs     = use_zdec ? (AUD_FS * 0.25f) : AUD_FS;
    if (use_zdec) {
        float zp = 0.0f;
        for (int i = 0; i < BB_NFFT; i++) {
            int idx = (g_zdec_pos + i) & (BB_NFFT - 1);
            zr[i] = g_zdec_re[idx]; zi[i] = g_zdec_im[idx];
            zp += zr[i] * zr[i] + zi[i] * zi[i];
        }
        float zinv = (zp > 1e-10f) ? (1.0f / sqrtf(zp / (float)BB_NFFT)) : 1.0f;
        for (int i = 0; i < BB_NFFT; i++) { zr[i] *= zinv; zi[i] *= zinv; }
    } else {
        memcpy(zr, br, sizeof(zr));
        memcpy(zi, bi, sizeof(zi));
    }

    /* z^1 FFT (EMA-averaged, stopband-immune!) */
    for (int i = 0; i < BB_NFFT; i++) {
        float w = g_win1024[i];
#ifdef HAVE_FFTW3F
        g_c1024_in[i][0] = zr[i] * w;
        g_c1024_in[i][1] = zi[i] * w;
#else
        g_l1024_in[i] = (zr[i] + zi[i] * _Complex_I) * w;
#endif
    }
    float z1_snr = 0.0f, c10 = 0.0f, k1 = 0.0f;
    c1024_ema_stats(g_z1_psd_ema, g_z_ema_init, false, &z1_snr, &c10, &k1);

    /* z^2 FFT (BPSK carrier line & |C20|; masks symmetric ±R baud-clock sidebands!) */
    for (int i = 0; i < BB_NFFT; i++) {
        float w = g_win1024[i];
        float r = zr[i], m = zi[i];
        float r2 = r * r - m * m, i2 = 2.0f * r * m;
#ifdef HAVE_FFTW3F
        g_c1024_in[i][0] = r2 * w;
        g_c1024_in[i][1] = i2 * w;
#else
        g_l1024_in[i] = (r2 + i2 * _Complex_I) * w;
#endif
    }
    float z2_snr = 0.0f, c20 = 0.0f, k2 = 0.0f;
    c1024_ema_stats(g_z2_psd_ema, g_z_ema_init, true, &z2_snr, &c20, &k2);

    /* z^4 FFT (soft-limited -> crisp QPSK line & |C40|; masks symmetric ±R clock sidebands!) */
    for (int i = 0; i < BB_NFFT; i++) {
        float w = g_win1024[i];
        float mag = sqrtf(zr[i] * zr[i] + zi[i] * zi[i]);
        float s = (mag > 0.20f) ? (1.0f / (mag + 0.12f)) : 0.0f;
        float ur = zr[i] * s, ui = zi[i] * s;
        float r2 = ur * ur - ui * ui, i2 = 2.0f * ur * ui;
        float r4 = r2 * r2 - i2 * i2, i4 = 2.0f * r2 * i2;
#ifdef HAVE_FFTW3F
        g_c1024_in[i][0] = r4 * w;
        g_c1024_in[i][1] = i4 * w;
#else
        g_l1024_in[i] = (r4 + i4 * _Complex_I) * w;
#endif
    }
    float z4_snr = 0.0f, m40 = 0.0f, k4 = 0.0f;
    c1024_ema_stats(g_z4_psd_ema, g_z_ema_init, true, &z4_snr, &m40, &k4);
    g_z_ema_init = true;

    float c40 = clampf(fabsf(m40 - 3.0f * c20 * c20), 0.0f, 2.5f);
    float c20_eff = (z2_snr > z1_snr + 2.0f || c10 > 0.65f) ? c20 : (c20 * 0.4f);
    float c42 = clampf(kurt_env - c20_eff * c20_eff - 2.0f, -2.5f, 8.0f);

    /* Power-weighted Instantaneous Frequency PDF Histogram */

    float target_span = clampf(0.85f * fmaxf(obw_cur, 160.0f), 140.0f, 1600.0f);
    if (!g_fhist_init || fabsf(target_span - g_fhist_span) > 0.35f * g_fhist_span) {
        memset(g_fhist_acc, 0, sizeof(g_fhist_acc));
        g_fhist_span = target_span;
        g_fhist_init = true;
    } else {
        for (int i = 0; i < SIGLAB_FHIST_BINS; i++) g_fhist_acc[i] *= 0.78f;
    }

    float f_mean = 0.0f, f_var = 0.0f, w_tot = 0.0f;
    float fi_arr[BB_NFFT];
    for (int i = 1; i < BB_NFFT; i++) {
        float r2 = br[i] * br[i] + bi[i] * bi[i];
        float dr = br[i] * br[i - 1] + bi[i] * bi[i - 1];
        float di = bi[i] * br[i - 1] - br[i] * bi[i - 1];
        float fi = atan2f(di, dr) * (AUD_FS / (2.0f * (float)M_PI));
        fi_arr[i] = fi;
        if (r2 > 0.14f) {
            f_mean += fi * r2;
            w_tot  += r2;
            float norm = (fi / g_fhist_span + 1.0f) * 0.5f;
            int idx = (int)(norm * (float)SIGLAB_FHIST_BINS);
            if (idx >= 0 && idx < SIGLAB_FHIST_BINS) g_fhist_acc[idx] += r2;
        }
    }
    fi_arr[0] = fi_arr[1];
    if (w_tot > 1e-6f) {
        f_mean /= w_tot;
        for (int i = 1; i < BB_NFFT; i++) {
            float r2 = br[i] * br[i] + bi[i] * bi[i];
            if (r2 > 0.14f) { float df = fi_arr[i] - f_mean; f_var += df * df * r2; }
        }
        f_var /= w_tot;
    }
    float bb_fsig = sqrtf(fmaxf(0.0f, f_var));

    float sm[SIGLAB_FHIST_BINS];
    float sm_max = 1e-9f, sm_sum = 0.0f;
    for (int i = 0; i < SIGLAB_FHIST_BINS; i++) {
        float l = (i > 0) ? g_fhist_acc[i - 1] : g_fhist_acc[i];
        float r = (i < SIGLAB_FHIST_BINS - 1) ? g_fhist_acc[i + 1] : g_fhist_acc[i];
        sm[i] = 0.25f * l + 0.50f * g_fhist_acc[i] + 0.25f * r;
        if (sm[i] > sm_max) sm_max = sm[i];
        sm_sum += sm[i];
    }
    for (int i = 0; i < SIGLAB_FHIST_BINS; i++) sm[i] /= sm_max;

    float acc = 0.0f, b25 = 0.0f, b75 = (float)(SIGLAB_FHIST_BINS - 1);
    bool got25 = false;
    for (int i = 0; i < SIGLAB_FHIST_BINS; i++) {
        acc += sm[i] * sm_max;
        if (!got25 && acc >= 0.25f * sm_sum) { b25 = (float)i; got25 = true; }
        if (acc >= 0.75f * sm_sum) { b75 = (float)i; break; }
    }
    float bin_f = (2.0f * g_fhist_span) / (float)SIGLAB_FHIST_BINS;
    float fhist_iqr = (b75 - b25) * bin_f;

    int   mpk[16];
    float mval[16];
    int   nm = 0;
    for (int i = 1; i < SIGLAB_FHIST_BINS - 1; i++) {
        if (sm[i] >= 0.20f && sm[i] >= sm[i - 1] && sm[i] >= sm[i + 1]) {
            if (nm > 0) {
                float valley = 1.0f;
                for (int j = mpk[nm - 1]; j <= i; j++)
                    if (sm[j] < valley) valley = sm[j];
                float smaller = fminf(mval[nm - 1], sm[i]);
                if (valley > 0.62f * smaller || (i - mpk[nm - 1]) < 2) {
                    if (sm[i] > mval[nm - 1]) { mpk[nm - 1] = i; mval[nm - 1] = sm[i]; }
                    continue;
                }
            }
            if (nm < 16) { mpk[nm] = i; mval[nm] = sm[i]; nm++; }
        }
    }
    float fhist_shift = 0.0f;
    if (nm >= 2) {
        int i1 = 0, i2 = 1;
        for (int i = 0; i < nm; i++) if (mval[i] > mval[i1]) i1 = i;
        i2 = (i1 == 0) ? 1 : 0;
        for (int i = 0; i < nm; i++) if (i != i1 && mval[i] > mval[i2]) i2 = i;
        fhist_shift = fabsf((float)(mpk[i1] - mpk[i2])) * bin_f;
    }

    /* OFDM Cyclic-Prefix Autocorrelation on 4x-decimated baseband (2756.25 Hz, latest 512 of g_zdec)
     * Rejects periodic pulse/chirp trains (OTHR / 120 Hz arcing) and non-Gaussian envelopes! */
    float cp_snr = 1.0f, cp_tu = 0.0f;
    if (g_zdec_filled >= BB_DEC4_RING && fabsf(c42) < 0.60f) {
        float dr[BB_DEC4_RING], di[BB_DEC4_RING];
        float p0 = 1e-12f;
        int zbase = (g_zdec_pos - BB_DEC4_RING) & (BB_NFFT - 1);
        for (int i = 0; i < BB_DEC4_RING; i++) {
            int idx = (zbase + i) & (BB_NFFT - 1);
            dr[i] = g_zdec_re[idx]; di[i] = g_zdec_im[idx];
            p0 += dr[i] * dr[i] + di[i] * di[i];
        }
        float ac[140], ac_s[140];
        int n_ac = 0, best_L = 0;
        float best_v = 0.0f;
        for (int L = 20; L <= 136; L++) {
            float sr = 0.0f, si = 0.0f;
            for (int i = L; i < BB_DEC4_RING; i++) {
                sr += dr[i] * dr[i - L] + di[i] * di[i - L];
                si += di[i] * dr[i - L] - dr[i] * di[i - L];
            }
            float v = sqrtf(sr * sr + si * si) / p0;
            ac[L] = v;
            ac_s[n_ac++] = v;
            if (L >= 23 && v > best_v) { best_v = v; best_L = L; }
        }
        float med = fmaxf(select_kth_f32(ac_s, n_ac, n_ac / 2), 1e-4f);
        /* True OFDM CP has ONE correlation spike at Tu (not a periodic comb at 2*Tu or Tu/2) */
        bool periodic_train = false;
        if (best_L >= 44 && ac[best_L / 2] > 0.65f * best_v) periodic_train = true;
        if (best_L * 2 <= 136 && ac[best_L * 2] > 0.65f * best_v) periodic_train = true;
        if (!periodic_train && best_L >= 23 && best_L <= 135 &&
            ac[best_L] >= ac[best_L - 1] && ac[best_L] >= ac[best_L + 1] && best_v >= 0.06f) {
            cp_snr = clampf(best_v / med, 1.0f, 15.0f);
            cp_tu  = (float)best_L * (1000.0f / (AUD_FS * 0.25f));
        }
    }

    /* Sub-bin carrier-derotated constellation & time traces */
    float df_hz = 0.0f;
    float bin_c = z_fs / (float)BB_NFFT;
    if (z1_snr >= 12.0f && c10 > 0.50f)      df_hz = k1 * bin_c;
    else if (z2_snr >= 8.0f && c20 > 0.35f)  df_hz = 0.5f * k2 * bin_c;
    else if (z4_snr >= 8.0f && m40 > 0.35f)  df_hz = 0.25f * k4 * bin_c;
    else                                      df_hz = f_mean;

    float iq_re[SIGLAB_IQ_PTS], iq_im[SIGLAB_IQ_PTS];
    float env_tr[SIGLAB_TRACE_PTS], frq_tr[SIGLAB_TRACE_PTS];
    float max_a = 1e-5f;
    int   step_iq = BB_NFFT / SIGLAB_IQ_PTS;
    if (step_iq < 1) step_iq = 1;
    float dph = -2.0f * (float)M_PI * df_hz * ((float)step_iq / AUD_FS);
    float dcs = cosf(dph), dsn = sinf(dph);
    float pr = 1.0f, pi = 0.0f;
    for (int i = 0; i < SIGLAB_IQ_PTS; i++) {
        int s = i * step_iq;
        float rr = br[s] * pr - bi[s] * pi;
        float ii = br[s] * pi + bi[s] * pr;
        float tr = pr * dcs - pi * dsn;
        pi = pr * dsn + pi * dcs;
        pr = tr;
        if ((i & 31) == 31) {
            float inv = 1.0f / sqrtf(pr * pr + pi * pi + 1e-12f);
            pr *= inv; pi *= inv;
        }
        iq_re[i] = rr; iq_im[i] = ii;
        float a = sqrtf(rr * rr + ii * ii);
        if (a > max_a) max_a = a;
    }
    for (int i = 0; i < SIGLAB_IQ_PTS; i++) {
        iq_re[i] = clampf(iq_re[i] / max_a, -1.0f, 1.0f);
        iq_im[i] = clampf(iq_im[i] / max_a, -1.0f, 1.0f);
    }
    float f_scale = fmaxf(g_fhist_span, 200.0f);
    int step_tr = BB_NFFT / SIGLAB_TRACE_PTS;
    for (int i = 0; i < SIGLAB_TRACE_PTS; i++) {
        int s = i * step_tr;
        env_tr[i] = clampf(sqrtf(br[s] * br[s] + bi[s] * bi[s]) / max_a, 0.0f, 1.0f);
        frq_tr[i] = clampf((fi_arr[s] - f_mean) / f_scale, -1.0f, 1.0f);
    }

    pthread_mutex_lock(&g_aud_lock);
    float em = g_snap.bb_valid ? 0.30f : 1.0f;
    g_snap.bb_valid         = true;
    g_snap.c10_est          = g_snap.c10_est   * (1.0f - em) + c10      * em;
    g_snap.c20_est          = g_snap.c20_est   * (1.0f - em) + c20      * em;
    g_snap.c40_est          = g_snap.c40_est   * (1.0f - em) + c40      * em;
    g_snap.c42_est          = g_snap.c42_est   * (1.0f - em) + c42      * em;
    g_snap.kurt_env         = g_snap.kurt_env  * (1.0f - em) + kurt_env * em;
    g_snap.z1_snr_db        = g_snap.z1_snr_db * (1.0f - em) + z1_snr   * em;
    g_snap.z2_snr_db        = g_snap.z2_snr_db * (1.0f - em) + z2_snr   * em;
    g_snap.z4_snr_db        = g_snap.z4_snr_db * (1.0f - em) + z4_snr   * em;
    g_snap.fhist_modes      = nm;
    g_snap.fhist_shift_hz   = fhist_shift;
    g_snap.fhist_iqr_hz     = fhist_iqr;
    g_snap.fhist_span_hz    = g_fhist_span;
    memcpy(g_snap.fhist, sm, sizeof(sm));
    g_snap.ofdm_cp_snr      = g_snap.ofdm_cp_snr * (1.0f - em) + cp_snr * em;
    if (cp_snr > 2.5f) g_snap.ofdm_tu_ms = cp_tu;
    else if (g_snap.ofdm_cp_snr < 2.2f) g_snap.ofdm_tu_ms = 0.0f;
    g_snap.bb_env_sigma     = g_snap.bb_env_sigma * (1.0f - em) + env_sig * em;
    g_snap.bb_freq_sigma_hz = g_snap.bb_freq_sigma_hz * (1.0f - em) + bb_fsig * em;
    memcpy(g_snap.iq_re, iq_re, sizeof(iq_re));
    memcpy(g_snap.iq_im, iq_im, sizeof(iq_im));
    memcpy(g_snap.env_trace, env_tr, sizeof(env_tr));
    memcpy(g_snap.freq_trace, frq_tr, sizeof(frq_tr));
    pthread_mutex_unlock(&g_aud_lock);
}

void siglab_audio_push(unsigned int n, const float *samples) {
    if (!atomic_load_explicit(&g_inited, memory_order_acquire) || !samples || n == 0) return;

    if (atomic_exchange_explicit(&g_aud_reset_req, false, memory_order_acq_rel))
        audio_reset_internal();

    double nco_step = -2.0 * M_PI * (double)g_bb_fc_hz / (double)AUD_FS;
    float  nco_cs   = (float)cos(nco_step);
    float  nco_sn   = (float)sin(nco_step);
    for (unsigned int i = 0; i < n; i++) {
        float x = samples[i];

        g_aud_ring[g_aud_pos] = x;
        g_aud_pos = (g_aud_pos + 1) & (AUD_NFFT - 1);
        if (g_aud_filled < AUD_NFFT) g_aud_filled++;
        g_aud_hop++;

        /* 63-tap antisymmetric Kaiser Hilbert analytic signal (power-of-2 ring, 16 muls/sample!) */
        g_hilb_buf[g_hilb_pos] = x;
        float re = g_hilb_buf[(g_hilb_pos - HILB_HALF) & HILB_MASK];
        float im = 0.0f;
        for (int t = 0; t < HILB_HALF; t += 2) {
            int i_lo = (g_hilb_pos - t) & HILB_MASK;
            int i_hi = (g_hilb_pos - (HILB_TAPS - 1 - t)) & HILB_MASK;
            im += (g_hilb_buf[i_lo] - g_hilb_buf[i_hi]) * g_hilb_coeff[t];
        }
        g_hilb_pos = (g_hilb_pos + 1) & HILB_MASK;

        float env2 = re * re + im * im;

        /* Continuous complex baseband mixer (fast phasor recurrence, zero per-sample trig) + Butterworth LPF */
        float c = g_bb_nco_r, s = g_bb_nco_i;
        float nr = c * nco_cs - s * nco_sn;
        float ni = c * nco_sn + s * nco_cs;
        g_bb_nco_r = nr; g_bb_nco_i = ni;
        if (++g_bb_nco_cnt >= 64) {
            g_bb_nco_cnt = 0;
            float inv = 1.0f / sqrtf(nr * nr + ni * ni + 1e-30f);
            g_bb_nco_r *= inv;
            g_bb_nco_i *= inv;
        }
        float mr = re * c - im * s;
        float mi = re * s + im * c;
        float br, bi;
        biquad_step(&g_bb_lpf, mr, mi, &br, &bi);

        g_bb_re[g_bb_pos] = br;
        g_bb_im[g_bb_pos] = bi;
        g_bb_pos = (g_bb_pos + 1) & (BB_RING - 1);
        if (g_bb_filled < BB_RING) g_bb_filled++;
        g_bb_hop++;

        /* Lock-free 512-sample batch push into Core 2/3 Pocket COMINT burst ring */
        g_comint_buf_re[g_comint_buf_n] = br;
        g_comint_buf_im[g_comint_buf_n] = bi;
        if (++g_comint_buf_n >= 512) {
            siglab_comint_push_bb(g_comint_buf_re, g_comint_buf_im, 512,
                                  g_bb_fc_hz, g_priv_obw,
                                  g_priv_cyc_rate, g_priv_cyc_snr,
                                  g_priv_hcyc_rate, g_priv_hcyc_snr,
                                  (siglab_mod_t)atomic_load_explicit(&g_meta_mod, memory_order_relaxed),
                                  atomic_load_explicit(&g_meta_rf_hz, memory_order_relaxed),
                                  atomic_load_explicit(&g_meta_rmode, memory_order_relaxed));
            g_comint_buf_n = 0;
        }

        g_dec4_ar += br; g_dec4_ai += bi;
        if (++g_dec4_cnt >= 4) {
            float d4r = g_dec4_ar * 0.25f, d4i = g_dec4_ai * 0.25f;
            g_zdec_re[g_zdec_pos] = d4r;
            g_zdec_im[g_zdec_pos] = d4i;
            g_zdec_pos = (g_zdec_pos + 1) & (BB_NFFT - 1);
            if (g_zdec_filled < BB_NFFT) g_zdec_filled++;
            g_dec4_ar = g_dec4_ai = 0.0f;
            g_dec4_cnt = 0;
        }

        /* Instantaneous frequency & transition energy */
        float b2 = br * br + bi * bi;
        g_bb_rms_ema = g_bb_rms_ema * 0.995f + b2 * 0.005f;
        float fi = g_bb_prev_fi;
        if (b2 > 0.14f * g_bb_rms_ema) {
            float dr = br * g_bb_prev_r + bi * g_bb_prev_i;
            float di = bi * g_bb_prev_r - br * g_bb_prev_i;
            fi = clampf(atan2f(di, dr) * (AUD_FS / (2.0f * (float)M_PI)), -2000.0f, 2000.0f);
        }
        float dfi = fabsf(fi - g_bb_prev_fi);
        if (dfi > 600.0f) dfi = 600.0f;
        g_bb_prev_fi = fi;
        g_bb_prev_r = br; g_bb_prev_i = bi;

        /* High-rate cyclic rings (env2 + full-rate dfi transition energy) */
        g_env_ring[g_env_pos] = env2;
        g_dfi_ring[g_env_pos] = dfi;
        g_env_pos = (g_env_pos + 1) & (HCYC_NFFT - 1);
        if (g_env_filled < HCYC_NFFT) g_env_filled++;
        g_env_hop++;

        /* Low-rate 16x-decimated dual cyclic rings: compute |df_i_dec/dt| AFTER 16x averaging!
         * Averages out 16x of AWGN phase noise -> nails FT8 (6.25), FT4 (20.8), WSPR (1.46), RTTY, ALE! */
        g_cyc_env_acc += env2;
        g_cyc_fi_acc  += fi;
        if (++g_cyc_dec_cnt >= CYC_DECIM) {
            float fi_dec = g_cyc_fi_acc * (1.0f / (float)CYC_DECIM);
            g_cyc_fi_smooth = g_cyc_fi_smooth * 0.55f + fi_dec * 0.45f;
            /* Track ABSOLUTE audio frequency (g_bb_fc_hz + fi_dec) so NCO slews never fake WSPR stepping! */
            float abs_fi = g_bb_fc_hz + fi_dec;
            g_cyc_fi_slow = (g_cyc_filled < 16) ? abs_fi : (g_cyc_fi_slow * 0.96f + abs_fi * 0.04f);
            float dfi_dec = fabsf(g_cyc_fi_smooth - g_cyc_fi_prev);
            if (dfi_dec > 450.0f) dfi_dec = 450.0f;
            g_cyc_fi_prev = g_cyc_fi_smooth;

            g_cyc_env_raw[g_cyc_pos]    = g_cyc_env_acc * (1.0f / (float)CYC_DECIM);
            g_cyc_dfi_raw[g_cyc_pos]    = dfi_dec;
            g_cyc_fslow_ring[g_cyc_pos] = g_cyc_fi_slow;
            g_cyc_pos = (g_cyc_pos + 1) & (CYC_NFFT - 1);
            if (g_cyc_filled < CYC_NFFT) g_cyc_filled++;
            g_cyc_hop++;
            g_cyc_env_acc = g_cyc_fi_acc = 0.0f;
            g_cyc_dec_cnt = 0;
        }

        if (g_aud_filled >= AUD_NFFT && g_aud_hop >= AUD_HOP) {
            g_aud_hop = 0;
            run_audio_fft();
            nco_step = -2.0 * M_PI * (double)g_bb_fc_hz / (double)AUD_FS;
            nco_cs   = (float)cos(nco_step);
            nco_sn   = (float)sin(nco_step);
        }
        if (g_env_filled >= HCYC_NFFT && g_env_hop >= HCYC_HOP) {
            g_env_hop = 0;
            run_high_cyclic();
        }
        if (g_bb_filled >= BB_NFFT && g_bb_hop >= BB_HOP) {
            g_bb_hop = 0;
            run_bb_forensics();
        }
        if (g_cyc_filled >= CYC_NFFT && g_cyc_hop >= CYC_HOP) {
            g_cyc_hop = 0;
            run_low_cyclic();
        } else if (g_cyc_filled >= 512 && g_cyc_hop >= CYC_HOP) {
            /* Fast CW keying pre-lock in ~0.74 s after tuning (before full 2.97 s cyclic FFT fills) */
            g_cyc_hop = 0;
            float cw_key = 0.0f, cw_duty = 0.0f, cw_wpm = 0.0f;
            analyze_cw_keying(g_cyc_filled, &cw_key, &cw_duty, &cw_wpm);
            pthread_mutex_lock(&g_aud_lock);
            g_snap.cw_key_score = cw_key;
            g_snap.cw_duty      = cw_duty;
            g_snap.cw_wpm       = cw_wpm;
            pthread_mutex_unlock(&g_aud_lock);
        }
    }
}

void siglab_audio_get_snap(siglab_aud_snap_t *out) {
    pthread_mutex_lock(&g_aud_lock);
    *out = g_snap;
    pthread_mutex_unlock(&g_aud_lock);
}
