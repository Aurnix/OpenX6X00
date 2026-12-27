/*
 *  OpenX6X00 Turbo - SigLab v2 Offline Synthetic Confusion-Matrix & CPU Benchmark
 *  Synthesizes 23 realistic HF signals (100 kHz RF IQ + 1024-pt BH4 PSD + continuous 11.025 kHz audio)
 *  and runs them through the real siglab_dsp.c + siglab_audio.c + siglab_classify.c!
 */

#include "siglab_dsp.h"
#include "siglab_cnn.h"
#include "siglab_comint.h"

#include <fftw3.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define RF_FS   100000.0
#define AUD_FS  11025.0
#define RF_NFFT 1024

static uint64_t g_rng = 0x123456789abcdef0ULL;
static float frand01(void) {
    g_rng = g_rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return (float)((g_rng >> 40) & 0xFFFFFF) / 16777216.0f;
}
static float grand(void) {
    float u1 = fmaxf(frand01(), 1e-7f);
    float u2 = frand01();
    return sqrtf(-2.0f * logf(u1)) * cosf(2.0f * (float)M_PI * u2);
}

typedef struct {
    const char  *label;
    siglab_mod_t expect;
    int          id;
    int          mode_hint; /* 2=USB, 0=LSB */
} test_case_t;

enum {
    TC_NOISE = 0, TC_CARRIER, TC_CW, TC_TIME, TC_AM, TC_USB, TC_LSB, TC_NFM,
    TC_RTTY, TC_SITOR, TC_PKT300, TC_WEFAX, TC_FT8, TC_FT4, TC_WSPR, TC_ALE,
    TC_BPSK31, TC_QPSK, TC_STANAG, TC_OFDM, TC_FMCW, TC_COMB, TC_IMP, TC_COUNT
};

static const test_case_t CASES[TC_COUNT] = {
    {"AWGN Noise",      SIGLAB_MOD_NOISE,      TC_NOISE,   2},
    {"Unmod Carrier",   SIGLAB_MOD_CARRIER,    TC_CARRIER, 2},
    {"CW Morse 20WPM",  SIGLAB_MOD_CW,         TC_CW,      2},
    {"WWV Time 1Hz",    SIGLAB_MOD_TIME,       TC_TIME,    2},
    {"AM Broadcast",    SIGLAB_MOD_AM,         TC_AM,      2},
    {"USB Voice",       SIGLAB_MOD_USB,        TC_USB,     2},
    {"LSB Voice",       SIGLAB_MOD_LSB,        TC_LSB,     0},
    {"NFM Voice",       SIGLAB_MOD_NFM,        TC_NFM,     2},
    {"RTTY 45.45/170",  SIGLAB_MOD_FSK2,       TC_RTTY,    2},
    {"SITOR/DSC 100",   SIGLAB_MOD_FSK2,       TC_SITOR,   2},
    {"Packet 300 Bd",   SIGLAB_MOD_FSK2,       TC_PKT300,  2},
    {"WEFAX 120 LPM",   SIGLAB_MOD_WEFAX,      TC_WEFAX,   2},
    {"FT8 6.25 Bd",     SIGLAB_MOD_MFSK,       TC_FT8,     2},
    {"FT4 20.8 Bd",     SIGLAB_MOD_MFSK,       TC_FT4,     2},
    {"WSPR 1.46 Bd",    SIGLAB_MOD_MFSK,       TC_WSPR,    2},
    {"2G-ALE 125 Bd",   SIGLAB_MOD_MFSK,       TC_ALE,     2},
    {"BPSK31",          SIGLAB_MOD_BPSK,       TC_BPSK31,  2},
    {"QPSK 62.5 Bd",    SIGLAB_MOD_QPSK,       TC_QPSK,    2},
    {"STANAG 2400 8PSK",SIGLAB_MOD_SERIAL_PSK, TC_STANAG,  2},
    {"OFDM / VARA",     SIGLAB_MOD_OFDM,       TC_OFDM,    2},
    {"FMCW / OTHR",     SIGLAB_MOD_FMCW,       TC_FMCW,    2},
    {"SMPS RFI Comb",   SIGLAB_MOD_RFI_COMB,   TC_COMB,    2},
    {"Impulsive RFI",   SIGLAB_MOD_RFI_IMP,    TC_IMP,     2},
};

/* Precomputed symbol / OFDM / voice tables for deterministic clean synthesis */
static int   g_sym[16384];
static float g_ofdm_re[256 * 64], g_ofdm_im[256 * 64];

static void init_tables(void) {
    for (int i = 0; i < 16384; i++) g_sym[i] = (int)(frand01() * 1024.0f);
    /* Pre-synthesize 256 OFDM symbols: Tu = 20 ms (220 samples @ 11025 Hz), CP = 4 ms (44 samples) -> 264 samp/sym
     * Wait: store at normalized phase in [0..1) of Tu with 32 QPSK subcarriers spaced 50 Hz (700..2250 Hz) */
    for (int s = 0; s < 64; s++) {
        float cr[32], ci[32];
        for (int k = 0; k < 32; k++) {
            int q = g_sym[s * 32 + k] & 3;
            cr[k] = (q & 1) ? 1.0f : -1.0f;
            ci[k] = (q & 2) ? 1.0f : -1.0f;
        }
        for (int n = 0; n < 256; n++) {
            float u = (float)n / 256.0f;
            float sr = 0.0f, si = 0.0f;
            for (int k = 0; k < 32; k++) {
                float ph = 2.0f * (float)M_PI * (float)(k - 16) * u;
                float c = cosf(ph), sn = sinf(ph);
                sr += cr[k] * c - ci[k] * sn;
                si += cr[k] * sn + ci[k] * c;
            }
            g_ofdm_re[s * 256 + n] = sr * 0.14f;
            g_ofdm_im[s * 256 + n] = si * 0.14f;
        }
    }
}

/* Generate complex baseband signal s(t) at arbitrary time t (seconds) for test case tc.
 * For USB signals, positive frequency offset in [300..2800 Hz]; for LSB, negative. */
static void synth_sample(int tc, double t, double *ph_state, float *re_out, float *im_out) {
    float sr = 0.0f, si = 0.0f;
    switch (tc) {
        case TC_NOISE:
            break;

        case TC_CARRIER: {
            double ph = 2.0 * M_PI * 1000.0 * t;
            sr = (float)cos(ph); si = (float)sin(ph);
            break;
        }

        case TC_CW: {
            /* 20 WPM -> dit = 60 ms. Pattern: dit(1) sp(1) dah(3) sp(1) dit(1) sp(1) dah(3) sp(3) = 14 units */
            static const int pat[] = {1,0,1,1,1,0,1,0,1,1,1,0,0,0, 1,1,1,0,1,0,1,0,0,0, 1,0,1,0,1,1,1,0,0,0};
            int n_pat = (int)(sizeof(pat) / sizeof(pat[0]));
            double u = t / 0.060;
            int idx = ((int)floor(u)) % n_pat;
            int nxt = (idx + 1) % n_pat;
            double frac = u - floor(u);
            float env = (float)pat[idx];
            if (frac > 0.90 && pat[idx] != pat[nxt]) {
                float f = (float)((frac - 0.90) / 0.10);
                env = pat[idx] ? (1.0f - f) : f;
            }
            double ph = 2.0 * M_PI * 750.0 * t;
            sr = env * (float)cos(ph);
            si = env * (float)sin(ph);
            break;
        }

        case TC_TIME: {
            /* WWV: AM carrier at +1000 Hz (so USB beat = 1000 Hz) + 1 Hz 15ms tick + 500 Hz tone */
            double frac = t - floor(t);
            float tick = (frac < 0.015) ? 0.85f * (float)cos(2.0 * M_PI * 1000.0 * t) : 0.0f;
            float mod  = 0.25f * (float)cos(2.0 * M_PI * 500.0 * t) + tick;
            float env  = 1.0f + mod;
            double ph  = 2.0 * M_PI * 1000.0 * t;
            sr = env * 0.7f * (float)cos(ph);
            si = env * 0.7f * (float)sin(ph);
            break;
        }

        case TC_AM: {
            /* Symmetric DSB-AM at 0 Hz RF offset (audio gets carrier at 1000 Hz) */
            float m = 0.35f * (float)cos(2.0 * M_PI * 420.0 * t) +
                      0.25f * (float)cos(2.0 * M_PI * 1150.0 * t) +
                      0.15f * (float)cos(2.0 * M_PI * 2200.0 * t);
            float env = 1.0f + m;
            sr = env * 0.8f; si = 0.0f;
            break;
        }

        case TC_USB:
        case TC_LSB: {
            /* Realistic voice: syllabic 3.3 Hz envelope + properly phase-integrated pitch f0(t)=120..180 Hz + formants */
            float syl = 0.55f + 0.45f * (float)sin(2.0 * M_PI * 3.3 * t + 0.4 * sin(2.0 * M_PI * 1.1 * t));
            if (syl < 0.12f) syl = 0.05f;
            float f0_now = 150.0f + 25.0f * (float)sin(2.0 * M_PI * 1.7 * t);
            /* Exact integral of f0(t) = 150*t - (25/(2*pi*1.7))*cos(2*pi*1.7*t) -> NO frequency blowup! */
            double f0_int = 150.0 * t - (25.0 / (2.0 * M_PI * 1.7)) * cos(2.0 * M_PI * 1.7 * t);
            float f1  = 580.0f + 200.0f * (float)sin(2.0 * M_PI * 2.4 * t);
            float f2  = 1650.0f + 420.0f * (float)cos(2.0 * M_PI * 1.9 * t);
            float sgn = (tc == TC_USB) ? 1.0f : -1.0f;
            for (int h = 2; h <= 16; h++) {
                float fh = (float)h * f0_now;
                if (fh < 250.0f || fh > 2700.0f) continue;
                float g1 = 1.0f / (1.0f + powf((fh - f1) / 140.0f, 2.0f));
                float g2 = 0.6f / (1.0f + powf((fh - f2) / 220.0f, 2.0f));
                float g  = (g1 + g2) * 0.65f;
                double ph = 2.0 * M_PI * sgn * (double)h * f0_int + (double)h * 0.7;
                sr += g * (float)cos(ph);
                si += g * (float)sin(ph);
            }
            sr *= syl; si *= syl;
            break;
        }

        case TC_NFM: {
            /* Constant-envelope FM: dev = ±2.8 kHz, voice-like modulating tones */
            double f_inst = 2400.0 * sin(2.0 * M_PI * 410.0 * t) +
                            1100.0 * cos(2.0 * M_PI * 1120.0 * t) +
                            600.0  * sin(2.0 * M_PI * 2100.0 * t);
            double ph = 2.0 * M_PI * (2400.0 / (2.0 * M_PI * 410.0) * (-cos(2.0 * M_PI * 410.0 * t)) +
                                      1100.0 / (2.0 * M_PI * 1120.0) * sin(2.0 * M_PI * 1120.0 * t) +
                                      600.0  / (2.0 * M_PI * 2100.0) * (-cos(2.0 * M_PI * 2100.0 * t)));
            (void)f_inst;
            sr = (float)cos(ph); si = (float)sin(ph);
            break;
        }

        case TC_RTTY:
        case TC_SITOR:
        case TC_PKT300: {
            double baud  = (tc == TC_RTTY) ? 45.45 : (tc == TC_SITOR ? 100.0 : 300.0);
            double shift = (tc == TC_PKT300) ? 200.0 : 170.0;
            int    si_k  = ((int)floor(t * baud)) & 16383;
            double f     = 1400.0 + ((g_sym[si_k] & 1) ? 0.5 * shift : -0.5 * shift);
            /* Continuous phase via analytic integral or step state */
            sr = (float)cos(*ph_state); si = (float)sin(*ph_state);
            *ph_state += 2.0 * M_PI * f; /* caller divides by fs! Wait: pass f via ph_state helper */
            break;
        }

        case TC_WEFAX: {
            /* 120 LPM = 2 Hz line rate; 800 Hz shift (1500 Hz black / 2300 Hz white) */
            double frac = (t * 2.0) - floor(t * 2.0);
            int bit = (frac < 0.08) ? 0 : ((frac < 0.50) ? 1 : (g_sym[((int)(t * 36.0)) & 16383] & 1));
            double f = bit ? 2300.0 : 1500.0;
            sr = (float)cos(*ph_state); si = (float)sin(*ph_state);
            *ph_state += 2.0 * M_PI * f;
            break;
        }

        case TC_FT8:
        case TC_FT4:
        case TC_WSPR:
        case TC_ALE: {
            double baud = (tc == TC_FT8) ? 6.25 : (tc == TC_FT4 ? 20.8333 : (tc == TC_WSPR ? 1.4648 : 125.0));
            double df   = (tc == TC_ALE) ? 250.0 : baud;
            int    M    = (tc == TC_FT4 || tc == TC_WSPR) ? 4 : 8;
            int    k    = ((int)floor(t * baud)) & 16383;
            int    tone = g_sym[k] % M;
            double f0   = (tc == TC_ALE) ? 750.0 : 1200.0;
            double f    = f0 + (double)tone * df;
            sr = (float)cos(*ph_state); si = (float)sin(*ph_state);
            *ph_state += 2.0 * M_PI * f;
            break;
        }

        case TC_BPSK31: {
            double baud = 31.25;
            double u = t * baud;
            int k = ((int)floor(u)) & 16383;
            double frac = u - floor(u);
            float b0 = (g_sym[k] & 1) ? 1.0f : -1.0f;
            float b1 = (g_sym[(k + 1) & 16383] & 1) ? 1.0f : -1.0f;
            float env = (b0 == b1) ? b0 : b0 * (float)cos(M_PI * frac);
            double ph = 2.0 * M_PI * 1150.0 * t;
            sr = env * (float)cos(ph);
            si = env * (float)sin(ph);
            break;
        }

        case TC_QPSK: {
            double baud = 62.5;
            double u = t * baud;
            int k = ((int)floor(u)) & 16383;
            double frac = u - floor(u);
            int s0 = g_sym[k] & 3, s1 = g_sym[(k + 1) & 16383] & 3;
            float r0 = (s0 & 1) ? 0.707f : -0.707f, i0 = (s0 & 2) ? 0.707f : -0.707f;
            float r1 = (s1 & 1) ? 0.707f : -0.707f, i1 = (s1 & 2) ? 0.707f : -0.707f;
            float w = 0.5f - 0.5f * (float)cos(M_PI * frac);
            float br = r0 * (1.0f - w) + r1 * w;
            float bi = i0 * (1.0f - w) + i1 * w;
            double ph = 2.0 * M_PI * 1300.0 * t;
            float c = (float)cos(ph), s = (float)sin(ph);
            sr = br * c - bi * s;
            si = br * s + bi * c;
            break;
        }

        case TC_STANAG: {
            /* 2400 Bd single-carrier 8-PSK centered at 1800 Hz */
            double baud = 2400.0;
            double u = t * baud;
            int k = ((int)floor(u)) & 16383;
            double frac = u - floor(u);
            float p0 = (float)(g_sym[k] & 7) * (float)(M_PI * 0.25);
            float p1 = (float)(g_sym[(k + 1) & 16383] & 7) * (float)(M_PI * 0.25);
            float w  = 0.5f - 0.5f * (float)cos(M_PI * frac);
            float br = cosf(p0) * (1.0f - w) + cosf(p1) * w;
            float bi = sinf(p0) * (1.0f - w) + sinf(p1) * w;
            double ph = 2.0 * M_PI * 1800.0 * t;
            float c = (float)cos(ph), s = (float)sin(ph);
            sr = br * c - bi * s;
            si = br * s + bi * c;
            break;
        }

        case TC_OFDM: {
            /* 32-carrier QPSK OFDM, Tu = 20 ms, CP = 4 ms -> Tsym = 24 ms, center 1500 Hz */
            double Tsym = 0.024, Tu = 0.020, Tcp = 0.004;
            int sym = ((int)floor(t / Tsym)) & 63;
            double lt = t - floor(t / Tsym) * Tsym;
            double u = (lt < Tcp) ? ((lt + Tu - Tcp) / Tu) : ((lt - Tcp) / Tu);
            int idx = ((int)(u * 256.0)) & 255;
            float br = g_ofdm_re[sym * 256 + idx];
            float bi = g_ofdm_im[sym * 256 + idx];
            double ph = 2.0 * M_PI * 1500.0 * t;
            float c = (float)cos(ph), s = (float)sin(ph);
            sr = br * c - bi * s;
            si = br * s + bi * c;
            break;
        }

        case TC_FMCW: {
            /* 12 kHz wide linear chirp @ 40 Hz PRF (480 kHz/s) */
            double prf = 40.0;
            double lt  = t - floor(t * prf) / prf;
            double bw  = 12000.0;
            double ph  = 2.0 * M_PI * (-0.5 * bw * lt + 0.5 * bw * prf * lt * lt);
            sr = (float)cos(ph); si = (float)sin(ph);
            break;
        }

        case TC_COMB: {
            /* 5 harmonic SMPS spurs spaced 8 kHz apart (-16, -8, 0, +8, +16 kHz) */
            for (int k = -2; k <= 2; k++) {
                double ph = 2.0 * M_PI * ((double)k * 8000.0 + 300.0) * t;
                sr += 0.45f * (float)cos(ph);
                si += 0.45f * (float)sin(ph);
            }
            break;
        }

        case TC_IMP: {
            /* Wideband arcing impulses modulated at 120 Hz */
            double frac = (t * 120.0) - floor(t * 120.0);
            if (frac < 0.04) {
                sr = grand() * 5.0f;
                si = grand() * 5.0f;
            }
            break;
        }
    }
    *re_out = sr;
    *im_out = si;
}

static bool is_fsk_phase_tc(int tc) {
    return tc == TC_RTTY || tc == TC_SITOR || tc == TC_PKT300 || tc == TC_WEFAX ||
           tc == TC_FT8  || tc == TC_FT4   || tc == TC_WSPR   || tc == TC_ALE;
}

static void run_one_case(int tc, float snr_db, siglab_report_t *out, double *cpu_ms_out) {
    siglab_open();
    int rmode = CASES[tc].mode_hint;
    siglab_set_radio_ctx(rmode, 100, 3000);
    siglab_set_cursor_hz(0);

    float sig_amp   = 1.0f;
    float noise_rf  = sig_amp * powf(10.0f, -snr_db / 20.0f) * 2.5f;
    float noise_aud = sig_amp * powf(10.0f, -snr_db / 20.0f) * 0.45f;

    /* 1024-pt Blackman-Harris RF FFT */
    fftwf_complex *rf_in  = (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * RF_NFFT);
    fftwf_complex *rf_out = (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * RF_NFFT);
    fftwf_plan     rf_pl  = fftwf_plan_dft_1d(RF_NFFT, rf_in, rf_out, FFTW_FORWARD, FFTW_ESTIMATE);
    float bh4[RF_NFFT];
    for (int i = 0; i < RF_NFFT; i++) {
        double a = 2.0 * M_PI * (double)i / (double)(RF_NFFT - 1);
        bh4[i] = (float)(0.35875 - 0.48829 * cos(a) + 0.14128 * cos(2*a) - 0.01168 * cos(3*a));
    }

    float lin_psd[RF_NFFT], db_psd[RF_NFFT];
    memset(lin_psd, 0, sizeof(lin_psd));

    /* Simulate 4.5 seconds of live reception: 125 frames @ 27.85 Hz (512 IQ + 396 audio samples/frame) */
    const int FRAMES = 125;
    const int AUD_PER_FR = (int)(AUD_FS / 27.85);
    double t_aud = 0.0, ph_aud = 0.0;
    double cpu_s = 0.0;

    for (int fr = 0; fr < FRAMES; fr++) {
        double t_rf0 = (double)fr / 27.85;
        float iq_buf[1024 * 2];
        double ph_rf = ph_aud;
        for (int i = 0; i < RF_NFFT; i++) {
            double t = t_rf0 + (double)i / RF_FS;
            float r, m;
            double ph_tmp = ph_rf;
            synth_sample(tc, t, &ph_tmp, &r, &m);
            if (is_fsk_phase_tc(tc)) ph_rf += (ph_tmp - ph_rf) / RF_FS;
            r += grand() * noise_rf;
            m += grand() * noise_rf;
            iq_buf[2 * i]     = r;
            iq_buf[2 * i + 1] = m;
            rf_in[i][0] = r * bh4[i];
            rf_in[i][1] = m * bh4[i];
        }
        fftwf_execute(rf_pl);
        for (int k = 0; k < RF_NFFT; k++) {
            int s = (k + RF_NFFT / 2) & (RF_NFFT - 1); /* fftshift */
            float re = rf_out[s][0], im = rf_out[s][1];
            float p = (re * re + im * im) / ((float)RF_NFFT * (float)RF_NFFT);
            lin_psd[k] = (fr == 0) ? p : (lin_psd[k] * 0.72f + p * 0.28f);
            db_psd[k]  = 10.0f * log10f(lin_psd[k] + 1e-12f) - 34.0f;
        }

        /* Continuous 11.025 kHz demodulated audio chunk (USB or LSB) */
        float aud[512];
        for (int i = 0; i < AUD_PER_FR; i++) {
            float r, m;
            double ph_tmp = ph_aud;
            synth_sample(tc, t_aud, &ph_tmp, &r, &m);
            if (is_fsk_phase_tc(tc)) ph_aud += (ph_tmp - ph_aud) / AUD_FS;
            if (tc == TC_AM) {
                /* USB tuning of AM carrier at +1000 Hz offset */
                double ph = 2.0 * M_PI * 1000.0 * t_aud;
                aud[i] = r * (float)cos(ph) * 0.45f + grand() * noise_aud;
            } else if (tc == TC_NFM) {
                /* Wide FM shifted into audio passband */
                double ph = 2.0 * M_PI * 1500.0 * t_aud;
                aud[i] = (r * (float)cos(ph) - m * (float)sin(ph)) * 0.45f + grand() * noise_aud;
            } else {
                aud[i] = r * 0.50f + grand() * noise_aud;
            }
            t_aud += 1.0 / AUD_FS;
        }

        struct timespec ts0, ts1;
        clock_gettime(CLOCK_MONOTONIC, &ts0);
        siglab_push_audio((unsigned int)AUD_PER_FR, aud);
        siglab_push_iq(iq_buf, 512, 100000, 14074000, false);
        siglab_push_spectrum(lin_psd, db_psd, RF_NFFT, 100000, 14074000, false);
        clock_gettime(CLOCK_MONOTONIC, &ts1);
        cpu_s += (double)(ts1.tv_sec - ts0.tv_sec) + (double)(ts1.tv_nsec - ts0.tv_nsec) * 1e-9;
    }

    siglab_get_report(out);
    siglab_close();
    fftwf_destroy_plan(rf_pl);
    fftwf_free(rf_in);
    fftwf_free(rf_out);
    *cpu_ms_out = (cpu_s / (double)FRAMES) * 1000.0;
}

/* Simple 2nd-order Butterworth bandpass filter for realistic radio RX audio passband simulation */
typedef struct {
    float b0, b1, b2, a1, a2;
    float z1, z2;
} r_biquad_t;

static void r_biquad_lpf(r_biquad_t *q, float fc, float fs) {
    float w0 = 2.0f * (float)M_PI * fc / fs;
    float cw = cosf(w0), sw = sinf(w0), al = sw / 1.41421356f, a0 = 1.0f + al;
    q->b0 = (1.0f - cw) * 0.5f / a0; q->b1 = (1.0f - cw) / a0; q->b2 = q->b0;
    q->a1 = -2.0f * cw / a0; q->a2 = (1.0f - al) / a0; q->z1 = q->z2 = 0.0f;
}

static void r_biquad_hpf(r_biquad_t *q, float fc, float fs) {
    float w0 = 2.0f * (float)M_PI * fc / fs;
    float cw = cosf(w0), sw = sinf(w0), al = sw / 1.41421356f, a0 = 1.0f + al;
    q->b0 = (1.0f + cw) * 0.5f / a0; q->b1 = -(1.0f + cw) / a0; q->b2 = q->b0;
    q->a1 = -2.0f * cw / a0; q->a2 = (1.0f - al) / a0; q->z1 = q->z2 = 0.0f;
}

static float r_biquad_step(r_biquad_t *q, float x) {
    float y = q->b0 * x + q->z1;
    q->z1   = q->b1 * x - q->a1 * y + q->z2;
    q->z2   = q->b2 * x - q->a2 * y;
    return y;
}

typedef struct {
    int      tc;
    int      rmode;
    int32_t  f_lo, f_hi;
    int32_t  cursor_hz;
    float    rf_shift_hz;
    bool     bp_filter_aud;
    bool     am_demod_aud;
    bool     add_off_comb;
    bool     crowded_left;
    bool     two_tone_imd;
    bool     slow_vfo_step;
    bool     mw_10k_raster;
    bool     wrong_sb_loud;
} extra_cfg_t;

static void run_extra_case(const extra_cfg_t *cfg, float snr_db, siglab_report_t *out) {
    siglab_open();
    siglab_set_radio_ctx(cfg->rmode, cfg->f_lo, cfg->f_hi);
    siglab_set_cursor_hz(cfg->cursor_hz);

    float sig_amp   = 1.0f;
    float noise_rf  = sig_amp * powf(10.0f, -snr_db / 20.0f) * 2.5f;
    float noise_aud = sig_amp * powf(10.0f, -snr_db / 20.0f) * 0.45f;

    r_biquad_t hp1, hp2, lp1, lp2;
    float pb_lo, pb_hi;
    if (cfg->f_hi <= 0 && cfg->f_lo < cfg->f_hi) {
        pb_lo = (float)(-cfg->f_hi);
        pb_hi = (float)(-cfg->f_lo);
    } else {
        pb_lo = (float)(cfg->f_lo > 0 ? cfg->f_lo : 120);
        pb_hi = (float)(cfg->f_hi > 0 ? cfg->f_hi : 2800);
    }
    r_biquad_hpf(&hp1, pb_lo, AUD_FS); r_biquad_hpf(&hp2, pb_lo, AUD_FS);
    r_biquad_lpf(&lp1, pb_hi, AUD_FS); r_biquad_lpf(&lp2, pb_hi, AUD_FS);

    fftwf_complex *rf_in  = (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * RF_NFFT);
    fftwf_complex *rf_out = (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * RF_NFFT);
    fftwf_plan     rf_pl  = fftwf_plan_dft_1d(RF_NFFT, rf_in, rf_out, FFTW_FORWARD, FFTW_ESTIMATE);
    float bh4[RF_NFFT];
    for (int i = 0; i < RF_NFFT; i++) {
        double a = 2.0 * M_PI * (double)i / (double)(RF_NFFT - 1);
        bh4[i] = (float)(0.35875 - 0.48829 * cos(a) + 0.14128 * cos(2*a) - 0.01168 * cos(3*a));
    }

    float lin_psd[RF_NFFT], db_psd[RF_NFFT];
    memset(lin_psd, 0, sizeof(lin_psd));

    const int FRAMES = 125;
    const int AUD_PER_FR = (int)(AUD_FS / 27.85);
    double t_aud = 0.0, ph_aud = 0.0;
    uint32_t center_hz = 14074000;

    for (int fr = 0; fr < FRAMES; fr++) {
        int active_tc = cfg->tc;
        if (cfg->slow_vfo_step) {
            if (fr < 40) active_tc = TC_CARRIER;
            else {
                active_tc = TC_CW;
                if (fr < 65) center_hz += 100; /* 25 smooth 100 Hz steps = 2.5 kHz total */
            }
        }
        double t_rf0 = (double)fr / 27.85;
        float iq_buf[1024 * 2];
        double ph_rf = ph_aud;
        for (int i = 0; i < RF_NFFT; i++) {
            double t = t_rf0 + (double)i / RF_FS;
            float r = 0.0f, m = 0.0f;
            if (cfg->two_tone_imd) {
                double p1 = 2.0 * M_PI * 1100.0 * t, p2 = 2.0 * M_PI * 1500.0 * t;
                double pl = 2.0 * M_PI * 700.0  * t, ph = 2.0 * M_PI * 1900.0 * t;
                r = 0.5f * (float)(cos(p1) + cos(p2)) + 0.02f * (float)(cos(pl) + cos(ph));
                m = 0.5f * (float)(sin(p1) + sin(p2)) + 0.02f * (float)(sin(pl) + sin(ph));
            } else {
                double ph_tmp = ph_rf;
                synth_sample(active_tc, t, &ph_tmp, &r, &m);
                if (is_fsk_phase_tc(active_tc)) ph_rf += (ph_tmp - ph_rf) / RF_FS;
            }
            if (cfg->rf_shift_hz != 0.0f) {
                double sh = 2.0 * M_PI * (double)cfg->rf_shift_hz * t;
                float cs = (float)cos(sh), sn = (float)sin(sh);
                float nr = r * cs - m * sn, ni = r * sn + m * cs;
                r = nr; m = ni;
            }
            if (cfg->add_off_comb) {
                /* 4-tooth SMPS comb at -36, -26, -16, -6 kHz (cursor at 0 Hz is NOT on a tooth!) */
                const double teeth[4] = {-36000.0, -26000.0, -16000.0, -6000.0};
                for (int k = 0; k < 4; k++) {
                    double p = 2.0 * M_PI * teeth[k] * t;
                    r += 0.9f * (float)cos(p);
                    m += 0.9f * (float)sin(p);
                }
            }
            if (cfg->crowded_left) {
                /* 10 modest peaks on left half + 1 loud +34 dB target at +28 kHz on right half */
                for (int k = 0; k < 10; k++) {
                    double p = 2.0 * M_PI * (-43000.0 + k * 2800.0) * t;
                    r += 0.35f * (float)cos(p);
                    m += 0.35f * (float)sin(p);
                }
                double pr = 2.0 * M_PI * 28000.0 * t;
                r += 2.2f * (float)cos(pr);
                m += 2.2f * (float)sin(pr);
            }
            if (cfg->mw_10k_raster) {
                /* 6 distant AM stations on exact 10 kHz US MW raster (-30..-10, +10..+30 kHz, 24-30 dB weaker) */
                const double ch[6] = {-30000.0, -20000.0, -10000.0, 10000.0, 20000.0, 30000.0};
                for (int k = 0; k < 6; k++) {
                    double p = 2.0 * M_PI * ch[k] * t;
                    float amp = 0.04f + 0.015f * (float)(k & 1);
                    r += amp * (float)cos(p);
                    m += amp * (float)sin(p);
                }
            }
            if (cfg->wrong_sb_loud) {
                /* +20 dB louder blowtorch carrier on the OPPOSITE sideband (-1800 Hz in USB mode!) */
                double p = 2.0 * M_PI * (-1800.0) * t;
                r += 6.0f * (float)cos(p);
                m += 6.0f * (float)sin(p);
            }
            r += grand() * noise_rf;
            m += grand() * noise_rf;
            iq_buf[2 * i]     = r;
            iq_buf[2 * i + 1] = m;
            rf_in[i][0] = r * bh4[i];
            rf_in[i][1] = m * bh4[i];
        }
        fftwf_execute(rf_pl);
        for (int k = 0; k < RF_NFFT; k++) {
            int s = (k + RF_NFFT / 2) & (RF_NFFT - 1);
            float re = rf_out[s][0], im = rf_out[s][1];
            float p = (re * re + im * im) / ((float)RF_NFFT * (float)RF_NFFT);
            lin_psd[k] = (fr == 0) ? p : (lin_psd[k] * 0.72f + p * 0.28f);
            db_psd[k]  = 10.0f * log10f(lin_psd[k] + 1e-12f) - 34.0f;
        }

        float aud[512];
        for (int i = 0; i < AUD_PER_FR; i++) {
            float sample = 0.0f;
            if (cfg->two_tone_imd) {
                double p1 = 2.0 * M_PI * 1100.0 * t_aud, p2 = 2.0 * M_PI * 1500.0 * t_aud;
                double pl = 2.0 * M_PI * 700.0  * t_aud, ph = 2.0 * M_PI * 1900.0 * t_aud;
                /* -28 dBc IMD3 -> 10^(-28/20) = 0.0398 relative to fundamental */
                sample = 0.40f * (float)(cos(p1) + cos(p2)) + 0.40f * 0.0398f * (float)(cos(pl) + cos(ph))
                       + grand() * (noise_aud * 0.25f);
            } else if (cfg->am_demod_aud) {
                /* Post-AM-envelope-detector audio: voice modulation only, carrier stripped to DC! */
                float mod = 0.45f * (float)sin(2.0 * M_PI * 420.0 * t_aud)
                          + 0.30f * (float)sin(2.0 * M_PI * 910.0 * t_aud)
                          + 0.25f * (float)sin(2.0 * M_PI * 1480.0 * t_aud);
                sample = mod * 0.45f + grand() * noise_aud;
            } else {
                float r, m;
                double ph_tmp = ph_aud;
                synth_sample(active_tc, t_aud, &ph_tmp, &r, &m);
                if (is_fsk_phase_tc(active_tc)) ph_aud += (ph_tmp - ph_aud) / AUD_FS;
                if (active_tc == TC_AM) {
                    double ph = 2.0 * M_PI * 1000.0 * t_aud;
                    sample = r * (float)cos(ph) * 0.45f + grand() * noise_aud;
                } else {
                    sample = r * 0.50f + grand() * noise_aud;
                }
            }
            if (cfg->bp_filter_aud) {
                sample = r_biquad_step(&hp1, sample);
                sample = r_biquad_step(&hp2, sample);
                sample = r_biquad_step(&lp1, sample);
                sample = r_biquad_step(&lp2, sample);
            }
            aud[i] = sample;
            t_aud += 1.0 / AUD_FS;
        }

        siglab_push_audio((unsigned int)AUD_PER_FR, aud);
        siglab_push_iq(iq_buf, 512, 100000, center_hz, false);
        siglab_push_spectrum(lin_psd, db_psd, RF_NFFT, 100000, center_hz, false);
    }

    siglab_get_report(out);
    siglab_close();
    fftwf_destroy_plan(rf_pl);
    fftwf_free(rf_in);
    fftwf_free(rf_out);
}

static int run_torture_suite(void) {
    printf("\n==================== REAL-WORLD TORTURE SUITE ====================\n");
    int pass = 0, total = 0;
    siglab_report_t rep;

    /* 1. Narrow 500 Hz CW filter stopband test */
    {
        extra_cfg_t c = {.tc = TC_CW, .rmode = 4, .f_lo = 500, .f_hi = 1000, .bp_filter_aud = true};
        run_extra_case(&c, 18.0f, &rep);
        bool ok = (rep.mod == SIGLAB_MOD_CW && rep.obw99_hz < 250.0f);
        printf("%-24s | %-25s | %-3s | obw=%.0f Hz (filt 500-1000)\n",
               "CW 500Hz RX Filter", rep.mod_name, ok ? "OK" : "MIS", rep.obw99_hz);
        pass += ok; total++;
    }
    /* 2. RTTY in 2.4 kHz SSB filter + verify IMD3 does NOT false-trigger */
    {
        extra_cfg_t c = {.tc = TC_RTTY, .rmode = 2, .f_lo = 300, .f_hi = 2700, .bp_filter_aud = true};
        run_extra_case(&c, 22.0f, &rep);
        bool ok = (rep.mod == SIGLAB_MOD_FSK2 && !rep.imd_valid);
        printf("%-24s | %-25s | %-3s | obw=%.0f imd_valid=%d\n",
               "RTTY 2.4k Filt (!IMD3)", rep.mod_name, ok ? "OK" : "MIS", rep.obw99_hz, rep.imd_valid);
        pass += ok; total++;
    }
    /* 3. Wide flat STANAG inside 2.7 kHz SSB filter */
    {
        extra_cfg_t c = {.tc = TC_STANAG, .rmode = 2, .f_lo = 200, .f_hi = 2900, .bp_filter_aud = true};
        run_extra_case(&c, 18.0f, &rep);
        bool ok = (rep.mod == SIGLAB_MOD_SERIAL_PSK);
        printf("%-24s | %-25s | %-3s | obw=%.0f hc=%.0f(%.0f)\n",
               "STANAG 2.7k RX Filter", rep.mod_name, ok ? "OK" : "MIS", rep.obw99_hz, rep.hcyc_rate_hz, rep.hcyc_snr_db);
        pass += ok; total++;
    }
    /* 4. AM station listened to in AM demod mode (carrier stripped in audio -> RF AMC fallback) */
    {
        extra_cfg_t c = {.tc = TC_AM, .rmode = 6, .f_lo = -3000, .f_hi = 3000, .am_demod_aud = true};
        run_extra_case(&c, 18.0f, &rep);
        bool ok = (rep.mod == SIGLAB_MOD_AM && rep.filter_warn);
        printf("%-24s | %-25s | %-3s | note=\"%s\"\n",
               "AM in AM Demod Mode", rep.mod_name, ok ? "OK" : "MIS", rep.filter_note);
        pass += ok; total++;
    }
    /* 5. AM tuned +1000 Hz off-zero-beat in USB mode (both RF & audio at +1 kHz!) */
    {
        extra_cfg_t c = {.tc = TC_AM, .rmode = 2, .f_lo = 100, .f_hi = 3000, .rf_shift_hz = 1000.0f};
        run_extra_case(&c, 18.0f, &rep);
        bool ok = (rep.mod == SIGLAB_MOD_AM && fabsf(rep.sym_p) < 0.25f);
        printf("%-24s | %-25s | %-3s | peak=%+d sym_p=%+.2f\n",
               "AM USB +1kHz RF Offset", rep.mod_name, ok ? "OK" : "MIS", rep.peak_off_hz, rep.sym_p);
        pass += ok; total++;
    }
    /* 6. Crowded band: 10 weak peaks on left + strong +34 dB station at +28 kHz */
    {
        extra_cfg_t c = {.tc = TC_NOISE, .rmode = 2, .f_lo = 100, .f_hi = 3000, .crowded_left = true};
        run_extra_case(&c, 18.0f, &rep);
        bool ok = (rep.peak_n >= 1 && abs(rep.peaks[0].offset_hz - 28000) < 500);
        printf("%-24s | top_peak=%+6d Hz (n=%d) | %-3s | snr=%.1f dB\n",
               "Crowded Band Right Peak", rep.peak_n > 0 ? rep.peaks[0].offset_hz : 0, rep.peak_n,
               ok ? "OK" : "MIS", rep.peak_n > 0 ? rep.peaks[0].snr_db : 0.0f);
        pass += ok; total++;
    }
    /* 7. Off-cursor SMPS RFI comb must NOT hijack CW beacon at 0 Hz */
    {
        extra_cfg_t c = {.tc = TC_CW, .rmode = 2, .f_lo = 100, .f_hi = 3000, .add_off_comb = true};
        run_extra_case(&c, 18.0f, &rep);
        bool ok = (rep.mod == SIGLAB_MOD_CW && rep.comb_count >= 3 && !rep.comb_on_cursor);
        printf("%-24s | %-25s | %-3s | comb=%dx on_cur=%d base=%+d\n",
               "Off-Cursor Comb + CW", rep.mod_name, ok ? "OK" : "MIS",
               rep.comb_count, rep.comb_on_cursor, rep.comb_base_hz);
        pass += ok; total++;
    }
    /* 8. Off-VFO RF-Only NFM at +15 kHz */
    {
        extra_cfg_t c = {.tc = TC_NFM, .rmode = 2, .f_lo = 100, .f_hi = 3000, .cursor_hz = 15000, .rf_shift_hz = 15000.0f};
        run_extra_case(&c, 18.0f, &rep);
        bool ok = (rep.mod == SIGLAB_MOD_NFM && !rep.audio_locked);
        printf("%-24s | %-25s | %-3s | aud_lock=%d rf_obw=%.0f\n",
               "Off-VFO RF-Only NFM", rep.mod_name, ok ? "OK" : "MIS", rep.audio_locked, rep.rf_obw99_hz);
        pass += ok; total++;
    }
    /* 9. Steady Two-Tone IMD3 (-28 dBc) */
    {
        extra_cfg_t c = {.tc = TC_NOISE, .rmode = 2, .f_lo = 300, .f_hi = 2700, .two_tone_imd = true};
        run_extra_case(&c, 22.0f, &rep);
        bool ok = (rep.imd_valid && rep.imd3_worst_dbc >= -33.0f && rep.imd3_worst_dbc <= -23.0f);
        printf("%-24s | IMD3=%.1f/%.1f dBc        | %-3s | valid=%d f1=%.0f f2=%.0f\n",
               "Steady Two-Tone IMD3", rep.imd3_lo_dbc, rep.imd3_hi_dbc,
               ok ? "OK" : "MIS", rep.imd_valid, rep.imd_f1_hz, rep.imd_f2_hz);
        pass += ok; total++;
    }
    /* 10. Slow 100 Hz VFO stepping (Carrier -> CW) */
    {
        extra_cfg_t c = {.tc = TC_CW, .rmode = 2, .f_lo = 100, .f_hi = 3000, .slow_vfo_step = true};
        run_extra_case(&c, 18.0f, &rep);
        bool ok = (rep.mod == SIGLAB_MOD_CW);
        printf("%-24s | %-25s | %-3s | center=%u key=%.2f\n",
               "Slow 100Hz VFO Sweep", rep.mod_name, ok ? "OK" : "MIS", rep.center_hz, rep.cw_key_score);
        pass += ok; total++;
    }
    /* 11. Strong local MW AM (+50 dB, +50 Hz LO offset) amidst 10 kHz broadcast raster! */
    {
        extra_cfg_t c = {.tc = TC_AM, .rmode = 6, .f_lo = -3000, .f_hi = 3000,
                         .rf_shift_hz = 50.0f, .am_demod_aud = true, .mw_10k_raster = true};
        run_extra_case(&c, 48.0f, &rep);
        bool ok = (rep.mod == SIGLAB_MOD_AM && fabsf(rep.sym_p) < 0.25f && !rep.comb_on_cursor);
        printf("%-24s | %-25s | %-3s | conf=%d%% sym=%+.2f obw=%.0f comb=%dx(cur=%d)\n",
               "MW AM +50dB +10k Raster", rep.mod_name, ok ? "OK" : "MIS",
               rep.confidence, rep.sym_p, rep.rf_obw99_hz, rep.comb_count, rep.comb_on_cursor);
        pass += ok; total++;
    }
    /* 12. Loud opposite-sideband neighbor (-1800 Hz) must NOT hijack USB RTTY (+1400 Hz) ROI! */
    {
        extra_cfg_t c = {.tc = TC_RTTY, .rmode = 2, .f_lo = 100, .f_hi = 2900,
                         .bp_filter_aud = true, .wrong_sb_loud = true};
        run_extra_case(&c, 16.0f, &rep);
        bool ok = (rep.mod == SIGLAB_MOD_FSK2 && rep.peak_off_hz > 0);
        printf("%-24s | %-25s | %-3s | peak=%+d obw=%.0f\n",
               "USB + Wrong-SB Neighbor", rep.mod_name, ok ? "OK" : "MIS",
               rep.peak_off_hz, rep.obw99_hz);
        pass += ok; total++;
    }
    /* 13. CW-R with real dsp.cpp negative filter coordinates (-1000..-500 Hz, CW RF at -750 Hz)! */
    {
        extra_cfg_t c = {.tc = TC_CW, .rmode = 5, .f_lo = -1000, .f_hi = -500,
                         .rf_shift_hz = -1500.0f, .bp_filter_aud = true};
        run_extra_case(&c, 18.0f, &rep);
        bool ok = (rep.mod == SIGLAB_MOD_CW && rep.peak_off_hz < 0 && rep.obw99_hz < 250.0f);
        printf("%-24s | %-25s | %-3s | peak=%+d obw=%.0f\n",
               "CW-R Neg Filter -1k/-500", rep.mod_name, ok ? "OK" : "MIS",
               rep.peak_off_hz, rep.obw99_hz);
        pass += ok; total++;
    }

    printf("Torture Suite: %d/%d (%.1f%%)\n", pass, total, 100.0f * (float)pass / (float)total);
    return (pass == total) ? 0 : 1;
}

/* ==================== COMINT v3 VERIFICATION SUITE ==================== */
static int run_comint_v3_suite(void) {
    printf("\n==================== POCKET COMINT v3 SUITE ====================\n");
    int pass = 0, total = 0;

    /* 1. INT8 NEON 2D-STFT CNN init & Cortex-A7 inference latency */
    {
        bool ext = false;
        bool init_ok = siglab_cnn_init(NULL, &ext);
        static float re[SIGLAB_CNN_SAMPLES], im[SIGLAB_CNN_SAMPLES];
        /* Realistic raised-cosine keyed 20 WPM Morse ("CQ DE X6100") at baseband */
        const char *morse = "11101011101000111011101011100000001110101000100000001110101011100011101010101";
        int mlen = (int)strlen(morse);
        float env_lp = 0.0f;
        for (int i = 0; i < SIGLAB_CNN_SAMPLES; i++) {
            int idx = (i / 661) % mlen; /* 60 ms dit @ 11025 Hz = 20 WPM */
            float tgt = (morse[idx] == '1') ? 1.0f : 0.0f;
            env_lp += 0.04f * (tgt - env_lp); /* ~5 ms raised-edge key shaping */
            re[i] = env_lp + 0.04f * grand();
            im[i] = 0.04f * grand();
        }
        uint8_t tile[SIGLAB_STFT_T][SIGLAB_STFT_F];
        float probs[SIGLAB_CNN_CLASSES], logits[SIGLAB_CNN_CLASSES];
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        siglab_cnn_build_stft(re, im, SIGLAB_CNN_SAMPLES, tile);
        bool inf_ok = siglab_cnn_infer(tile, probs, logits);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double ms = (double)(t1.tv_sec - t0.tv_sec) * 1e3 + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-6;
        int best = 0; float psum = 0.0f;
        for (int c = 0; c < SIGLAB_CNN_CLASSES; c++) {
            psum += probs[c];
            if (probs[c] > probs[best]) best = c;
        }
        bool ok = init_ok && inf_ok && fabsf(psum - 1.0f) < 1e-3f && best == SIGLAB_MOD_CW;
        printf("%-26s | %-25s | %-3s | top=%s(%.0f%%) %.2f ms\n",
               "2D-STFT INT8 NEON CNN", siglab_mod_short_name((siglab_mod_t)best),
               ok ? "OK" : "MIS", siglab_mod_short_name((siglab_mod_t)best), probs[best] * 100.0f, ms);
        pass += ok; total++;
    }

    /* 2. Stage-2 STANAG 4285 (256-sym frame) + Blind CMA Multipath Equalizer */
    {
        siglab_comint_reset();
        const int N = 22050;
        static float re[22050], im[22050];
        static float syms[5000];
        /* 80-sym PRBS repeating sync preamble + 176-sym random data = exact 256-sym STANAG 4285 frame */
        float sync80[80];
        uint32_t lfsr = 0x5Au;
        for (int k = 0; k < 80; k++) {
            uint32_t bit = ((lfsr >> 6) ^ (lfsr >> 5)) & 1u;
            lfsr = ((lfsr << 1) | bit) & 0x7Fu;
            sync80[k] = bit ? 1.0f : -1.0f;
        }
        for (int s = 0; s < 5000; s++) {
            int pos = s % 256;
            syms[s] = (pos < 80) ? sync80[pos] : (frand01() > 0.5f ? 1.0f : -1.0f);
        }
        double sps = AUD_FS / 2400.0;
        float prev_r = 0.0f, prev_i = 0.0f;
        for (int i = 0; i < N; i++) {
            int si = (int)((double)i / sps);
            float b = syms[si < 5000 ? si : 4999];
            /* Inject 2-path HF multipath (+0.42 delayed echo) + 20 Hz CFO + AWGN */
            double ph = 2.0 * M_PI * 20.0 * ((double)i / AUD_FS);
            float sr = b * (float)cos(ph);
            float si_ = b * (float)sin(ph);
            float mr = sr + 0.42f * prev_r + 0.04f * grand();
            float mi = si_ + 0.42f * prev_i + 0.04f * grand();
            prev_r = sr; prev_i = si_;
            re[i] = mr; im[i] = mi;
        }
        for (int off = 0; off < N; off += 512) {
            int chunk = (N - off < 512) ? (N - off) : 512;
            siglab_comint_push_bb(re + off, im + off, chunk, 1500.0f, 2400.0f,
                                  0.0f, 0.0f, 2400.0f, 20.0f, SIGLAB_MOD_SERIAL_PSK, 14074000, 2);
        }
        siglab_comint_rep_t cr;
        siglab_comint_run_sync(&cr);
        bool ok_s2  = cr.s2_valid && abs(cr.s2_frame_lag - 256) <= 2 && cr.s2_frame_corr >= 0.20f;
        bool ok_cma = cr.cma_valid && cr.cma_gain_db > 1.5f;
        printf("%-26s | %-25s | %-3s | lag=%d r=%.2f cma=%+.1fdB\n",
               "Stage-2 STANAG + CMA EQ", cr.s2_proto, (ok_s2 && ok_cma) ? "OK" : "MIS",
               cr.s2_frame_lag, cr.s2_frame_corr, cr.cma_gain_db);
        pass += (ok_s2 && ok_cma); total++;
    }

    /* 3. Stage-2 MIL-STD-188-110A (48-sym mini-probe @ 2400 Bd -> separates from STANAG!) */
    {
        siglab_comint_reset();
        const int N = 22050;
        static float re[22050], im[22050];
        static float syms[5000];
        float probe16[16] = {1,-1,1,1,-1,1,-1,-1,1,1,-1,-1,1,-1,1,-1};
        for (int s = 0; s < 5000; s++) {
            int pos = s % 48;
            syms[s] = (pos < 16) ? probe16[pos] : (frand01() > 0.5f ? 1.0f : -1.0f);
        }
        double sps = AUD_FS / 2400.0;
        for (int i = 0; i < N; i++) {
            int si = (int)((double)i / sps);
            float b = syms[si < 5000 ? si : 4999];
            re[i] = b + 0.05f * grand();
            im[i] = 0.05f * grand();
        }
        for (int off = 0; off < N; off += 512) {
            int chunk = (N - off < 512) ? (N - off) : 512;
            siglab_comint_push_bb(re + off, im + off, chunk, 1500.0f, 2400.0f,
                                  0.0f, 0.0f, 2400.0f, 20.0f, SIGLAB_MOD_SERIAL_PSK, 14074000, 2);
        }
        siglab_comint_rep_t cr;
        siglab_comint_run_sync(&cr);
        bool ok = cr.s2_valid && abs(cr.s2_frame_lag - 48) <= 1 && cr.s2_frame_corr >= 0.22f;
        printf("%-26s | %-25s | %-3s | lag=%d r=%.2f\n",
               "Stage-2 MIL-110A (48-sym)", cr.s2_proto, ok ? "OK" : "MIS",
               cr.s2_frame_lag, cr.s2_frame_corr);
        pass += ok; total++;
    }

    /* 4. Energy-Gated Burst Buffer & Hold on 0.5 s burst + 0.6 s silence */
    {
        siglab_comint_reset();
        float zre[512], zim[512];
        /* 0.3 s noise floor warmup */
        for (int b = 0; b < 6; b++) {
            for (int i = 0; i < 512; i++) { zre[i] = 0.02f * grand(); zim[i] = 0.02f * grand(); }
            siglab_comint_push_bb(zre, zim, 512, 1000.0f, 200.0f, 0, 0, 0, 0, SIGLAB_MOD_NOISE, 7074000, 2);
        }
        /* 0.55 s active burst */
        for (int b = 0; b < 12; b++) {
            for (int i = 0; i < 512; i++) { zre[i] = 1.0f + 0.02f * grand(); zim[i] = 0.02f * grand(); }
            siglab_comint_push_bb(zre, zim, 512, 1000.0f, 200.0f, 0, 0, 0, 0, SIGLAB_MOD_CW, 7074000, 2);
        }
        /* 0.6 s silence -> must transition to burst_held! */
        for (int b = 0; b < 13; b++) {
            for (int i = 0; i < 512; i++) { zre[i] = 0.02f * grand(); zim[i] = 0.02f * grand(); }
            siglab_comint_push_bb(zre, zim, 512, 1000.0f, 200.0f, 0, 0, 0, 0, SIGLAB_MOD_NOISE, 7074000, 2);
        }
        siglab_comint_rep_t cr;
        siglab_comint_run_sync(&cr);
        bool ok = (cr.burst_count >= 1 && cr.burst_held && cr.burst_dur_ms >= 350.0f);
        printf("%-26s | %-25s | %-3s | held=%d dur=%.0fms cnt=%u\n",
               "Energy-Gated Burst Hold", ok ? "BURST HELD" : "MISS", ok ? "OK" : "MIS",
               cr.burst_held, cr.burst_dur_ms, (unsigned)cr.burst_count);
        pass += ok; total++;
    }

    /* 5. On-Demand 2D Cyclostationary SCF (FAM) Deep Scan */
    {
        siglab_comint_reset();
        const int N = 22050;
        static float re[22050], im[22050];
        /* 100 Bd BPSK with 100 Hz cyclic feature */
        double sps = AUD_FS / 100.0;
        for (int i = 0; i < N; i++) {
            int si = (int)((double)i / sps);
            float b = ((si * 17 + 3) & 1) ? 1.0f : -1.0f;
            /* Raised-cosine pulse shaping so cyclic peak at alpha = 100 Hz is crisp */
            float frac = (float)((double)i / sps - (double)si);
            float p = 0.5f - 0.5f * cosf(2.0f * (float)M_PI * frac);
            re[i] = b * p + 0.35f * grand();
            im[i] = 0.35f * grand();
        }
        for (int off = 0; off < N; off += 512) {
            int chunk = (N - off < 512) ? (N - off) : 512;
            siglab_comint_push_bb(re + off, im + off, chunk, 1200.0f, 200.0f,
                                  100.0f, 15.0f, 0.0f, 0.0f, SIGLAB_MOD_BPSK, 7074000, 2);
        }
        siglab_comint_rep_t cr;
        siglab_comint_run_scf_sync(false, &cr);
        bool ok = cr.scf_valid && cr.scf_peak_snr_db >= 6.0f && fabsf(cr.scf_peak_a_hz - 100.0f) <= 10.0f;
        printf("%-26s | %-25s | %-3s | a=%.1fHz f=%+.0fHz +%.1fdB %.1fms\n",
               "2D FAM SCF Deep Scan", ok ? "SCF LOCKED" : "MISS", ok ? "OK" : "MIS",
               cr.scf_peak_a_hz, cr.scf_peak_f_hz, cr.scf_peak_snr_db, cr.scf_ms);
        pass += ok; total++;
    }

    printf("COMINT v3 Suite: %d/%d (%.1f%%)\n", pass, total, 100.0f * (float)pass / (float)total);
    return (pass == total) ? 0 : 1;
}

int main(void) {
    init_tables();
    const float snrs[] = {18.0f, 10.0f};
    int total_pass = 0, total_runs = 0, pass18 = 0;

    for (int s = 0; s < 2; s++) {
        float snr = snrs[s];
        int pass = 0;
        double sum_ms = 0.0;
        printf("\n==================== SIGLAB v3 BENCH @ SNR = %.0f dB ====================\n", snr);
        printf("%-18s | %-25s | Conf | OK? | Key Features\n", "Ground Truth", "Predicted");
        printf("-------------------+---------------------------+------+-----+------------------------------------------\n");
        for (int tc = 0; tc < TC_COUNT; tc++) {
            siglab_report_t rep;
            double ms = 0.0;
            run_one_case(tc, snr, &rep, &ms);
            sum_ms += ms;
            bool ok = (rep.mod == CASES[tc].expect);
            if (ok) { pass++; total_pass++; }
            total_runs++;
            printf("%-18s | %-25s | %3d%% | %-3s | obw=%.0f cyc=%.1f(%.0f) hc=%.0f(%.0f) z2=%.0f z4=%.0f c42=%+.2f fm=%d cp=%.1f flx=%.2f key=%.2f\n",
                   CASES[tc].label, rep.mod_name, rep.confidence, ok ? "OK" : "MIS",
                   rep.obw99_hz, rep.cyc_rate_hz, rep.cyc_snr_db, rep.hcyc_rate_hz, rep.hcyc_snr_db,
                   rep.z2_snr_db, rep.z4_snr_db, rep.c42_est, rep.fhist_modes, rep.ofdm_cp_snr,
                   rep.spec_flux, rep.cw_key_score);
        }
        if (s == 0) pass18 = pass;
        printf("Summary @ %.0f dB: %d/%d (%.1f%%) | Avg CPU/frame: %.2f ms (%.1f%% of 36 ms budget)\n",
               snr, pass, TC_COUNT, 100.0f * (float)pass / (float)TC_COUNT,
               sum_ms / (double)TC_COUNT, (sum_ms / (double)TC_COUNT) / 36.0 * 100.0);
    }
    printf("\nTOTAL: %d/%d (%.1f%%)\n", total_pass, total_runs, 100.0f * (float)total_pass / (float)total_runs);
    int torture_rc = run_torture_suite();
    int comint_rc  = run_comint_v3_suite();
    siglab_close();
    return (pass18 == TC_COUNT && torture_rc == 0 && comint_rc == 0) ? 0 : 1;
}
