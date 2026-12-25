/*
 *  OpenX6X00 Turbo - SigLab v2 Offline Synthetic Confusion-Matrix & CPU Benchmark
 *  Synthesizes 23 realistic HF signals (100 kHz RF IQ + 1024-pt BH4 PSD + continuous 11.025 kHz audio)
 *  and runs them through the real siglab_dsp.c + siglab_audio.c + siglab_classify.c!
 */

#include "siglab_dsp.h"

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

int main(void) {
    init_tables();
    const float snrs[] = {18.0f, 10.0f};
    int total_pass = 0, total_runs = 0;

    for (int s = 0; s < 2; s++) {
        float snr = snrs[s];
        int pass = 0;
        double sum_ms = 0.0;
        printf("\n==================== SIGLAB v2 BENCH @ SNR = %.0f dB ====================\n", snr);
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
        printf("Summary @ %.0f dB: %d/%d (%.1f%%) | Avg CPU/frame: %.2f ms (%.1f%% of 36 ms budget)\n",
               snr, pass, TC_COUNT, 100.0f * (float)pass / (float)TC_COUNT,
               sum_ms / (double)TC_COUNT, (sum_ms / (double)TC_COUNT) / 36.0 * 100.0);
    }
    printf("\nTOTAL: %d/%d (%.1f%%)\n", total_pass, total_runs, 100.0f * (float)total_pass / (float)total_runs);
    return 0;
}
