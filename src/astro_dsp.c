/*
 *  SPDX-License-Identifier: LGPL-2.1-or-later
 *
 *  OpenX6X00 Turbo - Astro / Iono DSP & Orbital Ephemeris Engine
 *  Millihertz Ionospheric Dopplergram + Radio JOVE 20.1 MHz Radiometer + Jupiter CML/Io Ephemeris
 */

#include "astro_dsp.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef HAVE_FFTW3F
#include <fftw3.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define AUD_FS         11025.0f
#define DOPP_DECIM     512        /* 11025 / 512 = 21.533203 Hz baseband rate */
#define DOPP_FS        (AUD_FS / (float)DOPP_DECIM)
#define DOPP_NFFT      256        /* 0.084114 Hz/bin (~84 mHz/bin, ±5 mHz parabolic!) */
#define DOPP_HOP       16         /* ~0.743 s per Dopplergram column */
#define RF_NFFT_MAX    1024

static const astro_target_t g_targets[] = {
    {"Custom VFO",  0,        0,        1000.0f, false},
    {"WWV 5 MHz",   4999000,  5000000,  1000.0f, false},
    {"WWV 10 MHz",  9999000,  10000000, 1000.0f, false},
    {"WWV 15 MHz",  14999000, 15000000, 1000.0f, false},
    {"CHU 7.85",    7849000,  7850000,  1000.0f, false},
    {"CHU 14.67",   14669000, 14670000, 1000.0f, false},
    {"JOVE 20.1",   20100000, 20100000, 0.0f,    true},
};

int astro_target_count(void) {
    return (int)(sizeof(g_targets) / sizeof(g_targets[0]));
}

const astro_target_t *astro_target_get(int idx) {
    int n = astro_target_count();
    if (idx < 0 || idx >= n) return &g_targets[0];
    return &g_targets[idx];
}

static atomic_bool g_active = false;
static atomic_bool g_hold   = false;

static pthread_mutex_t g_rep_mux = PTHREAD_MUTEX_INITIALIZER;
static astro_report_t  g_rep;

static pthread_mutex_t g_gram_mux = PTHREAD_MUTEX_INITIALIZER;
static uint8_t         g_dopp_gram[ASTRO_DOPP_COLS][ASTRO_DOPP_BINS];
static float           g_dopp_trace[ASTRO_DOPP_COLS];
static int             g_dopp_head = 0;

static pthread_mutex_t g_spec_mux = PTHREAD_MUTEX_INITIALIZER;
static uint8_t         g_jove_spec[ASTRO_SPEC_ROWS][ASTRO_SPEC_BINS];
static int             g_spec_head = 0;

/* Millihertz Doppler engine state (audio thread) */
static atomic_int   g_beat_hz_milli  = 1000000; /* 1000.000 Hz */
static atomic_uint  g_rf_carrier_hz  = 10000000;
static atomic_bool  g_zero_req       = false;
static atomic_bool  g_base_reset_req = false;

static double g_nco_phase = 0.0;
static float  g_cic_re = 0.0f, g_cic_im = 0.0f;
static int    g_cic_cnt = 0;
static float  g_lp_re = 0.0f, g_lp_im = 0.0f;
static float  g_bb_re[DOPP_NFFT];
static float  g_bb_im[DOPP_NFFT];
static int    g_bb_pos = 0;
static int    g_bb_filled = 0;
static int    g_bb_since = 0;
static float  g_dopp_win[DOPP_NFFT];
static float  g_zero_off_hz = 0.0f;
static float  g_carr_base_db = -120.0f;
static bool   g_carr_base_init = false;
static float  g_prev_dopp_hz = 0.0f;

#ifdef HAVE_FFTW3F
static fftwf_complex *g_dopp_in   = NULL;
static fftwf_complex *g_dopp_out  = NULL;
static fftwf_plan     g_dopp_plan = NULL;
#endif
static bool g_plans_ready = false;

/* Radio JOVE continuum radiometer state (IQ/spectrum thread) */
static float    g_flux_acc = 0.0f;
static int      g_flux_cnt = 0;
static float    g_flux_base_db = -110.0f;
static bool     g_flux_base_init = false;
static float    g_flux_hist[ASTRO_FLUX_PTS];
static int      g_flux_head = 0;
static float    g_flux_peak_db = 0.0f;
static int      g_burst_count = 0;
static bool     g_in_burst = false;
static uint32_t g_spec_seq = 0;
static float    g_spec_row_acc[ASTRO_SPEC_BINS];
static int      g_spec_row_cnt = 0;

/* Ephemeris state */
static double g_qth_lat = 40.7934; /* fallback: State College, PA */
static double g_qth_lon = -77.8600;

/* ---- Helpers ---- */

static float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static int cmp_float_asc(const void *a, const void *b) {
    float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

static double norm360(double deg) {
    deg = fmod(deg, 360.0);
    if (deg < 0.0) deg += 360.0;
    return deg;
}

static void init_plans(void) {
    if (g_plans_ready) return;
    for (int i = 0; i < DOPP_NFFT; i++) {
        g_dopp_win[i] = 0.5f * (1.0f - cosf(2.0f * (float)M_PI * (float)i / (float)(DOPP_NFFT - 1)));
    }
#ifdef HAVE_FFTW3F
    g_dopp_in  = fftwf_alloc_complex(DOPP_NFFT);
    g_dopp_out = fftwf_alloc_complex(DOPP_NFFT);
    if (g_dopp_in && g_dopp_out)
        g_dopp_plan = fftwf_plan_dft_1d(DOPP_NFFT, g_dopp_in, g_dopp_out, FFTW_FORWARD, FFTW_ESTIMATE);
#endif
    g_plans_ready = true;
}

/* ---- Offline Jupiter System III CML / Io-Phase & Solar Ephemeris (Meeus / NASA JOVE) ---- */

static const char *jove_storm_zone(float cml, float io) {
    /* Standard NASA Radio JOVE / Higgins et al. decametric storm probability boxes (20.1 MHz) */
    if (cml >= 105.0f && cml <= 185.0f && io >= 75.0f  && io <= 110.0f) return "Io-B";
    if (cml >= 200.0f && cml <= 275.0f && io >= 205.0f && io <= 260.0f) return "Io-A";
    if (cml >= 295.0f && cml <= 360.0f && io >= 225.0f && io <= 260.0f) return "Io-C";
    if (cml >= 0.0f   && cml <= 60.0f  && io >= 225.0f && io <= 260.0f) return "Io-C";
    if (cml >= 20.0f  && cml <= 105.0f && io >= 95.0f  && io <= 125.0f) return "Io-D";
    if (cml >= 215.0f && cml <= 275.0f && (io < 70.0f || io > 280.0f))  return "Non-Io-A";
    return NULL;
}

static void compute_jupiter_sun(double jd, double lat_deg, double lon_deg,
                                float *out_cml, float *out_io, float *out_dist_au,
                                float *out_jup_alt, float *out_jup_az,
                                float *out_sun_alt, float *out_sun_az) {
    const double D2R = M_PI / 180.0;
    const double R2D = 180.0 / M_PI;
    double d = jd - 2451545.0; /* days since J2000.0 */

    /* ---- Earth & Sun heliocentric / geocentric ---- */
    double M_e   = norm360(357.52910 + 0.98560028 * d);
    double L_sun = norm360(280.46646 + 0.98564736 * d + 1.9148 * sin(M_e * D2R) + 0.0200 * sin(2.0 * M_e * D2R));
    double R_e   = 1.00014 - 0.01671 * cos(M_e * D2R) - 0.00014 * cos(2.0 * M_e * D2R);
    double L_e   = norm360(L_sun + 180.0);

    /* ---- Jupiter heliocentric (Meeus Ch. 31 / Ch. 43) ---- */
    double V   = norm360(172.74 + 0.00111588 * d);
    double M_j = norm360(20.020 + 0.08308529 * d + 0.329 * sin(V * D2R));
    double J   = norm360(66.115 + 0.9025179 * d - 0.329 * sin(V * D2R));
    double A   = 1.915 * sin(M_e * D2R) + 0.020 * sin(2.0 * M_e * D2R);
    double B   = 5.555 * sin(M_j * D2R) + 0.168 * sin(2.0 * M_j * D2R);
    double K   = J + A - B;
    double R_j = 5.20872 - 0.25208 * cos(M_j * D2R) - 0.00611 * cos(2.0 * M_j * D2R);
    double Delta = sqrt(R_e * R_e + R_j * R_j - 2.0 * R_e * R_j * cos(K * D2R));
    double psi = asin(clampf((float)((R_e / Delta) * sin(K * D2R)), -1.0f, 1.0f)) * R2D;

    /* Light-travel time correction (days) */
    double tau = Delta / 173.1446327;
    double d_lt = d - tau;

    /* Jupiter System III (1965) Central Meridian Longitude (NASA Radio JOVE / IAU standard)
     * Reference J2000.0 (JD 2451545.0): W_III(0) = 284.95 deg, rate = 870.5360000 deg/day */
    double cml3 = norm360(284.95 + 870.5360000 * d_lt + psi + B - 5.555 * sin(M_j * D2R) + 0.0);
    /* More precise Meeus Ch. 43 System II/III alignment with phase angle correction: */
    double lambda_j = norm360(34.35 + 0.083091 * d + B);
    double xj = R_j * cos(lambda_j * D2R) - R_e * cos(L_e * D2R);
    double yj = R_j * sin(lambda_j * D2R) - R_e * sin(L_e * D2R);
    double geo_lon_j = norm360(atan2(yj, xj) * R2D);
    double geo_lat_j = 1.303 * sin((lambda_j - 100.46) * D2R) * (R_j / Delta);
    /* System III CML from IAU W0 + geocentric longitude shift */
    double cml_jove = norm360(138.41 + 870.5360000 * d_lt - geo_lon_j);
    (void)cml3;

    /* Io orbital phase from Superior Geocentric Conjunction (0 deg = behind Jupiter, 90 = eastern elong)
     * Mean longitude of Io at J2000: u1 = 106.07719 + 203.488955790 * d_lt (Meeus Ch. 44) */
    double u_io = norm360(106.07719 + 203.488955790 * d_lt);
    double io_phase = norm360(u_io + 180.0 - geo_lon_j);

    if (out_cml)     *out_cml     = (float)cml_jove;
    if (out_io)      *out_io      = (float)io_phase;
    if (out_dist_au) *out_dist_au = (float)Delta;

    if (out_jup_alt || out_sun_alt) {
        double eps = 23.4393 * D2R;
        /* Local Sidereal Time (deg) */
        double gmst = norm360(280.46061837 + 360.98564736629 * d);
        double lst  = norm360(gmst + lon_deg);
        double latr = lat_deg * D2R;

        /* Jupiter RA/Dec -> Alt/Az */
        double ljr = geo_lon_j * D2R, bjr = geo_lat_j * D2R;
        double dec_j = asin(sin(bjr) * cos(eps) + cos(bjr) * sin(eps) * sin(ljr));
        double ra_j  = norm360(atan2(sin(ljr) * cos(eps) - tan(bjr) * sin(eps), cos(ljr)) * R2D);
        double ha_j  = (lst - ra_j) * D2R;
        double alt_j = asin(clampf((float)(sin(latr) * sin(dec_j) + cos(latr) * cos(dec_j) * cos(ha_j)), -1.0f, 1.0f));
        double az_j  = norm360(atan2(-sin(ha_j), tan(dec_j) * cos(latr) - sin(latr) * cos(ha_j)) * R2D);
        if (out_jup_alt) *out_jup_alt = (float)(alt_j * R2D);
        if (out_jup_az)  *out_jup_az  = (float)az_j;

        /* Sun RA/Dec -> Alt/Az */
        double lsr = L_sun * D2R;
        double dec_s = asin(sin(eps) * sin(lsr));
        double ra_s  = norm360(atan2(cos(eps) * sin(lsr), cos(lsr)) * R2D);
        double ha_s  = (lst - ra_s) * D2R;
        double alt_s = asin(clampf((float)(sin(latr) * sin(dec_s) + cos(latr) * cos(dec_s) * cos(ha_s)), -1.0f, 1.0f));
        double az_s  = norm360(atan2(-sin(ha_s), tan(dec_s) * cos(latr) - sin(latr) * cos(ha_s)) * R2D);
        if (out_sun_alt) *out_sun_alt = (float)(alt_s * R2D);
        if (out_sun_az)  *out_sun_az  = (float)az_s;
    }
}

void astro_update_ephem(void) {
    time_t now = time(NULL);
    double jd  = (double)now / 86400.0 + 2440587.5;

    float cml, io, dist, jalt, jaz, salt, saz;
    compute_jupiter_sun(jd, g_qth_lat, g_qth_lon, &cml, &io, &dist, &jalt, &jaz, &salt, &saz);

    const char *act = jove_storm_zone(cml, io);
    float tr_cml[ASTRO_EPHEM_STEPS], tr_io[ASTRO_EPHEM_STEPS];
    const char *nxt_name = "None (>24h)";
    int         nxt_min  = -1;

    for (int s = 0; s < ASTRO_EPHEM_STEPS; s++) {
        double jd_s = jd + (double)(s * 10) / 1440.0;
        compute_jupiter_sun(jd_s, g_qth_lat, g_qth_lon, &tr_cml[s], &tr_io[s], NULL, NULL, NULL, NULL, NULL);
        if (s > 0 && nxt_min < 0) {
            const char *z = jove_storm_zone(tr_cml[s], tr_io[s]);
            if (z && (!act || strcmp(z, act) != 0)) {
                nxt_name = z;
                nxt_min  = s * 10;
            }
        }
    }

    pthread_mutex_lock(&g_rep_mux);
    g_rep.qth_lat_deg    = g_qth_lat;
    g_rep.qth_lon_deg    = g_qth_lon;
    g_rep.cml_deg        = cml;
    g_rep.io_phase_deg   = io;
    g_rep.jup_dist_au    = dist;
    g_rep.jup_alt_deg    = jalt;
    g_rep.jup_az_deg     = jaz;
    g_rep.sun_alt_deg    = salt;
    g_rep.sun_az_deg     = saz;
    snprintf(g_rep.active_storm, sizeof(g_rep.active_storm), "%s", act ? act : "None");
    snprintf(g_rep.next_storm, sizeof(g_rep.next_storm), "%s", nxt_name);
    g_rep.next_storm_min = nxt_min;
    memcpy(g_rep.track_cml, tr_cml, sizeof(tr_cml));
    memcpy(g_rep.track_io,  tr_io,  sizeof(tr_io));
    g_rep.valid = true;
    pthread_mutex_unlock(&g_rep_mux);
}

/* ---- State / Alert Fusion ---- */

static void update_state_locked(void) {
    if (g_rep.dopp_valid && g_rep.carrier_snr_db >= 8.0f && fabsf(g_rep.doppler_hz) >= 1.2f) {
        g_rep.state = ASTRO_STATE_SFD_FLARE;
        snprintf(g_rep.state_name, sizeof(g_rep.state_name), "SOLAR FLARE SFD?!");
        snprintf(g_rep.state_detail, sizeof(g_rep.state_detail), "df %+.3f Hz | F2 vel %+.1f m/s | SNR +%.0f dB",
                 g_rep.doppler_hz, g_rep.layer_vel_ms, g_rep.carrier_snr_db);
    } else if (g_rep.dopp_valid && g_rep.sid_drop_db >= 6.5f) {
        g_rep.state = ASTRO_STATE_SID_BLACKOUT;
        snprintf(g_rep.state_name, sizeof(g_rep.state_name), "SID D-LAYER DROP!");
        snprintf(g_rep.state_detail, sizeof(g_rep.state_detail), "Carrier -%.1f dB below baseline | Possible X/M flare",
                 g_rep.sid_drop_db);
    } else if (g_rep.jove_valid && g_rep.flux_delta_db >= 3.5f) {
        bool jup_up = g_rep.jup_alt_deg > 5.0f && strcmp(g_rep.active_storm, "None") != 0;
        g_rep.state = jup_up ? ASTRO_STATE_JOVE_STORM : ASTRO_STATE_SOLAR_BURST;
        snprintf(g_rep.state_name, sizeof(g_rep.state_name), jup_up ? "JOVE %s BURST!" : "RADIO BURST / FLUX!",
                 g_rep.active_storm);
        snprintf(g_rep.state_detail, sizeof(g_rep.state_detail), "Flux %+.1f dB | Bursts: %d | Kurt %.1f",
                 g_rep.flux_delta_db, g_rep.burst_count, g_rep.burst_kurt);
    } else if (g_rep.dopp_valid && g_rep.carrier_snr_db >= 8.0f && fabsf(g_rep.doppler_hz) >= 0.25f) {
        g_rep.state = ASTRO_STATE_TID_DRIFT;
        snprintf(g_rep.state_name, sizeof(g_rep.state_name), "IONOSPHERIC DRIFT / TID");
        snprintf(g_rep.state_detail, sizeof(g_rep.state_detail), "df %+.3f Hz | F2 %+.1f m/s | Spread %.2f Hz",
                 g_rep.doppler_hz, g_rep.layer_vel_ms, g_rep.doppler_spread_hz);
    } else if (strcmp(g_rep.active_storm, "None") != 0 && g_rep.jup_alt_deg > 0.0f) {
        g_rep.state = ASTRO_STATE_JOVE_STORM;
        snprintf(g_rep.state_name, sizeof(g_rep.state_name), "JUPITER %s WINDOW OPEN", g_rep.active_storm);
        snprintf(g_rep.state_detail, sizeof(g_rep.state_detail), "CML %.0f deg | Io %.0f deg | Jup Alt +%.0f deg",
                 g_rep.cml_deg, g_rep.io_phase_deg, g_rep.jup_alt_deg);
    } else {
        g_rep.state = ASTRO_STATE_QUIET;
        snprintf(g_rep.state_name, sizeof(g_rep.state_name), "QUIET IONOSPHERE / SKY");
        if (g_rep.dopp_valid && g_rep.carrier_snr_db >= 6.0f) {
            snprintf(g_rep.state_detail, sizeof(g_rep.state_detail), "df %+.3f Hz | F2 %+.1f m/s | JOVE %+.1f dB",
                     g_rep.doppler_hz, g_rep.layer_vel_ms, g_rep.flux_delta_db);
        } else {
            snprintf(g_rep.state_detail, sizeof(g_rep.state_detail), "JOVE %+.1f dB | Next storm: %s | Sun %+.0f deg",
                     g_rep.flux_delta_db, g_rep.next_storm, g_rep.sun_alt_deg);
        }
    }
}

/* ---- Lifecycle & controls ---- */

void astro_open(double lat_deg, double lon_deg) {
    init_plans();
    if (isfinite(lat_deg) && isfinite(lon_deg) && (lat_deg != 0.0 || lon_deg != 0.0)) {
        g_qth_lat = lat_deg;
        g_qth_lon = lon_deg;
    }

    g_nco_phase = 0.0;
    g_cic_re = g_cic_im = 0.0f; g_cic_cnt = 0;
    g_lp_re  = g_lp_im  = 0.0f;
    memset(g_bb_re, 0, sizeof(g_bb_re));
    memset(g_bb_im, 0, sizeof(g_bb_im));
    g_bb_pos = 0; g_bb_filled = 0; g_bb_since = 0;
    g_zero_off_hz = 0.0f;
    g_carr_base_init = false;
    g_prev_dopp_hz = 0.0f;

    g_flux_acc = 0.0f; g_flux_cnt = 0;
    g_flux_base_init = false;
    memset(g_flux_hist, 0, sizeof(g_flux_hist));
    g_flux_head = 0;
    g_flux_peak_db = 0.0f;
    g_burst_count = 0;
    g_in_burst = false;
    g_spec_row_cnt = 0;
    memset(g_spec_row_acc, 0, sizeof(g_spec_row_acc));

    pthread_mutex_lock(&g_gram_mux);
    memset(g_dopp_gram, 0, sizeof(g_dopp_gram));
    memset(g_dopp_trace, 0, sizeof(g_dopp_trace));
    g_dopp_head = 0;
    pthread_mutex_unlock(&g_gram_mux);

    pthread_mutex_lock(&g_spec_mux);
    memset(g_jove_spec, 0, sizeof(g_jove_spec));
    g_spec_head = 0;
    pthread_mutex_unlock(&g_spec_mux);

    pthread_mutex_lock(&g_rep_mux);
    memset(&g_rep, 0, sizeof(g_rep));
    pthread_mutex_unlock(&g_rep_mux);

    astro_update_ephem();
    atomic_store_explicit(&g_hold, false, memory_order_relaxed);
    atomic_store_explicit(&g_active, true, memory_order_release);
}

void astro_close(void) {
    atomic_store_explicit(&g_active, false, memory_order_release);
}

bool astro_is_active(void) {
    return atomic_load_explicit(&g_active, memory_order_relaxed);
}

void astro_set_target_beat(float beat_hz, uint32_t rf_carrier_hz) {
    if (beat_hz < 200.0f || beat_hz > 3000.0f) beat_hz = 1000.0f;
    atomic_store_explicit(&g_beat_hz_milli, (int)lrintf(beat_hz * 1000.0f), memory_order_relaxed);
    if (rf_carrier_hz > 0)
        atomic_store_explicit(&g_rf_carrier_hz, rf_carrier_hz, memory_order_relaxed);
    g_carr_base_init = false;
}

void astro_zero_doppler(void) {
    atomic_store_explicit(&g_zero_req, true, memory_order_relaxed);
}

void astro_reset_baseline(void) {
    atomic_store_explicit(&g_base_reset_req, true, memory_order_relaxed);
}

void astro_set_hold(bool hold) {
    atomic_store_explicit(&g_hold, hold, memory_order_relaxed);
}

bool astro_get_hold(void) {
    return atomic_load_explicit(&g_hold, memory_order_relaxed);
}

bool astro_get_report(astro_report_t *out) {
    if (!out) return false;
    pthread_mutex_lock(&g_rep_mux);
    *out = g_rep;
    pthread_mutex_unlock(&g_rep_mux);
    return out->valid;
}

void astro_copy_dopp_gram(uint8_t dst[ASTRO_DOPP_COLS][ASTRO_DOPP_BINS]) {
    pthread_mutex_lock(&g_gram_mux);
    /* Col 0 = oldest (left), col ASTRO_DOPP_COLS-1 = newest (right) */
    for (int c = 0; c < ASTRO_DOPP_COLS; c++) {
        int src = (g_dopp_head + 1 + c) % ASTRO_DOPP_COLS;
        memcpy(dst[c], g_dopp_gram[src], ASTRO_DOPP_BINS);
    }
    pthread_mutex_unlock(&g_gram_mux);
}

void astro_copy_jove_spec(uint8_t dst[ASTRO_SPEC_ROWS][ASTRO_SPEC_BINS]) {
    pthread_mutex_lock(&g_spec_mux);
    /* Row 0 = newest (top) */
    for (int r = 0; r < ASTRO_SPEC_ROWS; r++) {
        int src = (g_spec_head - r + ASTRO_SPEC_ROWS) % ASTRO_SPEC_ROWS;
        memcpy(dst[r], g_jove_spec[src], ASTRO_SPEC_BINS);
    }
    pthread_mutex_unlock(&g_spec_mux);
}

/* ---- Pillar 1: Millihertz Complex Baseband Dopplergram ---- */

static void run_doppler_fft(void) {
#ifndef HAVE_FFTW3F
    return;
#else
    if (!g_dopp_plan || g_bb_filled < 32) return;

    for (int i = 0; i < DOPP_NFFT; i++) {
        int idx = (g_bb_pos + i) & (DOPP_NFFT - 1);
        g_dopp_in[i][0] = g_bb_re[idx] * g_dopp_win[i];
        g_dopp_in[i][1] = g_bb_im[idx] * g_dopp_win[i];
    }
    fftwf_execute(g_dopp_plan);

    /* Shift FFT so bin DOPP_NFFT/2 is 0 Hz; bin_hz = 21.5332 / 256 = 0.084114 Hz */
    float bin_hz = DOPP_FS / (float)DOPP_NFFT;
    float pwr[DOPP_NFFT];
    float db[DOPP_NFFT];
    float sorted[DOPP_NFFT];

    for (int i = 0; i < DOPP_NFFT; i++) {
        int k = (i + DOPP_NFFT / 2) & (DOPP_NFFT - 1);
        float re = g_dopp_out[k][0], im = g_dopp_out[k][1];
        float p  = re * re + im * im;
        pwr[i] = p;
        db[i]  = 10.0f * log10f(p + 1e-20f);
        sorted[i] = db[i];
    }
    qsort(sorted, DOPP_NFFT, sizeof(float), cmp_float_asc);
    float floor_db = sorted[DOPP_NFFT / 4];

    /* Find peak inside ±5.0 Hz around 0 Hz (bins 128 ± 60) */
    int   c0 = DOPP_NFFT / 2;
    int   b0 = c0 - 60, b1 = c0 + 60;
    int   pk = c0;
    float pv = -1e9f;
    for (int i = b0; i <= b1; i++) {
        if (db[i] > pv) { pv = db[i]; pk = i; }
    }

    /* Parabolic sub-bin interpolation (~±5 mHz resolution!) */
    float frac = 0.0f;
    if (pk > b0 && pk < b1) {
        float y0 = db[pk - 1], y1 = db[pk], y2 = db[pk + 1];
        float den = y0 - 2.0f * y1 + y2;
        if (fabsf(den) > 1e-5f) frac = clampf(0.5f * (y0 - y2) / den, -0.5f, 0.5f);
    }
    float raw_hz = (((float)pk + frac) - (float)c0) * bin_hz;
    float snr_db = pv - floor_db;

    if (atomic_exchange_explicit(&g_zero_req, false, memory_order_relaxed)) {
        g_zero_off_hz = raw_hz;
        g_carr_base_db = pv;
        g_carr_base_init = true;
    }
    float dopp_hz = raw_hz - g_zero_off_hz;
    if (snr_db < 6.0f) dopp_hz = g_prev_dopp_hz * 0.9f;
    g_prev_dopp_hz = dopp_hz;

    /* Doppler spread (power-weighted RMS frequency width around peak within ±12 bins) */
    float wsum = 0.0f, wvar = 0.0f;
    float noise_lin = powf(10.0f, floor_db * 0.1f);
    for (int i = pk - 12; i <= pk + 12; i++) {
        if (i < 0 || i >= DOPP_NFFT) continue;
        float e = pwr[i] - noise_lin * 1.5f;
        if (e > 0.0f) {
            float df = ((float)i - ((float)pk + frac)) * bin_hz;
            wsum += e;
            wvar += e * df * df;
        }
    }
    float spread_hz = (wsum > 1e-20f) ? sqrtf(wvar / wsum) : 0.0f;

    /* SID carrier amplitude baseline & absorption drop */
    if (!g_carr_base_init && snr_db >= 8.0f) {
        g_carr_base_db = pv;
        g_carr_base_init = true;
    } else if (g_carr_base_init) {
        /* Very slow upward/steady tracking so sudden D-layer drops stand out */
        float a = (pv > g_carr_base_db) ? 0.04f : 0.005f;
        g_carr_base_db += (pv - g_carr_base_db) * a;
    }
    float sid_drop = g_carr_base_init ? clampf(g_carr_base_db - pv, 0.0f, 40.0f) : 0.0f;

    /* Apparent F2 vertical velocity v_z = -c * df / (2 * f0) */
    uint32_t rf_hz = atomic_load_explicit(&g_rf_carrier_hz, memory_order_relaxed);
    if (rf_hz < 500000) rf_hz = 10000000;
    float vel_ms = -299792458.0f * dopp_hz / (2.0f * (float)rf_hz);

    /* Extract ASTRO_DOPP_BINS (84 bins = ±3.5 Hz centered on zero_off_hz) for Dopplergram column */
    int     zero_bin = c0 + (int)lrintf(g_zero_off_hz / bin_hz);
    uint8_t col[ASTRO_DOPP_BINS];
    for (int i = 0; i < ASTRO_DOPP_BINS; i++) {
        int b = zero_bin - ASTRO_DOPP_BINS / 2 + i;
        float s = 0.0f;
        if (b >= 0 && b < DOPP_NFFT) s = db[b] - floor_db;
        float n = clampf(s / 28.0f, 0.0f, 1.0f);
        col[i] = (uint8_t)lrintf(n * 255.0f);
    }

    pthread_mutex_lock(&g_gram_mux);
    g_dopp_head = (g_dopp_head + 1) % ASTRO_DOPP_COLS;
    memcpy(g_dopp_gram[g_dopp_head], col, ASTRO_DOPP_BINS);
    g_dopp_trace[g_dopp_head] = clampf(dopp_hz, -3.5f, 3.5f);
    pthread_mutex_unlock(&g_gram_mux);

    pthread_mutex_lock(&g_rep_mux);
    g_rep.valid             = true;
    g_rep.dopp_valid        = true;
    g_rep.rf_freq_hz        = rf_hz;
    g_rep.beat_lock_hz      = (float)atomic_load_explicit(&g_beat_hz_milli, memory_order_relaxed) * 1e-3f;
    g_rep.doppler_hz        = dopp_hz;
    g_rep.zero_offset_hz    = g_zero_off_hz;
    g_rep.layer_vel_ms      = vel_ms;
    g_rep.doppler_spread_hz = spread_hz;
    g_rep.carrier_snr_db    = snr_db;
    g_rep.carrier_pwr_db    = pv;
    g_rep.carrier_base_db   = g_carr_base_db;
    g_rep.sid_drop_db       = sid_drop;
    g_rep.dopp_col_seq++;
    for (int c = 0; c < ASTRO_DOPP_COLS; c++) {
        int src = (g_dopp_head + 1 + c) % ASTRO_DOPP_COLS;
        g_rep.dopp_trace_hz[c] = g_dopp_trace[src];
    }
    update_state_locked();
    g_rep.seq++;
    pthread_mutex_unlock(&g_rep_mux);
#endif
}

void astro_push_audio(unsigned int n, float *samples) {
    if (!astro_is_active() || atomic_load_explicit(&g_hold, memory_order_relaxed) || !samples || n == 0)
        return;
    if (!g_plans_ready) return;

    double beat_hz = (double)atomic_load_explicit(&g_beat_hz_milli, memory_order_relaxed) * 1e-3;
    double dphi    = -2.0 * M_PI * beat_hz / (double)AUD_FS;

    for (unsigned int i = 0; i < n; i++) {
        float x = samples[i];
        float c = (float)cos(g_nco_phase);
        float s = (float)sin(g_nco_phase);
        g_nco_phase += dphi;
        if (g_nco_phase < -2.0 * M_PI) g_nco_phase += 2.0 * M_PI;

        g_cic_re += x * c;
        g_cic_im += x * s;
        g_cic_cnt++;

        if (g_cic_cnt >= DOPP_DECIM) {
            float re = g_cic_re * (1.0f / (float)DOPP_DECIM);
            float im = g_cic_im * (1.0f / (float)DOPP_DECIM);
            g_cic_re = 0.0f; g_cic_im = 0.0f; g_cic_cnt = 0;

            /* Light post-decimation LPF to clean alias skirt */
            g_lp_re += (re - g_lp_re) * 0.65f;
            g_lp_im += (im - g_lp_im) * 0.65f;

            g_bb_re[g_bb_pos] = g_lp_re;
            g_bb_im[g_bb_pos] = g_lp_im;
            g_bb_pos = (g_bb_pos + 1) & (DOPP_NFFT - 1);
            if (g_bb_filled < DOPP_NFFT) g_bb_filled++;
            g_bb_since++;
        }
    }

    if (g_bb_since >= DOPP_HOP) {
        g_bb_since = 0;
        run_doppler_fft();
    }
}

/* ---- Pillar 2: Radio JOVE 20.1 MHz Continuum Radiometer & Dynamic Spectrogram ---- */

void astro_push_spectrum(const float *lin_psd, const float *db_psd, uint16_t n_bins, uint32_t span_hz,
                         uint32_t center_hz, bool tx) {
    (void)span_hz; (void)tx;
    if (!astro_is_active() || atomic_load_explicit(&g_hold, memory_order_relaxed) || !lin_psd || !db_psd || n_bins < 128)
        return;

    int N = n_bins > RF_NFFT_MAX ? RF_NFFT_MAX : (int)n_bins;
    if (center_hz >= 500000)
        atomic_store_explicit(&g_rf_carrier_hz, center_hz, memory_order_relaxed);

    if (atomic_exchange_explicit(&g_base_reset_req, false, memory_order_relaxed)) {
        g_flux_base_init = false;
        g_flux_peak_db   = 0.0f;
        g_burst_count    = 0;
        g_in_burst       = false;
    }

    /* Trimmed-mean continuum power (20th..60th percentile of dB bins rejects narrowband carriers & RFI spikes!) */
    float sorted[RF_NFFT_MAX];
    memcpy(sorted, db_psd, (size_t)N * sizeof(float));
    qsort(sorted, (size_t)N, sizeof(float), cmp_float_asc);
    int   i0 = (N * 20) / 100;
    int   i1 = (N * 60) / 100;
    float sum_db = 0.0f;
    for (int i = i0; i < i1; i++) sum_db += sorted[i];
    float trim_db = sum_db / (float)(i1 > i0 ? (i1 - i0) : 1);

    /* Accumulate dynamic spectrogram row (average every 4 frames -> ~7.5 rows/s -> ~8.5 s span) */
    for (int i = 0; i < ASTRO_SPEC_BINS; i++) {
        int k0 = (i * N) / ASTRO_SPEC_BINS;
        int k1 = ((i + 1) * N) / ASTRO_SPEC_BINS - 1;
        if (k1 < k0) k1 = k0;
        float m = db_psd[k0];
        for (int k = k0 + 1; k <= k1; k++)
            if (db_psd[k] > m) m = db_psd[k];
        g_spec_row_acc[i] += m;
    }
    g_spec_row_cnt++;
    if (g_spec_row_cnt >= 4) {
        float inv = 1.0f / (float)g_spec_row_cnt;
        uint8_t row[ASTRO_SPEC_BINS];
        float base = g_flux_base_init ? g_flux_base_db : trim_db;
        for (int i = 0; i < ASTRO_SPEC_BINS; i++) {
            float d = g_spec_row_acc[i] * inv - base;
            float n = clampf((d + 3.0f) / 30.0f, 0.0f, 1.0f);
            row[i] = (uint8_t)lrintf(n * 255.0f);
            g_spec_row_acc[i] = 0.0f;
        }
        g_spec_row_cnt = 0;
        pthread_mutex_lock(&g_spec_mux);
        g_spec_head = (g_spec_head + 1) % ASTRO_SPEC_ROWS;
        memcpy(g_jove_spec[g_spec_head], row, ASTRO_SPEC_BINS);
        g_spec_seq++;
        pthread_mutex_unlock(&g_spec_mux);
    }

    /* Integrate radiometer (~0.5 s per chart point -> 15 frames @ 30 fps) */
    g_flux_acc += trim_db;
    g_flux_cnt++;
    if (g_flux_cnt < 15) return;

    float flux_db = g_flux_acc / (float)g_flux_cnt;
    g_flux_acc = 0.0f;
    g_flux_cnt = 0;

    if (!g_flux_base_init) {
        g_flux_base_db = flux_db;
        g_flux_base_init = true;
    } else {
        /* Slow galactic background tracking (tracks down quickly, rises slowly so bursts stay prominent) */
        float a = (flux_db < g_flux_base_db) ? 0.08f : 0.01f;
        g_flux_base_db += (flux_db - g_flux_base_db) * a;
    }
    float delta_db = flux_db - g_flux_base_db;
    if (delta_db > g_flux_peak_db) g_flux_peak_db = delta_db;

    /* Hysteresis burst counter (> +3.0 dB triggers, < +1.5 dB rearms) */
    if (!g_in_burst && delta_db >= 3.0f) {
        g_in_burst = true;
        g_burst_count++;
    } else if (g_in_burst && delta_db < 1.5f) {
        g_in_burst = false;
    }

    g_flux_head = (g_flux_head + 1) % ASTRO_FLUX_PTS;
    g_flux_hist[g_flux_head] = clampf(delta_db, -4.0f, 24.0f);

    /* Compute burst kurtosis across recent 32 chart points */
    float mean = 0.0f, m2 = 0.0f, m4 = 0.0f;
    for (int i = 0; i < 32; i++) {
        int idx = (g_flux_head - i + ASTRO_FLUX_PTS) % ASTRO_FLUX_PTS;
        mean += g_flux_hist[idx];
    }
    mean /= 32.0f;
    for (int i = 0; i < 32; i++) {
        int   idx = (g_flux_head - i + ASTRO_FLUX_PTS) % ASTRO_FLUX_PTS;
        float d   = g_flux_hist[idx] - mean;
        float d2  = d * d;
        m2 += d2;
        m4 += d2 * d2;
    }
    float kurt = (m2 > 1e-5f) ? ((m4 / 32.0f) / ((m2 / 32.0f) * (m2 / 32.0f))) : 3.0f;

    pthread_mutex_lock(&g_rep_mux);
    g_rep.valid         = true;
    g_rep.jove_valid    = true;
    g_rep.flux_db       = flux_db;
    g_rep.flux_base_db  = g_flux_base_db;
    g_rep.flux_delta_db = delta_db;
    g_rep.flux_peak_db  = g_flux_peak_db;
    g_rep.burst_kurt    = clampf(kurt, 1.0f, 30.0f);
    g_rep.burst_count   = g_burst_count;
    g_rep.spec_seq      = g_spec_seq;
    for (int i = 0; i < ASTRO_FLUX_PTS; i++) {
        int src = (g_flux_head + 1 + i) % ASTRO_FLUX_PTS;
        g_rep.flux_hist[i] = g_flux_hist[src];
    }
    update_state_locked();
    g_rep.seq++;
    pthread_mutex_unlock(&g_rep_mux);
}
