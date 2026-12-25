/*
 *  SPDX-License-Identifier: LGPL-2.1-or-later
 *
 *  OpenX6X00 Turbo - Astro / Iono: Millihertz Ionospheric Dopplergram + Radio JOVE 20.1 MHz
 *  Three-pillar space-weather & HF radio-astronomy engine:
 *    1. Millihertz Complex Baseband Dopplergram (0.084 Hz/bin, ±5 mHz interp, F2 velocity, SFD/SID)
 *    2. Radio JOVE 20.1 MHz Trimmed-Mean Continuum Radiometer + 100 kHz Dynamic Spectrogram
 *    3. Offline Jupiter System III CML / Io-Phase Storm Ephemeris + 24h Prediction + Sun/Jup Alt/Az
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ASTRO_DOPP_COLS     192   /* scrolling time columns (~2.4 min @ 0.74 s/col) */
#define ASTRO_DOPP_BINS     84    /* ±3.5 Hz centered on 0 Hz (0.0841 Hz/bin) */
#define ASTRO_FLUX_PTS      256   /* Radio JOVE continuum chart history */
#define ASTRO_SPEC_ROWS     64    /* 100 kHz dynamic spectrogram rows */
#define ASTRO_SPEC_BINS     256   /* 100 kHz dynamic spectrogram freq bins */
#define ASTRO_EPHEM_STEPS   144   /* 24h trajectory @ 10-min steps */

typedef enum {
    ASTRO_STATE_QUIET = 0,
    ASTRO_STATE_TID_DRIFT,
    ASTRO_STATE_SFD_FLARE,
    ASTRO_STATE_SID_BLACKOUT,
    ASTRO_STATE_JOVE_STORM,
    ASTRO_STATE_SOLAR_BURST,
} astro_state_t;

typedef struct {
    const char *name;
    int32_t     vfo_hz;      /* dial frequency (USB -1000 Hz for WWV/CHU -> 1000 Hz beat) */
    int32_t     carrier_hz;  /* true RF carrier frequency */
    float       beat_hz;     /* expected audio beat Hz (0 = wideband JOVE continuum) */
    bool        is_jove;
} astro_target_t;

typedef struct {
    uint32_t      seq;
    bool          valid;
    bool          dopp_valid;
    bool          jove_valid;

    uint32_t      rf_freq_hz;
    astro_state_t state;
    char          state_name[36];
    char          state_detail[96];

    /* Pillar 1: Millihertz Ionospheric Dopplergram */
    float    beat_lock_hz;       /* audio carrier frequency being tracked (~1000 Hz) */
    float    doppler_hz;         /* calibrated Doppler shift df (Hz, ±5 mHz res) */
    float    zero_offset_hz;     /* TCXO zeroing offset subtracted */
    float    layer_vel_ms;       /* apparent F2 vertical velocity v = -c*df/(2*f0) (m/s) */
    float    doppler_spread_hz;  /* spectral width of carrier (multipath/flutter indicator) */
    float    carrier_snr_db;     /* SNR of carrier in millihertz FFT */
    float    carrier_pwr_db;     /* carrier level (tracks SID drops) */
    float    carrier_base_db;    /* rolling baseline level */
    float    sid_drop_db;        /* dB drop below baseline (positive = absorption!) */
    uint32_t dopp_col_seq;
    float    dopp_trace_hz[ASTRO_DOPP_COLS]; /* peak Doppler trajectory history */

    /* Pillar 2: Radio JOVE 20.1 MHz Continuum Radiometer */
    float    flux_db;            /* trimmed-mean continuum power (dBm-relative) */
    float    flux_base_db;       /* slow galactic/quiet baseline */
    float    flux_delta_db;      /* excess above baseline (dB) */
    float    flux_peak_db;       /* max burst excess seen */
    float    burst_kurt;         /* impulsive vs smooth burst kurtosis */
    int      burst_count;        /* bursts > +3 dB above baseline */
    float    flux_hist[ASTRO_FLUX_PTS]; /* ΔdB chart history */
    uint32_t spec_seq;

    /* Pillar 3: Offline Jupiter Io-Phase / CML III & Solar Ephemeris */
    double   qth_lat_deg;
    double   qth_lon_deg;
    float    cml_deg;            /* Jupiter System III CML (0..360 deg) */
    float    io_phase_deg;       /* Io orbital phase from SGC (0..360 deg) */
    float    jup_alt_deg;        /* Jupiter altitude at QTH */
    float    jup_az_deg;         /* Jupiter azimuth at QTH */
    float    jup_dist_au;        /* Earth-Jupiter distance (AU) */
    float    sun_alt_deg;        /* Sun altitude at QTH (>0 = sunlit ionosphere) */
    float    sun_az_deg;
    char     active_storm[20];   /* "Io-B", "Io-A", "Io-C", "Io-D", or "None" */
    char     next_storm[20];     /* next storm zone name */
    int      next_storm_min;     /* minutes until next storm (-1 if >24h) */
    float    track_cml[ASTRO_EPHEM_STEPS];
    float    track_io[ASTRO_EPHEM_STEPS];
} astro_report_t;

/* Targets table */
int                   astro_target_count(void);
const astro_target_t *astro_target_get(int idx);

/* Lifecycle */
void astro_open(double lat_deg, double lon_deg);
void astro_close(void);
bool astro_is_active(void);

/* Controls */
void astro_set_target_beat(float beat_hz, uint32_t rf_carrier_hz);
void astro_zero_doppler(void);
void astro_reset_baseline(void);
void astro_set_hold(bool hold);
bool astro_get_hold(void);
void astro_update_ephem(void);

/* DSP thread taps */
void astro_push_audio(unsigned int n, float *samples);
void astro_push_spectrum(const float *lin_psd, const float *db_psd, uint16_t n_bins, uint32_t span_hz,
                         uint32_t center_hz, bool tx);

/* GUI readbacks */
bool astro_get_report(astro_report_t *out);
void astro_copy_dopp_gram(uint8_t dst[ASTRO_DOPP_COLS][ASTRO_DOPP_BINS]);
void astro_copy_jove_spec(uint8_t dst[ASTRO_SPEC_ROWS][ASTRO_SPEC_BINS]);

#ifdef __cplusplus
}
#endif
