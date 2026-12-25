/*
 *  SPDX-License-Identifier: LGPL-2.1-or-later
 *
 *  OpenX6X00 Turbo - RFI Hunter: Submarine DEMON / Lofargram + Harmonic Comb + ITU-R APD
 *  Real-time three-pillar RFI forensics engine:
 *    1. DEMON envelope FFT (0.67 Hz/bin, 0..500 Hz) + 64-row scrolling sonar Lofargram
 *    2. MFK-draggable Harmonic Comb Ruler (f0 + k*df) on 100 kHz RF spectrum + Auto-Comb lock
 *    3. ITU-R SM.1753 Amplitude Probability Distribution (APD) on Rayleigh grid + Vd ratio
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RFI_RF_BINS      512
#define RFI_DEMON_BINS   256    /* 0..250 Hz or 0..500 Hz display bins */
#define RFI_LOFAR_ROWS   64     /* scrolling Lofargram history depth */
#define RFI_APD_BINS     64     /* -12 dB .. +24 dB relative to RMS (0.5625 dB/bin) */
#define RFI_APD_MIN_DB   (-12.0f)
#define RFI_APD_MAX_DB   (24.0f)

typedef enum {
    RFI_CULPRIT_CLEAN = 0,
    RFI_CULPRIT_RECTIFIER_120,
    RFI_CULPRIT_MAINS_60_ARC,
    RFI_CULPRIT_MAINS_50_100,
    RFI_CULPRIT_SMPS_COMB,
    RFI_CULPRIT_IMPULSIVE,
    RFI_CULPRIT_MOD_HUM,
} rfi_culprit_t;

typedef struct {
    uint32_t seq;
    bool     valid;
    bool     demon_valid;
    bool     apd_valid;

    uint32_t center_hz;
    uint32_t span_hz;
    float    noise_db;
    float    peak_db;

    /* Culprit diagnosis & site quietness */
    rfi_culprit_t culprit;
    int           quiet_score;      /* 0..100 (100 = pristine thermal) */
    char          culprit_name[36];
    char          culprit_detail[96];

    /* Pillar 1: DEMON / Lofargram */
    float    demon_max_hz;          /* 250.0 or 500.0 */
    float    demon_peak_hz;
    float    demon_peak_snr_db;
    int      demon_harm_count;      /* how many integer harmonics of peak_hz exist */
    float    hum_60_db;             /* SNR at 60 Hz */
    float    hum_120_db;            /* SNR at 120 Hz */
    float    hum_180_db;            /* SNR at 180 Hz */
    float    hum_50_db;             /* SNR at 50 Hz */
    float    hum_100_db;            /* SNR at 100 Hz */
    float    arc_index;             /* odd-harmonic + impulsive arcing score */
    float    demon_db[RFI_DEMON_BINS];
    uint32_t lofar_seq;             /* increments each new Lofargram row */
    uint8_t  lofar_latest[RFI_DEMON_BINS]; /* 0..255 sonar intensity of newest row */

    /* Pillar 2: Draggable Harmonic Comb Ruler */
    float    comb_anchor_hz;        /* origin offset from VFO (-45k..+45k) */
    float    comb_step_hz;          /* tooth spacing (1k..40k) */
    int      comb_hits;             /* teeth landing on real spurs > +6 dB */
    int      comb_total;            /* total visible teeth inside ±46% span */
    float    rf_db[RFI_RF_BINS];
    float    rf_hold_db[RFI_RF_BINS];

    /* Pillar 3: ITU-R SM.1753 APD & Impulsive Noise */
    float    vd_db;                 /* ITU-R P.372 Vd = 20*log10(RMS/mean), Gauss = 1.05 dB */
    float    crest_iq_db;           /* 99.9% / RMS dB */
    float    apd_excess_01_db;      /* excess dB above Rayleigh line at P=0.1% */
    float    apd_prob[RFI_APD_BINS];/* exceedance probability P(|z| > thr), 0..1 */
} rfi_report_t;

/* Lifecycle */
void rfihunt_open(void);
void rfihunt_close(void);
bool rfihunt_is_active(void);

/* Controls */
void  rfihunt_set_comb_step(float step_hz);
float rfihunt_get_comb_step(void);
void  rfihunt_set_comb_anchor(float anchor_hz);
float rfihunt_get_comb_anchor(void);
void  rfihunt_auto_comb(void);
void  rfihunt_set_demon_500(bool wide_500);
bool  rfihunt_get_demon_500(void);
void  rfihunt_set_hold(bool hold);
bool  rfihunt_get_hold(void);
void  rfihunt_clear_history(void);

/* DSP thread taps */
void rfihunt_push_iq(const float *iq_interleaved, uint16_t n_complex, uint32_t span_hz, uint32_t center_hz, bool tx);
void rfihunt_push_spectrum(const float *lin_psd, const float *db_psd, uint16_t n_bins, uint32_t span_hz,
                           uint32_t center_hz, bool tx);
void rfihunt_push_audio(unsigned int n, float *samples);

/* Snapshot + Lofargram history readback for GUI */
bool rfihunt_get_report(rfi_report_t *out);
void rfihunt_copy_lofar(uint8_t dst[RFI_LOFAR_ROWS][RFI_DEMON_BINS]);

#ifdef __cplusplus
}
#endif
