/*
 *  SPDX-License-Identifier: LGPL-2.1-or-later
 *
 *  OpenX6X00 Turbo - SigLab: Blind Modulation Fingerprinter & Signal-Purity Lab
 *  Dual-engine real-time RF analyzer combining wideband 100 kHz complex IQ forensics
 *  (OBW, ACPR, AM depth, symmetry, instantaneous phase/freq/chirp, harmonic comb)
 *  with continuous 11.025 kHz audio cyclostationary envelope FFT (0.54 Hz/bin baud/PRF)
 *  and high-resolution 5.4 Hz/bin passband FFT (FSK shift, multi-tone, two-tone IMD3).
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SIGLAB_RF_BINS      512   /* display-decimated RF spectrum (from 1024-pt FFT) */
#define SIGLAB_CYC_BINS     256   /* 0..275 Hz cyclic envelope spectrum (~1.08 Hz/bin disp) */
#define SIGLAB_AUD_BINS     320   /* 0..3445 Hz high-res audio FFT (~10.8 Hz/bin disp) */
#define SIGLAB_IQ_PTS       192   /* baseband I/Q constellation scatter points */
#define SIGLAB_TRACE_PTS    128   /* instantaneous freq / envelope time trace */
#define SIGLAB_MAX_PEAKS    8

typedef enum {
    SIGLAB_MOD_NOISE = 0,
    SIGLAB_MOD_CARRIER,
    SIGLAB_MOD_CW,
    SIGLAB_MOD_AM,
    SIGLAB_MOD_USB,
    SIGLAB_MOD_LSB,
    SIGLAB_MOD_FSK2,
    SIGLAB_MOD_MFSK,
    SIGLAB_MOD_PSK,
    SIGLAB_MOD_FMCW,
    SIGLAB_MOD_RFI_COMB,
    SIGLAB_MOD_WIDE_DIG,
    SIGLAB_MOD_UNKNOWN,
} siglab_mod_t;

typedef enum {
    SIGLAB_BW_AUTO = 0,
    SIGLAB_BW_1K,
    SIGLAB_BW_3K,
    SIGLAB_BW_6K,
    SIGLAB_BW_12K,
    SIGLAB_BW_24K,
    SIGLAB_BW_COUNT,
} siglab_bw_t;

typedef struct {
    int32_t offset_hz;
    float   snr_db;
    float   power_db;
} siglab_peak_t;

typedef struct {
    uint32_t seq;
    bool     valid;
    bool     tx;
    bool     audio_valid;

    /* Frequency & span */
    uint32_t center_hz;
    uint32_t span_hz;
    int32_t  cursor_hz;      /* offset from center_hz */
    int32_t  peak_off_hz;    /* refined peak offset near cursor */
    float    noise_db;
    float    peak_db;
    float    snr_db;
    float    roi_bw_hz;      /* active analysis bandwidth */

    /* Classification */
    siglab_mod_t mod;
    int          confidence; /* 0..100 */
    char         mod_name[36];
    char         mod_detail[96];

    /* Signal purity metrics */
    float    obw99_hz;       /* ITU-R 99% occupied bandwidth */
    float    bw6_hz;         /* -6 dB bandwidth */
    float    bw26_hz;        /* -26 dB bandwidth */
    float    acpr_low_dbc;   /* lower adjacent channel power ratio (dBc, negative = clean) */
    float    acpr_hi_dbc;    /* upper adjacent channel power ratio (dBc) */
    float    sym_p;          /* spectral symmetry (-1 = pure USB, +1 = pure LSB, 0 = symmetric) */
    float    flatness;       /* Wiener spectral flatness 0..1 */
    float    crest_db;       /* spectral peak-to-average in channel */

    /* Instantaneous IQ envelope / phase / freq stats */
    float    env_sigma;      /* normalized centered amplitude std (sigma_aa) */
    float    env_kurt;       /* amplitude kurtosis (mu_42^a) */
    float    am_pos_pct;     /* AM positive modulation depth % */
    float    am_neg_pct;     /* AM negative modulation depth % */
    float    freq_sigma_hz;  /* instantaneous frequency deviation std (Hz) */
    float    chirp_khz_s;    /* linear chirp slope df/dt (kHz/s) */

    /* Cyclostationary & high-res passband metrics */
    float    cyc_rate_hz;    /* dominant cyclic baud / PRF rate (Hz) */
    float    cyc_snr_db;     /* SNR of dominant cyclic peak */
    char     cyc_tag[24];    /* e.g. "RTTY 45.45", "FT8 6.25", "HUM 120" */
    float    cw_wpm;         /* estimated CW WPM if keyed carrier */
    float    fsk_shift_hz;   /* detected FSK mark/space shift (Hz), 0 if none */
    int      tone_count;     /* distinct narrow tones inside passband */

    /* Two-tone IMD3 analyzer */
    bool     imd_valid;
    float    imd_f1_hz;
    float    imd_f2_hz;
    float    imd3_lo_dbc;
    float    imd3_hi_dbc;
    float    imd3_worst_dbc;

    /* Harmonic / RFI comb matcher */
    int      comb_count;     /* >= 3 means comb detected */
    float    comb_step_hz;

    /* Peaks across ±48 kHz span */
    int           peak_n;
    siglab_peak_t peaks[SIGLAB_MAX_PEAKS];

    /* Display traces */
    float    rf_db[SIGLAB_RF_BINS];
    float    rf_hold_db[SIGLAB_RF_BINS];
    float    cyc_db[SIGLAB_CYC_BINS];      /* cyclic SNR in dB (0..275 Hz) */
    float    cyc_max_hz;
    float    aud_db[SIGLAB_AUD_BINS];      /* high-res audio FFT dB (0..3445 Hz) */
    float    aud_max_hz;
    float    iq_re[SIGLAB_IQ_PTS];         /* normalized -1..+1 */
    float    iq_im[SIGLAB_IQ_PTS];
    float    env_trace[SIGLAB_TRACE_PTS];  /* normalized 0..1 */
    float    freq_trace[SIGLAB_TRACE_PTS]; /* normalized -1..+1 */
} siglab_report_t;

/* Lifecycle */
void siglab_open(void);
void siglab_close(void);
bool siglab_is_active(void);

/* Controls (called from GUI thread) */
void        siglab_set_cursor_hz(int32_t offset_hz);
int32_t     siglab_get_cursor_hz(void);
void        siglab_set_bw(siglab_bw_t bw);
siglab_bw_t siglab_get_bw(void);
const char *siglab_bw_name(siglab_bw_t bw);
int32_t     siglab_snap_next_peak(void);
void        siglab_clear_peak_hold(void);
void        siglab_set_hold(bool hold);
bool        siglab_get_hold(void);

/* DSP thread taps (called from dsp.cpp when siglab_is_active() is true) */
void siglab_push_iq(const float *iq_interleaved, uint16_t n_complex, uint32_t span_hz, uint32_t center_hz, bool tx);
void siglab_push_spectrum(const float *lin_psd, const float *db_psd, uint16_t n_bins, uint32_t span_hz,
                          uint32_t center_hz, bool tx);
void siglab_push_audio(unsigned int n, float *samples);

/* Snapshot copy for GUI thread (returns true if populated) */
bool siglab_get_report(siglab_report_t *out);

#ifdef __cplusplus
}
#endif
