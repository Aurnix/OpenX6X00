/*
 *  SPDX-License-Identifier: LGPL-2.1-or-later
 *  OpenX6X00 Turbo - SigLab v2 internal module bridge (RF/IQ <-> Audio <-> Classifier)
 */
#pragma once

#include "siglab_dsp.h"

#define SIGLAB_CYC_TOP 3

typedef struct {
    float hz;
    float snr_db;
    bool  from_freq;
} siglab_cyc_pk_t;

typedef struct {
    int             cyc_top_n;
    siglab_cyc_pk_t cyc_top[SIGLAB_CYC_TOP * 2]; /* up to 3 env + 3 freq peaks */
    float           c10_est;        /* single-bin linear carrier coherence 0..1 */
    float           kurt_env;       /* E[|b|^4] / E[|b|^2]^2 */
    float           aud_flatness;   /* audio-band Wiener flatness */
    float           aud_crest_db;   /* audio-band peak/mean dB */
    float           rf_env_flux;    /* multi-packet RF ROI amplitude std/mean */
    float           iq_bimodal;     /* off-VFO multi-packet envelope bimodality 0..1 */
    float           iq_duty;        /* off-VFO multi-packet ON duty 0..1 */
    float           iq_imp_crest;   /* wideband IQ 99%/RMS crest dB */
    float           tone_spacing_2x;/* autocorrelation at 2*L (multi-tone grid check) */
    float           snr_1hz;        /* direct bin probe @ 1.00 Hz (WWV/CHU) */
    float           snr_wspr;       /* direct bin probe @ 1.465 Hz (WSPR) */
    float           snr_2hz;        /* direct bin probe @ 2.00 Hz (WEFAX 120 LPM) */
    float           snr_jt65;       /* direct bin probe @ 2.69 Hz (JT65) */
    float           snr_ft8;        /* direct bin probe @ 6.25 Hz (FT8) */
    float           snr_ft4;        /* direct bin probe @ 20.83 Hz (FT4) */
    float           wspr_fi_std;    /* ultra-smoothed 4 Hz BW inst-freq std (WSPR vs Unmod Carrier) */
    float           sym_pk;         /* sideband symmetry around peak_off_hz (handles USB-offset AM/WWV) */
    bool            aud_linear;     /* true iff audio_locked AND linear demod mode (SSB/CW) */
    bool            reset_hist;     /* true on freq/cursor jump -> reset EMA hysteresis */
} siglab_extra_t;

typedef struct {
    bool            valid;
    bool            bb_valid;

    /* High-res 2.69 Hz/bin audio spectrum metrics */
    float           obw99_hz;
    float           bw6_hz;
    float           bw26_hz;
    float           centroid_hz;
    float           flatness;
    float           crest_db;
    float           spec_flux;
    float           fsk_shift_hz;
    int             tone_count;
    int             fine_tone_count;
    float           tone_spacing_hz;
    float           tone_spacing_r;
    float           tone_spacing_2x;

    /* IMD3 */
    bool            imd_valid;
    float           imd_f1_hz;
    float           imd_f2_hz;
    float           imd3_lo_dbc;
    float           imd3_hi_dbc;
    float           imd3_worst_dbc;

    /* Triple cyclostationary metrics */
    float           cyc_rate_hz;
    float           cyc_snr_db;
    bool            cyc_from_freq;
    float           fcyc_rate_hz;
    float           fcyc_snr_db;
    float           hcyc_rate_hz;
    float           hcyc_snr_db;
    char            cyc_tag[24];
    int             cyc_top_n;
    siglab_cyc_pk_t cyc_top[SIGLAB_CYC_TOP * 2];
    float           snr_1hz;
    float           snr_wspr;
    float           snr_2hz;
    float           snr_jt65;
    float           snr_ft8;
    float           snr_ft4;
    float           wspr_fi_std;

    /* Cumulants & z^1/z^2/z^4 carrier recovery */
    float           c10_est;
    float           c20_est;
    float           c40_est;
    float           c42_est;
    float           kurt_env;
    float           z1_snr_db;
    float           z2_snr_db;
    float           z4_snr_db;

    /* Inst-freq PDF histogram */
    int             fhist_modes;
    float           fhist_shift_hz;
    float           fhist_iqr_hz;
    float           fhist_span_hz;
    float           fhist[SIGLAB_FHIST_BINS];

    /* OFDM CP, speech pitch, CW keying */
    float           ofdm_cp_snr;
    float           ofdm_tu_ms;
    float           pitch_corr;
    float           cw_wpm;
    float           cw_key_score;
    float           cw_duty;

    /* Display traces */
    float           cyc_db[SIGLAB_CYC_BINS];
    float           fcyc_db[SIGLAB_CYC_BINS];
    float           aud_db[SIGLAB_AUD_BINS];
    float           iq_re[SIGLAB_IQ_PTS];
    float           iq_im[SIGLAB_IQ_PTS];
    float           env_trace[SIGLAB_TRACE_PTS];
    float           freq_trace[SIGLAB_TRACE_PTS];
    float           bb_env_sigma;
    float           bb_freq_sigma_hz;
} siglab_aud_snap_t;

void siglab_audio_init(void);
void siglab_audio_reset(void);
void siglab_audio_set_passband(int32_t lo_hz, int32_t hi_hz);
void siglab_audio_set_subchan_mode(bool narrow_isolate);
void siglab_audio_set_rf_meta(uint32_t center_rf_hz, int radio_mode, siglab_mod_t stage1_mod);
void siglab_audio_push(unsigned int n, const float *samples);
void siglab_audio_get_snap(siglab_aud_snap_t *out);

void siglab_classify_reset(void);
void siglab_classify_run(siglab_report_t *r, const siglab_extra_t *ex);
const char *siglab_mod_short_name(siglab_mod_t m);
