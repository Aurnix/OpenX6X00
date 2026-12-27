/*
 *  SPDX-License-Identifier: LGPL-2.1-or-later
 *
 *  OpenX6X00 Turbo - SigLab v2: Blind Modulation Fingerprinter & Signal-Purity Lab
 *  Multi-engine real-time RF + continuous analytic audio forensics:
 *    - Wideband 100 kHz IQ & Spectrum (OBW99, ACPR, symmetry, chirp, comb, multi-pkt envelope)
 *    - Continuous 11.025 kHz 63-tap Kaiser Hilbert analytic engine:
 *        * 4096-pt Passband FFT (2.69 Hz/bin), spectral flux, tone-grid autocorrelation, IMD3
 *        * Triple Cyclostationary FFT: low-rate env (1-275 Hz), inst-freq (1-275 Hz), high-rate (250-2900 Hz)
 *        * Frequency-offset-invariant higher-order cumulants (|C20|, |C40|, C42) & z^1/z^2/z^4 carrier recovery
 *        * Power-weighted instantaneous-frequency PDF histogram (1/2/4/8-FSK modality & shift)
 *        * OFDM cyclic-prefix lag autocorrelation, speech pitch correlation, CW bimodal dit-WPM
 *    - Evidence-scored 18-class probabilistic classifier with temporal hysteresis & Top-4 hypotheses
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SIGLAB_RF_BINS      512   /* display-decimated RF spectrum (from 1024-pt FFT) */
#define SIGLAB_CYC_BINS     256   /* 0..275 Hz cyclic spectrum (~1.08 Hz/bin disp) */
#define SIGLAB_AUD_BINS     320   /* 120..3200 Hz high-res audio FFT (~9.6 Hz/bin disp) */
#define SIGLAB_AUD_MIN_HZ   120.0f
#define SIGLAB_AUD_MAX_HZ   3200.0f
#define SIGLAB_IQ_PTS       192   /* baseband I/Q constellation scatter points */
#define SIGLAB_TRACE_PTS    128   /* instantaneous freq / envelope time trace */
#define SIGLAB_FHIST_BINS   64    /* instantaneous-frequency PDF histogram bins */
#define SIGLAB_MAX_PEAKS    8
#define SIGLAB_TOP_HYPS     4

/* SigLab v3 Pocket COMINT constants */
#define SIGLAB_MAX_EMITS    12    /* wideband tracked emissions across ±48 kHz */
#define SIGLAB_ACF_PTS      128   /* Stage-2 bitstream autocorrelation plot bins */
#define SIGLAB_CMA_PTS      128   /* Blind CMA equalized constellation scatter pts */
#define SIGLAB_SCF_FBINS    64    /* 2D Cyclostationary FAM freq axis */
#define SIGLAB_SCF_ABINS    48    /* 2D Cyclostationary FAM cyclic-alpha axis */
#define SIGLAB_CNN_CLASSES  18    /* SIGLAB_MOD_NOISE .. SIGLAB_MOD_RFI_IMP */
#define SIGLAB_STFT_T       64    /* 2D-STFT CNN time frames */
#define SIGLAB_STFT_F       64    /* 2D-STFT CNN dual-scale freq bins */

typedef enum {
    SIGLAB_MOD_NOISE = 0,
    SIGLAB_MOD_CARRIER,
    SIGLAB_MOD_CW,
    SIGLAB_MOD_TIME,
    SIGLAB_MOD_AM,
    SIGLAB_MOD_USB,
    SIGLAB_MOD_LSB,
    SIGLAB_MOD_NFM,
    SIGLAB_MOD_FSK2,
    SIGLAB_MOD_WEFAX,
    SIGLAB_MOD_MFSK,
    SIGLAB_MOD_BPSK,
    SIGLAB_MOD_QPSK,
    SIGLAB_MOD_SERIAL_PSK,
    SIGLAB_MOD_OFDM,
    SIGLAB_MOD_FMCW,
    SIGLAB_MOD_RFI_COMB,
    SIGLAB_MOD_RFI_IMP,
    SIGLAB_MOD_UNKNOWN,
    SIGLAB_MOD_COUNT,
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
    siglab_mod_t mod;
    int          prob_pct;
    char         name[24];
} siglab_hyp_t;

/* Tracked wideband emission from 2D Waterfall Signal Extractor (±48 kHz) */
typedef struct {
    int32_t  center_hz;      /* offset from VFO center_hz */
    float    bw_hz;          /* estimated emission bandwidth */
    float    snr_db;         /* peak SNR over noise floor */
    float    age_s;          /* seconds tracked */
    uint16_t bursts;         /* ON/OFF burst count */
    bool     active;         /* currently above threshold */
    char     tag[12];        /* quick RF tag: CW, FSK, SSB, AM, WIDE, RADR, COMB */
} siglab_emit_t;

/* Stage-2 COMINT + Blind CMA + 2D-STFT CNN + 2D SCF report block */
typedef struct {
    /* Energy-gated burst buffer & sub-channelizer */
    bool     burst_active;
    bool     burst_held;     /* true when displaying frozen last-burst analysis */
    float    burst_dur_ms;
    float    burst_snr_db;
    uint32_t burst_count;
    bool     subchan_locked; /* true when narrowband DDC isolated a single sub-channel */
    float    subchan_fc_hz;  /* isolated sub-channel center in audio passband */
    float    subchan_bw_hz;  /* isolated sub-channel bandwidth */

    /* Blind CMA Adaptive Equalizer */
    bool     cma_valid;
    float    cma_evm_pct;    /* post-CMA constellation EVM % */
    float    cma_gain_db;    /* kurtosis/EVM improvement over raw baseband (dB) */
    float    cma_re[SIGLAB_CMA_PTS];
    float    cma_im[SIGLAB_CMA_PTS];

    /* Stage-2 Blind Symbol Demod + Bitstream Autocorrelation R_b(L) */
    bool     s2_valid;
    float    s2_baud_hz;     /* locked Gardner symbol rate */
    int      s2_bits_n;      /* extracted symbol/bit count */
    int      s2_frame_lag;   /* dominant autocorrelation frame lag (symbols/bits) */
    float    s2_frame_corr;  /* normalized correlation strength 0..1 */
    char     s2_proto[36];   /* e.g. "STANAG 4285 (256-sym)", "MIL-110A (48-sym)" */
    float    s2_acf[SIGLAB_ACF_PTS]; /* lag 4..(4+2*i) max-pooled normalized 0..1 */

    /* Hybrid 2D-STFT INT8 NEON CNN */
    bool         cnn_valid;
    bool         cnn_loaded_ext; /* true if loaded from /mnt/siglab_cnn.bin */
    siglab_mod_t cnn_top_mod;
    int          cnn_conf_pct;
    float        cnn_ms;         /* last inference time (ms) */
    float        cnn_probs[SIGLAB_CNN_CLASSES];

    /* On-demand 2D Cyclostationary SCF (FAM) Deep Scan */
    bool     scf_running;
    bool     scf_valid;
    bool     scf_high_rate;  /* false: 1..250 Hz alpha, true: 100..2500 Hz alpha */
    float    scf_peak_f_hz;  /* peak spectral frequency offset */
    float    scf_peak_a_hz;  /* peak cyclic frequency alpha */
    float    scf_peak_snr_db;
    float    scf_ms;         /* last 2D FAM compute time (ms) */
    uint8_t  scf_map[SIGLAB_SCF_ABINS][SIGLAB_SCF_FBINS]; /* 0..255 thermal intensity */

    /* Last IQ capture status */
    char     cap_status[48];
} siglab_comint_rep_t;

typedef struct {
    uint32_t seq;
    bool     valid;
    bool     tx;
    bool     audio_valid;
    bool     audio_locked;   /* cursor near VFO and audio valid */
    bool     const_from_aud; /* true when iq_re/im & traces come from continuous audio baseband */

    /* Radio context (from dsp.cpp) */
    int      radio_mode;
    int32_t  filter_from_hz;
    int32_t  filter_to_hz;
    int32_t  filter_bw_hz;
    bool     filter_warn;
    char     filter_note[32];

    /* Frequency & span */
    uint32_t center_hz;
    uint32_t span_hz;
    int32_t  cursor_hz;      /* offset from center_hz */
    int32_t  peak_off_hz;    /* refined peak offset near cursor */
    int32_t  obw_lo_hz;      /* actual 99% OBW lower edge offset from center_hz */
    int32_t  obw_hi_hz;      /* actual 99% OBW upper edge offset from center_hz */
    float    noise_db;
    float    peak_db;
    float    snr_db;
    float    roi_bw_hz;      /* active analysis bandwidth */

    /* Classification (evidence-scored + temporal hysteresis) */
    siglab_mod_t mod;
    int          confidence; /* 0..99 calibrated from evidence margin */
    char         mod_name[36];
    char         mod_detail[96];
    int          hyp_n;
    siglab_hyp_t hyps[SIGLAB_TOP_HYPS];

    /* Signal purity metrics (RF & high-res audio) */
    float    obw99_hz;       /* effective 99% OBW (audio-refined when locked & narrower than filter) */
    float    rf_obw99_hz;    /* wideband RF 99% OBW */
    float    aud_obw99_hz;   /* high-res 2.69 Hz/bin audio 99% OBW */
    float    bw6_hz;         /* -6 dB bandwidth */
    float    bw26_hz;        /* -26 dB bandwidth */
    float    acpr_low_dbc;   /* lower adjacent channel power ratio (dBc) */
    float    acpr_hi_dbc;    /* upper adjacent channel power ratio (dBc) */
    float    sym_p;          /* spectral symmetry (-1 = pure USB, +1 = pure LSB, 0 = symmetric) */
    float    flatness;       /* Wiener spectral flatness 0..1 */
    float    crest_db;       /* spectral peak-to-average in channel */
    float    spec_flux;      /* frame-to-frame spectral flux 0..1 (voice high, digital low) */

    /* Instantaneous envelope / phase / freq / chirp stats */
    float    env_sigma;      /* normalized centered amplitude std (RF IQ) */
    float    env_kurt;       /* amplitude kurtosis (RF IQ) */
    float    bb_env_sigma;   /* continuous audio baseband envelope std (matches View 2 when const_from_aud) */
    float    bb_env_kurt;    /* continuous audio baseband envelope kurtosis */
    float    bb_freq_sigma_hz;/* continuous audio baseband inst-freq std (Hz) */
    float    am_pos_pct;     /* AM positive modulation depth % */
    float    am_neg_pct;     /* AM negative modulation depth % */
    float    freq_sigma_hz;  /* instantaneous frequency deviation std (Hz) */
    float    chirp_khz_s;    /* linear chirp slope df/dt (kHz/s, R^2 gated) */
    float    chirp_r2;       /* linear chirp fit R^2 */

    /* Higher-order cumulants & nonlinear carrier recovery (continuous audio baseband) */
    float    c20_est;        /* |C20| (~1 BPSK/carrier, ~0 QPSK/FSK/OFDM) */
    float    c40_est;        /* |C40| (~2 BPSK, ~1 QPSK, ~0 8PSK/OFDM) */
    float    c42_est;        /* C42 (-2 BPSK, -1 const-env/QPSK/FSK, ~0 OFDM/voice) */
    float    z1_snr_db;      /* linear carrier spike SNR */
    float    z2_snr_db;      /* z^2 BPSK carrier-recovery spike SNR */
    float    z4_snr_db;      /* z^4 QPSK carrier-recovery spike SNR */

    /* Instantaneous frequency PDF modality */
    int      fhist_modes;    /* distinct discrete frequency states (1, 2, 4, 8...) */
    float    fhist_shift_hz; /* separation between top-2 inst-freq peaks */
    float    fhist_iqr_hz;   /* 25..75% interquartile frequency spread */
    float    fhist_span_hz;  /* half-span of displayed histogram (±fhist_span_hz) */
    float    fhist[SIGLAB_FHIST_BINS]; /* normalized 0..1 */

    /* Triple cyclostationary & passband metrics */
    float    cyc_rate_hz;    /* winning low-rate cyclic baud/PRF (Hz, env or inst-freq) */
    float    cyc_snr_db;     /* SNR of winning low-rate cyclic peak */
    bool     cyc_from_freq;  /* true if winning cyclic peak came from inst-freq FFT */
    float    fcyc_rate_hz;   /* dominant inst-freq cyclic rate (Hz) */
    float    fcyc_snr_db;    /* SNR of inst-freq cyclic peak */
    float    hcyc_rate_hz;   /* high-rate cyclic peak (250..2900 Hz) */
    float    hcyc_snr_db;    /* SNR of high-rate cyclic peak */
    char     cyc_tag[24];    /* e.g. "RTTY 45.45", "FT8 6.25", "STANAG 2400" */

    /* CW keying, OFDM CP, speech pitch, multi-tone grid */
    float    cw_wpm;         /* dit-length estimated CW WPM */
    float    cw_key_score;   /* 0..1 bimodal keying sharpness */
    float    cw_duty;        /* 0..1 ON duty cycle */
    float    ofdm_cp_snr;    /* OFDM cyclic-prefix lag autocorrelation peak/median */
    float    ofdm_tu_ms;     /* detected OFDM useful symbol period Tu (ms) */
    float    pitch_corr;     /* speech vocal pitch autocorrelation (2.5..12.5 ms) */
    float    fsk_shift_hz;   /* detected 2-FSK mark/space shift (Hz) */
    int      tone_count;     /* wide distinct tones (min sep 65 Hz) */
    int      fine_tone_count;/* narrow distinct tones (min sep 5.4 Hz) */
    float    tone_spacing_hz;/* spectral autocorrelation tone-grid spacing */
    float    tone_spacing_r; /* normalized autocorrelation peak 0..1 */

    /* Two-tone IMD3 analyzer */
    bool     imd_valid;
    float    imd_f1_hz;
    float    imd_f2_hz;
    float    imd3_lo_dbc;
    float    imd3_hi_dbc;
    float    imd3_worst_dbc;

    /* Harmonic / RFI comb matcher */
    int      comb_count;     /* >= 3 means comb detected across span */
    float    comb_step_hz;
    int32_t  comb_base_hz;   /* anchor offset of detected comb (Hz from center_hz) */
    bool     comb_on_cursor; /* true iff cursor's peak_off_hz lies on a comb tooth */

    /* Peaks across ±48 kHz span */
    int           peak_n;
    siglab_peak_t peaks[SIGLAB_MAX_PEAKS];

    /* v3 Wideband 2D Signal Extractor emissions (±48 kHz) */
    int           emit_n;
    siglab_emit_t emits[SIGLAB_MAX_EMITS];

    /* v3 COMINT Stage-2 / CMA / 2D-STFT CNN / 2D SCF block */
    siglab_comint_rep_t comint;

    /* Display traces */
    float    rf_db[SIGLAB_RF_BINS];
    float    rf_hold_db[SIGLAB_RF_BINS];
    float    cyc_db[SIGLAB_CYC_BINS];      /* envelope cyclic SNR dB (0..275 Hz) */
    float    fcyc_db[SIGLAB_CYC_BINS];     /* inst-freq cyclic SNR dB (0..275 Hz) */
    float    cyc_max_hz;
    float    aud_db[SIGLAB_AUD_BINS];      /* high-res audio FFT dB (100..3200 Hz) */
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

/* v3 COMINT controls (called from GUI thread) */
void        siglab_trigger_scf(bool high_rate);
void        siglab_request_capture(void);
void        siglab_set_subchan_mode(bool narrow_isolate);
bool        siglab_get_subchan_mode(void);
void        siglab_set_cma_view(bool show_cma);
bool        siglab_get_cma_view(void);
void        siglab_request_reclassify(void);

/* DSP thread taps (called from dsp.cpp when siglab_is_active() is true) */
void siglab_set_radio_ctx(int radio_mode, int32_t filter_from_hz, int32_t filter_to_hz);
void siglab_push_iq(const float *iq_interleaved, uint16_t n_complex, uint32_t span_hz, uint32_t center_hz, bool tx);
void siglab_push_spectrum(const float *lin_psd, const float *db_psd, uint16_t n_bins, uint32_t span_hz,
                          uint32_t center_hz, bool tx);
void siglab_push_audio(unsigned int n, float *samples);

/* Snapshot copy for GUI thread (returns true if populated) */
bool siglab_get_report(siglab_report_t *out);
const char *siglab_mod_short_name(siglab_mod_t m);

#ifdef __cplusplus
}
#endif
