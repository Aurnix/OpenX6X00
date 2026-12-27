/*
 *  SPDX-License-Identifier: LGPL-2.1-or-later
 *
 *  OpenX6X00 Turbo - SigLab v2 Evidence-Scored Multi-Class Classifier
 *  Probabilistic soft-evidence scoring across 18 active signal classes with
 *  temporal EMA hysteresis, calibrated confidence, Top-4 hypotheses & sub-mode ID.
 */

#include "siglab_internal.h"

#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float        g_score_ema[SIGLAB_MOD_COUNT];
static bool         g_score_init   = false;
static siglab_mod_t g_last_win     = SIGLAB_MOD_NOISE;
static atomic_bool  g_cls_reset_req = ATOMIC_VAR_INIT(false);

static void classify_reset_internal(void) {
    memset(g_score_ema, 0, sizeof(g_score_ema));
    g_score_init = false;
    g_last_win   = SIGLAB_MOD_NOISE;
}

void siglab_classify_reset(void) {
    atomic_store_explicit(&g_cls_reset_req, true, memory_order_release);
}

const char *siglab_mod_short_name(siglab_mod_t m) {
    switch (m) {
        case SIGLAB_MOD_NOISE:      return "Noise";
        case SIGLAB_MOD_CARRIER:    return "Carrier";
        case SIGLAB_MOD_CW:         return "CW Morse";
        case SIGLAB_MOD_TIME:       return "Time Sig";
        case SIGLAB_MOD_AM:         return "AM";
        case SIGLAB_MOD_USB:        return "USB Voice";
        case SIGLAB_MOD_LSB:        return "LSB Voice";
        case SIGLAB_MOD_NFM:        return "NFM / FM";
        case SIGLAB_MOD_FSK2:       return "2-FSK/RTTY";
        case SIGLAB_MOD_WEFAX:      return "WEFAX";
        case SIGLAB_MOD_MFSK:       return "M-FSK";
        case SIGLAB_MOD_BPSK:       return "BPSK";
        case SIGLAB_MOD_QPSK:       return "QPSK";
        case SIGLAB_MOD_SERIAL_PSK: return "Serial PSK";
        case SIGLAB_MOD_OFDM:       return "OFDM/Wide";
        case SIGLAB_MOD_FMCW:       return "FMCW/OTHR";
        case SIGLAB_MOD_RFI_COMB:   return "RFI Comb";
        case SIGLAB_MOD_RFI_IMP:    return "Impuls RFI";
        default:                    return "Modulated";
    }
}

static float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static float ramp_up(float x, float x0, float x1) {
    if (x <= x0) return 0.0f;
    if (x >= x1) return 1.0f;
    return (x - x0) / (x1 - x0);
}

static float ramp_dn(float x, float x0, float x1) {
    return 1.0f - ramp_up(x, x0, x1);
}

static float band_score(float x, float lo, float hi, float edge) {
    if (x >= lo && x <= hi) return 1.0f;
    if (x < lo) return ramp_up(x, lo - edge, lo);
    return ramp_dn(x, hi, hi + edge);
}

static float match_cyc_peak(const siglab_extra_t *ex, float target_hz, float tol_hz, bool *from_freq) {
    float best_snr = 0.0f;
    bool  ff = false;
    for (int i = 0; i < ex->cyc_top_n; i++) {
        float d = fabsf(ex->cyc_top[i].hz - target_hz);
        if (d <= tol_hz && ex->cyc_top[i].snr_db > best_snr) {
            best_snr = ex->cyc_top[i].snr_db;
            ff = ex->cyc_top[i].from_freq;
        }
    }
    if (from_freq) *from_freq = ff;
    return best_snr;
}

static float match_cyc_range(const siglab_extra_t *ex, float lo_hz, float hi_hz) {
    float best = 0.0f;
    for (int i = 0; i < ex->cyc_top_n; i++) {
        if (!ex->cyc_top[i].from_freq && ex->cyc_top[i].hz >= lo_hz && ex->cyc_top[i].hz <= hi_hz) {
            if (ex->cyc_top[i].snr_db > best) best = ex->cyc_top[i].snr_db;
        }
    }
    return best;
}

static float clean_zero(float v, float eps) {
    return fabsf(v) < eps ? 0.0f : v;
}

void siglab_classify_run(siglab_report_t *r, const siglab_extra_t *ex) {
    if (atomic_exchange_explicit(&g_cls_reset_req, false, memory_order_acq_rel) || ex->reset_hist)
        classify_reset_internal();

    /* Noise gate: on a 1024-pt FFT, AWGN max-over-25th-pct sits around 5.5..7.5 dB.
     * Exception: wideband impulsive arcing RFI spreads flat in FFT while blasting time-domain kurtosis! */
    bool imp_override = (ex->iq_imp_crest >= 11.0f && r->env_kurt >= 6.0f) ||
                        (r->audio_locked && r->c42_est >= 2.2f &&
                         (match_cyc_peak(ex, 120.0f, 1.5f, NULL) >= 10.0f ||
                          match_cyc_peak(ex, 60.0f, 1.0f, NULL) >= 10.0f));
    if (r->snr_db < 7.8f && !imp_override) {
        classify_reset_internal();
        r->mod = SIGLAB_MOD_NOISE;
        r->confidence = 95;
        r->hyp_n = 1;
        r->hyps[0].mod = SIGLAB_MOD_NOISE;
        r->hyps[0].prob_pct = 95;
        snprintf(r->hyps[0].name, sizeof(r->hyps[0].name), "Noise");
        snprintf(r->mod_name, sizeof(r->mod_name), "NOISE / NO SIGNAL");
        snprintf(r->mod_detail, sizeof(r->mod_detail), "SNR %.1f dB | Floor %.0f dBm | Tune or Snap",
                 clean_zero(r->snr_db, 0.05f), r->noise_db);
        return;
    }

    bool  aud   = ex->aud_linear;
    float obw   = r->obw99_hz;
    float rfobw = r->rf_obw99_hz;
    float sym   = r->sym_p;
    float sym_c = ex->sym_pk;
    float flat  = aud ? ex->aud_flatness : r->flatness;
    float esig  = r->env_sigma;
    float flux  = aud ? r->spec_flux : ex->rf_env_flux;
    float shift = aud ? (r->fhist_shift_hz > 40.0f ? r->fhist_shift_hz : r->fsk_shift_hz) : 0.0f;
    bool  comb_hit = (r->comb_on_cursor && r->comb_count >= 3);

    /* Pre-check known cyclic baud/PRF rates (env + df_i/dt + direct local-baseline probes!) */
    /* Only accept a cyc_top peak at 1.00 Hz when it's an exact, dominant >= 24 dB tick (CHU zero-beat),
     * preventing random 1 Hz fading bumps on other signals from triggering WWV/CHU! */
    float p1_dom  = (aud && r->cyc_snr_db >= 24.0f && fabsf(r->cyc_rate_hz - 1.00f) <= 0.12f) ? r->cyc_snr_db : 0.0f;
    float s_1hz   = aud ? fmaxf(p1_dom, ex->snr_1hz) : 0.0f;
    float s_wspr  = aud ? fmaxf(match_cyc_peak(ex, 1.465f, 0.25f, NULL), ex->snr_wspr) : 0.0f;
    float s_2hz   = aud ? fmaxf(match_cyc_peak(ex, 2.00f,  0.25f, NULL), ex->snr_2hz)  : 0.0f;
    float s_jt65  = aud ? fmaxf(match_cyc_peak(ex, 2.69f,  0.30f, NULL), ex->snr_jt65) : 0.0f;
    float s_ft8   = aud ? fmaxf(fmaxf(match_cyc_peak(ex, 6.25f, 0.45f, NULL), ex->snr_ft8),
                                match_cyc_peak(ex, 12.50f, 0.45f, NULL) * 0.85f) : 0.0f;
    float s_js8   = aud ? match_cyc_peak(ex, 15.625f,0.55f, NULL) : 0.0f;
    float s_ft4   = aud ? fmaxf(match_cyc_peak(ex, 20.83f, 0.50f, NULL), ex->snr_ft4)  : 0.0f;
    float s_psk31 = aud ? match_cyc_peak(ex, 31.25f, 0.75f, NULL) : 0.0f;
    float s_rtty  = aud ? match_cyc_peak(ex, 45.45f, 0.90f, NULL) : 0.0f;
    float s_r50   = aud ? match_cyc_peak(ex, 50.00f, 0.80f, NULL) : 0.0f;
    float s_psk63 = aud ? match_cyc_peak(ex, 62.50f, 1.00f, NULL) : 0.0f;
    float s_r75   = aud ? match_cyc_peak(ex, 75.00f, 1.20f, NULL) : 0.0f;
    float s_100   = aud ? match_cyc_peak(ex, 100.0f, 1.40f, NULL) : 0.0f;
    float s_125   = aud ? match_cyc_peak(ex, 125.0f, 1.60f, NULL) : 0.0f;
    float s_syl   = aud ? match_cyc_range(ex, 1.8f,  7.5f)        : 0.0f;

    float sc[SIGLAB_MOD_COUNT];
    for (int i = 0; i < SIGLAB_MOD_COUNT; i++) sc[i] = -20.0f;

    /* ---- 1. UNMODULATED CARRIER / BEACON ---- */
    {
        float s = 0.0f;
        s += 6.0f * ramp_dn(obw, aud ? 25.0f : 260.0f, aud ? 90.0f : 480.0f);
        if (aud) {
            s += 4.5f * ramp_up(ex->c10_est, 0.65f, 0.92f);
            s += 2.5f * ramp_up(r->z1_snr_db, 14.0f, 26.0f);
            s += 2.5f * ramp_dn(r->cw_key_score, 0.20f, 0.50f);
            s += 2.0f * ramp_dn(flux, 0.05f, 0.16f);
            s += 1.5f * ramp_dn(r->am_pos_pct + r->am_neg_pct, 18.0f, 45.0f);
            /* Strong vetoes: AM sidebands, CW keying, WWV 1 Hz, WSPR/FT8, RFI comb */
            s -= 7.0f * ramp_up(r->cw_key_score, 0.35f, 0.65f);
            s -= 6.0f * ramp_up(s_1hz, 7.0f, 14.0f);
            s -= 6.0f * ramp_up(s_wspr, 6.0f, 12.0f);
            s -= 6.0f * ramp_up(s_ft8, 6.0f, 12.0f);
            s -= 6.0f * ramp_up(rfobw, 1300.0f, 2600.0f); /* AM/wideband is NOT unmod carrier! */
            if (obw > 300.0f) s -= 9.0f;
            if (ex->c10_est < 0.45f) s -= 9.0f;           /* Must have coherent linear carrier! */
            if (ex->wspr_fi_std >= 0.48f && ex->wspr_fi_std <= 6.0f && obw < 30.0f) s -= 9.0f; /* WSPR 1.46 Hz stepping! */
            if (r->fhist_modes >= 2) s -= 5.0f;
        } else {
            s += 3.5f * ramp_dn(esig, 0.15f, 0.28f);
            s += 2.5f * ramp_dn(ex->iq_bimodal, 0.25f, 0.55f);
            s += 2.0f * ramp_up(r->crest_db, 10.0f, 18.0f);
            s -= 4.5f * ramp_up(ex->iq_bimodal, 0.45f, 0.75f);
        }
        if (comb_hit) s -= 7.0f;
        sc[SIGLAB_MOD_CARRIER] = s;
    }

    /* ---- 2. CW MORSE ---- */
    {
        float s = 0.0f;
        s += 4.5f * ramp_dn(obw, aud ? 160.0f : 320.0f, aud ? 420.0f : 560.0f);
        if (aud) {
            s += 8.0f * ramp_up(r->cw_key_score, 0.35f, 0.72f);
            s += 2.5f * band_score(r->cw_duty, 0.18f, 0.72f, 0.12f);
            if (r->cw_wpm >= 6.0f && r->cw_wpm <= 55.0f) s += 2.5f;
            s += 1.5f * ramp_dn(r->fhist_iqr_hz, 15.0f, 60.0f);
            s -= 7.0f * ramp_up(r->z2_snr_db - r->z1_snr_db, 3.0f, 9.0f);
            s -= 6.0f * ramp_up(s_psk31, 7.0f, 14.0f);
            s -= 6.0f * ramp_up(s_ft8, 7.0f, 14.0f);
            s -= 6.0f * ramp_up(s_ft4, 7.0f, 14.0f);
            if (r->fhist_modes >= 2) s -= 5.0f;
            if (r->cw_key_score < 0.25f) s -= 6.0f;
        } else {
            s += 5.5f * ramp_up(ex->iq_bimodal, 0.35f, 0.72f);
            s += 2.5f * ramp_up(esig, 0.22f, 0.45f);
            s += 1.5f * band_score(ex->iq_duty, 0.18f, 0.72f, 0.12f);
            if (ex->iq_bimodal < 0.22f && esig < 0.22f) s -= 5.0f;
        }
        sc[SIGLAB_MOD_CW] = s;
    }

    /* ---- 3. TIME SIGNAL (WWV / CHU / BPM) ---- */
    {
        float s = -2.0f;
        /* Allow zero-beat USB-demodulated CHU/WWV when a strong 1.00 Hz tick comb (>= 14 dB) is locked! */
        if (aud && s_1hz >= 5.0f && (ex->c10_est >= 0.30f || s_1hz >= 14.0f)) {
            s += 10.5f * ramp_up(s_1hz, 4.5f, 12.0f);
            s += 6.0f  * ramp_up(s_1hz, 14.0f, 26.0f);
            s += 4.5f  * ramp_up(ex->c10_est, 0.35f, 0.78f);
            s += 3.0f  * ramp_up(r->z1_snr_db, 10.0f, 22.0f);
            s += 2.0f  * ramp_dn(flux, 0.08f, 0.25f);
            if (rfobw >= 900.0f && fabsf(sym_c) < 0.42f) s += 2.5f;
        }
        sc[SIGLAB_MOD_TIME] = s;
    }

    /* ---- 4. AM BROADCAST ---- */
    {
        float s = 0.0f;
        s += 5.5f * ramp_up(rfobw, 1500.0f, 3800.0f);
        s += 4.5f * ramp_dn(fabsf(sym_c), 0.15f, 0.40f);
        s += 4.0f * ramp_up(r->crest_db, 7.0f, 13.5f);
        s += 3.5f * ramp_up(r->am_pos_pct + r->am_neg_pct, 18.0f, 70.0f);
        if (aud) {
            s += 5.5f * ramp_up(ex->c10_est, 0.30f, 0.72f);
            if (obw >= 900.0f && ex->c10_est >= 0.35f) s += 3.0f; /* carrier + sidebands! */
            if (ex->c10_est < 0.25f) s -= 9.5f; /* True AM MUST have a linear carrier (vetoes NFM!) */
            s -= 8.0f * ramp_up(s_1hz, 4.5f, 7.5f); /* Smooth WWV 1 Hz veto (matches WWV trigger!) */
            if (s_2hz >= 10.0f && s_1hz < 5.0f && r->c42_est <= -0.75f && obw <= 2400.0f)
                s -= 9.0f; /* Constant-envelope 2 Hz scan-line comb is WEFAX, not AM! */
            if (obw < 700.0f)
                s -= 11.0f; /* Narrowband (< 700 Hz) signal is NEVER AM broadcast (carrier/CW/FT8/PSK)! */
            else if (obw < 1100.0f && r->c42_est <= -0.65f)
                s -= 9.0f;
            if (r->ofdm_cp_snr > 4.2f && flat > 0.50f) s -= 5.0f;
        }
        if (fabsf(sym_c) >= 0.55f) s -= 5.0f; /* Strongly single-sided is NOT symmetric DSB-AM */
        if (r->chirp_r2 > 0.40f && fabsf(r->chirp_khz_s) > 25.0f) s -= 7.0f;
        if (rfobw < 1400.0f) s -= 7.0f;
        /* Only veto AM for a comb when the target itself is narrow (not a wide modulated AM broadcast!) */
        if (comb_hit && rfobw < 3500.0f) s -= 6.0f;
        sc[SIGLAB_MOD_AM] = s;
    }

    /* ---- 5. NFM / FM VOICE ---- */
    {
        float s = -1.0f;
        s += 4.5f * ramp_up(rfobw, 4000.0f, 8000.0f);
        s += 2.5f * ramp_dn(fabsf(sym_c), 0.22f, 0.45f);
        s += 4.0f * ramp_dn(esig, 0.15f, 0.32f);
        s += 4.0f * ramp_up(r->freq_sigma_hz, 700.0f, 2200.0f);
        s += 2.0f * ramp_dn(r->crest_db, 10.5f, 14.5f);
        if (aud) {
            s += 2.5f * ramp_dn(r->c42_est, -0.75f, -0.30f);
            if (r->fhist_modes >= 2) s -= 4.0f;
        }
        if (r->chirp_r2 > 0.40f && fabsf(r->chirp_khz_s) > 25.0f) s -= 8.0f;
        if (aud && rfobw >= 9000.0f && r->cyc_snr_db >= 14.0f &&
            r->cyc_rate_hz >= 25.0f && r->cyc_rate_hz <= 155.0f) s -= 8.5f; /* OTHR PRF! */
        if (rfobw < 3500.0f) s -= 7.0f;
        sc[SIGLAB_MOD_NFM] = s;
    }

    /* ---- 6 & 7. USB / LSB VOICE ---- */
    {
        float base = 0.0f;
        float voice_bw = aud ? obw : rfobw;
        base += 4.5f * band_score(voice_bw, 1100.0f, 3400.0f, 650.0f);
        if (voice_bw < 650.0f) base -= 10.0f; /* Narrowband signals are NEVER voice! */
        if (aud) {
            /* Speech is SUPER-GAUSSIAN (c42 > +0.25) with syllabic 2-7 Hz envelope + vocal pitch + flux */
            base += 5.5f * ramp_up(r->c42_est, 0.15f, 0.90f);
            base += 4.5f * ramp_up(s_syl, 10.0f, 22.0f);
            base += 3.5f * ramp_up(flux, 0.15f, 0.32f);
            base += 3.0f * ramp_up(r->pitch_corr, 0.22f, 0.50f);
            base += 1.5f * ramp_dn(flat, 0.45f, 0.72f);
            /* Vetoes against constant-envelope digital modes & impulsive RFI (human speech is NEVER constant-env!) */
            base -= 7.0f * ramp_dn(r->c42_est, -0.80f, -0.45f);
            base -= 5.0f * ramp_up(r->ofdm_cp_snr, 3.8f, 6.5f);
            base -= 5.0f * ramp_up(r->hcyc_snr_db, 8.5f, 14.0f);
            base -= 5.0f * ramp_up(r->z2_snr_db, 11.0f, 18.0f);
            base -= 5.0f * ramp_up(r->z4_snr_db, 11.0f, 18.0f);
            base -= 6.0f * ramp_up(ex->iq_imp_crest, 12.5f, 18.0f);
            if (r->fhist_modes >= 2 && r->fhist_shift_hz >= 80.0f) base -= 4.5f;
        } else {
            base += 3.5f * ramp_up(ex->rf_env_flux, 0.16f, 0.38f);
            base += 2.5f * ramp_up(esig, 0.24f, 0.46f);
            base += 2.0f * ramp_dn(r->flatness, 0.42f, 0.68f);
        }
        float usb_bias = 0.0f, lsb_bias = 0.0f;
        if (abs(r->cursor_hz) <= 450) {
            usb_bias = 4.0f * ramp_up(-sym, 0.15f, 0.55f) - 3.5f * ramp_up(sym, 0.20f, 0.55f);
            lsb_bias = 4.0f * ramp_up(sym,  0.15f, 0.55f) - 3.5f * ramp_up(-sym, 0.20f, 0.55f);
        } else {
            usb_bias = (sym <= 0.0f) ? 1.2f : 0.4f;
            lsb_bias = (sym >  0.0f) ? 1.2f : 0.4f;
            if (r->center_hz > 0 && r->center_hz < 10000000U) lsb_bias += 1.0f;
            else if (r->center_hz >= 10000000U)               usb_bias += 1.0f;
        }
        sc[SIGLAB_MOD_USB] = base + usb_bias;
        sc[SIGLAB_MOD_LSB] = base + lsb_bias;
    }

    /* ---- 8. 2-FSK / RTTY / SITOR / DSC / PACKET 300 ---- */
    {
        float s = 0.0f;
        float fsk_cyc = fmaxf(fmaxf(s_rtty, s_r50), fmaxf(s_r75, s_100));
        bool  pkt300  = aud && r->hcyc_snr_db >= 7.0f && fabsf(r->hcyc_rate_hz - 300.0f) <= 16.0f &&
                        (s_100 < 6.0f || r->hcyc_snr_db > s_100 + 3.0f);
        s += 3.0f * band_score(obw, 160.0f, 1400.0f, 350.0f);
        if (aud) {
            if (r->fhist_modes == 2) s += 7.0f;
            else if (r->fhist_modes == 3 && shift >= 100.0f) s += 2.5f;
            s += 3.5f * band_score(shift, 120.0f, 950.0f, 50.0f);
            s += 6.5f * ramp_up(fsk_cyc, 5.5f, 13.0f);
            if (pkt300) s += 8.0f;
            s += 2.0f * ramp_dn(r->c42_est, -0.50f, -0.05f);
            if (s_rtty >= 5.5f && fabsf(shift - 170.0f) <= 45.0f) s += 4.0f;
            if (s_100  >= 5.5f && fabsf(shift - 170.0f) <= 45.0f) s += 4.0f;
            if (pkt300 && fabsf(shift - 200.0f) <= 60.0f)         s += 3.5f;
            if (s_2hz >= 6.5f && fabsf(shift - 800.0f) <= 120.0f) s -= 7.0f;
            if (r->fhist_modes >= 4) s -= 5.0f;
            if (s_125 >= 6.0f && obw >= 1100.0f) s -= 4.5f; /* 2G-ALE */
            if (ex->c10_est > 0.48f) s -= 8.0f;             /* 2-FSK has 2 tones, NOT a single AM carrier! */
            /* True 2-FSK is constant-envelope (C42 ~ -1.0): veto Gaussian OFDM (e.g. FreeDV 700D 75 Hz spacing!) */
            s -= 7.0f * ramp_up(r->c42_est, -0.50f, -0.15f);
            if (obw > 850.0f && r->fhist_modes < 2) s -= 5.0f;
            if (s_1hz >= 14.0f) s -= 6.0f;                  /* CHU 300 Bd time-code burst is a Time Signal */
        } else {
            s += 2.0f * ramp_dn(esig, 0.16f, 0.30f);
            s += 2.0f * ramp_up(r->freq_sigma_hz, 80.0f, 250.0f);
            if (rfobw > 2000.0f) s -= 5.0f;
        }
        sc[SIGLAB_MOD_FSK2] = s;
    }

    /* ---- 9. WEFAX / HF FAX (120 LPM = 2 Hz scan-line comb + 800 Hz shift) ---- */
    {
        float s = -2.0f;
        if (aud) {
            bool comb_2hz = (s_2hz >= 10.0f && s_1hz < 5.0f && r->c42_est <= -0.75f && obw >= 700.0f && obw <= 2400.0f);
            s += 7.0f * ramp_up(s_2hz, 5.5f, 13.0f);
            if (comb_2hz) s += 6.0f * ramp_up(s_2hz, 9.0f, 16.0f); /* White-heavy weather maps have fm=1! */
            s += 5.0f * band_score(shift, 700.0f, 900.0f, 110.0f);
            s += 3.0f * band_score(obw, 700.0f, 2400.0f, 350.0f);
            s += 2.5f * ramp_dn(r->c42_est, -0.50f, -0.05f);
            if (r->fhist_modes >= 3) s -= 6.0f; /* Multi-tone (>=3 discrete states) is M-FSK, not 2-level WEFAX! */
            if (s_2hz < 5.0f || (!comb_2hz && shift < 550.0f)) s -= 7.0f;
        }
        sc[SIGLAB_MOD_WEFAX] = s;
    }

    /* ---- 10. M-FSK (FT8 / FT4 / JS8 / WSPR / 2G-ALE / Olivia / MFSK16) ---- */
    {
        float s = 0.0f;
        float mfsk_cyc = fmaxf(fmaxf(s_ft8, s_ft4), fmaxf(fmaxf(s_js8, s_wspr), fmaxf(s_jt65, s_125)));
        if (aud) {
            s += 7.5f * ramp_up(mfsk_cyc, 5.0f, 12.0f);
            if (r->fhist_modes >= 4) s += 6.0f;
            else if (r->fhist_modes == 3) s += 3.0f;
            if (r->fine_tone_count >= 4) s += 3.5f * ramp_up((float)r->fine_tone_count, 3.0f, 8.0f);
            if (r->tone_spacing_r >= 0.28f && r->tone_spacing_hz >= 5.0f && r->tone_spacing_hz <= 265.0f) {
                s += 3.5f * ramp_up(r->tone_spacing_r, 0.24f, 0.58f);
                if (ex->tone_spacing_2x >= 0.18f) s += 2.5f;
            }
            s += 2.5f * ramp_dn(r->c42_est, -0.50f, -0.05f);
            if (s_wspr >= 5.0f && obw < 60.0f)  s += 8.0f;
            if (ex->wspr_fi_std >= 0.48f && ex->wspr_fi_std <= 6.0f && obw < 25.0f && r->cw_key_score < 0.25f)
                s += 11.0f; /* WSPR 4-FSK ultra-narrow 5.86 Hz frequency stepping! */
            if (s_ft8  >= 4.5f && obw < 160.0f) s += 7.0f;
            if (s_ft4  >= 4.5f && obw < 260.0f) s += 7.0f;
            if (s_125  >= 5.0f && obw >= 1000.0f && obw <= 2800.0f) s += 5.5f;
            /* Narrowband constant-envelope non-PSK non-CW non-carrier hopping -> FT8/FT4/JS8 M-FSK!
             * Note: 160 ms FT8 symbols span ~2.3 symbols in 371 ms, so c10 can be ~0.55 while flux >= 0.12! */
            if (obw >= 25.0f && obw <= 180.0f && r->c42_est <= -0.75f &&
                ex->c10_est < 0.78f && r->cw_key_score < 0.25f &&
                r->z2_snr_db < 10.5f && (r->z4_snr_db - r->z2_snr_db) < 3.5f &&
                s_psk31 < 8.0f && s_psk63 < 8.0f && flux >= 0.12f) {
                s += 9.5f;
            }
            /* M-FSK transmits ONE tone at a time -> strictly constant-envelope (c42 < -0.55)!
             * Wide (>= 600 Hz) Gaussian multi-tone (c42 > -0.40) is simultaneous-carrier OFDM (FreeDV/VARA/DRM)! */
            s -= 10.0f * ramp_up(r->c42_est, -0.30f, 0.20f);
            if (obw >= 600.0f && r->c42_est > -0.42f && s_125 < 8.0f)
                s -= 6.5f * ramp_up(r->c42_est, -0.42f, -0.10f);
            if (r->c42_est > 0.6f) s -= 12.0f;
            if (rfobw > 3400.0f) s -= 9.0f;                     /* vetoes NFM / OTHR! */
            if (ex->c10_est > 0.42f && obw > 350.0f) s -= 12.0f;/* vetoes AM / WWV carrier (NOT narrow FT8/FT4!) */
            if (obw < 22.0f && ex->wspr_fi_std < 0.45f && ex->c10_est > 0.80f)
                s -= 14.0f; /* Zero-deviation coherent tone = UNMOD CARRIER, not WSPR/JS8! */
            /* Veto genuine BPSK/QPSK */
            if (r->z2_snr_db > r->z1_snr_db + 3.5f && r->z2_snr_db >= 11.0f) s -= 9.0f;
            if (r->z4_snr_db > fmaxf(r->z1_snr_db, r->z2_snr_db) + 3.5f)     s -= 8.0f;
            if (s_psk31 >= 12.0f && obw < 120.0f) s -= 7.0f;
            if (s_psk63 >= 12.0f && obw < 180.0f) s -= 7.0f;
            /* Wide signal with locked 1800/2400 Bd serial-PSK clock is STANAG/MIL-110A/HFDL, not Olivia! */
            if (obw >= 1400.0f && r->hcyc_snr_db >= 9.0f &&
                (fabsf(r->hcyc_rate_hz - 2400.0f) <= 45.0f || fabsf(r->hcyc_rate_hz - 1800.0f) <= 40.0f))
                s -= 9.0f;
            s -= 4.0f * ramp_up(r->ofdm_cp_snr, 4.5f, 7.5f);
        } else {
            s += 2.5f * band_score(rfobw, 300.0f, 2600.0f, 400.0f);
            s += 2.0f * ramp_dn(esig, 0.16f, 0.32f);
            s += 2.0f * ramp_up(r->flatness, 0.28f, 0.55f);
        }
        sc[SIGLAB_MOD_MFSK] = s;
    }

    /* ---- 11. BPSK (PSK31 / PSK63 / PSK125 / Generic BPSK) ---- */
    {
        float s = -1.0f;
        if (aud) {
            float psk_cyc = fmaxf(fmaxf(s_psk31, s_psk63), s_125);
            float z2_gain = r->z2_snr_db - r->z1_snr_db;
            s += 7.0f * ramp_up(r->z2_snr_db, 8.5f, 17.0f);
            s += 5.5f * ramp_up(z2_gain, 2.5f, 8.5f);
            s += 5.0f * ramp_up(r->c20_est, 0.36f, 0.72f);
            s += 2.5f * ramp_dn(ex->c10_est, 0.25f, 0.45f);
            s += 4.0f * ramp_up(psk_cyc, 5.5f, 12.0f);
            s += 2.0f * band_score(obw, 30.0f, 800.0f, 220.0f);
            if (ex->c10_est > 0.38f) s -= 10.0f; /* AM/WWV carrier is NOT suppressed-carrier BPSK! */
            if (obw >= 1400.0f && r->hcyc_snr_db >= 9.0f &&
                (fabsf(r->hcyc_rate_hz - 2400.0f) <= 45.0f || fabsf(r->hcyc_rate_hz - 1800.0f) <= 40.0f))
                s -= 8.0f; /* Wide 1800/2400 Bd serial-PSK (HFDL/STANAG/MIL-110A) is NOT narrowband BPSK! */
            if (r->fhist_modes >= 2) s -= 4.5f;
            if (comb_hit)            s -= 7.0f;
        }
        sc[SIGLAB_MOD_BPSK] = s;
    }

    /* ---- 12. QPSK / 4-PSK ---- */
    {
        float s = -1.0f;
        if (aud) {
            float psk_cyc = fmaxf(fmaxf(s_psk31, s_psk63), s_125);
            float z4_gain = r->z4_snr_db - fmaxf(r->z1_snr_db, r->z2_snr_db);
            s += 7.0f * ramp_up(r->z4_snr_db, 7.0f, 14.0f);
            s += 6.5f * ramp_up(z4_gain, 1.8f, 6.5f);
            s += 4.0f * ramp_up(r->c40_est, 0.25f, 0.65f);
            s += 3.0f * ramp_dn(r->c20_est, 0.22f, 0.45f);
            s += 4.5f * ramp_up(psk_cyc, 5.5f, 12.0f);
            s += 2.5f * band_score(obw, 35.0f, 900.0f, 220.0f);
            s += 2.0f * ramp_dn(r->c42_est, -0.55f, -0.10f);
            if (ex->c10_est > 0.38f || r->c20_est > 0.45f || r->z2_snr_db >= 10.0f)
                s -= 12.0f; /* AM / WWV / BPSK (BPSK has strong z^2 AND z^4; true QPSK has z^2 flat!) */
            if (r->fhist_modes >= 2) s -= 4.5f;
        }
        sc[SIGLAB_MOD_QPSK] = s;
    }

    /* ---- 13. HIGH-RATE SERIAL PSK (STANAG 4285 / MIL-STD-188-110A / HFDL) ---- */
    {
        float s = -1.0f;
        if (aud) {
            bool is_serial =
                fabsf(r->hcyc_rate_hz - 2400.0f) <= 45.0f ||
                fabsf(r->hcyc_rate_hz - 1800.0f) <= 40.0f ||
                fabsf(r->hcyc_rate_hz - 1200.0f) <= 35.0f ||
                fabsf(r->hcyc_rate_hz - 600.0f)  <= 25.0f;
            if (is_serial)
                s += 9.0f * ramp_up(r->hcyc_snr_db, 6.5f, 14.0f);
            else
                s -= 6.0f; /* Non-standard audio tones (420/500 Hz AM/WWV) are NOT serial PSK! */
            s += 3.5f * band_score(obw, 1400.0f, 3600.0f, 500.0f);
            s += 3.0f * ramp_dn(r->c42_est, -0.50f, -0.15f);
            s += 2.5f * ramp_up(flat, 0.35f, 0.62f);
            s += 2.0f * ramp_dn(flux, 0.14f, 0.30f);
            s -= 4.5f * ramp_up(r->ofdm_cp_snr, 4.2f, 7.0f);
            if (ex->c10_est > 0.35f) s -= 10.0f; /* Serial PSK is suppressed-carrier! */
            if (r->c42_est > 0.60f)  s -= 12.0f; /* Super-Gaussian arcing/voice is NOT constant-env 8-PSK! */
            if (comb_hit)            s -= 7.0f;
        }
        sc[SIGLAB_MOD_SERIAL_PSK] = s;
    }

    /* ---- 14. OFDM / WIDE MULTI-CARRIER (VARA HF / FreeDV / DRM) ---- */
    {
        float s = 0.0f;
        float wbw = aud ? fmaxf(obw, rfobw > 4500.0f ? rfobw : obw) : rfobw;
        s += 3.5f * ramp_up(wbw, 900.0f, 2200.0f);
        s += 4.0f * ramp_up(flat, 0.38f, 0.68f);
        s += 2.5f * ramp_dn(flux, 0.16f, 0.32f);
        if (aud) {
            s += 7.0f * ramp_up(r->ofdm_cp_snr, 3.0f, 6.0f);
            /* Simultaneous multi-carrier OFDM (e.g. FreeDV 700D 17 carriers, DRM): dense tone grid + Gaussian C42 */
            if (wbw >= 700.0f && fabsf(r->c42_est) <= 0.32f && r->fine_tone_count >= 8 && r->tone_spacing_r >= 0.28f)
                s += 4.5f;
            /* STRICTLY Gaussian envelope: C42 near 0! Penalize BOTH constant-env AND super-Gaussian voice/RFI! */
            s += 4.0f * band_score(r->c42_est, -0.28f, 0.28f, 0.20f);
            s -= 6.5f * ramp_up(r->c42_est, 0.35f, 0.85f);  /* vetoes voice & impulsive RFI! */
            s -= 8.5f * ramp_up(-r->c42_est, 0.28f, 0.62f); /* vetoes NFM / 8PSK / FSK! */
            s -= 5.0f * ramp_up(s_syl, 14.0f, 24.0f);       /* vetoes syllabic voice! */
        } else {
            s += 2.5f * ramp_dn(ex->rf_env_flux, 0.14f, 0.32f);
            s += 2.0f * ramp_dn(r->crest_db, 8.0f, 12.0f);
        }
        if (r->chirp_r2 > 0.38f && fabsf(r->chirp_khz_s) > 25.0f) s -= 8.0f;
        if (rfobw >= 5500.0f && r->cyc_snr_db >= 20.0f) s -= 7.0f; /* OTHR radar */
        if (wbw < 450.0f) s -= 8.0f;                               /* Narrowband (<450 Hz) is NOT wide OFDM! */
        sc[SIGLAB_MOD_OFDM] = s;
    }

    /* ---- 15. FMCW / OTHR RADAR ---- */
    {
        float s = -1.0f;
        bool has_chirp = (r->chirp_r2 > 0.38f && fabsf(r->chirp_khz_s) > 25.0f);
        bool is_mains  = (fabsf(r->cyc_rate_hz - 60.0f) <= 1.5f ||
                          fabsf(r->cyc_rate_hz - 100.0f) <= 1.8f ||
                          fabsf(r->cyc_rate_hz - 120.0f) <= 2.0f);
        bool has_prf   = aud && (r->cyc_snr_db >= 10.0f && r->cyc_rate_hz >= 10.0f && r->cyc_rate_hz <= 155.0f);
        /* Coherent pulsed OTHR (e.g. 29B6 Kontayner 40 Hz, OTH-SW 43/86 Hz) even inside a 4-5 kHz passband! */
        bool coherent_radar = has_prf && !is_mains && r->cyc_snr_db >= 20.0f && flux < 0.06f && rfobw >= 3500.0f;
        s += 4.5f * ramp_up(rfobw, 4000.0f, 10000.0f);
        if (has_chirp) {
            s += 8.5f * ramp_up(fabsf(r->chirp_khz_s), 25.0f, 80.0f);
            s += 3.5f * ramp_up(r->chirp_r2, 0.38f, 0.72f);
        }
        if (coherent_radar) {
            s += 11.0f * ramp_up(r->cyc_snr_db, 16.0f, 34.0f);
            s += 5.0f  * ramp_dn(flux, 0.02f, 0.07f);
        } else if (has_prf && rfobw >= 9000.0f) {
            s += 8.5f * ramp_up(r->cyc_snr_db, 10.0f, 22.0f);
        }
        if (rfobw >= 9000.0f && r->ofdm_cp_snr >= 6.5f) s += 4.0f;
        if (!has_chirp && !coherent_radar && !(has_prf && rfobw >= 9000.0f)) s -= 9.0f;
        sc[SIGLAB_MOD_FMCW] = s;
    }

    /* ---- 16. SMPS / HARMONIC RFI COMB (cursor must sit on a narrow discrete comb tooth!) ---- */
    {
        float s = -2.0f;
        if (comb_hit) {
            s += 10.0f * ramp_up((float)r->comb_count, 2.5f, 5.0f);
            s += 4.0f  * ramp_dn(rfobw, 400.0f, 1600.0f);
            s += 2.5f  * ramp_dn(esig, 0.22f, 0.42f);
            if (r->comb_count >= 4) s += 4.0f;
            /* Wide modulated AM broadcast stations (e.g. 10 kHz MW raster!) are NOT narrow SMPS spurs */
            s -= 8.5f * ramp_up(rfobw, 3500.0f, 6500.0f);
            if ((r->am_pos_pct + r->am_neg_pct) >= 55.0f && rfobw >= 3200.0f) s -= 10.0f;
        }
        sc[SIGLAB_MOD_RFI_COMB] = s;
    }

    /* ---- 17. IMPULSIVE / BROADBAND ARCING RFI ---- */
    {
        float s = -2.0f;
        bool hum = aud && (match_cyc_peak(ex, 60.0f, 1.0f, NULL) >= 7.5f ||
                           match_cyc_peak(ex, 120.0f, 1.5f, NULL) >= 7.5f ||
                           match_cyc_peak(ex, 100.0f, 1.5f, NULL) >= 8.5f);
        s += 5.5f * ramp_up(ex->iq_imp_crest, 10.5f, 16.0f);
        s += 4.5f * ramp_up(r->env_kurt, 4.5f, 12.0f);
        s += 6.5f * ramp_up(r->c42_est, 1.5f, 3.5f);
        s += 3.0f * ramp_up(rfobw, 1600.0f, 8000.0f);
        if (hum) s += 5.0f;
        /* Coherent steady non-mains radar PRF (e.g. 40 Hz Kontayner, flux < 0.05) is OTHR, not arcing! */
        if (aud && !hum && flux < 0.05f && r->cyc_snr_db >= 20.0f &&
            r->cyc_rate_hz >= 10.0f && r->cyc_rate_hz <= 90.0f)
            s -= 10.0f;
        if (r->env_kurt < 4.0f && ex->iq_imp_crest < 10.5f && r->c42_est < 1.5f) s -= 7.0f;
        sc[SIGLAB_MOD_RFI_IMP] = s;
    }

    sc[SIGLAB_MOD_UNKNOWN] = 4.5f;

    /* ---- v3 Hybrid 2D-STFT INT8 CNN Soft Log-Odds Fusion (never overrides hard noise/comb vetoes!) ----
     * Gate on rfobw <= 3600 Hz because the 64x64 audio STFT tile spans ±1.72 kHz (3.45 kHz);
     * wider RF emissions (8 kHz NFM, 4.3 kHz AM, 10 kHz OTHR) are cropped inside the audio tile. */
    if (aud && rfobw <= 3600.0f && r->comint.cnn_valid && r->comint.cnn_conf_pct >= 35) {
        float w_cnn = (r->comint.cnn_conf_pct >= 65) ? 3.2f : 1.8f;
        for (int i = 1; i < SIGLAB_CNN_CLASSES; i++) {
            /* Do not let CNN override RFI comb veto or non-RF wideband OTHR/comb rules */
            if (i == SIGLAB_MOD_RFI_COMB && !comb_hit) continue;
            float p = clampf(r->comint.cnn_probs[i], 0.0f, 1.0f);
            sc[i] += w_cnn * (p - (1.0f / (float)SIGLAB_CNN_CLASSES));
        }
    }

    /* ---- Temporal EMA Hysteresis ---- */
    float ema_a = g_score_init ? 0.24f : 1.0f;
    for (int i = 1; i < SIGLAB_MOD_COUNT; i++) {
        g_score_ema[i] = g_score_init ? (g_score_ema[i] * (1.0f - ema_a) + sc[i] * ema_a) : sc[i];
    }
    g_score_init = true;

    int   order[SIGLAB_MOD_COUNT];
    float eff[SIGLAB_MOD_COUNT];
    int   nc = 0;
    for (int i = 1; i < SIGLAB_MOD_COUNT; i++) {
        eff[i] = g_score_ema[i] + ((siglab_mod_t)i == g_last_win ? 0.8f : 0.0f);
        order[nc++] = i;
    }
    for (int i = 0; i < nc; i++) {
        for (int j = i + 1; j < nc; j++) {
            if (eff[order[j]] > eff[order[i]]) {
                int t = order[i]; order[i] = order[j]; order[j] = t;
            }
        }
    }

    siglab_mod_t win = (siglab_mod_t)order[0];
    g_last_win = win;
    r->mod = win;

    /* For carrier-bearing winners (even tuned off-zero-beat in USB), unify displayed sym_p with carrier-anchored sym_pk
     * so Banner (PkSym), Purity symmetry gauge, and Right Telemetry table (SYM P) always agree! */
    if (win == SIGLAB_MOD_AM || win == SIGLAB_MOD_NFM || win == SIGLAB_MOD_TIME)
        r->sym_p = ex->sym_pk;

    float max_e = eff[order[0]];
    float sum_e = 0.0f;
    float p_raw[SIGLAB_TOP_HYPS];
    int   hn = nc < SIGLAB_TOP_HYPS ? nc : SIGLAB_TOP_HYPS;
    for (int i = 0; i < hn; i++) {
        float w = expf((eff[order[i]] - max_e) / 2.6f);
        p_raw[i] = w;
        sum_e += w;
    }
    r->hyp_n = hn;
    for (int i = 0; i < hn; i++) {
        siglab_mod_t m = (siglab_mod_t)order[i];
        int pct = (int)lrintf((p_raw[i] / (sum_e > 1e-6f ? sum_e : 1.0f)) * 100.0f);
        if (pct < 1) pct = 1;
        if (pct > 99) pct = 99;
        r->hyps[i].mod = m;
        r->hyps[i].prob_pct = pct;
        snprintf(r->hyps[i].name, sizeof(r->hyps[i].name), "%s", siglab_mod_short_name(m));
    }

    /* Use calibrated softmax share directly so banner (XX%) and Top-4 #1 bar ALWAYS match identically! */
    int conf = r->hyps[0].prob_pct;
    if (win == SIGLAB_MOD_UNKNOWN && conf > 58) conf = 58;
    if (!aud && conf > 86 && win != SIGLAB_MOD_CARRIER && win != SIGLAB_MOD_AM &&
        win != SIGLAB_MOD_FMCW && win != SIGLAB_MOD_RFI_COMB)
        conf = 86;
    r->confidence = (int)clampf((float)conf, 25.0f, 99.0f);
    r->hyps[0].prob_pct = r->confidence;

    /* ---- Sub-mode naming & evidence string ---- */
    float obw_k = obw * 1e-3f;
    switch (win) {
        case SIGLAB_MOD_CARRIER:
            snprintf(r->mod_name, sizeof(r->mod_name), "UNMOD CARRIER / BEACON");
            if (aud)
                snprintf(r->mod_detail, sizeof(r->mod_detail), "OBW %.0f Hz | z1 +%.0f dB | Flux %.2f",
                         obw, r->z1_snr_db, flux);
            else
                snprintf(r->mod_detail, sizeof(r->mod_detail), "OBW %.0f Hz | Crest %.1f dB | RF-ONLY",
                         obw, r->crest_db);
            break;

        case SIGLAB_MOD_CW:
            if (r->cw_wpm >= 6.0f && r->cw_wpm <= 55.0f)
                snprintf(r->mod_name, sizeof(r->mod_name), "CW MORSE (~%.0f WPM)", r->cw_wpm);
            else
                snprintf(r->mod_name, sizeof(r->mod_name), "CW / KEYED CARRIER");
            if (aud)
                snprintf(r->mod_detail, sizeof(r->mod_detail), "OBW %.0f Hz | Key %.0f%% | Duty %.0f%%",
                         obw, r->cw_key_score * 100.0f, r->cw_duty * 100.0f);
            else
                snprintf(r->mod_detail, sizeof(r->mod_detail), "OBW %.0f Hz | EnvSD %.2f | RF-ONLY",
                         obw, esig);
            break;

        case SIGLAB_MOD_TIME:
            snprintf(r->mod_name, sizeof(r->mod_name), "WWV / CHU TIME SIGNAL");
            snprintf(r->mod_detail, sizeof(r->mod_detail), "1.0 Hz Tick (+%.0f dB) | z1 +%.0f dB",
                     s_1hz, r->z1_snr_db);
            break;

        case SIGLAB_MOD_AM:
            snprintf(r->mod_name, sizeof(r->mod_name), "AM (m+%.0f%% / m-%.0f%%)", r->am_pos_pct, r->am_neg_pct);
            snprintf(r->mod_detail, sizeof(r->mod_detail), "OBW %.2f kHz | PkSym %+.2f | Crest %.1f dB",
                     obw_k, clean_zero(sym_c, 0.005f), r->crest_db);
            break;

        case SIGLAB_MOD_NFM:
            snprintf(r->mod_name, sizeof(r->mod_name), "NFM / FM VOICE");
            snprintf(r->mod_detail, sizeof(r->mod_detail), "OBW %.2f kHz | DevSD %.0f Hz | EnvSD %.2f",
                     rfobw * 1e-3f, r->freq_sigma_hz, esig);
            break;

        case SIGLAB_MOD_USB:
        case SIGLAB_MOD_LSB: {
            bool is_usb = (win == SIGLAB_MOD_USB);
            /* Only flag [WIDE!] on true >3.4 kHz OBW or bilateral splatter above the noise floor (SNR >= 26 dB) */
            bool wide   = (rfobw > 3400.0f || (r->snr_db >= 26.0f && r->acpr_low_dbc > -16.0f && r->acpr_hi_dbc > -16.0f));
            snprintf(r->mod_name, sizeof(r->mod_name), "%s%s",
                     is_usb ? "USB VOICE" : "LSB VOICE", wide ? " [WIDE!]" : "");
            if (aud)
                snprintf(r->mod_detail, sizeof(r->mod_detail), "OBW %.2f kHz | C42 %+.2f | Flux %.2f",
                         obw_k, clean_zero(r->c42_est, 0.005f), flux);
            else
                snprintf(r->mod_detail, sizeof(r->mod_detail), "OBW %.2f kHz | Sym %+.2f | RF-ONLY",
                         rfobw * 1e-3f, clean_zero(sym, 0.005f));
            break;
        }

        case SIGLAB_MOD_FSK2: {
            bool pkt300 = aud && r->hcyc_snr_db >= 7.0f && fabsf(r->hcyc_rate_hz - 300.0f) <= 16.0f &&
                          (s_100 < 6.0f || r->hcyc_snr_db > s_100 + 3.0f);
            if (pkt300)
                snprintf(r->mod_name, sizeof(r->mod_name), "HF PACKET 300 Bd");
            else if (s_rtty >= 5.5f && fabsf(shift - 170.0f) <= 45.0f)
                snprintf(r->mod_name, sizeof(r->mod_name), "RTTY 45.45 Bd / 170");
            else if (s_100 >= 5.5f && fabsf(shift - 170.0f) <= 45.0f)
                snprintf(r->mod_name, sizeof(r->mod_name), "SITOR-B / DSC 100 Bd");
            else if (s_r50 >= 5.5f && s_r50 >= s_100 && (shift >= 300.0f || s_r50 >= 9.0f))
                snprintf(r->mod_name, sizeof(r->mod_name), "RTTY-50 / DWD (%.0f)", shift);
            else if (s_r75 >= 5.5f)
                snprintf(r->mod_name, sizeof(r->mod_name), "RTTY-75 (75 Bd)");
            else if (shift > 0.0f)
                snprintf(r->mod_name, sizeof(r->mod_name), "2-FSK (%.0f Hz Shift)", shift);
            else
                snprintf(r->mod_name, sizeof(r->mod_name), "2-FSK / RTTY");
            snprintf(r->mod_detail, sizeof(r->mod_detail), "Shift %.0f Hz | %d states | Cyc %.1f Hz",
                     shift, r->fhist_modes, pkt300 ? r->hcyc_rate_hz : r->cyc_rate_hz);
            break;
        }

        case SIGLAB_MOD_WEFAX:
            snprintf(r->mod_name, sizeof(r->mod_name), "WEFAX / HF FAX (120 LPM)");
            snprintf(r->mod_detail, sizeof(r->mod_detail), "2.0 Hz (+%.0f dB) | Shift %.0f Hz | OBW %.2f kHz",
                     s_2hz, shift, obw_k);
            break;

        case SIGLAB_MOD_MFSK: {
            /* Pick the strongest matching M-FSK baud signature, preferring verified tone-grid spacing
             * before falling back to OBW heuristics so Olivia / MFSK16 aren't shadowed by FT8/FT4! */
            bool has_grid = (r->tone_spacing_r >= 0.32f && r->fine_tone_count >= 4);
            bool grid_ft8 = has_grid && fabsf(r->tone_spacing_hz - 6.25f) <= 2.2f;
            bool grid_ft4 = has_grid && fabsf(r->tone_spacing_hz - 20.83f) <= 3.5f;
            bool grid_other = has_grid && !grid_ft8 && !grid_ft4 && r->tone_spacing_hz >= 5.0f && obw >= 140.0f;

            float m_wspr = (obw < 30.0f) ? fmaxf(s_wspr, (ex->wspr_fi_std >= 0.48f && obw < 25.0f) ? 9.0f : 0.0f) : 0.0f;
            float m_ft8  = (obw < 160.0f) ? s_ft8 : 0.0f;
            float m_ft4  = (obw < 260.0f) ? s_ft4 : 0.0f;
            float m_js8  = (obw < 260.0f) ? s_js8 : 0.0f;
            float m_jt65 = (obw >= 100.0f && obw < 320.0f) ? s_jt65 : 0.0f;
            float m_ale  = (obw >= 1000.0f) ? s_125 : 0.0f;
            if (grid_ft8 && obw >= 25.0f && obw < 85.0f && m_ft8 < 6.0f)  m_ft8 = 6.0f;
            if (grid_ft4 && obw >= 65.0f && obw < 160.0f && m_ft4 < 6.0f) m_ft4 = 6.0f;

            float best_m = 5.0f;
            int   pick   = 0;
            if (m_wspr > best_m) { best_m = m_wspr; pick = 1; }
            if (m_ft8  > best_m) { best_m = m_ft8;  pick = 2; }
            if (m_ft4  > best_m) { best_m = m_ft4;  pick = 3; }
            if (m_js8  > best_m) { best_m = m_js8;  pick = 4; }
            if (m_jt65 > best_m) { best_m = m_jt65; pick = 5; }
            if (m_ale  > best_m) { best_m = m_ale;  pick = 6; }

            if (pick == 1)      snprintf(r->mod_name, sizeof(r->mod_name), "WSPR (4-FSK 1.46 Bd)");
            else if (pick == 2) snprintf(r->mod_name, sizeof(r->mod_name), "FT8 (8-GFSK 6.25 Bd)");
            else if (pick == 3) snprintf(r->mod_name, sizeof(r->mod_name), "FT4 (4-GFSK 20.8 Bd)");
            else if (pick == 4) snprintf(r->mod_name, sizeof(r->mod_name), "JS8Call (15.6 Bd)");
            else if (pick == 5) snprintf(r->mod_name, sizeof(r->mod_name), "JT65 (2.69 Bd)");
            else if (pick == 6) snprintf(r->mod_name, sizeof(r->mod_name), "2G-ALE (8-FSK 125 Bd)");
            else if (grid_other)
                snprintf(r->mod_name, sizeof(r->mod_name), "OLIVIA / MFSK (%.1f Hz)", r->tone_spacing_hz);
            else if (obw >= 25.0f && obw < 75.0f)
                snprintf(r->mod_name, sizeof(r->mod_name), "FT8 (8-GFSK 6.25 Bd)");
            else if (obw >= 70.0f && obw < 160.0f)
                snprintf(r->mod_name, sizeof(r->mod_name), "FT4 (4-GFSK 20.8 Bd)");
            else if (r->tone_spacing_r >= 0.28f && r->fine_tone_count >= 4)
                snprintf(r->mod_name, sizeof(r->mod_name), "OLIVIA / MFSK (%.1f Hz)", r->tone_spacing_hz);
            else
                snprintf(r->mod_name, sizeof(r->mod_name), "M-FSK / MULTI-TONE");
            snprintf(r->mod_detail, sizeof(r->mod_detail), "OBW %.0f Hz | Cyc %.1f Hz | Grid %.1f Hz",
                     obw, r->cyc_rate_hz, r->tone_spacing_hz);
            break;
        }

        case SIGLAB_MOD_BPSK:
            if (s_psk31 >= 5.5f)      snprintf(r->mod_name, sizeof(r->mod_name), "BPSK31 (31.25 Bd)");
            else if (s_psk63 >= 5.5f) snprintf(r->mod_name, sizeof(r->mod_name), "BPSK63 (62.5 Bd)");
            else if (s_125 >= 5.5f)   snprintf(r->mod_name, sizeof(r->mod_name), "BPSK125 (125 Bd)");
            else                      snprintf(r->mod_name, sizeof(r->mod_name), "BPSK / 2-PSK");
            snprintf(r->mod_detail, sizeof(r->mod_detail), "z2 +%.0f dB | C20 %.2f | C42 %+.2f",
                     r->z2_snr_db, r->c20_est, clean_zero(r->c42_est, 0.005f));
            break;

        case SIGLAB_MOD_QPSK:
            if (s_psk31 >= 5.5f)      snprintf(r->mod_name, sizeof(r->mod_name), "QPSK31 (31.25 Bd)");
            else if (s_psk63 >= 5.5f) snprintf(r->mod_name, sizeof(r->mod_name), "QPSK63 (62.5 Bd)");
            else                      snprintf(r->mod_name, sizeof(r->mod_name), "QPSK / 4-PSK");
            snprintf(r->mod_detail, sizeof(r->mod_detail), "z4 +%.0f dB | C40 %.2f | C42 %+.2f",
                     r->z4_snr_db, r->c40_est, clean_zero(r->c42_est, 0.005f));
            break;

        case SIGLAB_MOD_SERIAL_PSK:
            if (r->comint.s2_valid && r->comint.s2_frame_corr >= 0.24f &&
                (strncmp(r->comint.s2_proto, "STANAG", 6) == 0 ||
                 strncmp(r->comint.s2_proto, "MIL-110A", 8) == 0 ||
                 strncmp(r->comint.s2_proto, "HFDL", 4) == 0)) {
                snprintf(r->mod_name, sizeof(r->mod_name), "%s", r->comint.s2_proto);
            } else if (fabsf(r->hcyc_rate_hz - 2400.0f) <= 45.0f)
                snprintf(r->mod_name, sizeof(r->mod_name), "STANAG 4285 / MIL-110A");
            else if (fabsf(r->hcyc_rate_hz - 1800.0f) <= 40.0f)
                snprintf(r->mod_name, sizeof(r->mod_name), "HFDL (1800 Bd PSK)");
            else
                snprintf(r->mod_name, sizeof(r->mod_name), "SERIAL PSK (%.0f Bd)", r->hcyc_rate_hz);
            snprintf(r->mod_detail, sizeof(r->mod_detail), "HCyc %.0f Hz (+%.0f dB) | C42 %+.2f",
                     r->hcyc_rate_hz, r->hcyc_snr_db, clean_zero(r->c42_est, 0.005f));
            break;

        case SIGLAB_MOD_OFDM:
            if (rfobw >= 7000.0f)
                snprintf(r->mod_name, sizeof(r->mod_name), "DRM / WIDE OFDM");
            else if (r->ofdm_cp_snr >= 3.2f)
                snprintf(r->mod_name, sizeof(r->mod_name), "OFDM / VARA (Tu %.1fms)", r->ofdm_tu_ms);
            else
                snprintf(r->mod_name, sizeof(r->mod_name), "OFDM / WIDE DIGITAL");
            snprintf(r->mod_detail, sizeof(r->mod_detail), "OBW %.2f kHz | CP %.1fx | C42 %+.2f",
                     (rfobw >= 7000.0f ? rfobw : obw) * 1e-3f, r->ofdm_cp_snr, clean_zero(r->c42_est, 0.005f));
            break;

        case SIGLAB_MOD_FMCW:
            snprintf(r->mod_name, sizeof(r->mod_name), "FMCW / OTHR RADAR");
            snprintf(r->mod_detail, sizeof(r->mod_detail), "OBW %.2f kHz | Chirp %+.0f k/s | PRF %.0f Hz",
                     rfobw * 1e-3f, clean_zero(r->chirp_khz_s, 0.5f), r->cyc_rate_hz);
            break;

        case SIGLAB_MOD_RFI_COMB:
            snprintf(r->mod_name, sizeof(r->mod_name), "SMPS / RFI COMB");
            snprintf(r->mod_detail, sizeof(r->mod_detail), "%dx harmonics @ %.2f kHz | OBW %.0f Hz",
                     r->comb_count, r->comb_step_hz * 1e-3f, rfobw);
            break;

        case SIGLAB_MOD_RFI_IMP:
            snprintf(r->mod_name, sizeof(r->mod_name), "IMPULSIVE / ARCING RFI");
            snprintf(r->mod_detail, sizeof(r->mod_detail), "OBW %.2f kHz | Crest %.1f dB | K %.1f",
                     rfobw * 1e-3f, ex->iq_imp_crest, r->env_kurt);
            break;

        default:
            snprintf(r->mod_name, sizeof(r->mod_name), "MODULATED SIGNAL");
            snprintf(r->mod_detail, sizeof(r->mod_detail), "OBW %.2f kHz | Flat %.2f | C42 %+.2f",
                     obw_k, flat, clean_zero(r->c42_est, 0.005f));
            break;
    }
}
