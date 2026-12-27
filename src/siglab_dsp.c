/*
 *  SPDX-License-Identifier: LGPL-2.1-or-later
 *
 *  OpenX6X00 Turbo - SigLab v2 Wideband RF & IQ Forensics Orchestrator
 *  Combines 100 kHz IQ multi-packet baseband forensics (auto-coupled Butterworth LPF,
 *  peak-locked NCO, 48-packet rolling stats, R^2-gated FMCW chirp, impulsive crest)
 *  with 1024-pt RF spectrum purity (OBW99, ACPR, symmetry, harmonic comb) and
 *  bridges to continuous audio forensics (siglab_audio.c) & classifier (siglab_classify.c).
 */

#include "siglab_internal.h"
#include "siglab_comint.h"
#include "radio_types.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define IQ_HIST_LEN  48     /* ~1.7 s rolling packet-level history @ 27.85 pkt/s */
#define RF_FLUX_LEN  16

typedef struct {
    float mean_amp;
    float peak_amp;
    float min_amp;
} iq_pkt_stat_t;

typedef struct {
    float b0, b1, b2, a1, a2;
    float z1r, z2r, z1i, z2i;
} rf_biquad_t;

static atomic_bool g_active    = false;
static atomic_bool g_hold      = false;
static atomic_int  g_cursor_hz = 0;
static atomic_int  g_bw_mode   = SIGLAB_BW_AUTO;

/* Atomic bridge from Spectrum -> IQ engine (auto LPF & peak-locked NCO) */
static atomic_int  g_auto_roi_hz  = 3000;
static atomic_int  g_auto_peak_hz      = 0;
static atomic_int  g_radio_mode        = radio_mode_usb;
static atomic_int  g_filter_from       = 100;
static atomic_int  g_filter_to         = 2800;
static atomic_int  g_span_hz           = 100000;
static atomic_bool g_rf_hold_clear_req = false;
static atomic_bool g_rf_roi_reset_req  = false;
static atomic_bool g_reclassify_req    = false;
static atomic_bool g_subchan_mode      = false;
static atomic_bool g_cma_view          = false;

/* Wideband 2D Waterfall Signal Extractor (±48 kHz persistent emission tracker) */
static siglab_emit_t g_emits[SIGLAB_MAX_EMITS];
static float         g_emit_miss[SIGLAB_MAX_EMITS];
static int           g_emit_n = 0;

static pthread_mutex_t g_rep_lock = PTHREAD_MUTEX_INITIALIZER;
static siglab_report_t g_rep;
static float           g_rf_hold[SIGLAB_RF_BINS];
static bool            g_rf_hold_init  = false;
static uint32_t        g_last_center   = 0;
static uint32_t        g_anchor_center = 0;
static int32_t         g_anchor_cursor = 0;
static bool            g_last_tx       = false;
static int             g_last_rmode    = -1;
static uint32_t        g_seq           = 0;
static int             g_peak_cycle    = 0;

/* Wideband IQ snapshot + 48-packet rolling history */
static pthread_mutex_t g_iq_lock = PTHREAD_MUTEX_INITIALIZER;
static struct {
    bool          valid;
    float         env_sigma;
    float         env_kurt;
    float         am_pos_pct;
    float         am_neg_pct;
    float         freq_sigma_hz;
    float         chirp_khz_s;
    float         chirp_r2;
    float         iq_bimodal;
    float         iq_duty;
    float         iq_imp_crest;
    float         iq_re[SIGLAB_IQ_PTS];
    float         iq_im[SIGLAB_IQ_PTS];
    float         env_trace[SIGLAB_TRACE_PTS];
    float         freq_trace[SIGLAB_TRACE_PTS];
    iq_pkt_stat_t hist[IQ_HIST_LEN];
    int           hist_pos;
    int           hist_n;
} g_iq;

/* RF ROI amplitude rolling buffer for off-VFO voice vs steady digital */
static float g_rf_roi_amp[RF_FLUX_LEN];
static int   g_rf_roi_pos = 0;
static int   g_rf_roi_n   = 0;

static float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

/* O(N) in-place Hoare quickselect (zero qsort callback overhead on Cortex-A7) */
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

static void rf_biquad_set_lpf(rf_biquad_t *q, float fc_hz, float fs_hz) {
    float f = clampf(fc_hz, 200.0f, 0.42f * fs_hz);
    float w0 = 2.0f * (float)M_PI * f / fs_hz;
    float cw = cosf(w0), sw = sinf(w0);
    float alpha = sw / 1.41421356f;
    float a0 = 1.0f + alpha;
    q->b0 = ((1.0f - cw) * 0.5f) / a0;
    q->b1 = (1.0f - cw) / a0;
    q->b2 = q->b0;
    q->a1 = (-2.0f * cw) / a0;
    q->a2 = (1.0f - alpha) / a0;
    q->z1r = q->z2r = q->z1i = q->z2i = 0.0f;
}

static inline void rf_biquad_step(rf_biquad_t *q, float xr, float xi, float *yr, float *yi) {
    float or_ = q->b0 * xr + q->z1r;
    q->z1r    = q->b1 * xr - q->a1 * or_ + q->z2r;
    q->z2r    = q->b2 * xr - q->a2 * or_;

    float oi_ = q->b0 * xi + q->z1i;
    q->z1i    = q->b1 * xi - q->a1 * oi_ + q->z2i;
    q->z2i    = q->b2 * xi - q->a2 * oi_;

    *yr = or_;
    *yi = oi_;
}

static float bw_mode_hz(siglab_bw_t bw) {
    switch (bw) {
        case SIGLAB_BW_1K:  return 1000.0f;
        case SIGLAB_BW_3K:  return 3000.0f;
        case SIGLAB_BW_6K:  return 6000.0f;
        case SIGLAB_BW_12K: return 12000.0f;
        case SIGLAB_BW_24K: return 24000.0f;
        default:            return 0.0f;
    }
}

static void reset_iq_history(void) {
    pthread_mutex_lock(&g_iq_lock);
    g_iq.hist_pos = 0;
    g_iq.hist_n   = 0;
    pthread_mutex_unlock(&g_iq_lock);
    atomic_store_explicit(&g_rf_roi_reset_req, true, memory_order_release);
}

/* ==================== Lifecycle & GUI controls ==================== */

void siglab_open(void) {
    siglab_audio_init();
    siglab_audio_reset();
    siglab_classify_reset();
    siglab_comint_start();
    siglab_comint_reset();

    pthread_mutex_lock(&g_rep_lock);
    memset(&g_rep, 0, sizeof(g_rep));
    memset(g_emits, 0, sizeof(g_emits));
    memset(g_emit_miss, 0, sizeof(g_emit_miss));
    g_emit_n = 0;
    g_rep.cyc_max_hz = 275.0f;
    g_rep.aud_max_hz = SIGLAB_AUD_MAX_HZ;
    g_rep.fhist_span_hz = 400.0f;
    snprintf(g_rep.cyc_tag, sizeof(g_rep.cyc_tag), "--");
    g_rf_hold_init  = false;
    g_last_center   = 0;
    g_anchor_center = 0;
    g_anchor_cursor = 0;
    g_last_tx       = false;
    g_last_rmode    = -1;
    g_seq           = 0;
    g_peak_cycle    = 0;
    pthread_mutex_unlock(&g_rep_lock);

    pthread_mutex_lock(&g_iq_lock);
    memset(&g_iq, 0, sizeof(g_iq));
    pthread_mutex_unlock(&g_iq_lock);

    atomic_store_explicit(&g_rf_hold_clear_req, true, memory_order_release);
    atomic_store_explicit(&g_rf_roi_reset_req,  true, memory_order_release);
    atomic_store_explicit(&g_cursor_hz, 0, memory_order_relaxed);
    atomic_store_explicit(&g_hold, false, memory_order_relaxed);
    atomic_store_explicit(&g_active, true, memory_order_release);
}

void siglab_close(void) {
    atomic_store_explicit(&g_active, false, memory_order_release);
    siglab_comint_stop();
}

bool siglab_is_active(void) {
    return atomic_load_explicit(&g_active, memory_order_acquire);
}

void siglab_set_radio_ctx(int radio_mode, int32_t filter_from_hz, int32_t filter_to_hz) {
    atomic_store_explicit(&g_radio_mode,  radio_mode,     memory_order_relaxed);
    atomic_store_explicit(&g_filter_from, filter_from_hz, memory_order_relaxed);
    atomic_store_explicit(&g_filter_to,   filter_to_hz,   memory_order_relaxed);

    /* Derive active audio passband [lo, hi] Hz for stopband-immune audio noise floor */
    int32_t pb_lo = (int32_t)SIGLAB_AUD_MIN_HZ;
    int32_t pb_hi = (int32_t)SIGLAB_AUD_MAX_HZ;
    int32_t bw    = abs(filter_to_hz - filter_from_hz);
    if (bw >= 120) {
        if (radio_mode >= radio_mode_am) {
            pb_lo = (int32_t)SIGLAB_AUD_MIN_HZ;
            pb_hi = bw / 2;
        } else if (radio_mode == radio_mode_lsb || radio_mode == radio_mode_lsb_dig || radio_mode == radio_mode_cwr) {
            if (filter_to_hz <= 0 && filter_from_hz < filter_to_hz) {
                pb_lo = -filter_to_hz;
                pb_hi = -filter_from_hz;
            } else if (filter_from_hz >= 0 && filter_to_hz > filter_from_hz) {
                pb_lo = filter_from_hz;
                pb_hi = filter_to_hz;
            } else {
                pb_lo = (int32_t)SIGLAB_AUD_MIN_HZ;
                pb_hi = pb_lo + bw;
            }
        } else {
            if (filter_from_hz >= 0 && filter_to_hz > filter_from_hz) {
                pb_lo = filter_from_hz;
                pb_hi = filter_to_hz;
            } else {
                pb_lo = (int32_t)SIGLAB_AUD_MIN_HZ;
                pb_hi = pb_lo + bw;
            }
        }
    }
    siglab_audio_set_passband(pb_lo, pb_hi);
}

void siglab_set_cursor_hz(int32_t offset_hz) {
    int32_t span = atomic_load_explicit(&g_span_hz, memory_order_relaxed);
    int32_t lim  = (span >= 4000) ? (int32_t)((int64_t)span * 46 / 100) : 46000;
    if (offset_hz < -lim) offset_hz = -lim;
    if (offset_hz >  lim) offset_hz =  lim;
    int32_t prev = atomic_exchange_explicit(&g_cursor_hz, offset_hz, memory_order_relaxed);
    if (abs(offset_hz - prev) > 350) reset_iq_history();
}

int32_t siglab_get_cursor_hz(void) {
    return atomic_load_explicit(&g_cursor_hz, memory_order_relaxed);
}

void siglab_set_bw(siglab_bw_t bw) {
    if (bw >= SIGLAB_BW_COUNT) bw = SIGLAB_BW_AUTO;
    atomic_store_explicit(&g_bw_mode, (int)bw, memory_order_relaxed);
}

siglab_bw_t siglab_get_bw(void) {
    return (siglab_bw_t)atomic_load_explicit(&g_bw_mode, memory_order_relaxed);
}

const char *siglab_bw_name(siglab_bw_t bw) {
    switch (bw) {
        case SIGLAB_BW_AUTO: return "Auto";
        case SIGLAB_BW_1K:   return "1 kHz";
        case SIGLAB_BW_3K:   return "3 kHz";
        case SIGLAB_BW_6K:   return "6 kHz";
        case SIGLAB_BW_12K:  return "12 kHz";
        case SIGLAB_BW_24K:  return "24 kHz";
        default:             return "Auto";
    }
}

int32_t siglab_snap_next_peak(void) {
    int32_t cur = atomic_load_explicit(&g_cursor_hz, memory_order_relaxed);
    int32_t off = 0;
    pthread_mutex_lock(&g_rep_lock);
    if (g_rep.peak_n > 0) {
        int picked = g_peak_cycle % g_rep.peak_n;
        /* Skip peaks within 700 Hz of current cursor so live SNR jitter never oscillates on 2 peaks */
        if (g_rep.peak_n > 1) {
            for (int k = 0; k < g_rep.peak_n; k++) {
                int cand = (g_peak_cycle + k) % g_rep.peak_n;
                if (abs(g_rep.peaks[cand].offset_hz - cur) > 700) {
                    picked = cand;
                    break;
                }
            }
        }
        g_peak_cycle = (picked + 1) % g_rep.peak_n;
        off = g_rep.peaks[picked].offset_hz;
    }
    pthread_mutex_unlock(&g_rep_lock);
    siglab_set_cursor_hz(off);
    return off;
}

void siglab_clear_peak_hold(void) {
    atomic_store_explicit(&g_rf_hold_clear_req, true, memory_order_release);
}

void siglab_set_hold(bool hold) {
    atomic_store_explicit(&g_hold, hold, memory_order_relaxed);
}

bool siglab_get_hold(void) {
    return atomic_load_explicit(&g_hold, memory_order_relaxed);
}

void siglab_trigger_scf(bool high_rate) {
    siglab_comint_trigger_scf(high_rate);
}

void siglab_request_capture(void) {
    siglab_comint_request_capture();
}

void siglab_set_subchan_mode(bool narrow_isolate) {
    atomic_store_explicit(&g_subchan_mode, narrow_isolate, memory_order_relaxed);
    siglab_audio_set_subchan_mode(narrow_isolate);
}

bool siglab_get_subchan_mode(void) {
    return atomic_load_explicit(&g_subchan_mode, memory_order_relaxed);
}

void siglab_set_cma_view(bool show_cma) {
    atomic_store_explicit(&g_cma_view, show_cma, memory_order_relaxed);
}

bool siglab_get_cma_view(void) {
    return atomic_load_explicit(&g_cma_view, memory_order_relaxed);
}

void siglab_request_reclassify(void) {
    atomic_store_explicit(&g_reclassify_req, true, memory_order_release);
}

bool siglab_get_report(siglab_report_t *out) {
    if (!out) return false;
    pthread_mutex_lock(&g_rep_lock);
    bool ok = g_rep.valid;
    if (ok) *out = g_rep;
    pthread_mutex_unlock(&g_rep_lock);
    return ok;
}

/* ==================== Engine B tap ==================== */

void siglab_push_audio(unsigned int n, float *samples) {
    if (!siglab_is_active() || atomic_load_explicit(&g_hold, memory_order_relaxed))
        return;
    siglab_audio_push(n, samples);
}

/* ==================== Engine A1: 100 kHz Complex IQ Forensics ==================== */

void siglab_push_iq(const float *iq_interleaved, uint16_t n_complex, uint32_t span_hz, uint32_t center_hz, bool tx) {
    (void)center_hz; (void)tx;
    if (!siglab_is_active() || atomic_load_explicit(&g_hold, memory_order_relaxed))
        return;
    if (!iq_interleaved || n_complex < 64 || span_hz < 1000)
        return;

    float   fs      = (float)span_hz;
    int32_t cur_hz  = atomic_load_explicit(&g_cursor_hz, memory_order_relaxed);
    int32_t pk_hz   = atomic_load_explicit(&g_auto_peak_hz, memory_order_relaxed);
    int32_t roi_hz  = atomic_load_explicit(&g_auto_roi_hz, memory_order_relaxed);
    float   user_bw = bw_mode_hz(siglab_get_bw());
    float   eff_bw  = (user_bw > 0.0f) ? user_bw : (float)roi_hz;

    /* Lock NCO to refined peak_off_hz if inside active ROI -> stops spinning constellation! */
    int32_t mix_hz = (abs(pk_hz - cur_hz) <= (int32_t)(0.55f * eff_bw) + 400) ? pk_hz : cur_hz;
    /* Couple Butterworth LPF cutoff to eff_bw so wide 10-40 kHz OTHR chirps aren't filtered out! */
    float   cutoff_hz = clampf(0.65f * eff_bw, 600.0f, 0.40f * fs);

    rf_biquad_t lpf;
    rf_biquad_set_lpf(&lpf, cutoff_hz, fs);

    float w_nco = -2.0f * (float)M_PI * (float)mix_hz / fs;
    float cs = cosf(w_nco), sn = sinf(w_nco);
    float nr = 1.0f, ni = 0.0f;

    int n = n_complex > 1024 ? 1024 : (int)n_complex;
    float br[1024], bi[1024], amp[1024], fi[1024];

    for (int i = 0; i < n; i++) {
        float xr = iq_interleaved[2 * i];
        float xi = iq_interleaved[2 * i + 1];
        float mr = xr * nr - xi * ni;
        float mi = xr * ni + xi * nr;
        float tr = nr * cs - ni * sn;
        ni = nr * sn + ni * cs;
        nr = tr;
        if ((i & 31) == 31) {
            float inv = 1.0f / sqrtf(nr * nr + ni * ni + 1e-12f);
            nr *= inv; ni *= inv;
        }
        rf_biquad_step(&lpf, mr, mi, &br[i], &bi[i]);
    }

    /* Scale startup skip to Butterworth LPF settling (~0.5*fs/fc) so narrow 600 Hz LPF doesn't dip env_trace */
    int skip = (n > 128) ? (int)(0.5f * fs / cutoff_hz) : 8;
    if (skip < 24 && n > 128) skip = 24;
    if (skip > n / 4) skip = n / 4;
    int m = n - skip;
    if (m < 32) return;

    float sum_a = 0.0f, sum_a2 = 0.0f, max_a = 1e-9f, min_a = 1e9f;
    float amp_sorted[1024];
    for (int i = 0; i < m; i++) {
        float r = br[skip + i], im = bi[skip + i];
        float a = sqrtf(r * r + im * im);
        amp[i] = a;
        amp_sorted[i] = a;
        sum_a  += a;
        sum_a2 += a * a;
        if (a > max_a) max_a = a;
        if (a < min_a) min_a = a;
    }
    float mean_a = sum_a / (float)m;
    float rms_a  = sqrtf(fmaxf(sum_a2 / (float)m, 1e-18f));
    if (mean_a < 1e-7f) return;

    float a99 = select_kth_f32(amp_sorted, m, (m * 99) / 100);
    float a95 = select_kth_f32(amp_sorted, m, (m * 95) / 100);
    float a05 = select_kth_f32(amp_sorted, m, (m * 5)  / 100);
    float imp_crest = 20.0f * log10f(a99 / (rms_a + 1e-12f) + 1e-6f);

    float m2 = 0.0f, m4 = 0.0f;
    for (int i = 0; i < m; i++) {
        float d = (amp[i] - mean_a) / mean_a;
        float d2 = d * d;
        m2 += d2;
        m4 += d2 * d2;
    }
    m2 /= (float)m;
    m4 /= (float)m;
    float pkt_esig = sqrtf(fmaxf(m2, 0.0f));
    float pkt_kurt = (m2 > 1e-6f) ? clampf(m4 / (m2 * m2), 0.5f, 30.0f) : 1.5f;

    /* Instantaneous frequency + wrap-tolerant R^2-gated linear chirp regression */
    float dt = 1.0f / fs;
    for (int i = 1; i < m; i++) {
        float r0 = br[skip + i - 1], i0 = bi[skip + i - 1];
        float r1 = br[skip + i],     i1 = bi[skip + i];
        float dr = r1 * r0 + i1 * i0;
        float di = i1 * r0 - r1 * i0;
        fi[i] = atan2f(di, dr) * (fs / (2.0f * (float)M_PI));
    }
    fi[0] = fi[1];

    /* Find longest contiguous segment without a sawtooth chirp reset jump (|df| > 4 kHz/sample) */
    int seg_l = 1, seg_r = 1, best_l = 1, best_r = 1;
    for (int i = 2; i < m; i++) {
        if (fabsf(fi[i] - fi[i - 1]) > 0.04f * fs) {
            if (seg_r - seg_l > best_r - best_l) { best_l = seg_l; best_r = seg_r; }
            seg_l = i + 2;
            seg_r = seg_l;
        } else {
            seg_r = i;
        }
    }
    if (seg_r - seg_l > best_r - best_l) { best_l = seg_l; best_r = seg_r; }
    if (best_r >= m) best_r = m - 1;

    float sum_f = 0.0f, sum_t = 0.0f, sum_tt = 0.0f, sum_tf = 0.0f;
    int   f_cnt = 0;
    for (int i = best_l; i <= best_r; i++) {
        if (amp[i] > 0.35f * mean_a) {
            float t = (float)(i - best_l) * dt;
            sum_t  += t;
            sum_f  += fi[i];
            sum_tt += t * t;
            sum_tf += t * fi[i];
            f_cnt++;
        }
    }

    float mean_f = (f_cnt > 8) ? (sum_f / (float)f_cnt) : 0.0f;
    float f_var  = 0.0f;
    for (int i = best_l; i <= best_r; i++) {
        if (amp[i] > 0.35f * mean_a) {
            float df = fi[i] - mean_f;
            f_var += df * df;
        }
    }
    float freq_sig = (f_cnt > 8) ? sqrtf(fmaxf(f_var / (float)f_cnt, 0.0f)) : 0.0f;

    float chirp_khz_s = 0.0f, chirp_r2 = 0.0f;
    if (f_cnt > 24) {
        float den = (float)f_cnt * sum_tt - sum_t * sum_t;
        if (fabsf(den) > 1e-12f) {
            float slope = ((float)f_cnt * sum_tf - sum_t * sum_f) / den;
            float icpt  = (sum_f - slope * sum_t) / (float)f_cnt;
            float ss_res = 0.0f, ss_tot = 1e-9f;
            for (int i = best_l; i <= best_r; i++) {
                if (amp[i] > 0.35f * mean_a) {
                    float t = (float)(i - best_l) * dt;
                    float res = fi[i] - (icpt + slope * t);
                    float tot = fi[i] - mean_f;
                    ss_res += res * res;
                    ss_tot += tot * tot;
                }
            }
            float r2 = clampf(1.0f - ss_res / ss_tot, 0.0f, 1.0f);
            chirp_r2 = r2;
            if (r2 >= 0.35f) chirp_khz_s = clampf(slope * 1e-3f, -5000.0f, 5000.0f);
        }
    }

    /* Update 48-packet (~1.7 s) rolling history for long-window AM depth, off-VFO CW & voice! */
    float iq_re[SIGLAB_IQ_PTS], iq_im[SIGLAB_IQ_PTS];
    float env_tr[SIGLAB_TRACE_PTS], frq_tr[SIGLAB_TRACE_PTS];
    for (int i = 0; i < SIGLAB_IQ_PTS; i++) {
        int s = skip + (i * (m - 1)) / (SIGLAB_IQ_PTS - 1);
        /* Derotate by mean_f to stabilize off-VFO constellation */
        float ph = -2.0f * (float)M_PI * mean_f * ((float)(s - skip) * dt);
        float cp = cosf(ph), sp = sinf(ph);
        float rr = br[s] * cp - bi[s] * sp;
        float ii = br[s] * sp + bi[s] * cp;
        iq_re[i] = clampf(rr / max_a, -1.0f, 1.0f);
        iq_im[i] = clampf(ii / max_a, -1.0f, 1.0f);
    }
    float f_scale = fmaxf(cutoff_hz, 800.0f);
    for (int i = 0; i < SIGLAB_TRACE_PTS; i++) {
        int s = (i * (m - 1)) / (SIGLAB_TRACE_PTS - 1);
        env_tr[i] = clampf(amp[s] / max_a, 0.0f, 1.0f);
        frq_tr[i] = clampf((fi[s] - mean_f) / f_scale, -1.0f, 1.0f);
    }

    pthread_mutex_lock(&g_iq_lock);
    g_iq.hist[g_iq.hist_pos].mean_amp = mean_a;
    g_iq.hist[g_iq.hist_pos].peak_amp = a95;
    g_iq.hist[g_iq.hist_pos].min_amp  = a05;
    g_iq.hist_pos = (g_iq.hist_pos + 1) % IQ_HIST_LEN;
    if (g_iq.hist_n < IQ_HIST_LEN) g_iq.hist_n++;

    /* Aggregate 48-packet rolling envelope stats (1.7 s window!) */
    float long_esig = pkt_esig, am_pos = 0.0f, am_neg = 0.0f;
    float iq_bimodal = 0.0f, iq_duty = 0.5f;
    int hn = g_iq.hist_n;
    if (hn >= 6) {
        float hm[IQ_HIST_LEN], hpk[IQ_HIST_LEN], hmn[IQ_HIST_LEN];
        float hsum = 0.0f;
        for (int i = 0; i < hn; i++) {
            hm[i]  = g_iq.hist[i].mean_amp;
            hpk[i] = g_iq.hist[i].peak_amp;
            hmn[i] = g_iq.hist[i].min_amp;
            hsum  += hm[i];
        }
        float hmean = hsum / (float)hn;
        float hvar  = 0.0f;
        for (int i = 0; i < hn; i++) { float d = (hm[i] - hmean) / (hmean + 1e-9f); hvar += d * d; }
        long_esig = fmaxf(pkt_esig, sqrtf(hvar / (float)hn));

        float p95 = select_kth_f32(hpk, hn, (hn * 92) / 100);
        float p05 = select_kth_f32(hmn, hn, (hn * 8)  / 100);
        am_pos = clampf((p95 - hmean) / (hmean + 1e-9f) * 100.0f, 0.0f, 160.0f);
        am_neg = clampf((hmean - p05) / (hmean + 1e-9f) * 100.0f, 0.0f, 100.0f);

        /* Off-VFO CW bimodality across packets */
        float e10 = select_kth_f32(hm, hn, (hn * 10) / 100);
        float e90 = select_kth_f32(hm, hn, (hn * 90) / 100);
        float contr = (e90 - e10) / (e90 + 1e-9f);
        float lo_b = e10 + 0.30f * (e90 - e10);
        float hi_b = e10 + 0.70f * (e90 - e10);
        float th   = e10 + 0.48f * (e90 - e10);
        int mid_c = 0, on_c = 0;
        for (int i = 0; i < hn; i++) {
            if (hm[i] > lo_b && hm[i] < hi_b) mid_c++;
            if (hm[i] >= th) on_c++;
        }
        iq_duty = (float)on_c / (float)hn;
        float sharp = clampf((0.35f - (float)mid_c / (float)hn) / 0.28f, 0.0f, 1.0f);
        float cok   = clampf((contr - 0.40f) / 0.45f, 0.0f, 1.0f);
        iq_bimodal = sharp * cok * ((iq_duty >= 0.15f && iq_duty <= 0.80f) ? 1.0f : 0.3f);
    } else {
        am_pos = clampf((a95 - mean_a) / mean_a * 100.0f, 0.0f, 160.0f);
        am_neg = clampf((mean_a - a05) / mean_a * 100.0f, 0.0f, 100.0f);
    }

    float em = g_iq.valid ? 0.30f : 1.0f;
    g_iq.valid         = true;
    g_iq.env_sigma     = g_iq.env_sigma     * (1.0f - em) + long_esig   * em;
    g_iq.env_kurt      = g_iq.env_kurt      * (1.0f - em) + pkt_kurt    * em;
    g_iq.am_pos_pct    = g_iq.am_pos_pct    * (1.0f - em) + am_pos      * em;
    g_iq.am_neg_pct    = g_iq.am_neg_pct    * (1.0f - em) + am_neg      * em;
    g_iq.freq_sigma_hz = g_iq.freq_sigma_hz * (1.0f - em) + freq_sig    * em;
    g_iq.chirp_khz_s   = g_iq.chirp_khz_s   * (1.0f - em) + chirp_khz_s * em;
    g_iq.chirp_r2      = g_iq.chirp_r2      * (1.0f - em) + chirp_r2    * em;
    g_iq.iq_bimodal    = g_iq.iq_bimodal    * (1.0f - em) + iq_bimodal  * em;
    g_iq.iq_duty       = g_iq.iq_duty       * (1.0f - em) + iq_duty     * em;
    g_iq.iq_imp_crest  = g_iq.iq_imp_crest  * (1.0f - em) + imp_crest   * em;
    memcpy(g_iq.iq_re, iq_re, sizeof(iq_re));
    memcpy(g_iq.iq_im, iq_im, sizeof(iq_im));
    memcpy(g_iq.env_trace, env_tr, sizeof(env_tr));
    memcpy(g_iq.freq_trace, frq_tr, sizeof(frq_tr));
    pthread_mutex_unlock(&g_iq_lock);
}

/* ==================== Harmonic / SMPS RFI Comb Detector ==================== */

typedef struct {
    siglab_peak_t pk;
    float         prom_db;  /* height above both ±5-bin shoulders (high for discrete spurs, low on AM sidebands) */
} cand_peak_t;

static void detect_rfi_comb(const cand_peak_t *peaks, int np, int32_t target_off_hz,
                            float target_db, float target_prom,
                            int *count_out, float *step_out, int32_t *base_out, bool *on_cursor_out) {
    *count_out     = 0;
    *step_out      = 0.0f;
    *base_out      = 0;
    *on_cursor_out = false;
    if (np < 3) return;

    /* Filter to sharp discrete peaks only (rejects broad ripples inside AM/SSB modulation sidebands!) */
    cand_peak_t sharp[24];
    int m = 0;
    for (int i = 0; i < np && m < 24; i++) {
        if (peaks[i].prom_db >= 5.5f) sharp[m++] = peaks[i];
    }
    if (m < 3) return;

    for (int i = 0; i < m; i++)
        for (int j = i + 1; j < m; j++)
            if (sharp[j].pk.offset_hz < sharp[i].pk.offset_hz) {
                cand_peak_t t = sharp[i]; sharp[i] = sharp[j]; sharp[j] = t;
            }

    int     best_c    = 0;
    float   best_step = 0.0f;
    int32_t best_base = 0;
    float   best_db   = -200.0f;
    for (int i = 0; i < m; i++) {
        for (int j = i + 1; j < m; j++) {
            float step = (float)(sharp[j].pk.offset_hz - sharp[i].pk.offset_hz);
            if (step < 1500.0f || step > 35000.0f) continue;
            /* Real SMPS comb teeth have comparable amplitudes (rejects +52 dB local AM vs +12 dB neighbors!) */
            if (fabsf(sharp[j].pk.power_db - sharp[i].pk.power_db) > 18.0f) continue;
            float ref_db = 0.5f * (sharp[i].pk.power_db + sharp[j].pk.power_db);
            int   cnt    = 2;
            float tol    = clampf(step * 0.025f, 200.0f, 450.0f);
            for (int k = 0; k < m; k++) {
                if (k == i || k == j) continue;
                if (fabsf(sharp[k].pk.power_db - ref_db) > 18.0f) continue;
                float ratio = (float)(sharp[k].pk.offset_hz - sharp[i].pk.offset_hz) / step;
                float near  = roundf(ratio);
                if (near == 0.0f || fabsf(near) > 8.0f) continue;
                if (fabsf((float)(sharp[k].pk.offset_hz - sharp[i].pk.offset_hz) - near * step) <= tol) cnt++;
            }
            if (cnt > best_c) {
                best_c    = cnt;
                best_step = step;
                best_base = sharp[i].pk.offset_hz;
                best_db   = ref_db;
            }
        }
    }
    if (best_c >= 3) {
        *count_out = best_c;
        *step_out  = best_step;
        *base_out  = best_base;
        float tol  = clampf(best_step * 0.025f, 200.0f, 450.0f);
        float near = roundf((float)(target_off_hz - best_base) / best_step);
        if (target_prom >= 5.5f &&
            fabsf(target_db - best_db) <= 18.0f &&
            fabsf((float)(target_off_hz - best_base) - near * best_step) <= tol) {
            *on_cursor_out = true;
        }
    }
}

/* ==================== Engine A2: RF Spectrum Purity + Report Assembly ==================== */

/* ---- Wideband 2D Waterfall Signal Extractor (±48 kHz persistent emission tracker) ---- */
static void update_signal_extractor(const float *db_psd, int n, float bin_hz, float noise_db,
                                    int comb_count, float comb_step, int32_t comb_base, bool reset_tracks) {
    if (reset_tracks) {
        memset(g_emits, 0, sizeof(g_emits));
        memset(g_emit_miss, 0, sizeof(g_emit_miss));
        g_emit_n = 0;
    }

    int margin = n / 25;
    if (margin < 6) margin = 6;
    float thr = noise_db + 7.5f;
    int   max_gap = (int)fmaxf(1.0f, 240.0f / bin_hz);

    typedef struct { int32_t c_hz; float bw_hz; float snr_db; char tag[12]; } det_emit_t;
    det_emit_t dets[24];
    int n_det = 0;

    int b = margin;
    while (b < n - margin && n_det < 24) {
        if (db_psd[b] < thr) { b++; continue; }
        int b0 = b, b1 = b, gap = 0, pk_b = b;
        float pk_v = db_psd[b];
        b++;
        while (b < n - margin) {
            if (db_psd[b] >= thr) {
                b1 = b;
                gap = 0;
                if (db_psd[b] > pk_v) { pk_v = db_psd[b]; pk_b = b; }
            } else {
                if (++gap > max_gap) break;
            }
            b++;
        }
        float snr = pk_v - noise_db;
        if (snr < 9.0f) continue;
        float bw = (float)(b1 - b0 + 1) * bin_hz;
        int32_t c_hz = (int32_t)lrintf((((float)(b0 + b1) * 0.5f) - (float)n * 0.5f) * bin_hz);

        const char *tag = "FSK";
        bool on_comb = false;
        if (comb_count >= 3 && comb_step >= 1500.0f) {
            float k_f = ((float)c_hz - (float)comb_base) / comb_step;
            float err = fabsf(k_f - roundf(k_f)) * comb_step;
            if (err <= 320.0f) on_comb = true;
        }
        if (on_comb && bw < 1400.0f) tag = "COMB";
        else if (bw >= 7500.0f)      tag = "RADR";
        else if (bw >= 4200.0f)      tag = "WIDE";
        else if (bw >= 1700.0f) {
            float pk_off = ((float)pk_b - 0.5f * (float)(b0 + b1)) / (float)(b1 - b0 + 1);
            float sh_l = (pk_b >= 4) ? db_psd[pk_b - 4] : noise_db;
            float sh_r = (pk_b + 4 < n) ? db_psd[pk_b + 4] : noise_db;
            tag = (fabsf(pk_off) < 0.16f && (pk_v - fmaxf(sh_l, sh_r)) >= 7.0f) ? "AM" : "SSB";
        } else if (bw < 190.0f) {
            tag = "CW";
        }

        dets[n_det].c_hz   = c_hz;
        dets[n_det].bw_hz  = bw;
        dets[n_det].snr_db = snr;
        snprintf(dets[n_det].tag, sizeof(dets[n_det].tag), "%s", tag);
        n_det++;
    }

    bool matched_det[24];
    memset(matched_det, 0, sizeof(matched_det));

    /* Associate detections to existing tracks */
    for (int i = 0; i < g_emit_n; i++) {
        int   best_d = -1;
        float best_dist = 1e9f;
        for (int d = 0; d < n_det; d++) {
            if (matched_det[d]) continue;
            float dist = fabsf((float)(dets[d].c_hz - g_emits[i].center_hz));
            float gate = fmaxf(450.0f, 0.55f * (dets[d].bw_hz + g_emits[i].bw_hz));
            if (dist <= gate && dist < best_dist) { best_dist = dist; best_d = d; }
        }
        if (best_d >= 0) {
            matched_det[best_d] = true;
            if (!g_emits[i].active) g_emits[i].bursts++;
            g_emits[i].active    = true;
            g_emits[i].center_hz = (int32_t)lrintf((float)g_emits[i].center_hz * 0.70f + (float)dets[best_d].c_hz * 0.30f);
            g_emits[i].bw_hz     = g_emits[i].bw_hz * 0.75f + dets[best_d].bw_hz * 0.25f;
            g_emits[i].snr_db    = g_emits[i].snr_db * 0.65f + dets[best_d].snr_db * 0.35f;
            g_emits[i].age_s    += 0.036f;
            snprintf(g_emits[i].tag, sizeof(g_emits[i].tag), "%s", dets[best_d].tag);
            g_emit_miss[i] = 0.0f;
        } else {
            g_emits[i].active = false;
            g_emit_miss[i]   += 0.036f;
        }
    }

    /* Evict tracks missing > 3.5 s */
    int out_n = 0;
    for (int i = 0; i < g_emit_n; i++) {
        if (g_emit_miss[i] <= 3.5f) {
            if (out_n != i) {
                g_emits[out_n]     = g_emits[i];
                g_emit_miss[out_n] = g_emit_miss[i];
            }
            out_n++;
        }
    }
    g_emit_n = out_n;

    /* Spawn new tracks for unmatched detections */
    for (int d = 0; d < n_det; d++) {
        if (matched_det[d]) continue;
        int slot = -1;
        if (g_emit_n < SIGLAB_MAX_EMITS) {
            slot = g_emit_n++;
        } else {
            float worst = dets[d].snr_db;
            for (int i = 0; i < g_emit_n; i++) {
                float sc = g_emits[i].snr_db - (g_emits[i].active ? 0.0f : 12.0f);
                if (sc < worst) { worst = sc; slot = i; }
            }
        }
        if (slot >= 0) {
            g_emits[slot].center_hz = dets[d].c_hz;
            g_emits[slot].bw_hz     = dets[d].bw_hz;
            g_emits[slot].snr_db    = dets[d].snr_db;
            g_emits[slot].age_s     = 0.036f;
            g_emits[slot].bursts    = 1;
            g_emits[slot].active    = true;
            snprintf(g_emits[slot].tag, sizeof(g_emits[slot].tag), "%s", dets[d].tag);
            g_emit_miss[slot] = 0.0f;
        }
    }

    /* Sort tracks: active first, then strongest SNR */
    for (int i = 0; i < g_emit_n; i++) {
        for (int j = i + 1; j < g_emit_n; j++) {
            bool swap = (!g_emits[i].active && g_emits[j].active) ||
                        (g_emits[i].active == g_emits[j].active && g_emits[j].snr_db > g_emits[i].snr_db);
            if (swap) {
                siglab_emit_t te = g_emits[i]; g_emits[i] = g_emits[j]; g_emits[j] = te;
                float tm = g_emit_miss[i]; g_emit_miss[i] = g_emit_miss[j]; g_emit_miss[j] = tm;
            }
        }
    }
}

void siglab_push_spectrum(const float *lin_psd, const float *db_psd, uint16_t n_bins, uint32_t span_hz,
                          uint32_t center_hz, bool tx) {
    if (!siglab_is_active() || atomic_load_explicit(&g_hold, memory_order_relaxed))
        return;
    if (!lin_psd || !db_psd || n_bins < 64 || span_hz < 1000)
        return;

    atomic_store_explicit(&g_span_hz, (int)span_hz, memory_order_relaxed);

    int     n      = (int)n_bins;
    float   bin_hz = (float)span_hz / (float)n;
    int32_t cur_hz = atomic_load_explicit(&g_cursor_hz, memory_order_relaxed);
    int     rmode  = atomic_load_explicit(&g_radio_mode,  memory_order_relaxed);
    int32_t f_lo   = atomic_load_explicit(&g_filter_from, memory_order_relaxed);
    int32_t f_hi   = atomic_load_explicit(&g_filter_to,   memory_order_relaxed);
    int32_t f_bw   = abs(f_hi - f_lo);

    if (atomic_exchange_explicit(&g_rf_hold_clear_req, false, memory_order_acq_rel))
        g_rf_hold_init = false;
    /* Any VFO step shifts bin indices relative to center_hz -> clear peak-hold to prevent ghost smear */
    if (g_last_center != 0 && center_hz != g_last_center)
        g_rf_hold_init = false;

    /* Anchored jump detection catches BOTH sudden jumps AND smooth 100/250 Hz tuning sweeps! */
    if (g_anchor_center == 0) {
        g_anchor_center = center_hz;
        g_anchor_cursor = cur_hz;
    }
    bool reclass_req  = atomic_exchange_explicit(&g_reclassify_req, false, memory_order_acq_rel);
    bool vfo_jumped   = (abs((int32_t)center_hz - (int32_t)g_anchor_center) > 400);
    bool cur_jumped   = (abs(cur_hz - g_anchor_cursor) > 400);
    bool tx_changed   = (g_last_center != 0 && tx != g_last_tx);
    bool mode_changed = (g_last_rmode >= 0 && rmode != g_last_rmode);
    bool jumped       = reclass_req || vfo_jumped || cur_jumped || tx_changed || mode_changed;
    if (jumped) {
        g_anchor_center = center_hz;
        g_anchor_cursor = cur_hz;
        g_rf_hold_init  = false;
        reset_iq_history();
        if (reclass_req || vfo_jumped || tx_changed || mode_changed) {
            siglab_audio_reset();
            siglab_comint_reset();
        }
        if (reclass_req) {
            siglab_classify_reset();
        }
    }
    g_last_center = center_hz;
    g_last_tx     = tx;
    g_last_rmode  = rmode;

    /* 1. Robust noise floor (25th percentile via O(N) quickselect) */
    float sorted[2048];
    int   ns = n > 2048 ? 2048 : n;
    memcpy(sorted, db_psd, (size_t)ns * sizeof(float));
    float noise_db = select_kth_f32(sorted, ns, ns / 4);

    /* 2. Display-decimated RF spectrum + Peak Hold */
    float disp_rf[SIGLAB_RF_BINS];
    for (int i = 0; i < SIGLAB_RF_BINS; i++) {
        int b0 = (i * n) / SIGLAB_RF_BINS;
        int b1 = ((i + 1) * n) / SIGLAB_RF_BINS;
        if (b1 <= b0) b1 = b0 + 1;
        if (b1 > n)   b1 = n;
        float mx = db_psd[b0];
        for (int b = b0 + 1; b < b1; b++) if (db_psd[b] > mx) mx = db_psd[b];
        disp_rf[i] = mx;
        if (!g_rf_hold_init) g_rf_hold[i] = mx;
        else if (mx > g_rf_hold[i]) g_rf_hold[i] = mx;
    }
    g_rf_hold_init = true;

    /* 3. Span-wide peak scanner (collect up to 96 peaks + local ±5-bin prominence BEFORE sorting top 8!) */
    cand_peak_t all_peaks[96];
    int n_all = 0;
    int min_sep = (int)fmaxf(4.0f, 1200.0f / bin_hz);
    int margin  = n / 25;
    if (margin < 6) margin = 6;
    for (int b = margin; b < n - margin; b++) {
        float snr = db_psd[b] - noise_db;
        if (snr < 8.5f) continue;
        if (db_psd[b] >= db_psd[b - 1] && db_psd[b] >= db_psd[b + 1] &&
            db_psd[b] >= db_psd[b - 2] && db_psd[b] >= db_psd[b + 2]) {
            int32_t off = (int32_t)lrintf(((float)b - (float)n * 0.5f) * bin_hz);
            float   sh_hi = fmaxf(db_psd[b - 5], db_psd[b + 5]);
            float   prom  = db_psd[b] - sh_hi;
            if (n_all > 0 && abs(off - all_peaks[n_all - 1].pk.offset_hz) < (int32_t)(min_sep * bin_hz)) {
                if (db_psd[b] > all_peaks[n_all - 1].pk.power_db) {
                    all_peaks[n_all - 1].pk.offset_hz = off;
                    all_peaks[n_all - 1].pk.snr_db    = snr;
                    all_peaks[n_all - 1].pk.power_db  = db_psd[b];
                    all_peaks[n_all - 1].prom_db      = prom;
                }
            } else if (n_all < 96) {
                all_peaks[n_all].pk.offset_hz = off;
                all_peaks[n_all].pk.snr_db    = snr;
                all_peaks[n_all].pk.power_db  = db_psd[b];
                all_peaks[n_all].prom_db      = prom;
                n_all++;
            }
        }
    }
    for (int i = 0; i < n_all; i++)
        for (int j = i + 1; j < n_all; j++)
            if (all_peaks[j].pk.snr_db > all_peaks[i].pk.snr_db) {
                cand_peak_t t = all_peaks[i]; all_peaks[i] = all_peaks[j]; all_peaks[j] = t;
            }

    siglab_peak_t peaks[SIGLAB_MAX_PEAKS];
    int np = n_all > SIGLAB_MAX_PEAKS ? SIGLAB_MAX_PEAKS : n_all;
    for (int i = 0; i < np; i++) peaks[i] = all_peaks[i].pk;

    /* 4. ROI around cursor (sideband-aware Auto search window resists wrong-sideband neighbor hijack!) */
    int cbin = n / 2 + (int)lrintf((float)cur_hz / bin_hz);
    if (cbin < 4) cbin = 4;
    if (cbin > n - 5) cbin = n - 5;

    float user_bw = bw_mode_hz(siglab_get_bw());
    int s0, s1;
    if (user_bw > 0.0f) {
        int search_half = (int)fmaxf(3.0f, (user_bw * 0.5f) / bin_hz);
        s0 = cbin - search_half;
        s1 = cbin + search_half;
    } else if (abs(cur_hz) <= 450 && f_bw >= 120) {
        /* Derive signed RF passband around VFO so a loud neighbor on the OPPOSITE sideband never steals pbin! */
        int32_t rf_lo = f_lo, rf_hi = f_hi;
        if (rmode == radio_mode_lsb || rmode == radio_mode_lsb_dig || rmode == radio_mode_cwr) {
            if (f_lo >= 0 && f_hi > f_lo) { rf_lo = -f_hi; rf_hi = -f_lo; }
        }
        int32_t w_lo, w_hi;
        if (f_bw < 1200 && (rf_lo >= 200 || rf_hi <= -200)) {
            /* Narrow CW/CW-R filter: hug the passband tightly */
            w_lo = rf_lo - 300;
            w_hi = rf_hi + 300;
        } else {
            /* Wideband SSB/AM/FM: include 0 Hz carrier guard so zero-beat AM/WWV in USB still locks */
            w_lo = (rf_lo < 0 ? rf_lo : 0) - 350;
            w_hi = (rf_hi > 0 ? rf_hi : 0) + 350;
            if (w_lo < -3200) w_lo = -3200;
            if (w_hi >  3200) w_hi =  3200;
        }
        s0 = n / 2 + (int)lrintf((float)(cur_hz + w_lo) / bin_hz);
        s1 = n / 2 + (int)lrintf((float)(cur_hz + w_hi) / bin_hz);
        if (s1 - s0 < 6) { s0 = cbin - 3; s1 = cbin + 3; }
    } else {
        int search_half = (int)fmaxf(3.0f, 1800.0f / bin_hz);
        s0 = cbin - search_half;
        s1 = cbin + search_half;
    }
    if (s0 < 2) s0 = 2;
    if (s1 > n - 3) s1 = n - 3;

    int pbin = cbin; float p_db = db_psd[cbin];
    for (int b = s0; b <= s1; b++) {
        if (db_psd[b] > p_db) { p_db = db_psd[b]; pbin = b; }
    }
    float   snr_db   = p_db - noise_db;
    int32_t peak_off = (int32_t)lrintf(((float)pbin - (float)n * 0.5f) * bin_hz);
    float   target_prom = (pbin >= 5 && pbin < n - 5)
                          ? (p_db - fmaxf(db_psd[pbin - 5], db_psd[pbin + 5])) : 0.0f;

    int     comb_count  = 0;
    float   comb_step   = 0.0f;
    int32_t comb_base   = 0;
    bool    comb_on_cur = false;
    detect_rfi_comb(all_peaks, n_all, peak_off, p_db, target_prom,
                    &comb_count, &comb_step, &comb_base, &comb_on_cur);

    int roi_l, roi_r;
    if (user_bw > 0.0f) {
        int half = (int)fmaxf(2.0f, (0.5f * user_bw) / bin_hz);
        roi_l = cbin - half;
        roi_r = cbin + half;
    } else {
        /* Cap Auto-ROI floor at p_db - 35 dB so +50 dB local AM blowtorches don't expand into
         * -46 dB phase-noise skirts, IBOC sidebands, or adjacent 10 kHz MW channels! */
        float thr = fmaxf(noise_db + fmaxf(3.0f, fminf(6.0f, snr_db * 0.25f)), p_db - 35.0f);
        int max_expand = (int)(16000.0f / bin_hz);
        /* Bridge narrow intra-signal valleys (<= 550 Hz, e.g. AM carrier-to-sideband or RTTY mark/space)
         * without ever jumping across >= 1 kHz inter-station gaps */
        int bridge = (int)fmaxf(1.0f, 550.0f / bin_hz);
        if (bridge > 6) bridge = 6;
        roi_l = pbin;
        while (roi_l > 2 && (pbin - roi_l) < max_expand) {
            if (db_psd[roi_l - 1] > thr) {
                roi_l--;
            } else {
                int jump = 0;
                for (int d = 2; d <= bridge && roi_l - d >= 2 && (pbin - (roi_l - d)) < max_expand; d++) {
                    if (db_psd[roi_l - d] > thr) { jump = d; break; }
                }
                if (jump) roi_l -= jump;
                else break;
            }
        }
        roi_r = pbin;
        while (roi_r < n - 3 && (roi_r - pbin) < max_expand) {
            if (db_psd[roi_r + 1] > thr) {
                roi_r++;
            } else {
                int jump = 0;
                for (int d = 2; d <= bridge && roi_r + d <= n - 3 && ((roi_r + d) - pbin) < max_expand; d++) {
                    if (db_psd[roi_r + d] > thr) { jump = d; break; }
                }
                if (jump) roi_r += jump;
                else break;
            }
        }
        int pad = (int)fmaxf(2.0f, 350.0f / bin_hz);
        roi_l -= pad; roi_r += pad;
    }
    if (roi_l < 2) roi_l = 2;
    if (roi_r > n - 3) roi_r = n - 3;
    float roi_bw = (float)(roi_r - roi_l + 1) * bin_hz;

    /* Feed auto ROI & peak offset back to IQ engine */
    atomic_store_explicit(&g_auto_roi_hz,  (int)lrintf(roi_bw), memory_order_relaxed);
    atomic_store_explicit(&g_auto_peak_hz, (int)peak_off,       memory_order_relaxed);

    /* 5. ITU-R 99% RF OBW, -6/-26 dB BW, Flatness, Crest, ACPR, Symmetry */
    float noise_lin = lin_psd[0];
    {
        float ls[2048];
        memcpy(ls, lin_psd, (size_t)ns * sizeof(float));
        noise_lin = fmaxf(select_kth_f32(ls, ns, ns / 4), 1e-18f);
    }

    float tot_ex = 0.0f, tot_raw = 0.0f;
    for (int b = roi_l; b <= roi_r; b++) {
        tot_raw += lin_psd[b];
        float ex = lin_psd[b] - noise_lin * 1.3f;
        if (ex > 0.0f) tot_ex += ex;
    }

    /* Multi-frame RF ROI amplitude flux (radio thread exclusively owns g_rf_roi_*) */
    if (atomic_exchange_explicit(&g_rf_roi_reset_req, false, memory_order_acq_rel)) {
        g_rf_roi_pos = 0;
        g_rf_roi_n   = 0;
    }
    g_rf_roi_amp[g_rf_roi_pos] = sqrtf(fmaxf(tot_ex, 1e-18f));
    g_rf_roi_pos = (g_rf_roi_pos + 1) % RF_FLUX_LEN;
    if (g_rf_roi_n < RF_FLUX_LEN) g_rf_roi_n++;
    float rf_env_flux = 0.0f;
    if (g_rf_roi_n >= 6) {
        float fm = 0.0f, fv = 0.0f;
        for (int i = 0; i < g_rf_roi_n; i++) fm += g_rf_roi_amp[i];
        fm /= (float)g_rf_roi_n;
        for (int i = 0; i < g_rf_roi_n; i++) { float d = (g_rf_roi_amp[i] - fm) / (fm + 1e-9f); fv += d * d; }
        rf_env_flux = sqrtf(fv / (float)g_rf_roi_n);
    }

    int obw_l = roi_l, obw_r = roi_r;
    float rf_obw99 = 0.0f;
    if (tot_ex > 1e-18f) {
        float acc = 0.0f;
        for (int b = roi_l; b <= roi_r; b++) {
            float ex = lin_psd[b] - noise_lin * 1.3f;
            if (ex > 0.0f) acc += ex;
            if (acc >= 0.005f * tot_ex) { obw_l = b; break; }
        }
        acc = 0.0f;
        for (int b = roi_r; b >= roi_l; b--) {
            float ex = lin_psd[b] - noise_lin * 1.3f;
            if (ex > 0.0f) acc += ex;
            if (acc >= 0.005f * tot_ex) { obw_r = b; break; }
        }
        rf_obw99 = (float)(obw_r - obw_l + 1) * bin_hz;
    }
    int32_t obw_lo_hz = (int32_t)lrintf(((float)obw_l - (float)n * 0.5f) * bin_hz);
    int32_t obw_hi_hz = (int32_t)lrintf(((float)(obw_r + 1) - (float)n * 0.5f) * bin_hz);

    int l6 = pbin, r6 = pbin, l26 = pbin, r26 = pbin;
    for (int b = roi_l; b <= pbin; b++) { if (db_psd[b] >= p_db - 6.0f)  { l6  = b; break; } }
    for (int b = roi_r; b >= pbin; b--) { if (db_psd[b] >= p_db - 6.0f)  { r6  = b; break; } }
    for (int b = roi_l; b <= pbin; b++) { if (db_psd[b] >= p_db - 26.0f) { l26 = b; break; } }
    for (int b = roi_r; b >= pbin; b--) { if (db_psd[b] >= p_db - 26.0f) { r26 = b; break; } }
    float rf_bw6  = (float)(r6  - l6  + 1) * bin_hz;
    float rf_bw26 = (float)(r26 - l26 + 1) * bin_hz;

    float log_sum = 0.0f, lin_sum = 0.0f, pk_lin = 1e-18f;
    int m_cnt = 0;
    for (int b = obw_l; b <= obw_r; b++) {
        float p = fmaxf(lin_psd[b], 1e-18f);
        log_sum += logf(p);
        lin_sum += p;
        if (p > pk_lin) pk_lin = p;
        m_cnt++;
    }
    float rf_flat = 0.0f, rf_crest = 0.0f;
    if (m_cnt >= 2 && lin_sum > 1e-18f) {
        float am = lin_sum / (float)m_cnt;
        rf_flat  = clampf(expf(log_sum / (float)m_cnt) / am, 0.0f, 1.0f);
        rf_crest = 10.0f * log10f(pk_lin / am + 1e-9f);
    }

    int ch_bins = (obw_r - obw_l + 1);
    if (ch_bins < 4) ch_bins = 4;
    float p_lo = 1e-18f, p_hi = 1e-18f;
    int lo0 = obw_l - ch_bins; if (lo0 < 1) lo0 = 1;
    int lo1 = obw_l - 1;       if (lo1 < lo0) lo1 = lo0;
    for (int b = lo0; b <= lo1; b++) p_lo += lin_psd[b];
    int hi0 = obw_r + 1;       if (hi0 > n - 2) hi0 = n - 2;
    int hi1 = obw_r + ch_bins; if (hi1 > n - 2) hi1 = n - 2;
    for (int b = hi0; b <= hi1; b++) p_hi += lin_psd[b];
    float acpr_lo = clampf(10.0f * log10f(p_lo / fmaxf(tot_raw, 1e-18f)), -65.0f, 10.0f);
    float acpr_hi = clampf(10.0f * log10f(p_hi / fmaxf(tot_raw, 1e-18f)), -65.0f, 10.0f);

    /* Dual symmetry:
     *  - sym_pk: sidebands around pbin EXCLUDING the ±2-bin carrier mainlobe (immune to sub-bin LO offset!)
     *  - sym_p:  for centered carrier modes (AM/NFM/SAM/WFM) or when a sharp carrier sits right at VFO
     *            (|pbin - cbin| <= 2), use sym_pk so a 40 Hz crystal offset never dumps the +50 dB carrier
     *            into USB/LSB; for suppressed-carrier SSB, anchor on VFO (cbin)! */
    float pl2 = 0.0f, pu2 = 0.0f;
    for (int b = roi_l; b < pbin - 2; b++) { float e = lin_psd[b] - noise_lin; if (e > 0.0f) pl2 += e; }
    for (int b = pbin + 3; b <= roi_r; b++) { float e = lin_psd[b] - noise_lin; if (e > 0.0f) pu2 += e; }
    float sym_pk = (pl2 + pu2 > 1e-18f) ? clampf((pl2 - pu2) / (pl2 + pu2), -1.0f, 1.0f) : 0.0f;

    float sym_p;
    bool  centered_carrier = (rmode >= radio_mode_am) || (abs(cur_hz) <= 450 && abs(pbin - cbin) <= 2 && target_prom >= 6.0f);
    if (centered_carrier || abs(cur_hz) > 450) {
        sym_p = sym_pk;
    } else {
        float p_l = 0.0f, p_u = 0.0f;
        for (int b = roi_l; b < cbin; b++) { float e = lin_psd[b] - noise_lin; if (e > 0.0f) p_l += e; }
        for (int b = cbin + 1; b <= roi_r; b++) { float e = lin_psd[b] - noise_lin; if (e > 0.0f) p_u += e; }
        sym_p = (p_l + p_u > 1e-18f) ? clampf((p_l - p_u) / (p_l + p_u), -1.0f, 1.0f) : 0.0f;
    }

    /* 5b. Wideband 2D Waterfall Signal Extractor (±48 kHz persistent emission tracker) */
    update_signal_extractor(db_psd, n, bin_hz, noise_db, comb_count, comb_step, comb_base, vfo_jumped);

    /* 6. Pull Audio & IQ snapshots and assemble report */
    siglab_aud_snap_t as;
    siglab_audio_get_snap(&as);

    siglab_report_t rep;
    memset(&rep, 0, sizeof(rep));
    rep.seq            = ++g_seq;
    rep.valid          = true;
    rep.tx             = tx;
    rep.center_hz      = center_hz;
    rep.span_hz        = span_hz;
    rep.cursor_hz      = cur_hz;
    rep.peak_off_hz    = peak_off;
    rep.obw_lo_hz      = obw_lo_hz;
    rep.obw_hi_hz      = obw_hi_hz;
    rep.noise_db       = noise_db;
    rep.peak_db        = p_db;
    rep.snr_db         = snr_db;
    rep.roi_bw_hz      = roi_bw;
    rep.rf_obw99_hz    = rf_obw99;
    rep.obw99_hz       = rf_obw99;
    rep.bw6_hz         = rf_bw6;
    rep.bw26_hz        = rf_bw26;
    rep.acpr_low_dbc   = acpr_lo;
    rep.acpr_hi_dbc    = acpr_hi;
    rep.sym_p          = sym_p;
    rep.flatness       = rf_flat;
    rep.crest_db       = rf_crest;
    rep.comb_count     = comb_count;
    rep.comb_step_hz   = comb_step;
    rep.comb_base_hz   = comb_base;
    rep.comb_on_cursor = comb_on_cur;
    rep.peak_n         = np;
    memcpy(rep.peaks, peaks, (size_t)np * sizeof(siglab_peak_t));
    rep.emit_n         = g_emit_n;
    if (g_emit_n > 0) memcpy(rep.emits, g_emits, (size_t)g_emit_n * sizeof(siglab_emit_t));
    siglab_comint_get_report(&rep.comint);
    rep.comint.subchan_locked = siglab_get_subchan_mode() && as.valid;
    if (as.valid) {
        rep.comint.subchan_fc_hz = as.centroid_hz;
        rep.comint.subchan_bw_hz = as.obw99_hz;
    }
    memcpy(rep.rf_db, disp_rf, sizeof(disp_rf));
    memcpy(rep.rf_hold_db, g_rf_hold, sizeof(g_rf_hold));
    rep.cyc_max_hz     = 275.0f;
    rep.aud_max_hz     = SIGLAB_AUD_MAX_HZ;
    rep.fhist_span_hz  = 400.0f;
    snprintf(rep.cyc_tag, sizeof(rep.cyc_tag), "--");

    /* Radio mode & sideband-aware filter sanity check */
    rep.radio_mode     = rmode;
    rep.filter_from_hz = f_lo;
    rep.filter_to_hz   = f_hi;
    rep.filter_bw_hz   = f_bw;

    bool cursor_in_passband = (abs(cur_hz) <= 450) ||
                              (f_hi > f_lo && cur_hz >= f_lo - 350 && cur_hz <= f_hi + 350);
    bool linear_mode        = (rmode <= radio_mode_cwr);
    rep.audio_valid         = as.valid;
    rep.audio_locked        = cursor_in_passband && as.valid;

    if (rep.audio_locked) {
        if (!linear_mode) {
            const char *mn = (rmode == radio_mode_am)  ? "AM"  :
                             (rmode == radio_mode_nfm) ? "FM"  :
                             (rmode == radio_mode_sam) ? "SAM" : "WFM";
            rep.filter_warn = true;
            snprintf(rep.filter_note, sizeof(rep.filter_note), "%s demod (RF AMC)", mn);
        } else if (f_bw > 0 && f_bw < 1800 && rf_obw99 > (float)f_bw + 450.0f) {
            rep.filter_warn = true;
            snprintf(rep.filter_note, sizeof(rep.filter_note), "Filter %dHz clips!", f_bw);
        } else {
            snprintf(rep.filter_note, sizeof(rep.filter_note), "AUDIO LOCKED");
        }
    } else {
        snprintf(rep.filter_note, sizeof(rep.filter_note), "RF-ONLY (QSY)");
    }

    siglab_extra_t ex;
    memset(&ex, 0, sizeof(ex));
    ex.rf_env_flux = rf_env_flux;
    ex.sym_pk      = sym_pk;
    ex.aud_linear  = rep.audio_locked && linear_mode;
    ex.reset_hist  = jumped;

    pthread_mutex_lock(&g_iq_lock);
    if (g_iq.valid) {
        rep.env_sigma     = g_iq.env_sigma;
        rep.env_kurt      = g_iq.env_kurt;
        rep.am_pos_pct    = g_iq.am_pos_pct;
        rep.am_neg_pct    = g_iq.am_neg_pct;
        rep.freq_sigma_hz = g_iq.freq_sigma_hz;
        rep.chirp_khz_s   = g_iq.chirp_khz_s;
        rep.chirp_r2      = g_iq.chirp_r2;
        ex.iq_bimodal     = g_iq.iq_bimodal;
        ex.iq_duty        = g_iq.iq_duty;
        ex.iq_imp_crest   = g_iq.iq_imp_crest;
        memcpy(rep.iq_re, g_iq.iq_re, sizeof(rep.iq_re));
        memcpy(rep.iq_im, g_iq.iq_im, sizeof(rep.iq_im));
        memcpy(rep.env_trace, g_iq.env_trace, sizeof(rep.env_trace));
        memcpy(rep.freq_trace, g_iq.freq_trace, sizeof(rep.freq_trace));
    }
    pthread_mutex_unlock(&g_iq_lock);

    if (rep.audio_locked) {
        rep.aud_obw99_hz    = as.obw99_hz;
        /* Use high-res 2.69 Hz/bin audio OBW & flatness only in linear demod when signal fits inside filter! */
        if (linear_mode && as.obw99_hz > 5.0f && rf_obw99 < 3200.0f) {
            rep.obw99_hz = as.obw99_hz;
            rep.bw6_hz   = as.bw6_hz;
            rep.bw26_hz  = as.bw26_hz;
            rep.flatness = as.flatness;
        }
        rep.spec_flux       = as.spec_flux;
        rep.cyc_rate_hz     = as.cyc_rate_hz;
        rep.cyc_snr_db      = as.cyc_snr_db;
        rep.cyc_from_freq   = as.cyc_from_freq;
        rep.fcyc_rate_hz    = as.fcyc_rate_hz;
        rep.fcyc_snr_db     = as.fcyc_snr_db;
        rep.hcyc_rate_hz    = as.hcyc_rate_hz;
        rep.hcyc_snr_db     = as.hcyc_snr_db;
        snprintf(rep.cyc_tag, sizeof(rep.cyc_tag), "%s", as.cyc_tag);

        rep.c20_est         = as.c20_est;
        rep.c40_est         = as.c40_est;
        rep.c42_est         = as.c42_est;
        rep.z1_snr_db       = as.z1_snr_db;
        rep.z2_snr_db       = as.z2_snr_db;
        rep.z4_snr_db       = as.z4_snr_db;

        rep.fhist_modes     = as.fhist_modes;
        rep.fhist_shift_hz  = as.fhist_shift_hz;
        rep.fhist_iqr_hz    = as.fhist_iqr_hz;
        rep.fhist_span_hz   = as.fhist_span_hz;
        memcpy(rep.fhist, as.fhist, sizeof(rep.fhist));

        rep.cw_wpm          = as.cw_wpm;
        rep.cw_key_score    = as.cw_key_score;
        rep.cw_duty         = as.cw_duty;
        rep.ofdm_cp_snr     = as.ofdm_cp_snr;
        rep.ofdm_tu_ms      = as.ofdm_tu_ms;
        rep.pitch_corr      = as.pitch_corr;
        rep.fsk_shift_hz    = as.fsk_shift_hz;
        rep.tone_count      = as.tone_count;
        rep.fine_tone_count = as.fine_tone_count;
        rep.tone_spacing_hz = as.tone_spacing_hz;
        rep.tone_spacing_r  = as.tone_spacing_r;

        rep.imd_valid       = as.imd_valid;
        rep.imd_f1_hz       = as.imd_f1_hz;
        rep.imd_f2_hz       = as.imd_f2_hz;
        rep.imd3_lo_dbc     = as.imd3_lo_dbc;
        rep.imd3_hi_dbc     = as.imd3_hi_dbc;
        rep.imd3_worst_dbc  = as.imd3_worst_dbc;

        memcpy(rep.cyc_db,  as.cyc_db,  sizeof(rep.cyc_db));
        memcpy(rep.fcyc_db, as.fcyc_db, sizeof(rep.fcyc_db));
        memcpy(rep.aud_db,  as.aud_db,  sizeof(rep.aud_db));

        /* Use crisp carrier-derotated continuous audio baseband for View 2 in linear demod when in passband! */
        if (linear_mode && as.bb_valid && rf_obw99 < 3600.0f) {
            rep.const_from_aud   = true;
            rep.bb_env_sigma     = as.bb_env_sigma;
            rep.bb_env_kurt      = as.kurt_env;
            rep.bb_freq_sigma_hz = as.bb_freq_sigma_hz;
            memcpy(rep.iq_re, as.iq_re, sizeof(rep.iq_re));
            memcpy(rep.iq_im, as.iq_im, sizeof(rep.iq_im));
            memcpy(rep.env_trace, as.env_trace, sizeof(rep.env_trace));
            memcpy(rep.freq_trace, as.freq_trace, sizeof(rep.freq_trace));
        }

        ex.cyc_top_n       = as.cyc_top_n;
        memcpy(ex.cyc_top, as.cyc_top, sizeof(ex.cyc_top));
        ex.c10_est         = as.c10_est;
        ex.kurt_env        = as.kurt_env;
        ex.aud_flatness    = as.flatness;
        ex.aud_crest_db    = as.crest_db;
        ex.tone_spacing_2x = as.tone_spacing_2x;
        ex.snr_1hz         = as.snr_1hz;
        ex.snr_wspr        = as.snr_wspr;
        ex.snr_2hz         = as.snr_2hz;
        ex.snr_jt65        = as.snr_jt65;
        ex.snr_ft8         = as.snr_ft8;
        ex.snr_ft4         = as.snr_ft4;
        ex.wspr_fi_std     = as.wspr_fi_std;
    }

    siglab_classify_run(&rep, &ex);
    siglab_audio_set_rf_meta(center_hz, rmode, rep.mod);

    pthread_mutex_lock(&g_rep_lock);
    g_rep = rep;
    pthread_mutex_unlock(&g_rep_lock);
}
