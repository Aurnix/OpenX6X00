/*
 *  SPDX-License-Identifier: LGPL-2.1-or-later
 *
 *  OpenX6X00 Turbo - SigLab v2: Pocket R&S / SIGINT & Signal-Purity Analyzer
 *  Live 20 Hz multi-view instrument:
 *    View 0 (RF+CYC): Wideband ±48 kHz RF Spectrum (OBW, ACPR, Peak-Hold, Comb)
 *                     + Continuous 0.34 Hz/bin Dual Cyclostationary FFT (Env + dF/dt)
 *    View 1 (PURITY): High-Res 2.69 Hz/bin Passband FFT (Two-Tone IMD3, FSK Shift, Grid)
 *                     + Sideband Symmetry & Shape-Factor Bars
 *    View 2 (CONST):  Carrier-Derotated Baseband I/Q Vector Scope
 *                     + Instantaneous Frequency f_i(t) & Envelope A(t) Time Traces
 *    View 3 (CLASS):  Top-4 Ranked Signal Hypotheses + Inst-Freq PDF Histogram + AMC Forensics
 */

#include "dialog_siglab.h"
#include "siglab_dsp.h"

#include "buttons.h"
#include "cfg/cfg_api.h"
#include "events.h"
#include "fonts/font_select.h"
#include "gui_styles.h"
#include "keyboard.h"
#include "key_input.h"
#include "main_screen.h"
#include "msg_box.h"
#include "radio.h"
#include "radio_types.h"
#include "screen_main.h"
#include "styles.h"
#include "theme.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef enum {
    VIEW_RF_CYC = 0,
    VIEW_PURITY,
    VIEW_CONST,
    VIEW_CLASS,
    VIEW_COMINT,
    VIEW_SCF,
    VIEW_COUNT,
} siglab_view_t;

static void open_cb(lv_obj_t *parent);
static void close_cb(void);
static void rotary_cb(int32_t steps);
static void view_cb(button_data_t *b);
static void snap_cb(button_data_t *b);
static void snap_long_cb(button_data_t *b);
static void qsy_cb(button_data_t *b);
static void qsy_long_cb(button_data_t *b);
static void bw_cb(button_data_t *b);
static void hold_cb(button_data_t *b);
static void hold_long_cb(button_data_t *b);

static const char *view_label(void);
static const char *snap_label(void);
static const char *qsy_label(void);
static const char *bw_label(void);
static const char *hold_label(void);

static button_data_t btn_view = {.type = BTN_TEXT_FN, .label_fn = view_label, .press = view_cb};
static button_data_t btn_snap = {.type = BTN_TEXT_FN, .label_fn = snap_label, .press = snap_cb, .hold = snap_long_cb};
static button_data_t btn_qsy  = {.type = BTN_TEXT_FN, .label_fn = qsy_label,  .press = qsy_cb,  .hold = qsy_long_cb};
static button_data_t btn_bw   = {.type = BTN_TEXT_FN, .label_fn = bw_label,   .press = bw_cb};
static button_data_t btn_hold = {.type = BTN_TEXT_FN, .label_fn = hold_label, .press = hold_cb, .hold = hold_long_cb};

static buttons_page_t page = {{&btn_view, &btn_snap, &btn_qsy, &btn_bw, &btn_hold}};

static dialog_t dialog = {
    .run          = false,
    .construct_cb = open_cb,
    .destruct_cb  = close_cb,
    .btn_page     = &page,
    .rotary_cb    = rotary_cb,
};

dialog_t *dialog_siglab = &dialog;

static lv_obj_t       *plot;
static lv_timer_t     *refresh_tmr;
static siglab_view_t   cur_view = VIEW_RF_CYC;
static siglab_report_t rep;
static bool            have_rep = false;
static uint32_t        last_seq = 0;

/* ---- Color & formatting helpers ---- */

static float clean_z(float v, float eps) {
    return fabsf(v) < eps ? 0.0f : v;
}

/* Single consistent bandwidth formatter across Purity footer & Telemetry table */
static void fmt_bw(char *buf, size_t sz, float hz) {
    if (hz >= 1000.0f) snprintf(buf, sz, "%.2fk", hz * 1e-3f);
    else               snprintf(buf, sz, "%.0fHz", hz);
}

static lv_color_t mod_color(siglab_mod_t m) {
    switch (m) {
        case SIGLAB_MOD_CARRIER:    return lv_color_hex(0x4FC3F7); /* icy cyan */
        case SIGLAB_MOD_CW:         return lv_color_hex(0x00E5FF); /* bright cyan */
        case SIGLAB_MOD_TIME:       return lv_color_hex(0x80D8FF); /* sky blue */
        case SIGLAB_MOD_FSK2:       return lv_color_hex(0x00E676); /* neon green */
        case SIGLAB_MOD_WEFAX:      return lv_color_hex(0x69F0AE); /* mint */
        case SIGLAB_MOD_MFSK:       return lv_color_hex(0x76FF03); /* lime */
        case SIGLAB_MOD_BPSK:       return lv_color_hex(0xEA80FC); /* magenta */
        case SIGLAB_MOD_QPSK:       return lv_color_hex(0xCE93D8); /* lavender */
        case SIGLAB_MOD_SERIAL_PSK: return lv_color_hex(0xFF80AB); /* rose */
        case SIGLAB_MOD_AM:         return lv_color_hex(0xFFD54F); /* gold */
        case SIGLAB_MOD_NFM:        return lv_color_hex(0xFFE082); /* pale gold */
        case SIGLAB_MOD_USB:
        case SIGLAB_MOD_LSB:        return lv_color_hex(0xFFB74D); /* warm amber */
        case SIGLAB_MOD_OFDM:       return lv_color_hex(0x80CBC4); /* teal */
        case SIGLAB_MOD_FMCW:       return lv_color_hex(0xFF5252); /* radar red */
        case SIGLAB_MOD_RFI_COMB:   return lv_color_hex(0xFF6E40); /* alert orange */
        case SIGLAB_MOD_RFI_IMP:    return lv_color_hex(0xFF7043); /* deep orange */
        case SIGLAB_MOD_NOISE:      return lv_color_hex(0x78909C); /* muted slate */
        default:                    return lv_color_hex(0xB0BEC5);
    }
}

static lv_color_t acpr_color(float worst_dbc) {
    if (worst_dbc <= -28.0f) return lv_color_hex(0x69F0AE); /* clean */
    if (worst_dbc <= -20.0f) return lv_color_hex(0xFFD54F); /* marginal */
    return lv_color_hex(0xFF5252);                          /* splatter */
}

/* ---- Drawing primitives ---- */

static void draw_txt(lv_draw_ctx_t *ctx, const lv_font_t *font, lv_color_t col,
                     lv_coord_t x, lv_coord_t y, lv_coord_t w, lv_text_align_t align, const char *s) {
    lv_draw_label_dsc_t d;
    lv_area_t           a;
    lv_draw_label_dsc_init(&d);
    d.font  = font;
    d.color = col;
    d.align = align;
    a.x1 = x;
    a.y1 = y;
    a.x2 = x + w - 1;
    a.y2 = y + lv_font_get_line_height(font) + 2;
    lv_draw_label(ctx, &d, &a, s, NULL);
}

static void draw_box(lv_draw_ctx_t *ctx, lv_coord_t x, lv_coord_t y, lv_coord_t w, lv_coord_t h,
                     lv_color_t bg, lv_opa_t bg_opa, lv_color_t border, lv_opa_t border_opa, lv_coord_t rad) {
    lv_draw_rect_dsc_t r;
    lv_area_t          a = {x, y, x + w - 1, y + h - 1};
    lv_draw_rect_dsc_init(&r);
    r.bg_color     = bg;
    r.bg_opa       = bg_opa;
    r.border_color = border;
    r.border_opa   = border_opa;
    r.border_width = border_opa ? 1 : 0;
    r.radius       = rad;
    lv_draw_rect(ctx, &r, &a);
}

static void draw_seg(lv_draw_ctx_t *ctx, lv_coord_t x1, lv_coord_t y1, lv_coord_t x2, lv_coord_t y2,
                     lv_color_t col, lv_coord_t width, lv_opa_t opa) {
    lv_draw_line_dsc_t l;
    lv_point_t         p1 = {x1, y1}, p2 = {x2, y2};
    lv_draw_line_dsc_init(&l);
    l.color = col;
    l.width = width;
    l.opa   = opa;
    lv_draw_line(ctx, &l, &p1, &p2);
}

/* ---- View 0: RF Spectrum + Cyclostationary Envelope Spectrum ---- */

static void draw_view_rf_cyc(lv_draw_ctx_t *ctx, lv_coord_t x0, lv_coord_t y0, lv_coord_t w, lv_coord_t h) {
    lv_coord_t rf_h  = (h * 60) / 100;
    lv_coord_t gap   = 8;
    lv_coord_t cyc_y = y0 + rf_h + gap;
    lv_coord_t cyc_h = h - rf_h - gap;

    lv_color_t bg     = lv_color_hex(0x0A0E14);
    lv_color_t grid   = lv_color_hex(0x1E2A38);
    lv_color_t border = lv_color_hex(0x2E4054);
    lv_color_t dim    = lv_color_hex(0x8899AA);

    /* ---- Top box: Wideband RF Spectrum ---- */
    draw_box(ctx, x0, y0, w, rf_h, bg, LV_OPA_COVER, border, LV_OPA_COVER, 4);

    lv_coord_t px = x0 + 6, py = y0 + 18, pw = w - 12, ph = rf_h - 32;
    float      span_hz = rep.span_hz ? (float)rep.span_hz : 100000.0f;
    float      db_min  = rep.noise_db - 6.0f;
    float      db_max  = rep.noise_db + 54.0f;
    if (rep.peak_db + 6.0f > db_max) db_max = rep.peak_db + 6.0f;
    float db_rng = db_max - db_min;
    if (db_rng < 20.0f) db_rng = 20.0f;

    /* Horizontal dB grid (every 15 dB) */
    for (int g = 1; g <= 3; g++) {
        lv_coord_t gy = py + (ph * g) / 4;
        draw_seg(ctx, px, gy, px + pw, gy, grid, 1, LV_OPA_80);
    }

    /* Vertical frequency ticks (-40k, -20k, VFO, +20k, +40k) */
    for (int q = -2; q <= 2; q++) {
        float      off_hz = q * span_hz * 0.2f;
        lv_coord_t gx     = px + (lv_coord_t)((0.5f + off_hz / span_hz) * (float)pw);
        draw_seg(ctx, gx, py, gx, py + ph, q == 0 ? lv_color_hex(0x3A5068) : grid, 1, LV_OPA_80);
        char lbl[16];
        if (q == 0) snprintf(lbl, sizeof(lbl), "VFO");
        else        snprintf(lbl, sizeof(lbl), "%+.0fk", off_hz * 1e-3f);
        draw_txt(ctx, &sony_14, q == 0 ? lv_color_hex(0xB0C4DE) : dim, gx - 24, py + ph + 1, 48, LV_TEXT_ALIGN_CENTER, lbl);
    }

    /* Shaded 99% OBW & ACPR adjacent-channel brackets placed on exact measured [obw_lo_hz..obw_hi_hz] */
    float      cur_norm = 0.5f + (float)rep.cursor_hz / span_hz;
    lv_coord_t cx       = px + (lv_coord_t)(cur_norm * (float)pw);
    lv_coord_t obw_x1, obw_x2;
    if (rep.obw_hi_hz > rep.obw_lo_hz) {
        obw_x1 = px + (lv_coord_t)((0.5f + (float)rep.obw_lo_hz / span_hz) * (float)pw);
        obw_x2 = px + (lv_coord_t)((0.5f + (float)rep.obw_hi_hz / span_hz) * (float)pw);
        if (obw_x2 - obw_x1 < 6) {
            lv_coord_t mid = (obw_x1 + obw_x2) / 2;
            obw_x1 = mid - 3; obw_x2 = mid + 3;
        }
    } else {
        float      obw_w    = (rep.obw99_hz > 250.0f ? rep.obw99_hz : rep.roi_bw_hz) / span_hz * (float)pw;
        lv_coord_t half_obw = (lv_coord_t)(obw_w * 0.5f);
        if (half_obw < 3) half_obw = 3;
        obw_x1 = cx - half_obw;
        obw_x2 = cx + half_obw;
    }
    if (obw_x1 < px) obw_x1 = px;
    if (obw_x2 > px + pw) obw_x2 = px + pw;
    if (obw_x2 > obw_x1) {
        draw_box(ctx, obw_x1, py, obw_x2 - obw_x1, ph, lv_color_hex(0x00BCD4), LV_OPA_20, lv_color_hex(0x00BCD4), LV_OPA_40, 0);
    }

    /* Adjacent channel brackets match the measured OBW channel width */
    float worst_acpr = rep.acpr_low_dbc > rep.acpr_hi_dbc ? rep.acpr_low_dbc : rep.acpr_hi_dbc;
    lv_color_t ac_col = acpr_color(worst_acpr);
    lv_coord_t adj_w  = obw_x2 - obw_x1;
    if (adj_w < 6) adj_w = 6;
    if (obw_x1 - adj_w >= px)
        draw_box(ctx, obw_x1 - adj_w, py + ph - 12, adj_w, 12, ac_col, LV_OPA_20, ac_col, LV_OPA_50, 0);
    if (obw_x2 + adj_w <= px + pw)
        draw_box(ctx, obw_x2, py + ph - 12, adj_w, 12, ac_col, LV_OPA_20, ac_col, LV_OPA_50, 0);

    /* Wideband 2D Signal Extractor active emission brackets across ±48 kHz */
    for (int e = 0; e < rep.emit_n && e < 8; e++) {
        if (!rep.emits[e].active) continue;
        float f_lo = (float)rep.emits[e].center_hz - rep.emits[e].bw_hz * 0.5f;
        float f_hi = (float)rep.emits[e].center_hz + rep.emits[e].bw_hz * 0.5f;
        lv_coord_t ex1 = px + (lv_coord_t)((0.5f + f_lo / span_hz) * (float)pw);
        lv_coord_t ex2 = px + (lv_coord_t)((0.5f + f_hi / span_hz) * (float)pw);
        if (ex1 < px) ex1 = px;
        if (ex2 > px + pw) ex2 = px + pw;
        if (ex2 < ex1 + 3) ex2 = ex1 + 3;
        lv_color_t ec = (strcmp(rep.emits[e].tag, "COMB") == 0) ? lv_color_hex(0xFF6E40) : lv_color_hex(0x69F0AE);
        draw_seg(ctx, ex1, py + 2, ex2, py + 2, ec, 2, LV_OPA_80);
        draw_seg(ctx, ex1, py + 2, ex1, py + 6, ec, 1, LV_OPA_80);
        draw_seg(ctx, ex2, py + 2, ex2, py + 6, ec, 1, LV_OPA_80);
    }

    /* Harmonic comb tick marks anchored on actual comb base offset across the full visible span */
    if (rep.comb_count >= 3 && rep.comb_step_hz >= 1500.0f) {
        float lim = span_hz * 0.48f;
        int k_lo = (int)ceilf((-lim - (float)rep.comb_base_hz) / rep.comb_step_hz);
        int k_hi = (int)floorf(( lim - (float)rep.comb_base_hz) / rep.comb_step_hz);
        if (k_lo < -32) k_lo = -32;
        if (k_hi >  32) k_hi =  32;
        for (int k = k_lo; k <= k_hi; k++) {
            float f_off = (float)rep.comb_base_hz + (float)k * rep.comb_step_hz;
            if (fabsf(f_off) > lim) continue;
            lv_coord_t tx = px + (lv_coord_t)((0.5f + f_off / span_hz) * (float)pw);
            draw_seg(ctx, tx, py, tx, py + 7, lv_color_hex(0xFF6E40), 2, LV_OPA_COVER);
        }
    }

    /* Peak-hold ghost trace (amber) + Live RF spectrum trace (cyan) */
    lv_coord_t prev_x = px, prev_hy = py + ph, prev_ly = py + ph;
    for (int i = 0; i < SIGLAB_RF_BINS; i++) {
        lv_coord_t sx = px + (i * pw) / (SIGLAB_RF_BINS - 1);
        float      hn = (rep.rf_hold_db[i] - db_min) / db_rng;
        float      ln = (rep.rf_db[i]      - db_min) / db_rng;
        if (hn < 0.0f) hn = 0.0f; else if (hn > 1.0f) hn = 1.0f;
        if (ln < 0.0f) ln = 0.0f; else if (ln > 1.0f) ln = 1.0f;
        lv_coord_t hy = py + ph - (lv_coord_t)(hn * (float)ph);
        lv_coord_t ly = py + ph - (lv_coord_t)(ln * (float)ph);
        if (i > 0) {
            draw_seg(ctx, prev_x, prev_hy, sx, hy, lv_color_hex(0xFF9800), 1, LV_OPA_50);
            draw_seg(ctx, prev_x, prev_ly, sx, ly, lv_color_hex(0x26C6DA), 2, LV_OPA_COVER);
        }
        prev_x = sx; prev_hy = hy; prev_ly = ly;
    }

    /* Cursor crosshair */
    if (cx >= px && cx <= px + pw) {
        draw_seg(ctx, cx, py, cx, py + ph, lv_color_hex(0xFFEE58), 1, LV_OPA_90);
    }

    /* Title overlays */
    char hdr[64];
    snprintf(hdr, sizeof(hdr), "RF SPECTRUM  %.0f kHz  |  ROI %.1f kHz", span_hz * 1e-3f, rep.roi_bw_hz * 1e-3f);
    draw_txt(ctx, &sony_14, lv_color_hex(0xB0C4DE), x0 + 8, y0 + 2, w - 16, LV_TEXT_ALIGN_LEFT, hdr);
    snprintf(hdr, sizeof(hdr), "Noise %.0f dBm", rep.noise_db);
    draw_txt(ctx, &sony_14, dim, x0 + w - 140, y0 + 2, 132, LV_TEXT_ALIGN_RIGHT, hdr);

    /* ---- Bottom box: Cyclostationary Envelope Spectrum (0..275 Hz) ---- */
    draw_box(ctx, x0, cyc_y, w, cyc_h, bg, LV_OPA_COVER, border, LV_OPA_COVER, 4);

    lv_coord_t cx0 = x0 + 6, cy0 = cyc_y + 18, cw = w - 12, ch = cyc_h - 32;
    float      cmax = rep.cyc_max_hz > 10.0f ? rep.cyc_max_hz : 275.0f;

    /* Known baud/PRF vertical reference lines (well-spaced so labels never collide) */
    static const struct { float hz; const char *lbl; } refs[] = {
        {6.25f, "FT8"}, {31.25f, "PSK"}, {60.0f, "60"},
        {100.0f, "DSC"}, {125.0f, "ALE"}, {200.0f, "200"}, {250.0f, "250"},
    };
    for (size_t r = 0; r < sizeof(refs) / sizeof(refs[0]); r++) {
        if (refs[r].hz > cmax) continue;
        lv_coord_t rx = cx0 + (lv_coord_t)((refs[r].hz / cmax) * (float)cw);
        draw_seg(ctx, rx, cy0, rx, cy0 + ch, grid, 1, LV_OPA_90);
        draw_txt(ctx, &sony_14, dim, rx - 16, cy0 + ch + 1, 32, LV_TEXT_ALIGN_CENTER, refs[r].lbl);
    }
    /* Threshold line at +6 dB cyclic SNR */
    lv_coord_t thr_y = cy0 + ch - (lv_coord_t)((6.0f / 30.0f) * (float)ch);
    draw_seg(ctx, cx0, thr_y, cx0 + cw, thr_y, lv_color_hex(0x37474F), 1, LV_OPA_70);

    /* Dual cyclic spectrum traces: Inst-Freq df/dt (cyan) + Envelope |z|^2 (neon green) */
    if (rep.audio_locked) {
        lv_coord_t px_f = cx0, py_f = cy0 + ch;
        lv_coord_t px_c = cx0, py_c = cy0 + ch;
        for (int i = 0; i < SIGLAB_CYC_BINS; i++) {
            lv_coord_t sx = cx0 + (i * cw) / (SIGLAB_CYC_BINS - 1);
            float      nf = rep.fcyc_db[i] / 30.0f;
            float      nc = rep.cyc_db[i]  / 30.0f;
            if (nf < 0.0f) nf = 0.0f; else if (nf > 1.0f) nf = 1.0f;
            if (nc < 0.0f) nc = 0.0f; else if (nc > 1.0f) nc = 1.0f;
            lv_coord_t syf = cy0 + ch - (lv_coord_t)(nf * (float)ch);
            lv_coord_t syc = cy0 + ch - (lv_coord_t)(nc * (float)ch);
            if (i > 0) {
                draw_seg(ctx, px_f, py_f, sx, syf, lv_color_hex(0x26C6DA), 1, LV_OPA_80);
                draw_seg(ctx, px_c, py_c, sx, syc, lv_color_hex(0x00E676), 2, LV_OPA_COVER);
            }
            px_f = sx; py_f = syf;
            px_c = sx; py_c = syc;
        }
        /* Highlight dominant cyclic peak */
        if (rep.cyc_snr_db >= 5.5f && rep.cyc_rate_hz <= cmax) {
            lv_coord_t pkx = cx0 + (lv_coord_t)((rep.cyc_rate_hz / cmax) * (float)cw);
            float      pkn = rep.cyc_snr_db / 30.0f; if (pkn > 1.0f) pkn = 1.0f;
            lv_coord_t pky = cy0 + ch - (lv_coord_t)(pkn * (float)ch);
            draw_seg(ctx, pkx, cy0, pkx, cy0 + ch, lv_color_hex(0xFF5252), 1, LV_OPA_80);
            draw_box(ctx, pkx - 3, pky - 3, 7, 7, lv_color_hex(0xFF5252), LV_OPA_COVER, lv_color_white(), LV_OPA_COVER, 3);
        }
    }

    draw_txt(ctx, &sony_14, lv_color_hex(0x80CBC4), x0 + 8, cyc_y + 2, w - 16, LV_TEXT_ALIGN_LEFT,
             "DUAL CYCLIC FFT (0.34 Hz/bin)");
    if (!rep.audio_locked) {
        draw_txt(ctx, &sony_14, lv_color_hex(0xFFD54F), x0 + w - 210, cyc_y + 2, 202, LV_TEXT_ALIGN_RIGHT,
                 "Press QSY to lock audio");
    } else if (rep.hcyc_snr_db >= 7.0f && (rep.mod == SIGLAB_MOD_SERIAL_PSK || fabsf(rep.hcyc_rate_hz - 300.0f) <= 16.0f)) {
        snprintf(hdr, sizeof(hdr), "HiCyc %.0f Hz (+%.0f dB)", rep.hcyc_rate_hz, rep.hcyc_snr_db);
        draw_txt(ctx, &sony_14, lv_color_hex(0xFF80AB), x0 + w - 210, cyc_y + 2, 202, LV_TEXT_ALIGN_RIGHT, hdr);
    } else if (rep.cyc_snr_db >= 5.5f) {
        snprintf(hdr, sizeof(hdr), "%s %.1f Hz (+%.0f dB)",
                 rep.cyc_from_freq ? "dF" : "Env", rep.cyc_rate_hz, rep.cyc_snr_db);
        draw_txt(ctx, &sony_14, lv_color_hex(0xFF8A80), x0 + w - 210, cyc_y + 2, 202, LV_TEXT_ALIGN_RIGHT, hdr);
    } else {
        draw_txt(ctx, &sony_14, dim, x0 + w - 180, cyc_y + 2, 172, LV_TEXT_ALIGN_RIGHT, "No cyclic peak");
    }
}

/* ---- View 1: High-Res Passband FFT + IMD3 + Symmetry / Purity Bars ---- */

static void draw_view_purity(lv_draw_ctx_t *ctx, lv_coord_t x0, lv_coord_t y0, lv_coord_t w, lv_coord_t h) {
    lv_coord_t fft_h = (h * 70) / 100;
    lv_coord_t gap   = 8;
    lv_coord_t bar_y = y0 + fft_h + gap;
    lv_coord_t bar_h = h - fft_h - gap;

    lv_color_t bg     = lv_color_hex(0x0A0E14);
    lv_color_t grid   = lv_color_hex(0x1E2A38);
    lv_color_t border = lv_color_hex(0x2E4054);
    lv_color_t dim    = lv_color_hex(0x8899AA);

    draw_box(ctx, x0, y0, w, fft_h, bg, LV_OPA_COVER, border, LV_OPA_COVER, 4);

    lv_coord_t px = x0 + 6, py = y0 + 20, pw = w - 12, ph = fft_h - 36;
    float      amin = SIGLAB_AUD_MIN_HZ, amax = SIGLAB_AUD_MAX_HZ, arng = amax - amin;

    /* Grid: 500 Hz verticals + 15 dB horizontals */
    for (int g = 1; g <= 3; g++)
        draw_seg(ctx, px, py + (ph * g) / 4, px + pw, py + (ph * g) / 4, grid, 1, LV_OPA_80);
    for (int f = 500; f <= 3000; f += 500) {
        lv_coord_t gx = px + (lv_coord_t)((((float)f - amin) / arng) * (float)pw);
        draw_seg(ctx, gx, py, gx, py + ph, grid, 1, LV_OPA_80);
        char lbl[12];
        snprintf(lbl, sizeof(lbl), "%.1fk", (float)f * 1e-3f);
        draw_txt(ctx, &sony_14, dim, gx - 20, py + ph + 2, 40, LV_TEXT_ALIGN_CENTER, lbl);
    }

    if (rep.audio_locked) {
        lv_coord_t ox = px, oy = py + ph;
        for (int i = 0; i < SIGLAB_AUD_BINS; i++) {
            lv_coord_t sx = px + (i * pw) / (SIGLAB_AUD_BINS - 1);
            float      n  = (rep.aud_db[i] + 6.0f) / 60.0f;
            if (n < 0.0f) n = 0.0f; else if (n > 1.0f) n = 1.0f;
            lv_coord_t sy = py + ph - (lv_coord_t)(n * (float)ph);
            if (i > 0) draw_seg(ctx, ox, oy, sx, sy, lv_color_hex(0x4FC3F7), 2, LV_OPA_COVER);
            ox = sx; oy = sy;
        }

        /* Annotate Two-Tone IMD3 markers */
        if (rep.imd_valid) {
            float f_lo = 2.0f * rep.imd_f1_hz - rep.imd_f2_hz;
            float f_hi = 2.0f * rep.imd_f2_hz - rep.imd_f1_hz;
            lv_coord_t x1  = px + (lv_coord_t)(((rep.imd_f1_hz - amin) / arng) * (float)pw);
            lv_coord_t x2  = px + (lv_coord_t)(((rep.imd_f2_hz - amin) / arng) * (float)pw);
            lv_coord_t xlo = px + (lv_coord_t)(((f_lo - amin) / arng) * (float)pw);
            lv_coord_t xhi = px + (lv_coord_t)(((f_hi - amin) / arng) * (float)pw);
            if (x1  < px) x1  = px; else if (x1  > px + pw) x1  = px + pw;
            if (x2  < px) x2  = px; else if (x2  > px + pw) x2  = px + pw;
            if (xlo < px) xlo = px; else if (xlo > px + pw) xlo = px + pw;
            if (xhi < px) xhi = px; else if (xhi > px + pw) xhi = px + pw;
            draw_seg(ctx, x1, py, x1, py + ph, lv_color_hex(0x00E676), 1, LV_OPA_90);
            draw_seg(ctx, x2, py, x2, py + ph, lv_color_hex(0x00E676), 1, LV_OPA_90);
            draw_seg(ctx, xlo, py + 12, xlo, py + ph, lv_color_hex(0xFF5252), 1, LV_OPA_90);
            draw_seg(ctx, xhi, py + 12, xhi, py + ph, lv_color_hex(0xFF5252), 1, LV_OPA_90);
            char tag[32];
            snprintf(tag, sizeof(tag), "IMD3 %.1f/%.1f dBc", rep.imd3_lo_dbc, rep.imd3_hi_dbc);
            draw_txt(ctx, &sony_14, lv_color_hex(0xFF8A80), px + pw - 200, py + 2, 196, LV_TEXT_ALIGN_RIGHT, tag);
        } else if (rep.fsk_shift_hz >= 70.0f) {
            char tag[36];
            snprintf(tag, sizeof(tag), "2-Tone / Shift: %.0f Hz", rep.fsk_shift_hz);
            draw_txt(ctx, &sony_14, lv_color_hex(0x69F0AE), px + pw - 220, py + 2, 216, LV_TEXT_ALIGN_RIGHT, tag);
        } else if (rep.tone_spacing_r >= 0.28f && rep.tone_spacing_hz >= 5.0f) {
            char tag[36];
            snprintf(tag, sizeof(tag), "Tone Grid: %.1f Hz", rep.tone_spacing_hz);
            draw_txt(ctx, &sony_14, lv_color_hex(0x76FF03), px + pw - 220, py + 2, 216, LV_TEXT_ALIGN_RIGHT, tag);
        }
    } else {
        draw_txt(ctx, &sony_16, lv_color_hex(0xFFD54F), px, py + ph / 2 - 10, pw, LV_TEXT_ALIGN_CENTER,
                 "Press QSY to lock audio passband");
    }

    draw_txt(ctx, &sony_14, lv_color_hex(0xB0C4DE), x0 + 8, y0 + 2, w - 16, LV_TEXT_ALIGN_LEFT,
             "HIGH-RES PASSBAND FFT (2.69 Hz/bin) & IMD3");

    /* ---- Bottom box: Sideband Symmetry & Bandwidth Purity Bars ---- */
    draw_box(ctx, x0, bar_y, w, bar_h, bg, LV_OPA_COVER, border, LV_OPA_COVER, 4);

    lv_coord_t bx = x0 + 12, bw = w - 24;
    /* Row 1: Sideband Symmetry gauge (LSB left .. SYM center .. USB right) */
    draw_txt(ctx, &sony_14, dim, bx, bar_y + 6, 90, LV_TEXT_ALIGN_LEFT, "LSB");
    draw_txt(ctx, &sony_14, lv_color_hex(0xCFD8DC), bx + bw / 2 - 70, bar_y + 6, 140, LV_TEXT_ALIGN_CENTER, "SIDEBAND SYM");
    draw_txt(ctx, &sony_14, dim, bx + bw - 90, bar_y + 6, 90, LV_TEXT_ALIGN_RIGHT, "USB");

    lv_coord_t g1y = bar_y + 24;
    draw_box(ctx, bx, g1y, bw, 12, lv_color_hex(0x16202C), LV_OPA_COVER, grid, LV_OPA_COVER, 3);
    lv_coord_t mid_x = bx + bw / 2;
    draw_seg(ctx, mid_x, g1y - 2, mid_x, g1y + 14, lv_color_hex(0x90A4AE), 1, LV_OPA_COVER);
    /* sym_p: +1 = LSB (left), -1 = USB (right) */
    lv_coord_t sym_dx = (lv_coord_t)(-rep.sym_p * (float)(bw / 2 - 2));
    if (sym_dx >= 0)
        draw_box(ctx, mid_x, g1y + 2, sym_dx > 2 ? sym_dx : 2, 8, lv_color_hex(0xFFB74D), LV_OPA_COVER, bg, 0, 2);
    else
        draw_box(ctx, mid_x + sym_dx, g1y + 2, (-sym_dx) > 2 ? (-sym_dx) : 2, 8, lv_color_hex(0x4FC3F7), LV_OPA_COVER, bg, 0, 2);

    /* Row 2: Bandwidth / Shape Factor summary (same precision as table & banner) */
    float sf = (rep.bw6_hz > 10.0f) ? (rep.bw26_hz / rep.bw6_hz) : 0.0f;
    char  obw_s[20], bw6_s[16], bw26_s[16], sline[96];
    if (rep.obw99_hz >= 1000.0f) snprintf(obw_s, sizeof(obw_s), "%.2f kHz", rep.obw99_hz * 1e-3f);
    else                         snprintf(obw_s, sizeof(obw_s), "%.0f Hz",  rep.obw99_hz);
    fmt_bw(bw6_s,  sizeof(bw6_s),  rep.bw6_hz);
    fmt_bw(bw26_s, sizeof(bw26_s), rep.bw26_hz);
    snprintf(sline, sizeof(sline), "OBW99: %s  |  -6 dB: %s  |  -26 dB: %s  |  SF: %.2f",
             obw_s, bw6_s, bw26_s, sf);
    draw_txt(ctx, &sony_14, lv_color_hex(0xE0E6ED), bx, bar_y + bar_h - 22, bw, LV_TEXT_ALIGN_LEFT, sline);
}

/* ---- View 2: Baseband I/Q Vector Scatter + Instantaneous Freq & Envelope Traces ---- */

static void draw_view_const(lv_draw_ctx_t *ctx, lv_coord_t x0, lv_coord_t y0, lv_coord_t w, lv_coord_t h) {
    lv_color_t bg     = lv_color_hex(0x0A0E14);
    lv_color_t grid   = lv_color_hex(0x1E2A38);
    lv_color_t border = lv_color_hex(0x2E4054);
    lv_color_t dim    = lv_color_hex(0x8899AA);

    lv_coord_t sq_w = h < (w / 2) ? h : (w / 2);
    if (sq_w > 248) sq_w = 248;
    lv_coord_t gap  = 8;
    lv_coord_t rx0  = x0 + sq_w + gap;
    lv_coord_t rw   = w - sq_w - gap;

    /* ---- Left square: Baseband I/Q Vector Scope (Raw or Blind CMA Equalized) ---- */
    bool use_cma = siglab_get_cma_view() && rep.comint.cma_valid;
    draw_box(ctx, x0, y0, sq_w, h, bg, LV_OPA_COVER, border, LV_OPA_COVER, 4);
    if (use_cma) {
        char chdr[40];
        snprintf(chdr, sizeof(chdr), "CMA EQ  EVM %.0f%% (%+.1fdB)", rep.comint.cma_evm_pct, rep.comint.cma_gain_db);
        draw_txt(ctx, &sony_14, lv_color_hex(0xFFD54F), x0 + 6, y0 + 4, sq_w - 12, LV_TEXT_ALIGN_LEFT, chdr);
    } else {
        draw_txt(ctx, &sony_14, lv_color_hex(0xB0C4DE), x0 + 8, y0 + 4, sq_w - 16, LV_TEXT_ALIGN_LEFT,
                 rep.const_from_aud ? "AUDIO BASEBAND I/Q" : "RF IQ BASEBAND");
    }

    lv_coord_t cx = x0 + sq_w / 2;
    lv_coord_t cy = y0 + 22 + (h - 28) / 2;
    lv_coord_t rad = ((sq_w - 28) < (h - 44) ? (sq_w - 28) : (h - 44)) / 2;
    if (rad < 30) rad = 30;

    /* Crosshairs & reference circles (0.5 and 1.0) */
    draw_seg(ctx, cx - rad, cy, cx + rad, cy, grid, 1, LV_OPA_90);
    draw_seg(ctx, cx, cy - rad, cx, cy + rad, grid, 1, LV_OPA_90);
    draw_box(ctx, cx - rad, cy - rad, rad * 2, rad * 2, bg, LV_OPA_TRANSP, grid, LV_OPA_90, rad);
    draw_box(ctx, cx - rad / 2, cy - rad / 2, rad, rad, bg, LV_OPA_TRANSP, grid, LV_OPA_60, rad / 2);

    /* Plot I/Q dots (CMA gold when equalized, else older dim cyan -> newer bright cyan) */
    if (use_cma) {
        for (int i = 0; i < SIGLAB_CMA_PTS; i++) {
            lv_coord_t px = cx + (lv_coord_t)(rep.comint.cma_re[i] * (float)(rad - 2));
            lv_coord_t py = cy - (lv_coord_t)(rep.comint.cma_im[i] * (float)(rad - 2));
            lv_color_t c  = (i > SIGLAB_CMA_PTS * 2 / 3) ? lv_color_hex(0xFFD54F) : lv_color_hex(0xFFA000);
            draw_box(ctx, px - 1, py - 1, 3, 3, c, LV_OPA_COVER, c, 0, 1);
        }
    } else {
        for (int i = 0; i < SIGLAB_IQ_PTS; i++) {
            lv_coord_t px = cx + (lv_coord_t)(rep.iq_re[i] * (float)(rad - 2));
            lv_coord_t py = cy - (lv_coord_t)(rep.iq_im[i] * (float)(rad - 2));
            lv_color_t c  = (i > SIGLAB_IQ_PTS * 2 / 3) ? lv_color_hex(0x00E5FF) : lv_color_hex(0x00838F);
            draw_box(ctx, px - 1, py - 1, 3, 3, c, LV_OPA_COVER, c, 0, 1);
        }
    }

    /* ---- Right top: Instantaneous Frequency f_i(t) (stats match plotted source!) ---- */
    float disp_fsd  = rep.const_from_aud ? rep.bb_freq_sigma_hz : rep.freq_sigma_hz;
    float disp_esd  = rep.const_from_aud ? rep.bb_env_sigma     : rep.env_sigma;
    float disp_ek   = rep.const_from_aud ? rep.bb_env_kurt      : rep.env_kurt;

    lv_coord_t half_h = (h - gap) / 2;
    draw_box(ctx, rx0, y0, rw, half_h, bg, LV_OPA_COVER, border, LV_OPA_COVER, 4);
    char hdr[48];
    snprintf(hdr, sizeof(hdr), "INST FREQ  SD=%.0f Hz", disp_fsd);
    draw_txt(ctx, &sony_14, lv_color_hex(0x69F0AE), rx0 + 8, y0 + 3, rw - 16, LV_TEXT_ALIGN_LEFT, hdr);

    lv_coord_t fx0 = rx0 + 6, fy0 = y0 + 22, fw = rw - 12, fh = half_h - 28;
    lv_coord_t fmid = fy0 + fh / 2;
    draw_seg(ctx, fx0, fmid, fx0 + fw, fmid, grid, 1, LV_OPA_90);
    lv_coord_t prev_x = fx0, prev_y = fmid;
    for (int i = 0; i < SIGLAB_TRACE_PTS; i++) {
        lv_coord_t sx = fx0 + (i * fw) / (SIGLAB_TRACE_PTS - 1);
        lv_coord_t sy = fmid - (lv_coord_t)(rep.freq_trace[i] * (float)(fh / 2 - 4));
        if (i > 0) draw_seg(ctx, prev_x, prev_y, sx, sy, lv_color_hex(0x00E676), 2, LV_OPA_COVER);
        prev_x = sx; prev_y = sy;
    }

    /* ---- Right bottom: Instantaneous Envelope A(t) ---- */
    lv_coord_t ey_box = y0 + half_h + gap;
    lv_coord_t eh_box = h - half_h - gap;
    draw_box(ctx, rx0, ey_box, rw, eh_box, bg, LV_OPA_COVER, border, LV_OPA_COVER, 4);
    snprintf(hdr, sizeof(hdr), "ENV A(t)  SD=%.2f  K=%.1f", disp_esd, disp_ek);
    draw_txt(ctx, &sony_14, lv_color_hex(0xFFD54F), rx0 + 8, ey_box + 3, rw - 16, LV_TEXT_ALIGN_LEFT, hdr);

    lv_coord_t ex0 = rx0 + 6, ey0 = ey_box + 22, ew = rw - 12, eh = eh_box - 28;
    draw_seg(ctx, ex0, ey0 + eh / 2, ex0 + ew, ey0 + eh / 2, grid, 1, LV_OPA_80);
    prev_x = ex0; prev_y = ey0 + eh;
    for (int i = 0; i < SIGLAB_TRACE_PTS; i++) {
        lv_coord_t sx = ex0 + (i * ew) / (SIGLAB_TRACE_PTS - 1);
        lv_coord_t sy = ey0 + eh - (lv_coord_t)(rep.env_trace[i] * (float)(eh - 2));
        if (i > 0) draw_seg(ctx, prev_x, prev_y, sx, sy, lv_color_hex(0xFFD54F), 2, LV_OPA_COVER);
        prev_x = sx; prev_y = sy;
    }
}

/* ---- View 3: Classifier Forensics (Top-4 Hypotheses + Inst-Freq PDF + Cumulants) ---- */

static void draw_view_class(lv_draw_ctx_t *ctx, lv_coord_t x0, lv_coord_t y0, lv_coord_t w, lv_coord_t h) {
    lv_color_t bg     = lv_color_hex(0x0A0E14);
    lv_color_t grid   = lv_color_hex(0x1E2A38);
    lv_color_t border = lv_color_hex(0x2E4054);
    lv_color_t dim    = lv_color_hex(0x8899AA);
    lv_color_t white  = lv_color_hex(0xECEFF1);

    lv_coord_t top_h = (h * 45) / 100;
    lv_coord_t gap   = 8;
    lv_coord_t bot_y = y0 + top_h + gap;
    lv_coord_t bot_h = h - top_h - gap;

    /* ---- Top box: Top-4 Ranked Signal Hypotheses ---- */
    draw_box(ctx, x0, y0, w, top_h, bg, LV_OPA_COVER, border, LV_OPA_COVER, 4);
    draw_txt(ctx, &sony_14, lv_color_hex(0xB0C4DE), x0 + 8, y0 + 3, w - 16, LV_TEXT_ALIGN_LEFT,
             "TOP-4 SIGNAL HYPOTHESES");
    lv_color_t st_col = rep.filter_warn ? lv_color_hex(0xFFD54F) :
                        (rep.audio_locked ? lv_color_hex(0x69F0AE) : dim);
    draw_txt(ctx, &sony_14, st_col, x0 + w - 180, y0 + 3, 172, LV_TEXT_ALIGN_RIGHT, rep.filter_note);

    int hn = rep.hyp_n;
    if (hn > SIGLAB_TOP_HYPS) hn = SIGLAB_TOP_HYPS;
    lv_coord_t row_y0 = y0 + 22;
    lv_coord_t row_h  = (top_h - 26) / 4;
    if (row_h < 18) row_h = 18;
    lv_coord_t lbl_w  = 112;
    lv_coord_t pct_w  = 46;
    lv_coord_t bar_x  = x0 + 10 + lbl_w;
    lv_coord_t bar_w  = w - 20 - lbl_w - pct_w;
    if (bar_w < 60) bar_w = 60;

    for (int i = 0; i < hn; i++) {
        lv_coord_t ry = row_y0 + i * row_h;
        lv_color_t hc = mod_color(rep.hyps[i].mod);
        draw_txt(ctx, &sony_14, i == 0 ? hc : white, x0 + 8, ry + 1, lbl_w - 4, LV_TEXT_ALIGN_LEFT,
                 rep.hyps[i].name);
        draw_box(ctx, bar_x, ry + 3, bar_w, row_h - 7, lv_color_hex(0x141D28), LV_OPA_COVER, grid, LV_OPA_COVER, 2);
        lv_coord_t fw = (lv_coord_t)((rep.hyps[i].prob_pct * (bar_w - 2)) / 100);
        if (fw < 2 && rep.hyps[i].prob_pct > 0) fw = 2;
        draw_box(ctx, bar_x + 1, ry + 4, fw, row_h - 9, hc, i == 0 ? LV_OPA_COVER : LV_OPA_70, hc, 0, 2);
        char ptxt[12];
        snprintf(ptxt, sizeof(ptxt), "%d%%", rep.hyps[i].prob_pct);
        draw_txt(ctx, &sony_14, i == 0 ? hc : dim, bar_x + bar_w + 4, ry + 1, pct_w - 4, LV_TEXT_ALIGN_RIGHT, ptxt);
    }

    /* ---- Bottom-left box: Instantaneous Frequency PDF Histogram ---- */
    lv_coord_t lw = (w * 57) / 100;
    lv_coord_t rx = x0 + lw + gap;
    lv_coord_t rw = w - lw - gap;

    draw_box(ctx, x0, bot_y, lw, bot_h, bg, LV_OPA_COVER, border, LV_OPA_COVER, 4);
    char hdr[48];
    if (!rep.audio_locked) {
        snprintf(hdr, sizeof(hdr), "INST-FREQ PDF (QSY to lock)");
    } else if (rep.fhist_modes >= 2 && rep.fhist_shift_hz >= 40.0f) {
        snprintf(hdr, sizeof(hdr), "FREQ PDF  %d states  dF %.0f Hz", rep.fhist_modes, rep.fhist_shift_hz);
    } else {
        snprintf(hdr, sizeof(hdr), "FREQ PDF  %d state%s  IQR %.0f Hz",
                 rep.fhist_modes, rep.fhist_modes == 1 ? "" : "s", rep.fhist_iqr_hz);
    }
    draw_txt(ctx, &sony_14, lv_color_hex(0x69F0AE), x0 + 8, bot_y + 3, lw - 16, LV_TEXT_ALIGN_LEFT, hdr);

    lv_coord_t hx = x0 + 8, hy = bot_y + 22, hw = lw - 16, hh = bot_h - 38;
    draw_seg(ctx, hx + hw / 2, hy, hx + hw / 2, hy + hh, grid, 1, LV_OPA_90);
    draw_seg(ctx, hx, hy + hh, hx + hw, hy + hh, grid, 1, LV_OPA_90);
    if (rep.audio_locked) {
        lv_coord_t bw = hw / SIGLAB_FHIST_BINS;
        if (bw < 2) bw = 2;
        for (int i = 0; i < SIGLAB_FHIST_BINS; i++) {
            float v = rep.fhist[i];
            if (v < 0.02f) continue;
            if (v > 1.0f) v = 1.0f;
            lv_coord_t bx = hx + (i * hw) / SIGLAB_FHIST_BINS;
            lv_coord_t bh = (lv_coord_t)(v * (float)(hh - 2));
            if (bh < 2) bh = 2;
            lv_color_t bc = (v > 0.65f) ? lv_color_hex(0x00E676) : lv_color_hex(0x26C6DA);
            draw_box(ctx, bx, hy + hh - bh, bw, bh, bc, LV_OPA_90, bc, 0, 1);
        }
    }
    char axl[16], axr[16];
    snprintf(axl, sizeof(axl), "-%.0f", rep.fhist_span_hz);
    snprintf(axr, sizeof(axr), "+%.0f", rep.fhist_span_hz);
    draw_txt(ctx, &sony_14, dim, hx, hy + hh + 1, 56, LV_TEXT_ALIGN_LEFT, axl);
    draw_txt(ctx, &sony_14, dim, hx + hw / 2 - 20, hy + hh + 1, 40, LV_TEXT_ALIGN_CENTER, "0");
    draw_txt(ctx, &sony_14, dim, hx + hw - 56, hy + hh + 1, 56, LV_TEXT_ALIGN_RIGHT, axr);

    /* ---- Bottom-right box: Cumulants & AMC Forensics Readout ---- */
    draw_box(ctx, rx, bot_y, rw, bot_h, bg, LV_OPA_COVER, border, LV_OPA_COVER, 4);
    draw_txt(ctx, &sony_14, lv_color_hex(0xEA80FC), rx + 8, bot_y + 3, rw - 16, LV_TEXT_ALIGN_LEFT,
             "AMC FORENSICS");

    lv_coord_t fy   = bot_y + 22;
    lv_coord_t fstp = (bot_h - 26) / 6;
    if (fstp < 17) fstp = 17;
    char v[32];

    if (!rep.audio_locked) {
        draw_txt(ctx, &sony_14, dim, rx + 8, fy + fstp * 2, rw - 16, LV_TEXT_ALIGN_CENTER, "QSY for audio AMC");
    } else if (rep.radio_mode >= radio_mode_am) {
        draw_txt(ctx, &sony_14, lv_color_hex(0xFFD54F), rx + 8, fy + fstp,     rw - 16, LV_TEXT_ALIGN_CENTER, "AM/FM: RF AMC");
        draw_txt(ctx, &sony_14, dim,                    rx + 8, fy + fstp * 2, rw - 16, LV_TEXT_ALIGN_CENTER, "Use USB for I/Q");
    } else {
        snprintf(v, sizeof(v), "%.2f / %.2f", rep.c20_est, rep.c40_est);
        draw_txt(ctx, &sony_14, dim,   rx + 8,  fy, 68, LV_TEXT_ALIGN_LEFT,  "C20/C40");
        draw_txt(ctx, &sony_14, white, rx + 76, fy, rw - 84, LV_TEXT_ALIGN_RIGHT, v);
        fy += fstp;

        snprintf(v, sizeof(v), "%+.2f", clean_z(rep.c42_est, 0.005f));
        lv_color_t c42c = (rep.c42_est < -0.55f) ? lv_color_hex(0x4FC3F7) :
                          (rep.c42_est >  0.40f) ? lv_color_hex(0xFFB74D) : lv_color_hex(0x80CBC4);
        draw_txt(ctx, &sony_14, dim,  rx + 8,  fy, 68, LV_TEXT_ALIGN_LEFT,  "Cum C42");
        draw_txt(ctx, &sony_14, c42c, rx + 76, fy, rw - 84, LV_TEXT_ALIGN_RIGHT, v);
        fy += fstp;

        snprintf(v, sizeof(v), "+%.0f / +%.0f", rep.z2_snr_db, rep.z4_snr_db);
        lv_color_t zc = (rep.z2_snr_db >= 11.0f || rep.z4_snr_db >= 10.0f) ? lv_color_hex(0xEA80FC) : white;
        draw_txt(ctx, &sony_14, dim, rx + 8,  fy, 68, LV_TEXT_ALIGN_LEFT,  "z2/z4 dB");
        draw_txt(ctx, &sony_14, zc,  rx + 76, fy, rw - 84, LV_TEXT_ALIGN_RIGHT, v);
        fy += fstp;

        snprintf(v, sizeof(v), "%.2f / %.2f", rep.spec_flux, rep.pitch_corr);
        draw_txt(ctx, &sony_14, dim,   rx + 8,  fy, 68, LV_TEXT_ALIGN_LEFT,  "Flx/Ptch");
        draw_txt(ctx, &sony_14, white, rx + 76, fy, rw - 84, LV_TEXT_ALIGN_RIGHT, v);
        fy += fstp;

        if (rep.ofdm_cp_snr >= 2.8f)
            snprintf(v, sizeof(v), "%.1fx (%.0fms)", rep.ofdm_cp_snr, rep.ofdm_tu_ms);
        else
            snprintf(v, sizeof(v), "%.1fx", rep.ofdm_cp_snr);
        draw_txt(ctx, &sony_14, dim, rx + 8,  fy, 68, LV_TEXT_ALIGN_LEFT,  "OFDM CP");
        draw_txt(ctx, &sony_14, rep.ofdm_cp_snr >= 3.2f ? lv_color_hex(0x80CBC4) : dim,
                 rx + 76, fy, rw - 84, LV_TEXT_ALIGN_RIGHT, v);
        fy += fstp;

        if (rep.hcyc_snr_db >= 7.0f)
            snprintf(v, sizeof(v), "%.0f (+%.0f)", rep.hcyc_rate_hz, rep.hcyc_snr_db);
        else if (rep.comint.cnn_valid)
            snprintf(v, sizeof(v), "%s %d%%", siglab_mod_short_name(rep.comint.cnn_top_mod), rep.comint.cnn_conf_pct);
        else
            snprintf(v, sizeof(v), "---");
        draw_txt(ctx, &sony_14, dim, rx + 8,  fy, 68, LV_TEXT_ALIGN_LEFT,
                 (rep.hcyc_snr_db >= 7.0f) ? "HiCyc Hz" : "2D CNN");
        draw_txt(ctx, &sony_14, (rep.hcyc_snr_db >= 7.0f) ? lv_color_hex(0xFF80AB) :
                 (rep.comint.cnn_valid ? mod_color(rep.comint.cnn_top_mod) : dim),
                 rx + 76, fy, rw - 84, LV_TEXT_ALIGN_RIGHT, v);
    }
}

/* ---- Thermal RGB Palette for 2D Cyclostationary SCF Heatmap ---- */
static lv_color_t scf_heat_color(uint8_t v) {
    if (v < 48)  return lv_color_make(8, 12 + v / 3, 24 + v);
    if (v < 112) { int t = v - 48;  return lv_color_make(8 + t / 4, 28 + t * 2, 72 + t * 2); }
    if (v < 180) { int t = v - 112; return lv_color_make(24 + t * 3, 156 + t, 200 - t * 2); }
    { int t = v - 180; int g = 224 + t / 3; if (g > 255) g = 255; return lv_color_make(255, g, 64 + t * 2); }
}

/* ---- View 4: Pocket COMINT (Stage-2 Bitstream ACF + Wideband Extractor + Physics/CNN) ---- */

static void draw_view_comint(lv_draw_ctx_t *ctx, lv_coord_t x0, lv_coord_t y0, lv_coord_t w, lv_coord_t h) {
    lv_color_t bg     = lv_color_hex(0x0A0E14);
    lv_color_t grid   = lv_color_hex(0x1E2A38);
    lv_color_t border = lv_color_hex(0x2E4054);
    lv_color_t dim    = lv_color_hex(0x8899AA);
    lv_color_t white  = lv_color_hex(0xECEFF1);

    lv_coord_t gap   = 6;
    lv_coord_t top_h = (h * 47) / 100;
    lv_coord_t bot_y = y0 + top_h + gap;
    lv_coord_t bot_h = h - top_h - gap;

    /* ---- Top Panel: Stage-2 Blind Demod & Bitstream Autocorrelation R_b(L) ---- */
    draw_box(ctx, x0, y0, w, top_h, bg, LV_OPA_COVER, border, LV_OPA_COVER, 4);
    char hdr[96];
    if (rep.comint.s2_valid) {
        snprintf(hdr, sizeof(hdr), "STAGE-2 BITSTREAM ACF  %.1f Bd (%d sym)",
                 rep.comint.s2_baud_hz, rep.comint.s2_bits_n);
        draw_txt(ctx, &sony_14, lv_color_hex(0x00E5FF), x0 + 8, y0 + 3, w - 190, LV_TEXT_ALIGN_LEFT, hdr);
        draw_txt(ctx, &sony_14,
                 (rep.comint.s2_frame_corr >= 0.22f) ? lv_color_hex(0xFFD54F) : dim,
                 x0 + w - 188, y0 + 3, 180, LV_TEXT_ALIGN_RIGHT, rep.comint.s2_proto);
    } else {
        draw_txt(ctx, &sony_14, lv_color_hex(0x00E5FF), x0 + 8, y0 + 3, w - 16, LV_TEXT_ALIGN_LEFT,
                 "STAGE-2 BITSTREAM AUTOCORRELATION  (waiting for symbol lock)");
    }

    lv_coord_t px = x0 + 8, py = y0 + 22, pw = w - 16, ph = top_h - 38;
    for (int g = 1; g <= 3; g++) {
        lv_coord_t gy = py + (g * ph) / 4;
        draw_seg(ctx, px, gy, px + pw, gy, grid, 1, LV_OPA_80);
    }
    if (rep.comint.s2_valid) {
        lv_coord_t bw_bar = pw / SIGLAB_ACF_PTS;
        if (bw_bar < 2) bw_bar = 2;
        int pk_bin = (rep.comint.s2_frame_lag >= 4) ? ((rep.comint.s2_frame_lag - 4) / 2) : -1;
        for (int i = 0; i < SIGLAB_ACF_PTS; i++) {
            float v = rep.comint.s2_acf[i];
            if (v < 0.0f) v = 0.0f; else if (v > 1.0f) v = 1.0f;
            lv_coord_t bh = (lv_coord_t)(v * (float)(ph - 2));
            if (bh < 1) continue;
            lv_coord_t bx = px + (i * pw) / SIGLAB_ACF_PTS;
            lv_color_t bc = (i == pk_bin && rep.comint.s2_frame_corr >= 0.22f)
                            ? lv_color_hex(0xFFD54F) : lv_color_hex(0x26C6DA);
            draw_box(ctx, bx, py + ph - bh, bw_bar, bh, bc, LV_OPA_COVER, bc, 0, 0);
        }
        if (pk_bin >= 0 && pk_bin < SIGLAB_ACF_PTS && rep.comint.s2_frame_corr >= 0.22f) {
            lv_coord_t lx = px + (pk_bin * pw) / SIGLAB_ACF_PTS + 1;
            draw_seg(ctx, lx, py, lx, py + ph, lv_color_hex(0xFF6E40), 1, LV_OPA_90);
        }
    }
    /* Lag axis markers (4 .. 260 symbols) */
    const int lags[6] = {7, 24, 48, 100, 180, 256};
    for (int i = 0; i < 6; i++) {
        lv_coord_t lx = px + ((lags[i] - 4) * pw) / 256;
        char lt[12];
        snprintf(lt, sizeof(lt), "L%d", lags[i]);
        draw_txt(ctx, &sony_14, dim, lx - 16, py + ph + 1, 34, LV_TEXT_ALIGN_CENTER, lt);
    }

    /* ---- Bottom Left: Wideband Signal Extractor Table (±48 kHz) ---- */
    lv_coord_t lw = (w * 56) / 100;
    lv_coord_t rx = x0 + lw + gap;
    lv_coord_t rw = w - lw - gap;

    draw_box(ctx, x0, bot_y, lw, bot_h, bg, LV_OPA_COVER, border, LV_OPA_COVER, 4);
    snprintf(hdr, sizeof(hdr), "WIDEBAND EXTRACTOR (%d)", rep.emit_n);
    draw_txt(ctx, &sony_14, lv_color_hex(0x69F0AE), x0 + 8, bot_y + 3, lw - 16, LV_TEXT_ALIGN_LEFT, hdr);

    lv_coord_t ey = bot_y + 22;
    lv_coord_t estp = (bot_h - 26) / 5;
    if (estp < 18) estp = 18;
    if (rep.emit_n == 0) {
        draw_txt(ctx, &sony_14, dim, x0 + 8, ey + estp, lw - 16, LV_TEXT_ALIGN_CENTER, "No emitters > +9 dB");
    } else {
        for (int i = 0; i < rep.emit_n && i < 5; i++) {
            const siglab_emit_t *em = &rep.emits[i];
            char bws[14], line[64];
            fmt_bw(bws, sizeof(bws), em->bw_hz);
            snprintf(line, sizeof(line), "%+5.1fk  %5s  +%2.0fdB  #%u",
                     (float)em->center_hz * 1e-3f, bws, em->snr_db, (unsigned)em->bursts);
            lv_color_t tc = em->active ? white : dim;
            draw_txt(ctx, &sony_14, tc, x0 + 8, ey, lw - 62, LV_TEXT_ALIGN_LEFT, line);
            draw_txt(ctx, &sony_14, em->active ? lv_color_hex(0x00E5FF) : dim,
                     x0 + lw - 54, ey, 48, LV_TEXT_ALIGN_RIGHT, em->tag);
            ey += estp;
        }
    }

    /* ---- Bottom Right: Hybrid Physics vs. 2D-STFT CNN + Burst Gate ---- */
    draw_box(ctx, rx, bot_y, rw, bot_h, bg, LV_OPA_COVER, border, LV_OPA_COVER, 4);
    draw_txt(ctx, &sony_14, lv_color_hex(0xEA80FC), rx + 8, bot_y + 3, rw - 16, LV_TEXT_ALIGN_LEFT,
             "HYBRID AMC & CMA");

    lv_coord_t ry = bot_y + 22;
    lv_coord_t rstp = (bot_h - 26) / 5;
    if (rstp < 18) rstp = 18;
    char val[36];

    snprintf(val, sizeof(val), "%s (%d%%)", siglab_mod_short_name(rep.mod), rep.confidence);
    draw_txt(ctx, &sony_14, dim, rx + 8, ry, 54, LV_TEXT_ALIGN_LEFT, "Fused");
    draw_txt(ctx, &sony_14, mod_color(rep.mod), rx + 62, ry, rw - 70, LV_TEXT_ALIGN_RIGHT, val);
    ry += rstp;

    if (rep.comint.cnn_valid) {
        snprintf(val, sizeof(val), "%s %d%% %.0fms",
                 siglab_mod_short_name(rep.comint.cnn_top_mod), rep.comint.cnn_conf_pct, rep.comint.cnn_ms);
        draw_txt(ctx, &sony_14, dim, rx + 8, ry, 54, LV_TEXT_ALIGN_LEFT,
                 rep.comint.cnn_loaded_ext ? "CNN*" : "CNN");
        draw_txt(ctx, &sony_14, mod_color(rep.comint.cnn_top_mod), rx + 62, ry, rw - 70, LV_TEXT_ALIGN_RIGHT, val);
    } else {
        draw_txt(ctx, &sony_14, dim, rx + 8, ry, 54, LV_TEXT_ALIGN_LEFT, "CNN");
        draw_txt(ctx, &sony_14, dim, rx + 62, ry, rw - 70, LV_TEXT_ALIGN_RIGHT, "Acquiring...");
    }
    ry += rstp;

    if (rep.comint.cma_valid)
        snprintf(val, sizeof(val), "EVM %.0f%% (%+.1fdB)", rep.comint.cma_evm_pct, rep.comint.cma_gain_db);
    else
        snprintf(val, sizeof(val), "---");
    draw_txt(ctx, &sony_14, dim, rx + 8, ry, 54, LV_TEXT_ALIGN_LEFT, "CMA EQ");
    draw_txt(ctx, &sony_14, rep.comint.cma_valid ? lv_color_hex(0xFFD54F) : dim,
             rx + 62, ry, rw - 70, LV_TEXT_ALIGN_RIGHT, val);
    ry += rstp;

    if (rep.comint.burst_active)
        snprintf(val, sizeof(val), "ON %.1fs (#%u)", rep.comint.burst_dur_ms * 1e-3f, (unsigned)rep.comint.burst_count);
    else if (rep.comint.burst_held)
        snprintf(val, sizeof(val), "HELD %.1fs (#%u)", rep.comint.burst_dur_ms * 1e-3f, (unsigned)rep.comint.burst_count);
    else
        snprintf(val, sizeof(val), "IDLE (#%u)", (unsigned)rep.comint.burst_count);
    draw_txt(ctx, &sony_14, dim, rx + 8, ry, 54, LV_TEXT_ALIGN_LEFT, "Burst");
    draw_txt(ctx, &sony_14, rep.comint.burst_active ? lv_color_hex(0x69F0AE) :
             (rep.comint.burst_held ? lv_color_hex(0xFFD54F) : dim),
             rx + 62, ry, rw - 70, LV_TEXT_ALIGN_RIGHT, val);
    ry += rstp;

    snprintf(val, sizeof(val), "%s (%.0fHz)",
             siglab_get_subchan_mode() ? "ISOL" : "WIDE", rep.comint.subchan_fc_hz);
    draw_txt(ctx, &sony_14, dim, rx + 8, ry, 54, LV_TEXT_ALIGN_LEFT, "SubCh");
    draw_txt(ctx, &sony_14, siglab_get_subchan_mode() ? lv_color_hex(0x00E5FF) : white,
             rx + 62, ry, rw - 70, LV_TEXT_ALIGN_RIGHT, val);
}

/* ---- View 5: On-Demand 2D Cyclostationary SCF (FAM) Deep Scan & IQ Capture ---- */

static void draw_view_scf(lv_draw_ctx_t *ctx, lv_coord_t x0, lv_coord_t y0, lv_coord_t w, lv_coord_t h) {
    lv_color_t bg     = lv_color_hex(0x0A0E14);
    lv_color_t border = lv_color_hex(0x2E4054);
    lv_color_t dim    = lv_color_hex(0x8899AA);

    lv_coord_t gap   = 6;
    lv_coord_t bar_h = 34;
    lv_coord_t map_h = h - bar_h - gap;

    /* ---- Top Panel: 2D Spectral Correlation Function |S_x^alpha(f)| Heatmap ---- */
    draw_box(ctx, x0, y0, w, map_h, bg, LV_OPA_COVER, border, LV_OPA_COVER, 4);
    char hdr[96];
    if (rep.comint.scf_running) {
        snprintf(hdr, sizeof(hdr), "2D CYCLOSTATIONARY SCF (FAM)  —  Scanning on Core 2/3...");
        draw_txt(ctx, &sony_14, lv_color_hex(0xFFD54F), x0 + 8, y0 + 3, w - 16, LV_TEXT_ALIGN_LEFT, hdr);
    } else if (rep.comint.scf_valid) {
        snprintf(hdr, sizeof(hdr), "2D SCF (%s)  Pk a=%.1fHz f=%+.0fHz (+%.1fdB) %.0fms",
                 rep.comint.scf_high_rate ? "0.1-2.5k" : "1-250Hz",
                 rep.comint.scf_peak_a_hz, rep.comint.scf_peak_f_hz,
                 rep.comint.scf_peak_snr_db, rep.comint.scf_ms);
        draw_txt(ctx, &sony_14, lv_color_hex(0x00E5FF), x0 + 8, y0 + 3, w - 16, LV_TEXT_ALIGN_LEFT, hdr);
    } else {
        draw_txt(ctx, &sony_14, lv_color_hex(0x00E5FF), x0 + 8, y0 + 3, w - 16, LV_TEXT_ALIGN_LEFT,
                 "2D CYCLOSTATIONARY SCF (FAM)  —  F2: Lo Scan | Long-F2: Hi Scan");
    }

    lv_coord_t px = x0 + 36, py = y0 + 22, pw = w - 44, ph = map_h - 40;
    if (rep.comint.scf_valid) {
        for (int a = 0; a < SIGLAB_SCF_ABINS; a++) {
            lv_coord_t cy0 = py + ((SIGLAB_SCF_ABINS - 1 - a) * ph) / SIGLAB_SCF_ABINS;
            lv_coord_t cy1 = py + ((SIGLAB_SCF_ABINS - a) * ph) / SIGLAB_SCF_ABINS;
            lv_coord_t ch  = (cy1 > cy0) ? (cy1 - cy0) : 1;
            for (int f = 0; f < SIGLAB_SCF_FBINS; f++) {
                lv_coord_t cx0 = px + (f * pw) / SIGLAB_SCF_FBINS;
                lv_coord_t cx1 = px + ((f + 1) * pw) / SIGLAB_SCF_FBINS;
                lv_coord_t cw  = (cx1 > cx0) ? (cx1 - cx0) : 1;
                lv_color_t col = scf_heat_color(rep.comint.scf_map[a][f]);
                draw_box(ctx, cx0, cy0, cw, ch, col, LV_OPA_COVER, col, 0, 0);
            }
        }
        /* Peak crosshair */
        float a_max = rep.comint.scf_high_rate ? 2500.0f : 250.0f;
        float f_norm = (rep.comint.scf_peak_f_hz + 1600.0f) / 3200.0f;
        float a_norm = rep.comint.scf_peak_a_hz / a_max;
        if (f_norm < 0.0f) f_norm = 0.0f; else if (f_norm > 1.0f) f_norm = 1.0f;
        if (a_norm < 0.0f) a_norm = 0.0f; else if (a_norm > 1.0f) a_norm = 1.0f;
        lv_coord_t kx = px + (lv_coord_t)(f_norm * (float)pw);
        lv_coord_t ky = py + ph - (lv_coord_t)(a_norm * (float)ph);
        draw_seg(ctx, px, ky, px + pw, ky, lv_color_hex(0xFFFFFF), 1, LV_OPA_50);
        draw_seg(ctx, kx, py, kx, py + ph, lv_color_hex(0xFFFFFF), 1, LV_OPA_50);
        draw_box(ctx, kx - 4, ky - 4, 9, 9, bg, LV_OPA_TRANSP, lv_color_hex(0xFF5252), LV_OPA_COVER, 4);
    } else {
        draw_box(ctx, px, py, pw, ph, lv_color_hex(0x06090D), LV_OPA_COVER, lv_color_hex(0x1E2A38), LV_OPA_COVER, 2);
        draw_txt(ctx, &sony_16, dim, px + 8, py + ph / 2 - 10, pw - 16, LV_TEXT_ALIGN_CENTER,
                 rep.comint.scf_running ? "Computing 2D FAM on 2s IQ..." : "Press F2 for Deep 2D SCF Scan");
    }

    /* Axis labels (Y: cyclic alpha, X: spectral freq) */
    draw_txt(ctx, &sony_14, dim, x0 + 2, py,          32, LV_TEXT_ALIGN_RIGHT, rep.comint.scf_high_rate ? "2.5k" : "250");
    draw_txt(ctx, &sony_14, dim, x0 + 2, py + ph / 2 - 7, 32, LV_TEXT_ALIGN_RIGHT, "aHz");
    draw_txt(ctx, &sony_14, dim, x0 + 2, py + ph - 14, 32, LV_TEXT_ALIGN_RIGHT, "0");
    draw_txt(ctx, &sony_14, dim, px,           py + ph + 1, 60, LV_TEXT_ALIGN_LEFT,   "-1.6k");
    draw_txt(ctx, &sony_14, dim, px + pw/2-30, py + ph + 1, 60, LV_TEXT_ALIGN_CENTER, "f = 0");
    draw_txt(ctx, &sony_14, dim, px + pw - 60, py + ph + 1, 60, LV_TEXT_ALIGN_RIGHT,  "+1.6k");

    /* ---- Bottom Strip: Burst Gate & 5s IQ Capture Status ---- */
    lv_coord_t by = y0 + map_h + gap;
    draw_box(ctx, x0, by, w, bar_h, bg, LV_OPA_COVER, border, LV_OPA_COVER, 4);
    char bstat[64];
    snprintf(bstat, sizeof(bstat), "Burst: %s %.1fs (#%u)",
             rep.comint.burst_active ? "ACTIVE" : (rep.comint.burst_held ? "HELD" : "IDLE"),
             rep.comint.burst_dur_ms * 1e-3f, (unsigned)rep.comint.burst_count);
    draw_txt(ctx, &sony_14, rep.comint.burst_active ? lv_color_hex(0x69F0AE) : lv_color_hex(0xFFD54F),
             x0 + 8, by + 9, 210, LV_TEXT_ALIGN_LEFT, bstat);
    const char *cap_s = (rep.comint.cap_status[0] != '\0') ? rep.comint.cap_status : "F3: Save 5s IQ -> /mnt/siglab_captures";
    draw_txt(ctx, &sony_14, lv_color_hex(0xB0BEC5), x0 + 218, by + 9, w - 226, LV_TEXT_ALIGN_RIGHT, cap_s);
}

/* ---- Right-Hand Rohde & Schwarz Lab Telemetry Table ---- */

static void draw_row(lv_draw_ctx_t *ctx, lv_coord_t x, lv_coord_t y, lv_coord_t w, lv_coord_t step,
                     const char *k, const char *v, lv_color_t vc) {
    draw_txt(ctx, &sony_14, lv_color_hex(0x8FA3B8), x + 8, y + 2, 82, LV_TEXT_ALIGN_LEFT, k);
    draw_txt(ctx, &sony_14, vc, x + 90, y + 2, w - 98, LV_TEXT_ALIGN_RIGHT, v);
    draw_seg(ctx, x + 6, y + step - 1, x + w - 6, y + step - 1, lv_color_hex(0x18222E), 1, LV_OPA_80);
}

static void draw_table(lv_draw_ctx_t *ctx, lv_coord_t x0, lv_coord_t y0, lv_coord_t w, lv_coord_t h) {
    lv_color_t bg     = lv_color_hex(0x0D1219);
    lv_color_t border = lv_color_hex(0x2E4054);
    lv_color_t white  = lv_color_hex(0xECEFF1);
    lv_color_t cyan   = lv_color_hex(0x4FC3F7);
    lv_color_t dim    = lv_color_hex(0x78909C);

    draw_box(ctx, x0, y0, w, h, bg, LV_OPA_COVER, border, LV_OPA_COVER, 4);

    lv_coord_t footer_h = 19;
    lv_coord_t step     = (h - footer_h - 6) / 10;
    if (step < 17) step = 17;
    lv_coord_t ry       = y0 + 3;
    bool       aud_lock = rep.audio_locked;
    char       val[40];

    /* 1. OBW 99% */
    if (rep.obw99_hz >= 1000.0f) snprintf(val, sizeof(val), "%.2f kHz", rep.obw99_hz * 1e-3f);
    else                         snprintf(val, sizeof(val), "%.0f Hz", rep.obw99_hz);
    lv_color_t obw_c = ((rep.mod == SIGLAB_MOD_USB || rep.mod == SIGLAB_MOD_LSB) && rep.obw99_hz > 3200.0f)
                       ? lv_color_hex(0xFF5252) : cyan;
    draw_row(ctx, x0, ry, w, step, "OBW 99%", val, obw_c); ry += step;

    /* 2. -6 / -26 dB BW (same fmt_bw precision as Purity view footer) */
    char bw6_s[16], bw26_s[16];
    fmt_bw(bw6_s,  sizeof(bw6_s),  rep.bw6_hz);
    fmt_bw(bw26_s, sizeof(bw26_s), rep.bw26_hz);
    snprintf(val, sizeof(val), "%s / %s", bw6_s, bw26_s);
    draw_row(ctx, x0, ry, w, step, "-6/-26dB", val, white); ry += step;

    /* 3. ACPR L / U */
    snprintf(val, sizeof(val), "%.0f / %.0f dBc", clean_z(rep.acpr_low_dbc, 0.5f), clean_z(rep.acpr_hi_dbc, 0.5f));
    float worst_acpr = rep.acpr_low_dbc > rep.acpr_hi_dbc ? rep.acpr_low_dbc : rep.acpr_hi_dbc;
    draw_row(ctx, x0, ry, w, step, "ACPR L/U", val, acpr_color(worst_acpr)); ry += step;

    /* 4. Cyclic Baud / PRF (shows high-rate serial/packet when dominant!) */
    if (!aud_lock) {
        draw_row(ctx, x0, ry, w, step, "BAUD/PRF", "QSY to lock", dim);
    } else if (rep.hcyc_snr_db >= 7.0f && (rep.mod == SIGLAB_MOD_SERIAL_PSK || fabsf(rep.hcyc_rate_hz - 300.0f) <= 16.0f)) {
        snprintf(val, sizeof(val), "%.0f Hz (+%.0f)", rep.hcyc_rate_hz, rep.hcyc_snr_db);
        draw_row(ctx, x0, ry, w, step, "BAUD/PRF", val, lv_color_hex(0xFF80AB));
    } else if (rep.cyc_snr_db >= 5.5f) {
        snprintf(val, sizeof(val), "%.1f Hz (+%.0f)", rep.cyc_rate_hz, rep.cyc_snr_db);
        draw_row(ctx, x0, ry, w, step, "BAUD/PRF", val, lv_color_hex(0x69F0AE));
    } else {
        draw_row(ctx, x0, ry, w, step, "BAUD/PRF", "---", dim);
    }
    ry += step;

    /* 5. FSK Shift / Tone Grid */
    float sh = rep.fhist_shift_hz >= 40.0f ? rep.fhist_shift_hz : rep.fsk_shift_hz;
    if (!aud_lock) {
        draw_row(ctx, x0, ry, w, step, "SHIFT", "QSY to lock", dim);
    } else if (sh >= 70.0f && (rep.fhist_modes == 2 || rep.fsk_shift_hz >= 70.0f)) {
        snprintf(val, sizeof(val), "%.0f Hz (%dst)", sh, rep.fhist_modes > 0 ? rep.fhist_modes : rep.tone_count);
        draw_row(ctx, x0, ry, w, step, "SHIFT", val, lv_color_hex(0x69F0AE));
    } else if (rep.tone_spacing_r >= 0.28f && rep.tone_spacing_hz >= 5.0f) {
        snprintf(val, sizeof(val), "%.1f Hz grid", rep.tone_spacing_hz);
        draw_row(ctx, x0, ry, w, step, "GRID", val, lv_color_hex(0x76FF03));
    } else if (rep.fine_tone_count >= 3) {
        snprintf(val, sizeof(val), "%d tone%s", rep.fine_tone_count, rep.fine_tone_count == 1 ? "" : "s");
        draw_row(ctx, x0, ry, w, step, "TONES", val, cyan);
    } else {
        draw_row(ctx, x0, ry, w, step, "SHIFT", "---", dim);
    }
    ry += step;

    /* 6. Two-Tone IMD3 or Cumulant C42 */
    if (aud_lock && rep.imd_valid) {
        snprintf(val, sizeof(val), "%.1f dBc", rep.imd3_worst_dbc);
        lv_color_t ic = rep.imd3_worst_dbc <= -28.0f ? lv_color_hex(0x69F0AE) :
                        rep.imd3_worst_dbc <= -20.0f ? lv_color_hex(0xFFD54F) : lv_color_hex(0xFF5252);
        draw_row(ctx, x0, ry, w, step, "IMD3", val, ic);
    } else if (aud_lock) {
        snprintf(val, sizeof(val), "%+.2f | +%.0f dB", clean_z(rep.c42_est, 0.005f), rep.z2_snr_db);
        draw_row(ctx, x0, ry, w, step, "C42 / z2", val, lv_color_hex(0xEA80FC));
    } else {
        snprintf(val, sizeof(val), "%.1f dB", rep.crest_db);
        draw_row(ctx, x0, ry, w, step, "CREST", val, white);
    }
    ry += step;

    /* 7. Sideband Symmetry P */
    float sp = clean_z(rep.sym_p, 0.005f);
    const char *sdir = sp < -0.30f ? "USB" : (sp > 0.30f ? "LSB" : "SYM");
    snprintf(val, sizeof(val), "%+.2f (%s)", sp, sdir);
    draw_row(ctx, x0, ry, w, step, "SYM P", val, lv_color_hex(0xFFB74D)); ry += step;

    /* 8. AM Depth or Envelope Sigma/Kurtosis (matches View 2 plotted source!) */
    if (rep.mod == SIGLAB_MOD_AM) {
        snprintf(val, sizeof(val), "+%.0f/-%.0f%%", rep.am_pos_pct, rep.am_neg_pct);
        draw_row(ctx, x0, ry, w, step, "AM MOD", val, lv_color_hex(0xFFD54F));
    } else {
        float disp_esd = rep.const_from_aud ? rep.bb_env_sigma : rep.env_sigma;
        float disp_ek  = rep.const_from_aud ? rep.bb_env_kurt  : rep.env_kurt;
        snprintf(val, sizeof(val), "%.2f / %.1f", disp_esd, disp_ek);
        draw_row(ctx, x0, ry, w, step, "ENV SD/K", val, white);
    }
    ry += step;

    /* 9. Flatness / Chirp */
    snprintf(val, sizeof(val), "%.2f | %+.0fk/s", rep.flatness, clean_z(rep.chirp_khz_s, 0.5f));
    lv_color_t fc = fabsf(rep.chirp_khz_s) > 30.0f ? lv_color_hex(0xFF5252) : white;
    draw_row(ctx, x0, ry, w, step, "FLT/CHRP", val, fc); ry += step;

    /* 10. RFI Comb (alert orange only when cursor sits on a comb tooth; muted when elsewhere in span) */
    if (rep.comb_count >= 3) {
        if (rep.comb_on_cursor) {
            snprintf(val, sizeof(val), "%dx @ %.1fk", rep.comb_count, rep.comb_step_hz * 1e-3f);
            draw_row(ctx, x0, ry, w, step, "COMB", val, lv_color_hex(0xFF6E40));
        } else {
            snprintf(val, sizeof(val), "%dx %.1fk (off)", rep.comb_count, rep.comb_step_hz * 1e-3f);
            draw_row(ctx, x0, ry, w, step, "COMB", val, lv_color_hex(0x90A4AE));
        }
    } else {
        draw_row(ctx, x0, ry, w, step, "COMB", "None", dim);
    }

    /* Footer hint cleanly below row 10 */
    draw_txt(ctx, &sony_14, dim, x0 + 4, y0 + h - footer_h + 1, w - 8, LV_TEXT_ALIGN_CENTER,
             "MFK:Cur  Click:Snap  VFO:Tune");
}

/* ---- Main LVGL draw callback ---- */

static void draw_cb(lv_event_t *e) {
    lv_obj_t      *obj = lv_event_get_target(e);
    lv_draw_ctx_t *ctx = lv_event_get_draw_ctx(e);
    lv_area_t      a;
    lv_obj_get_coords(obj, &a);

    lv_coord_t x0 = a.x1;
    lv_coord_t y0 = a.y1;
    lv_coord_t w  = lv_area_get_width(&a);
    lv_coord_t h  = lv_area_get_height(&a);

    if (!have_rep) {
        draw_txt(ctx, &sony_22, lv_color_hex(0x90A4AE), x0, y0 + h / 2 - 14, w, LV_TEXT_ALIGN_CENTER,
                 "SigLab: Acquiring 100 kHz IQ & cyclic audio...");
        return;
    }

    /* ---- Top Banner (50 px) ---- */
    lv_coord_t top_h = 50;
    lv_color_t mc    = mod_color(rep.mod);

    /* Left classification badge + dedicated right confidence slot (prevents sony_22 wrap/clip!) */
    draw_box(ctx, x0, y0, 466, top_h, lv_color_hex(0x111822), LV_OPA_COVER, mc, LV_OPA_80, 5);
    draw_box(ctx, x0 + 3, y0 + 3, 6, top_h - 6, mc, LV_OPA_COVER, mc, 0, 2);

    char conf_s[16];
    snprintf(conf_s, sizeof(conf_s), "(%d%%)", rep.confidence);
    draw_txt(ctx, &sony_22, mc, x0 + 16, y0 + 3, 368, LV_TEXT_ALIGN_LEFT, rep.mod_name);
    draw_txt(ctx, &sony_22, mc, x0 + 384, y0 + 3, 76, LV_TEXT_ALIGN_RIGHT, conf_s);
    draw_txt(ctx, &sony_16, lv_color_hex(0xB0BEC5), x0 + 16, y0 + 28, 444, LV_TEXT_ALIGN_LEFT, rep.mod_detail);

    /* Right frequency + SNR + Hold badge */
    lv_coord_t rx = x0 + 474, rw = w - 474;
    draw_box(ctx, rx, y0, rw, top_h, lv_color_hex(0x111822), LV_OPA_COVER, lv_color_hex(0x2E4054), LV_OPA_COVER, 5);

    int64_t vfo_hz = rep.center_hz ? (int64_t)rep.center_hz : (int64_t)cparam_i_get(cfg_fg_freq);
    int64_t f_cur  = vfo_hz + (int64_t)rep.cursor_hz;
    if (f_cur < 0) f_cur = 0;
    char ftxt[40];
    snprintf(ftxt, sizeof(ftxt), "%d.%03d.%03d", (int)(f_cur / 1000000), (int)((f_cur / 1000) % 1000), (int)(f_cur % 1000));
    draw_txt(ctx, &sony_22, lv_color_hex(0xFFEE58), rx + 10, y0 + 3, 200, LV_TEXT_ALIGN_LEFT, ftxt);

    char sline[48];
    snprintf(sline, sizeof(sline), "dF %+.2fk | SNR %+.1f dB",
             clean_z((float)rep.cursor_hz * 1e-3f, 0.005f), clean_z(rep.snr_db, 0.05f));
    draw_txt(ctx, &sony_16, lv_color_hex(0xB0BEC5), rx + 10, y0 + 28, rw - 20, LV_TEXT_ALIGN_LEFT, sline);

    if (siglab_get_hold()) {
        draw_box(ctx, rx + rw - 72, y0 + 5, 64, 20, lv_color_hex(0xFF5252), LV_OPA_COVER, lv_color_hex(0xFF8A80), LV_OPA_COVER, 3);
        draw_txt(ctx, &sony_14, lv_color_white(), rx + rw - 72, y0 + 6, 64, LV_TEXT_ALIGN_CENTER, "HOLD");
    } else if (rep.tx) {
        draw_box(ctx, rx + rw - 72, y0 + 5, 64, 20, lv_color_hex(0xD32F2F), LV_OPA_COVER, lv_color_hex(0xFF8A80), LV_OPA_COVER, 3);
        draw_txt(ctx, &sony_14, lv_color_white(), rx + rw - 72, y0 + 6, 64, LV_TEXT_ALIGN_CENTER, "TX MON");
    } else if (rep.filter_warn) {
        const char *warn_lbl = (rep.radio_mode >= radio_mode_am) ? "RF AMC" : "FILT!";
        draw_txt(ctx, &sony_14, lv_color_hex(0xFFD54F), rx + rw - 92, y0 + 6, 84, LV_TEXT_ALIGN_RIGHT, warn_lbl);
    } else {
        draw_txt(ctx, &sony_14, lv_color_hex(0x69F0AE), rx + rw - 72, y0 + 6, 64, LV_TEXT_ALIGN_RIGHT, "LIVE");
    }

    /* ---- Body: Left Scope (510 px) + Right Telemetry Table ---- */
    lv_coord_t body_y = y0 + top_h + 6;
    lv_coord_t body_h = h - top_h - 6;
    lv_coord_t tbl_w  = 256;
    lv_coord_t sc_w   = w - tbl_w - 8;

    switch (cur_view) {
        case VIEW_RF_CYC: draw_view_rf_cyc(ctx, x0, body_y, sc_w, body_h); break;
        case VIEW_PURITY: draw_view_purity(ctx, x0, body_y, sc_w, body_h); break;
        case VIEW_CONST:  draw_view_const(ctx, x0, body_y, sc_w, body_h);  break;
        case VIEW_CLASS:  draw_view_class(ctx, x0, body_y, sc_w, body_h);  break;
        case VIEW_COMINT: draw_view_comint(ctx, x0, body_y, sc_w, body_h); break;
        case VIEW_SCF:    draw_view_scf(ctx, x0, body_y, sc_w, body_h);    break;
        default:          break;
    }
    draw_table(ctx, x0 + sc_w + 8, body_y, tbl_w, body_h);
}

/* ---- Refresh timer (20 Hz, skips redundant redraws when frozen or between DSP frames) ---- */

static void refresh_cb(lv_timer_t *t) {
    (void)t;
    if (!dialog.run || !plot) return;
    if (siglab_get_report(&rep)) {
        have_rep = true;
        if (rep.seq != last_seq) {
            last_seq = rep.seq;
            lv_obj_invalidate(plot);
        }
    }
}

/* ---- Input & Button Handlers ---- */

static void mfk_move(int dir) {
    if (siglab_get_hold()) return;
    int32_t step = (siglab_get_bw() == SIGLAB_BW_1K) ? 100 : 250;
    siglab_set_cursor_hz(siglab_get_cursor_hz() + dir * step);
    lv_obj_invalidate(plot);
}

static void key_cb(lv_event_t *e) {
    uint32_t key = *(uint32_t *)lv_event_get_param(e);

    if (key == LV_KEY_ESC) {
        dialog_destruct();
    } else if (key == KEY_VOL_LEFT_EDIT || key == KEY_VOL_LEFT_SELECT) {
        radio_change_vol(-1);
    } else if (key == KEY_VOL_RIGHT_EDIT || key == KEY_VOL_RIGHT_SELECT) {
        radio_change_vol(1);
    } else if (key == LV_KEY_LEFT || key == LV_KEY_UP) {
        mfk_move(-1);
    } else if (key == LV_KEY_RIGHT || key == LV_KEY_DOWN) {
        mfk_move(1);
    } else if (key == LV_KEY_ENTER) {
        snap_cb(NULL);
    }
}

static void pressed_cb(lv_event_t *e) {
    (void)e;
    snap_cb(NULL);
}

static void rotary_cb(int32_t steps) {
    int32_t cur_f = cparam_i_get(cfg_fg_freq);
    int32_t step  = param_i_get(cfg_mode_freq_step);
    if (step <= 0) step = 100;
    main_screen_set_freq(cur_f + steps * step);
}

static const char *view_label(void) {
    switch (cur_view) {
        case VIEW_RF_CYC: return "View:\nRF+CYC";
        case VIEW_PURITY: return "View:\nPurity";
        case VIEW_CONST:  return "View:\nI/Q+Mod";
        case VIEW_CLASS:  return "View:\nClass";
        case VIEW_COMINT: return "View:\nCOMINT";
        case VIEW_SCF:    return "View:\nDeep SCF";
        default:          return "View";
    }
}

static const char *snap_label(void) {
    if (cur_view == VIEW_COMINT)
        return siglab_get_subchan_mode() ? "SubCh:\nISOL" : "SubCh:\nWide";
    if (cur_view == VIEW_SCF)
        return "2D SCF:\nScan";
    return "Snap\nPeak";
}

static const char *qsy_label(void) {
    if (cur_view == VIEW_COMINT)
        return siglab_get_cma_view() ? "CMA EQ:\nON" : "CMA EQ:\nRaw";
    if (cur_view == VIEW_SCF)
        return "Save\nIQ 5s";
    return "QSY\nCursor";
}

static const char *bw_label(void) {
    static char s[24];
    snprintf(s, sizeof(s), "ROI:\n%s", siglab_bw_name(siglab_get_bw()));
    return s;
}

static const char *hold_label(void) {
    return siglab_get_hold() ? "Hold:\nFROZEN" : "Hold:\nLive";
}

static void view_cb(button_data_t *b) {
    (void)b;
    cur_view = (siglab_view_t)((cur_view + 1) % VIEW_COUNT);
    buttons_refresh(&btn_view);
    buttons_refresh(&btn_snap);
    buttons_refresh(&btn_qsy);
    lv_obj_invalidate(plot);
}

static void snap_cb(button_data_t *b) {
    (void)b;
    if (cur_view == VIEW_COMINT) {
        siglab_set_subchan_mode(!siglab_get_subchan_mode());
        buttons_refresh(&btn_snap);
        lv_obj_invalidate(plot);
        return;
    }
    if (cur_view == VIEW_SCF) {
        siglab_trigger_scf(false); /* Low-rate 1..250 Hz 2D FAM scan */
        lv_obj_invalidate(plot);
        return;
    }
    if (siglab_get_hold()) return;
    siglab_snap_next_peak();
    lv_obj_invalidate(plot);
}

static void snap_long_cb(button_data_t *b) {
    (void)b;
    if (cur_view == VIEW_SCF) {
        siglab_trigger_scf(true); /* High-rate 100..2500 Hz 2D FAM scan */
    } else {
        siglab_set_subchan_mode(!siglab_get_subchan_mode());
        buttons_refresh(&btn_snap);
    }
    lv_obj_invalidate(plot);
}

static void qsy_long_cb(button_data_t *b) {
    (void)b;
    siglab_set_cma_view(!siglab_get_cma_view());
    buttons_refresh(&btn_qsy);
    lv_obj_invalidate(plot);
}

static void qsy_cb(button_data_t *b) {
    (void)b;
    if (cur_view == VIEW_COMINT) {
        siglab_set_cma_view(!siglab_get_cma_view());
        buttons_refresh(&btn_qsy);
        lv_obj_invalidate(plot);
        return;
    }
    if (cur_view == VIEW_SCF) {
        siglab_request_capture();
        lv_obj_invalidate(plot);
        return;
    }
    if (!have_rep) return;
    int32_t off = siglab_get_cursor_hz();
    if (off == 0) return;
    if (siglab_get_hold()) {
        siglab_set_hold(false);
        buttons_refresh(&btn_hold);
    }
    int32_t base_f   = rep.center_hz ? (int32_t)rep.center_hz : (int32_t)cparam_i_get(cfg_fg_freq);
    int32_t pass_mid = 0;
    /* In linear single-sideband/CW modes, land snapped peak at the center of the active RX passband
     * instead of 0 Hz zero-beat (which would land outside the CW/SSB filter & hit the DC blocker!) */
    if (rep.radio_mode >= radio_mode_lsb && rep.radio_mode <= radio_mode_cwr && rep.filter_to_hz > rep.filter_from_hz) {
        pass_mid = (rep.filter_from_hz + rep.filter_to_hz) / 2;
        if (pass_mid < -2000) pass_mid = -2000;
        if (pass_mid >  2000) pass_mid =  2000;
    }
    int32_t new_f = base_f + off - pass_mid;
    if (new_f >= 500000 && new_f <= 54000000) {
        main_screen_set_freq(new_f);
        siglab_set_cursor_hz(0);
        siglab_clear_peak_hold();
    }
    lv_obj_invalidate(plot);
}

static void bw_cb(button_data_t *b) {
    (void)b;
    siglab_set_bw((siglab_bw_t)((siglab_get_bw() + 1) % SIGLAB_BW_COUNT));
    buttons_refresh(&btn_bw);
    lv_obj_invalidate(plot);
}

static void hold_cb(button_data_t *b) {
    (void)b;
    siglab_set_hold(!siglab_get_hold());
    buttons_refresh(&btn_hold);
    lv_obj_invalidate(plot);
}

static void hold_long_cb(button_data_t *b) {
    (void)b;
    siglab_clear_peak_hold();
    lv_obj_invalidate(plot);
}

/* ---- Dialog lifecycle ---- */

static void open_cb(lv_obj_t *parent) {
    dialog.obj = dialog_init(parent);
    have_rep   = false;
    last_seq   = 0;
    siglab_open();

    plot = lv_obj_create(dialog.obj);
    lv_obj_remove_style_all(plot);
    lv_obj_set_size(plot, DIALOG_W - 16, DIALOG_H - 12);
    lv_obj_center(plot);
    lv_obj_set_style_bg_opa(plot, LV_OPA_TRANSP, 0);
    lv_obj_add_event_cb(plot, draw_cb, LV_EVENT_DRAW_MAIN_END, NULL);
    lv_obj_add_event_cb(plot, key_cb, LV_EVENT_KEY, NULL);
    lv_obj_add_event_cb(plot, pressed_cb, LV_EVENT_PRESSED, NULL);

    lv_group_add_obj(keyboard_group, plot);
    lv_group_focus_obj(plot);
    lv_group_set_editing(keyboard_group, true);

    refresh_tmr = lv_timer_create(refresh_cb, 50, NULL); /* 20 Hz UI refresh */
}

static void close_cb(void) {
    if (refresh_tmr) {
        lv_timer_del(refresh_tmr);
        refresh_tmr = NULL;
    }
    siglab_close();
    plot = NULL;
}
