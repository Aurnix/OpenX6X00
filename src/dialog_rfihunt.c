/*
 *  SPDX-License-Identifier: LGPL-2.1-or-later
 *
 *  OpenX6X00 Turbo - RFI Hunter: Submarine Sonar DEMON/Lofargram + Harmonic Comb + ITU-R APD
 *    View 0 (DEMON): Live 0.67 Hz/bin Envelope Spectrum + 64-row Scrolling Sonar Lofargram
 *    View 1 (COMB):  100 kHz RF Spectrum + MFK-Draggable Harmonic Comb Ruler (f0 + k*df)
 *    View 2 (APD):   ITU-R SM.1753 Amplitude Probability Distribution on Rayleigh Grid + Quietness Bars
 */

#include "dialog_rfihunt.h"
#include "rfihunt_dsp.h"

#include "buttons.h"
#include "cfg/cfg_api.h"
#include "events.h"
#include "fonts/font_select.h"
#include "gui_styles.h"
#include "keyboard.h"
#include "key_input.h"
#include "main_screen.h"
#include "radio.h"
#include "screen_main.h"
#include "styles.h"
#include "theme.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef enum {
    RVIEW_DEMON = 0,
    RVIEW_COMB,
    RVIEW_APD,
    RVIEW_COUNT,
} rfi_view_t;

static void open_cb(lv_obj_t *parent);
static void close_cb(void);
static void rotary_cb(int32_t steps);
static void view_cb(button_data_t *b);
static void auto_cb(button_data_t *b);
static void mfk_role_cb(button_data_t *b);
static void span_cb(button_data_t *b);
static void hold_cb(button_data_t *b);
static void hold_long_cb(button_data_t *b);

static const char *view_label(void);
static const char *mfk_role_label(void);
static const char *span_label(void);
static const char *hold_label(void);

static button_data_t btn_view = {.type = BTN_TEXT_FN, .label_fn = view_label,     .press = view_cb};
static button_data_t btn_auto = {.type = BTN_TEXT,    .label = "Auto\nComb",      .press = auto_cb};
static button_data_t btn_mfk  = {.type = BTN_TEXT_FN, .label_fn = mfk_role_label, .press = mfk_role_cb};
static button_data_t btn_span = {.type = BTN_TEXT_FN, .label_fn = span_label,     .press = span_cb};
static button_data_t btn_hold = {.type = BTN_TEXT_FN, .label_fn = hold_label,     .press = hold_cb, .hold = hold_long_cb};

static buttons_page_t page = {{&btn_view, &btn_auto, &btn_mfk, &btn_span, &btn_hold}};

static dialog_t dialog = {
    .run          = false,
    .construct_cb = open_cb,
    .destruct_cb  = close_cb,
    .btn_page     = &page,
    .rotary_cb    = rotary_cb,
};

dialog_t *dialog_rfihunt = &dialog;

static lv_obj_t    *plot;
static lv_timer_t  *refresh_tmr;
static rfi_view_t   cur_view   = RVIEW_DEMON;
static bool         mfk_anchor = false; /* false = MFK drags Comb Step, true = MFK drags Comb Anchor */
static rfi_report_t rep;
static bool         have_rep   = false;

/* Submarine Sonar Lofargram pixel buffer (max 512 x 128 x 4B = 256 KB static) */
#define LOFAR_MAX_W 512
#define LOFAR_MAX_H 128
static lv_color_t lofar_px[LOFAR_MAX_W * LOFAR_MAX_H];
static lv_color_t sonar_lut[256];
static bool       lut_ready = false;

static void init_sonar_lut(void) {
    if (lut_ready) return;
    /* Authentic submarine sonar phosphor ramp: abyssal blue -> deep teal -> emerald green -> gold -> white */
    for (int i = 0; i < 256; i++) {
        uint8_t r, g, b;
        if (i < 48) {
            float t = (float)i / 48.0f;
            r = (uint8_t)(4 + t * 2);
            g = (uint8_t)(10 + t * 34);
            b = (uint8_t)(20 + t * 44);
        } else if (i < 128) {
            float t = (float)(i - 48) / 80.0f;
            r = (uint8_t)(6 + t * 14);
            g = (uint8_t)(44 + t * 150);
            b = (uint8_t)(64 + t * 28);
        } else if (i < 208) {
            float t = (float)(i - 128) / 80.0f;
            r = (uint8_t)(20 + t * 225);
            g = (uint8_t)(194 + t * 46);
            b = (uint8_t)(92 - t * 62);
        } else {
            float t = (float)(i - 208) / 47.0f;
            r = (uint8_t)(245 + t * 10);
            g = (uint8_t)(240 + t * 15);
            b = (uint8_t)(30 + t * 225);
        }
        sonar_lut[i] = lv_color_make(r, g, b);
    }
    lut_ready = true;
}

/* ---- Color helpers ---- */

static lv_color_t culprit_color(rfi_culprit_t c) {
    switch (c) {
        case RFI_CULPRIT_CLEAN:         return lv_color_hex(0x69F0AE); /* emerald */
        case RFI_CULPRIT_RECTIFIER_120: return lv_color_hex(0xFFD54F); /* gold */
        case RFI_CULPRIT_MAINS_50_100:  return lv_color_hex(0xFFB74D); /* amber */
        case RFI_CULPRIT_SMPS_COMB:     return lv_color_hex(0xFF6E40); /* alert orange */
        case RFI_CULPRIT_MAINS_60_ARC:
        case RFI_CULPRIT_IMPULSIVE:     return lv_color_hex(0xFF5252); /* alarm red */
        case RFI_CULPRIT_MOD_HUM:       return lv_color_hex(0x4FC3F7); /* cyan */
        default:                        return lv_color_hex(0xB0BEC5);
    }
}

static lv_color_t quiet_color(int score) {
    if (score >= 75) return lv_color_hex(0x69F0AE);
    if (score >= 45) return lv_color_hex(0xFFD54F);
    return lv_color_hex(0xFF5252);
}

static lv_color_t vd_color(float vd) {
    if (vd <= 1.8f) return lv_color_hex(0x69F0AE);
    if (vd <= 3.8f) return lv_color_hex(0xFFD54F);
    return lv_color_hex(0xFF5252);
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

/* ---- View 0: Submarine DEMON Envelope Spectrum + Scrolling Sonar Lofargram ---- */

static void draw_view_demon(lv_draw_ctx_t *ctx, lv_coord_t x0, lv_coord_t y0, lv_coord_t w, lv_coord_t h) {
    lv_coord_t sp_h  = (h * 45) / 100;
    lv_coord_t gap   = 6;
    lv_coord_t lof_y = y0 + sp_h + gap;
    lv_coord_t lof_h = h - sp_h - gap;

    lv_color_t bg     = lv_color_hex(0x060C14);
    lv_color_t grid   = lv_color_hex(0x162836);
    lv_color_t border = lv_color_hex(0x28455A);
    lv_color_t dim    = lv_color_hex(0x7FA0B5);

    float dmax = rep.demon_max_hz > 100.0f ? rep.demon_max_hz : 250.0f;

    /* ---- Top box: DEMON Envelope Spectrum ---- */
    draw_box(ctx, x0, y0, w, sp_h, bg, LV_OPA_COVER, border, LV_OPA_COVER, 4);
    lv_coord_t px = x0 + 6, py = y0 + 18, pw = w - 12, ph = sp_h - 32;

    /* Horizontal grid + +6 dB threshold */
    for (int g = 1; g <= 2; g++)
        draw_seg(ctx, px, py + (ph * g) / 3, px + pw, py + (ph * g) / 3, grid, 1, LV_OPA_80);

    /* Mains / inverter reference markers */
    static const float ticks250[] = {50.0f, 60.0f, 100.0f, 120.0f, 180.0f, 240.0f};
    static const float ticks500[] = {60.0f, 120.0f, 180.0f, 240.0f, 360.0f, 480.0f};
    const float *ticks = (dmax > 300.0f) ? ticks500 : ticks250;
    for (int t = 0; t < 6; t++) {
        lv_coord_t gx = px + (lv_coord_t)((ticks[t] / dmax) * (float)pw);
        bool       maj = (ticks[t] == 60.0f || ticks[t] == 120.0f);
        draw_seg(ctx, gx, py, gx, py + ph, maj ? lv_color_hex(0x2A4D5E) : grid, 1, LV_OPA_90);
        char lbl[12];
        snprintf(lbl, sizeof(lbl), "%.0f", ticks[t]);
        draw_txt(ctx, &sony_14, maj ? lv_color_hex(0x90CAF9) : dim, gx - 16, py + ph + 1, 32, LV_TEXT_ALIGN_CENTER, lbl);
    }

    if (rep.demon_valid) {
        lv_coord_t ox = px, oy = py + ph;
        for (int i = 0; i < RFI_DEMON_BINS; i++) {
            lv_coord_t sx = px + (i * pw) / (RFI_DEMON_BINS - 1);
            float      n  = rep.demon_db[i] / 28.0f;
            if (n < 0.0f) n = 0.0f; else if (n > 1.0f) n = 1.0f;
            lv_coord_t sy = py + ph - (lv_coord_t)(n * (float)ph);
            if (i > 0) draw_seg(ctx, ox, oy, sx, sy, lv_color_hex(0x00E676), 2, LV_OPA_COVER);
            ox = sx; oy = sy;
        }
        /* Highlight dominant DEMON fundamental + its integer harmonics (2x, 3x, 4x) */
        if (rep.demon_peak_snr_db >= 6.0f && rep.demon_peak_hz >= 4.0f) {
            for (int m = 1; m <= 4; m++) {
                float fh = rep.demon_peak_hz * (float)m;
                if (fh > dmax) break;
                lv_coord_t hx = px + (lv_coord_t)((fh / dmax) * (float)pw);
                draw_seg(ctx, hx, py, hx, py + (m == 1 ? ph : 12),
                         m == 1 ? lv_color_hex(0xFF5252) : lv_color_hex(0xFFD54F), m == 1 ? 1 : 2, LV_OPA_90);
            }
        }
    }

    char hdr[64];
    snprintf(hdr, sizeof(hdr), "DEMON ENVELOPE FFT (0-%.0f Hz, 0.67 Hz/bin)", dmax);
    draw_txt(ctx, &sony_14, lv_color_hex(0x80CBC4), x0 + 8, y0 + 2, 310, LV_TEXT_ALIGN_LEFT, hdr);
    if (rep.demon_valid && rep.demon_peak_snr_db >= 6.0f) {
        snprintf(hdr, sizeof(hdr), "Pk %.1f Hz (+%.0f dB)", rep.demon_peak_hz, rep.demon_peak_snr_db);
        draw_txt(ctx, &sony_14, lv_color_hex(0xFF8A80), x0 + w - 180, y0 + 2, 172, LV_TEXT_ALIGN_RIGHT, hdr);
    } else {
        draw_txt(ctx, &sony_14, dim, x0 + w - 150, y0 + 2, 142, LV_TEXT_ALIGN_RIGHT, "No hum/mod");
    }

    /* ---- Bottom box: 64-Row Scrolling Submarine Sonar Lofargram ---- */
    draw_box(ctx, x0, lof_y, w, lof_h, bg, LV_OPA_COVER, border, LV_OPA_COVER, 4);
    draw_txt(ctx, &sony_14, lv_color_hex(0x69F0AE), x0 + 8, lof_y + 2, 260, LV_TEXT_ALIGN_LEFT,
             "LOFARGRAM (TIME v  |  SONAR PHOSPHOR)");
    draw_txt(ctx, &sony_14, dim, x0 + w - 160, lof_y + 2, 152, LV_TEXT_ALIGN_RIGHT,
             "~6 s history");

    lv_coord_t lx = x0 + 6, ly = lof_y + 18, lw = w - 12, lh = lof_h - 24;
    if (lw > LOFAR_MAX_W) lw = LOFAR_MAX_W;
    if (lh > LOFAR_MAX_H) lh = LOFAR_MAX_H;
    if (lw > 8 && lh > 8) {
        static uint8_t lofar_hist[RFI_LOFAR_ROWS][RFI_DEMON_BINS];
        rfihunt_copy_lofar(lofar_hist);
        for (int y = 0; y < lh; y++) {
            int            src_r = (y * RFI_LOFAR_ROWS) / lh;
            const uint8_t *row   = lofar_hist[src_r];
            lv_color_t    *dst   = lofar_px + y * lw;
            for (int x = 0; x < lw; x++) {
                int b = (x * RFI_DEMON_BINS) / lw;
                dst[x] = sonar_lut[row[b]];
            }
        }
        lv_draw_img_dsc_t id;
        lv_draw_img_dsc_init(&id);
        lv_img_dsc_t img = {
            .header.always_zero = 0,
            .header.cf          = LV_IMG_CF_TRUE_COLOR,
            .header.w           = (uint32_t)lw,
            .header.h           = (uint32_t)lh,
            .data_size          = (uint32_t)(lw * lh * (int)sizeof(lv_color_t)),
            .data               = (const uint8_t *)lofar_px,
        };
        lv_area_t ia = {lx, ly, lx + lw - 1, ly + lh - 1};
        lv_draw_img(ctx, &id, &ia, &img);

        /* Subtle 60 / 120 Hz vertical alignment lines over Lofargram */
        for (int t = 0; t < 2; t++) {
            float f = (t == 0) ? 60.0f : 120.0f;
            lv_coord_t gx = lx + (lv_coord_t)((f / dmax) * (float)lw);
            draw_seg(ctx, gx, ly, gx, ly + lh - 1, lv_color_hex(0xFFFFFF), 1, LV_OPA_20);
        }
    }
}

/* ---- View 1: Draggable Harmonic Comb Ruler on 100 kHz RF Spectrum ---- */

static void draw_view_comb(lv_draw_ctx_t *ctx, lv_coord_t x0, lv_coord_t y0, lv_coord_t w, lv_coord_t h) {
    lv_color_t bg     = lv_color_hex(0x060C14);
    lv_color_t grid   = lv_color_hex(0x162836);
    lv_color_t border = lv_color_hex(0x28455A);
    lv_color_t dim    = lv_color_hex(0x7FA0B5);

    draw_box(ctx, x0, y0, w, h, bg, LV_OPA_COVER, border, LV_OPA_COVER, 4);

    lv_coord_t px = x0 + 6, py = y0 + 22, pw = w - 12, ph = h - 54;
    float      span_hz = rep.span_hz ? (float)rep.span_hz : 100000.0f;
    float      db_min  = rep.noise_db - 6.0f;
    float      db_max  = rep.noise_db + 52.0f;
    if (rep.peak_db + 6.0f > db_max) db_max = rep.peak_db + 6.0f;
    float db_rng = db_max - db_min;
    if (db_rng < 20.0f) db_rng = 20.0f;

    /* Horizontal dB grid + +6 dB spur-hit threshold line */
    for (int g = 1; g <= 3; g++)
        draw_seg(ctx, px, py + (ph * g) / 4, px + pw, py + (ph * g) / 4, grid, 1, LV_OPA_80);
    float thr_n = (rep.noise_db + 6.0f - db_min) / db_rng;
    if (thr_n > 0.0f && thr_n < 1.0f) {
        lv_coord_t ty = py + ph - (lv_coord_t)(thr_n * (float)ph);
        draw_seg(ctx, px, ty, px + pw, ty, lv_color_hex(0x455A64), 1, LV_OPA_80);
    }

    /* Frequency ticks */
    for (int q = -2; q <= 2; q++) {
        float      off_hz = q * span_hz * 0.2f;
        lv_coord_t gx     = px + (lv_coord_t)((0.5f + off_hz / span_hz) * (float)pw);
        draw_seg(ctx, gx, py, gx, py + ph, q == 0 ? lv_color_hex(0x3A5068) : grid, 1, LV_OPA_80);
        char lbl[16];
        if (q == 0)              snprintf(lbl, sizeof(lbl), "VFO");
        else if (span_hz < 30e3) snprintf(lbl, sizeof(lbl), "%+.1fk", off_hz * 1e-3f);
        else                     snprintf(lbl, sizeof(lbl), "%+.0fk", off_hz * 1e-3f);
        draw_txt(ctx, &sony_14, q == 0 ? lv_color_hex(0xB0C4DE) : dim, gx - 24, py + ph + 2, 48, LV_TEXT_ALIGN_CENTER, lbl);
    }

    /* Harmonic Comb Ruler teeth (f0 + k * step) */
    float anc  = rep.comb_anchor_hz;
    float step = rep.comb_step_hz >= 1000.0f ? rep.comb_step_hz : 10000.0f;
    float half = span_hz * 0.48f;
    int   kmin = (int)ceilf((-half - anc) / step);
    int   kmax = (int)floorf((half - anc) / step);
    if (kmax - kmin <= 80) {
        for (int k = kmin; k <= kmax; k++) {
            float      f   = anc + (float)k * step;
            float      un  = 0.5f + f / span_hz;
            lv_coord_t tx  = px + (lv_coord_t)(un * (float)pw);
            int        bin = (int)lrintf(un * (float)(RFI_RF_BINS - 1));
            bool       hit = false;
            for (int d = -2; d <= 2; d++) {
                int b = bin + d;
                if (b >= 0 && b < RFI_RF_BINS && rep.rf_db[b] >= rep.noise_db + 6.0f) {
                    hit = true;
                    break;
                }
            }
            if (k == 0) {
                /* Anchor tooth in bright yellow */
                draw_seg(ctx, tx, py, tx, py + ph, lv_color_hex(0xFFEE58), 2, LV_OPA_COVER);
                draw_box(ctx, tx - 4, py, 9, 8, lv_color_hex(0xFFEE58), LV_OPA_COVER, bg, 0, 2);
            } else if (hit) {
                /* Matched harmonic spur in alert orange-red */
                draw_seg(ctx, tx, py, tx, py + ph, lv_color_hex(0xFF6E40), 2, LV_OPA_80);
                draw_box(ctx, tx - 3, py, 7, 7, lv_color_hex(0xFF5252), LV_OPA_COVER, lv_color_white(), LV_OPA_80, 2);
            } else {
                /* Empty ruler tooth in dim dashed grey */
                draw_seg(ctx, tx, py, tx, py + ph, lv_color_hex(0x546E7A), 1, LV_OPA_40);
                draw_box(ctx, tx - 2, py, 5, 5, lv_color_hex(0x546E7A), LV_OPA_60, bg, 0, 1);
            }
        }
    }

    /* Peak-hold + Live RF spectrum */
    lv_coord_t ox = px, ohy = py + ph, oly = py + ph;
    for (int i = 0; i < RFI_RF_BINS; i++) {
        lv_coord_t sx = px + (i * pw) / (RFI_RF_BINS - 1);
        float      hn = (rep.rf_hold_db[i] - db_min) / db_rng;
        float      ln = (rep.rf_db[i]      - db_min) / db_rng;
        if (hn < 0.0f) hn = 0.0f; else if (hn > 1.0f) hn = 1.0f;
        if (ln < 0.0f) ln = 0.0f; else if (ln > 1.0f) ln = 1.0f;
        lv_coord_t hy = py + ph - (lv_coord_t)(hn * (float)ph);
        lv_coord_t ly = py + ph - (lv_coord_t)(ln * (float)ph);
        if (i > 0) {
            draw_seg(ctx, ox, ohy, sx, hy, lv_color_hex(0xFF9800), 1, LV_OPA_50);
            draw_seg(ctx, ox, oly, sx, ly, lv_color_hex(0x26C6DA), 2, LV_OPA_COVER);
        }
        ox = sx; ohy = hy; oly = ly;
    }

    /* Header + bottom ruler status bar */
    char hdr[80];
    snprintf(hdr, sizeof(hdr), "HARMONIC COMB RULER  |  MFK -> %s", mfk_anchor ? "ANCHOR f0" : "SPACING df");
    draw_txt(ctx, &sony_14, lv_color_hex(0xFFEE58), x0 + 8, y0 + 3, 330, LV_TEXT_ALIGN_LEFT, hdr);
    snprintf(hdr, sizeof(hdr), "Hits: %d / %d", rep.comb_hits, rep.comb_total);
    draw_txt(ctx, &sony_14, rep.comb_hits >= 4 ? lv_color_hex(0xFF6E40) : lv_color_hex(0x69F0AE),
             x0 + w - 140, y0 + 3, 132, LV_TEXT_ALIGN_RIGHT, hdr);

    snprintf(hdr, sizeof(hdr), "Step df: %.2f kHz   |   Anchor f0: %+.2f kHz   |   Click MFK = Auto-Lock",
             step * 1e-3f, anc * 1e-3f);
    draw_txt(ctx, &sony_14, lv_color_hex(0xCFD8DC), x0 + 8, y0 + h - 18, w - 16, LV_TEXT_ALIGN_LEFT, hdr);
}

/* ---- View 2: ITU-R SM.1753 Rayleigh APD Plot + Quietness Bars ---- */

/* Map probability P in [0.0005, 0.99] to Rayleigh-linearized Y coordinate [0..1] (0=top/99%, 1=bottom/0.05%)
 * On Rayleigh axes, y = log10(-ln(P)) makes Gaussian/Rayleigh noise a PERFECT STRAIGHT LINE vs dB! */
static float rayleigh_y_norm(float p) {
    if (p > 0.99f)   p = 0.99f;
    if (p < 0.0003f) p = 0.0003f;
    float y    = log10f(-logf(p));          /* P=0.99 -> -2.0, P=0.0003 -> +0.91 */
    float ymin = -2.0f, ymax = 0.92f;
    float n    = (y - ymin) / (ymax - ymin);
    if (n < 0.0f) n = 0.0f;
    if (n > 1.0f) n = 1.0f;
    return n;
}

static void draw_bar_meter(lv_draw_ctx_t *ctx, lv_coord_t x, lv_coord_t y, lv_coord_t w,
                           const char *lbl, const char *val, float frac, lv_color_t col) {
    draw_txt(ctx, &sony_14, lv_color_hex(0x90A4AE), x, y, 88, LV_TEXT_ALIGN_LEFT, lbl);
    lv_coord_t bx = x + 90, bw = w - 162;
    draw_box(ctx, bx, y + 3, bw, 10, lv_color_hex(0x13202E), LV_OPA_COVER, lv_color_hex(0x28455A), LV_OPA_COVER, 2);
    if (frac < 0.0f) frac = 0.0f; else if (frac > 1.0f) frac = 1.0f;
    lv_coord_t fw = (lv_coord_t)(frac * (float)(bw - 2));
    if (fw > 1) draw_box(ctx, bx + 1, y + 4, fw, 8, col, LV_OPA_COVER, col, 0, 1);
    draw_txt(ctx, &sony_14, col, x + w - 68, y, 68, LV_TEXT_ALIGN_RIGHT, val);
}

static void draw_view_apd(lv_draw_ctx_t *ctx, lv_coord_t x0, lv_coord_t y0, lv_coord_t w, lv_coord_t h) {
    lv_coord_t apd_h = (h * 66) / 100;
    lv_coord_t gap   = 6;
    lv_coord_t mtr_y = y0 + apd_h + gap;
    lv_coord_t mtr_h = h - apd_h - gap;

    lv_color_t bg     = lv_color_hex(0x060C14);
    lv_color_t grid   = lv_color_hex(0x162836);
    lv_color_t border = lv_color_hex(0x28455A);
    lv_color_t dim    = lv_color_hex(0x7FA0B5);

    /* ---- Top box: Rayleigh-Linearized ITU-R SM.1753 APD Curve ---- */
    draw_box(ctx, x0, y0, w, apd_h, bg, LV_OPA_COVER, border, LV_OPA_COVER, 4);
    lv_coord_t px = x0 + 44, py = y0 + 20, pw = w - 54, ph = apd_h - 36;

    /* Probability horizontal gridlines (well-spaced on Rayleigh scale: 90%, 50%, 10%, 0.1%) */
    static const struct { float p; const char *lbl; } plines[] = {
        {0.90f, "90%"}, {0.50f, "50%"}, {0.10f, "10%"}, {0.001f, "0.1%"},
    };
    for (size_t i = 0; i < sizeof(plines) / sizeof(plines[0]); i++) {
        lv_coord_t gy = py + (lv_coord_t)(rayleigh_y_norm(plines[i].p) * (float)ph);
        draw_seg(ctx, px, gy, px + pw, gy, grid, 1, LV_OPA_90);
        draw_txt(ctx, &sony_14, dim, x0 + 3, gy - 7, 38, LV_TEXT_ALIGN_RIGHT, plines[i].lbl);
    }

    /* Amplitude vertical gridlines (-10, -5, 0 RMS, +5, +10, +15, +20 dB) */
    for (int db = -10; db <= 20; db += 5) {
        float      un = ((float)db - RFI_APD_MIN_DB) / (RFI_APD_MAX_DB - RFI_APD_MIN_DB);
        lv_coord_t gx = px + (lv_coord_t)(un * (float)pw);
        draw_seg(ctx, gx, py, gx, py + ph, db == 0 ? lv_color_hex(0x3A5A70) : grid, 1, LV_OPA_80);
        char lbl[12];
        if (db == 0) snprintf(lbl, sizeof(lbl), "0");
        else         snprintf(lbl, sizeof(lbl), "%+d", db);
        draw_txt(ctx, &sony_14, db == 0 ? lv_color_hex(0xCFD8DC) : dim, gx - 16, py + ph + 1, 32, LV_TEXT_ALIGN_CENTER, lbl);
    }

    /* Theoretical Rayleigh / Gaussian straight reference line: P = exp(-10^(dB/10)) */
    lv_coord_t rx_prev = 0, ry_prev = 0;
    bool       r_started = false;
    for (int i = 0; i < RFI_APD_BINS; i++) {
        float db = RFI_APD_MIN_DB + ((float)i / (float)(RFI_APD_BINS - 1)) * (RFI_APD_MAX_DB - RFI_APD_MIN_DB);
        float p  = expf(-powf(10.0f, db * 0.1f));
        if (p < 0.0003f || p > 0.995f) continue;
        lv_coord_t sx = px + (i * pw) / (RFI_APD_BINS - 1);
        lv_coord_t sy = py + (lv_coord_t)(rayleigh_y_norm(p) * (float)ph);
        if (r_started && (i & 1)) {
            draw_seg(ctx, rx_prev, ry_prev, sx, sy, lv_color_hex(0x69F0AE), 1, LV_OPA_80);
        }
        rx_prev = sx; ry_prev = sy; r_started = true;
    }

    /* Live measured APD curve (bright cyan when Gaussian, gold/red when impulsive) */
    if (rep.apd_valid) {
        lv_color_t cc = rep.vd_db <= 1.8f ? lv_color_hex(0x00E5FF) : vd_color(rep.vd_db);
        lv_coord_t ox = 0, oy = 0;
        bool       started = false;
        for (int i = 0; i < RFI_APD_BINS; i++) {
            float p = rep.apd_prob[i];
            if (p <= 0.00035f || p >= 0.995f) continue;
            lv_coord_t sx = px + (i * pw) / (RFI_APD_BINS - 1);
            lv_coord_t sy = py + (lv_coord_t)(rayleigh_y_norm(p) * (float)ph);
            if (started) draw_seg(ctx, ox, oy, sx, sy, cc, 2, LV_OPA_COVER);
            ox = sx; oy = sy; started = true;
        }
    }

    draw_txt(ctx, &sony_14, lv_color_hex(0xB0C4DE), x0 + 8, y0 + 2, 290, LV_TEXT_ALIGN_LEFT,
             "ITU-R SM.1753 APD (dB vs RMS)");
    draw_txt(ctx, &sony_14, lv_color_hex(0x69F0AE), x0 + w - 185, y0 + 2, 177, LV_TEXT_ALIGN_RIGHT,
             "Dashed = Ideal Thermal");

    /* ---- Bottom box: 3 Quick EMC Diagnostic Bars ---- */
    draw_box(ctx, x0, mtr_y, w, mtr_h, bg, LV_OPA_COVER, border, LV_OPA_COVER, 4);
    lv_coord_t mx = x0 + 10, mw = w - 20;
    lv_coord_t row_s = (mtr_h - 8) / 3;
    if (row_s < 18) row_s = 18;
    char vbuf[24];

    snprintf(vbuf, sizeof(vbuf), "%.2f dB", rep.vd_db);
    draw_bar_meter(ctx, mx, mtr_y + 4, mw, "ITU Vd:", vbuf, (rep.vd_db - 1.0f) / 8.0f, vd_color(rep.vd_db));

    float hum_max = rep.hum_120_db > rep.hum_60_db ? rep.hum_120_db : rep.hum_60_db;
    snprintf(vbuf, sizeof(vbuf), "+%.0f dB", hum_max);
    draw_bar_meter(ctx, mx, mtr_y + 4 + row_s, mw, "Mains Hum:", vbuf, hum_max / 24.0f,
                   hum_max >= 10.0f ? lv_color_hex(0xFF5252) : (hum_max >= 5.0f ? lv_color_hex(0xFFD54F) : lv_color_hex(0x69F0AE)));

    snprintf(vbuf, sizeof(vbuf), "%d / 100", rep.quiet_score);
    draw_bar_meter(ctx, mx, mtr_y + 4 + 2 * row_s, mw, "Quietness:", vbuf, (float)rep.quiet_score / 100.0f,
                   quiet_color(rep.quiet_score));
}

/* ---- Right-Hand Telemetry Table (10 dynamic rows + footer, zero clipping) ---- */

static void draw_row(lv_draw_ctx_t *ctx, lv_coord_t x, lv_coord_t y, lv_coord_t w, lv_coord_t step,
                     const char *k, const char *v, lv_color_t vc) {
    draw_txt(ctx, &sony_14, lv_color_hex(0x8FA3B8), x + 8, y + 2, 82, LV_TEXT_ALIGN_LEFT, k);
    draw_txt(ctx, &sony_14, vc, x + 90, y + 2, w - 98, LV_TEXT_ALIGN_RIGHT, v);
    draw_seg(ctx, x + 6, y + step - 1, x + w - 6, y + step - 1, lv_color_hex(0x18222E), 1, LV_OPA_80);
}

static void draw_table(lv_draw_ctx_t *ctx, lv_coord_t x0, lv_coord_t y0, lv_coord_t w, lv_coord_t h) {
    lv_color_t bg     = lv_color_hex(0x0D1219);
    lv_color_t border = lv_color_hex(0x28455A);
    lv_color_t white  = lv_color_hex(0xECEFF1);
    lv_color_t cyan   = lv_color_hex(0x4FC3F7);
    lv_color_t dim    = lv_color_hex(0x78909C);

    draw_box(ctx, x0, y0, w, h, bg, LV_OPA_COVER, border, LV_OPA_COVER, 4);

    lv_coord_t footer_h = 19;
    lv_coord_t step     = (h - footer_h - 6) / 10;
    if (step < 17) step = 17;
    lv_coord_t ry = y0 + 3;
    char       val[40];

    /* 1. Site Quietness Score */
    snprintf(val, sizeof(val), "%d / 100", rep.quiet_score);
    draw_row(ctx, x0, ry, w, step, "QUIET SCR", val, quiet_color(rep.quiet_score)); ry += step;

    /* 2. Noise Floor */
    snprintf(val, sizeof(val), "%.1f dBm", rep.noise_db);
    draw_row(ctx, x0, ry, w, step, "NOISE FLR", val, cyan); ry += step;

    /* 3. ITU-R P.372 Vd */
    if (rep.apd_valid) {
        const char *tag = rep.vd_db <= 1.8f ? "Gauss" : (rep.vd_db <= 3.8f ? "Mod" : "IMP!");
        snprintf(val, sizeof(val), "%.2fdB (%s)", rep.vd_db, tag);
        draw_row(ctx, x0, ry, w, step, "ITU Vd", val, vd_color(rep.vd_db));
    } else {
        draw_row(ctx, x0, ry, w, step, "ITU Vd", "---", dim);
    }
    ry += step;

    /* 4. APD 0.1% Excess over Rayleigh */
    if (rep.apd_valid) {
        snprintf(val, sizeof(val), "%+.1f dB", rep.apd_excess_01_db);
        lv_color_t ec = rep.apd_excess_01_db <= 1.5f ? lv_color_hex(0x69F0AE) :
                        rep.apd_excess_01_db <= 4.0f ? lv_color_hex(0xFFD54F) : lv_color_hex(0xFF5252);
        draw_row(ctx, x0, ry, w, step, "dAPD 0.1%", val, ec);
    } else {
        draw_row(ctx, x0, ry, w, step, "dAPD 0.1%", "---", dim);
    }
    ry += step;

    /* 5. Dominant DEMON Peak */
    if (rep.demon_valid && rep.demon_peak_snr_db >= 5.5f) {
        snprintf(val, sizeof(val), "%.1fHz (+%.0f)", rep.demon_peak_hz, rep.demon_peak_snr_db);
        draw_row(ctx, x0, ry, w, step, "DEMON PK", val, lv_color_hex(0x69F0AE));
    } else {
        draw_row(ctx, x0, ry, w, step, "DEMON PK", "---", dim);
    }
    ry += step;

    /* 6. US 60 / 120 Hz Hum */
    snprintf(val, sizeof(val), "+%.0f / +%.0f dB", rep.hum_60_db, rep.hum_120_db);
    lv_color_t h60c = (rep.hum_120_db >= 9.0f || rep.hum_60_db >= 9.0f) ? lv_color_hex(0xFFD54F) : white;
    draw_row(ctx, x0, ry, w, step, "60/120Hz", val, h60c); ry += step;

    /* 7. EU 50 / 100 Hz Hum */
    snprintf(val, sizeof(val), "+%.0f / +%.0f dB", rep.hum_50_db, rep.hum_100_db);
    draw_row(ctx, x0, ry, w, step, "50/100Hz", val, white); ry += step;

    /* 8. Power-line Arcing Index */
    const char *atag = rep.arc_index >= 5.0f ? "HIGH" : (rep.arc_index >= 2.5f ? "MED" : "LOW");
    snprintf(val, sizeof(val), "%s (%.1f)", atag, rep.arc_index);
    lv_color_t ac = rep.arc_index >= 5.0f ? lv_color_hex(0xFF5252) :
                    rep.arc_index >= 2.5f ? lv_color_hex(0xFFD54F) : lv_color_hex(0x69F0AE);
    draw_row(ctx, x0, ry, w, step, "ARC IDX", val, ac); ry += step;

    /* 9. Comb Match */
    snprintf(val, sizeof(val), "%d/%d @ %.1fk", rep.comb_hits, rep.comb_total, rep.comb_step_hz * 1e-3f);
    draw_row(ctx, x0, ry, w, step, "COMB HIT", val, rep.comb_hits >= 4 ? lv_color_hex(0xFF6E40) : cyan); ry += step;

    /* 10. Comb Anchor */
    snprintf(val, sizeof(val), "%+.2f kHz", rep.comb_anchor_hz * 1e-3f);
    draw_row(ctx, x0, ry, w, step, "COMB ORG", val, lv_color_hex(0xFFEE58));

    draw_txt(ctx, &sony_14, dim, x0 + 4, y0 + h - footer_h + 1, w - 8, LV_TEXT_ALIGN_CENTER,
             "MFK:Comb  Click:Auto  VFO:Tune");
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
                 "RFI Hunter: Initializing DEMON sonar & APD...");
        return;
    }

    /* ---- Top Diagnosis Banner (50 px) ---- */
    lv_coord_t top_h = 50;
    lv_color_t cc    = culprit_color(rep.culprit);

    draw_box(ctx, x0, y0, 466, top_h, lv_color_hex(0x0D1520), LV_OPA_COVER, cc, LV_OPA_80, 5);
    draw_box(ctx, x0 + 3, y0 + 3, 6, top_h - 6, cc, LV_OPA_COVER, cc, 0, 2);
    draw_txt(ctx, &sony_22, cc, x0 + 16, y0 + 3, 444, LV_TEXT_ALIGN_LEFT, rep.culprit_name);
    draw_txt(ctx, &sony_16, lv_color_hex(0xB0BEC5), x0 + 16, y0 + 28, 444, LV_TEXT_ALIGN_LEFT, rep.culprit_detail);

    /* Right Quietness + Vd + Live/Hold badge */
    lv_coord_t rx = x0 + 474, rw = w - 474;
    draw_box(ctx, rx, y0, rw, top_h, lv_color_hex(0x0D1520), LV_OPA_COVER, lv_color_hex(0x28455A), LV_OPA_COVER, 5);

    char qtxt[32];
    snprintf(qtxt, sizeof(qtxt), "QUIET %d/100", rep.quiet_score);
    draw_txt(ctx, &sony_22, quiet_color(rep.quiet_score), rx + 10, y0 + 3, 195, LV_TEXT_ALIGN_LEFT, qtxt);

    char sline[48];
    snprintf(sline, sizeof(sline), "Vd %.2f dB  |  Flr %.1f dBm", rep.apd_valid ? rep.vd_db : 1.05f, rep.noise_db);
    draw_txt(ctx, &sony_16, lv_color_hex(0xB0BEC5), rx + 10, y0 + 28, rw - 20, LV_TEXT_ALIGN_LEFT, sline);

    if (rfihunt_get_hold()) {
        draw_box(ctx, rx + rw - 72, y0 + 5, 64, 20, lv_color_hex(0xFF5252), LV_OPA_COVER, lv_color_hex(0xFF8A80), LV_OPA_COVER, 3);
        draw_txt(ctx, &sony_14, lv_color_white(), rx + rw - 72, y0 + 6, 64, LV_TEXT_ALIGN_CENTER, "HOLD");
    } else {
        draw_txt(ctx, &sony_14, lv_color_hex(0x69F0AE), rx + rw - 72, y0 + 6, 64, LV_TEXT_ALIGN_RIGHT, "SONAR");
    }

    /* ---- Body: Left Scope + Right Table ---- */
    lv_coord_t body_y = y0 + top_h + 6;
    lv_coord_t body_h = h - top_h - 6;
    lv_coord_t tbl_w  = 256;
    lv_coord_t sc_w   = w - tbl_w - 8;

    switch (cur_view) {
        case RVIEW_DEMON: draw_view_demon(ctx, x0, body_y, sc_w, body_h); break;
        case RVIEW_COMB:  draw_view_comb(ctx, x0, body_y, sc_w, body_h);  break;
        case RVIEW_APD:   draw_view_apd(ctx, x0, body_y, sc_w, body_h);   break;
        default:          break;
    }
    draw_table(ctx, x0 + sc_w + 8, body_y, tbl_w, body_h);
}

/* ---- Refresh timer (20 Hz) ---- */

static void refresh_cb(lv_timer_t *t) {
    (void)t;
    if (!dialog.run || !plot) return;
    if (rfihunt_get_report(&rep)) have_rep = true;
    lv_obj_invalidate(plot);
}

/* ---- Input & Button Handlers ---- */

static void mfk_move(int dir) {
    if (mfk_anchor) {
        rfihunt_set_comb_anchor(rfihunt_get_comb_anchor() + (float)dir * 250.0f);
    } else {
        float cur  = rfihunt_get_comb_step();
        float step = (cur >= 10000.0f) ? 250.0f : 100.0f;
        rfihunt_set_comb_step(cur + (float)dir * step);
    }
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
        auto_cb(NULL);
    }
}

static void pressed_cb(lv_event_t *e) {
    (void)e;
    auto_cb(NULL);
}

static void rotary_cb(int32_t steps) {
    int32_t cur_f = cparam_i_get(cfg_fg_freq);
    int32_t step  = param_i_get(cfg_mode_freq_step);
    if (step <= 0) step = 100;
    main_screen_set_freq(cur_f + steps * step);
}

static const char *view_label(void) {
    switch (cur_view) {
        case RVIEW_DEMON: return "View:\nDEMON";
        case RVIEW_COMB:  return "View:\nComb";
        case RVIEW_APD:   return "View:\nAPD";
        default:          return "View";
    }
}

static const char *mfk_role_label(void) {
    return mfk_anchor ? "MFK:\nAnchor" : "MFK:\nStep df";
}

static const char *span_label(void) {
    return rfihunt_get_demon_500() ? "DEMON:\n500 Hz" : "DEMON:\n250 Hz";
}

static const char *hold_label(void) {
    return rfihunt_get_hold() ? "Hold:\nFROZEN" : "Hold:\nLive";
}

static void view_cb(button_data_t *b) {
    (void)b;
    cur_view = (rfi_view_t)((cur_view + 1) % RVIEW_COUNT);
    buttons_refresh(&btn_view);
    lv_obj_invalidate(plot);
}

static void auto_cb(button_data_t *b) {
    (void)b;
    rfihunt_auto_comb();
    lv_obj_invalidate(plot);
}

static void mfk_role_cb(button_data_t *b) {
    (void)b;
    mfk_anchor = !mfk_anchor;
    buttons_refresh(&btn_mfk);
    lv_obj_invalidate(plot);
}

static void span_cb(button_data_t *b) {
    (void)b;
    rfihunt_set_demon_500(!rfihunt_get_demon_500());
    buttons_refresh(&btn_span);
    lv_obj_invalidate(plot);
}

static void hold_cb(button_data_t *b) {
    (void)b;
    rfihunt_set_hold(!rfihunt_get_hold());
    buttons_refresh(&btn_hold);
    lv_obj_invalidate(plot);
}

static void hold_long_cb(button_data_t *b) {
    (void)b;
    rfihunt_clear_history();
    lv_obj_invalidate(plot);
}

/* ---- Dialog lifecycle ---- */

static void open_cb(lv_obj_t *parent) {
    init_sonar_lut();
    dialog.obj = dialog_init(parent);
    have_rep   = false;
    rfihunt_open();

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
    rfihunt_close();
    plot = NULL;
}
