/*
 *  SPDX-License-Identifier: LGPL-2.1-or-later
 *
 *  OpenX6X00 Turbo - Astro / Iono: Space Weather & HF Radio Astronomy Observatory
 *    View 0 (DOPPLER): HamSCI Millihertz Ionospheric Dopplergram (±3.5 Hz, 84 mHz/bin, F2 vel, SFD/SID)
 *    View 1 (JOVE):    Radio JOVE 20.1 MHz Trimmed-Mean Continuum Chart + 100 kHz Dynamic Spectrogram
 *    View 2 (EPHEM):   Offline NASA Radio JOVE CML III vs Io-Phase Storm Map + 24h Track + Alt/Az
 */

#include "dialog_astro.h"
#include "astro_dsp.h"

#include "buttons.h"
#include "cfg/cfg_api.h"
#include "events.h"
#include "fonts/font_select.h"
#include "gui_styles.h"
#include "keyboard.h"
#include "key_input.h"
#include "main_screen.h"
#include "params/params.h"
#include "qth/qth.h"
#include "radio.h"
#include "screen_main.h"
#include "styles.h"
#include "theme.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef enum {
    AVIEW_DOPPLER = 0,
    AVIEW_JOVE,
    AVIEW_EPHEM,
    AVIEW_COUNT,
} astro_view_t;

static void open_cb(lv_obj_t *parent);
static void close_cb(void);
static void rotary_cb(int32_t steps);
static void view_cb(button_data_t *b);
static void target_cb(button_data_t *b);
static void zero_cb(button_data_t *b);
static void base_cb(button_data_t *b);
static void hold_cb(button_data_t *b);

static const char *view_label(void);
static const char *target_label(void);
static const char *hold_label(void);

static button_data_t btn_view   = {.type = BTN_TEXT_FN, .label_fn = view_label,   .press = view_cb};
static button_data_t btn_target = {.type = BTN_TEXT_FN, .label_fn = target_label, .press = target_cb};
static button_data_t btn_zero   = {.type = BTN_TEXT,    .label = "Zero\nDoppler", .press = zero_cb};
static button_data_t btn_base   = {.type = BTN_TEXT,    .label = "Reset\nFlux",   .press = base_cb};
static button_data_t btn_hold   = {.type = BTN_TEXT_FN, .label_fn = hold_label,   .press = hold_cb};

static buttons_page_t page = {{&btn_view, &btn_target, &btn_zero, &btn_base, &btn_hold}};

static dialog_t dialog = {
    .run          = false,
    .construct_cb = open_cb,
    .destruct_cb  = close_cb,
    .btn_page     = &page,
    .rotary_cb    = rotary_cb,
};

dialog_t *dialog_astro = &dialog;

static lv_obj_t       *plot;
static lv_timer_t     *refresh_tmr;
static astro_view_t    cur_view   = AVIEW_DOPPLER;
static int             target_idx = 0;
static float           cur_beat_hz = 1000.0f;
static int             ephem_tick = 0;
static astro_report_t  rep;
static bool            have_rep   = false;

/* Shared 1:1 bitmap scratch buffer for Dopplergram & JOVE Spectrogram (max 512 x 220 x 4B) */
#define IMG_MAX_W 512
#define IMG_MAX_H 220
static lv_color_t astro_px[IMG_MAX_W * IMG_MAX_H];
static lv_color_t plasma_lut[256];
static bool       lut_ready = false;

static void init_plasma_lut(void) {
    if (lut_ready) return;
    /* Cosmic Plasma / Inferno ramp: space black -> deep indigo -> violet -> cyan/orange -> solar gold -> white */
    for (int i = 0; i < 256; i++) {
        uint8_t r, g, b;
        if (i < 56) {
            float t = (float)i / 56.0f;
            r = (uint8_t)(6 + t * 28);
            g = (uint8_t)(8 + t * 10);
            b = (uint8_t)(22 + t * 78);
        } else if (i < 128) {
            float t = (float)(i - 56) / 72.0f;
            r = (uint8_t)(34 + t * 130);
            g = (uint8_t)(18 + t * 38);
            b = (uint8_t)(100 + t * 68);
        } else if (i < 200) {
            float t = (float)(i - 128) / 72.0f;
            r = (uint8_t)(164 + t * 88);
            g = (uint8_t)(56 + t * 144);
            b = (uint8_t)(168 - t * 138);
        } else {
            float t = (float)(i - 200) / 55.0f;
            r = (uint8_t)(252 + t * 3);
            g = (uint8_t)(200 + t * 55);
            b = (uint8_t)(30 + t * 225);
        }
        plasma_lut[i] = lv_color_make(r, g, b);
    }
    lut_ready = true;
}

/* ---- Color helpers ---- */

static lv_color_t state_color(astro_state_t s) {
    switch (s) {
        case ASTRO_STATE_QUIET:        return lv_color_hex(0x69F0AE);
        case ASTRO_STATE_TID_DRIFT:    return lv_color_hex(0x4FC3F7);
        case ASTRO_STATE_JOVE_STORM:   return lv_color_hex(0xEA80FC);
        case ASTRO_STATE_SOLAR_BURST:  return lv_color_hex(0xFFD54F);
        case ASTRO_STATE_SFD_FLARE:
        case ASTRO_STATE_SID_BLACKOUT: return lv_color_hex(0xFF5252);
        default:                       return lv_color_hex(0xB0BEC5);
    }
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

/* ---- View 0: HamSCI Millihertz Ionospheric Dopplergram ---- */

static void draw_view_doppler(lv_draw_ctx_t *ctx, lv_coord_t x0, lv_coord_t y0, lv_coord_t w, lv_coord_t h) {
    lv_color_t bg     = lv_color_hex(0x070914);
    lv_color_t border = lv_color_hex(0x2E3B59);
    lv_color_t dim    = lv_color_hex(0x8A9BB8);

    draw_box(ctx, x0, y0, w, h, bg, LV_OPA_COVER, border, LV_OPA_COVER, 4);

    lv_coord_t gx = x0 + 42, gy = y0 + 22, gw = w - 48, gh = h - 46;
    if (gw > IMG_MAX_W) gw = IMG_MAX_W;
    if (gh > IMG_MAX_H) gh = IMG_MAX_H;

    if (gw > 16 && gh > 16) {
        static uint8_t gram[ASTRO_DOPP_COLS][ASTRO_DOPP_BINS];
        astro_copy_dopp_gram(gram);
        /* X = time (left=oldest, right=newest), Y = frequency (+3.5 Hz top, -3.5 Hz bottom) */
        for (int y = 0; y < gh; y++) {
            int b = ASTRO_DOPP_BINS - 1 - (y * ASTRO_DOPP_BINS) / gh;
            if (b < 0) b = 0;
            if (b >= ASTRO_DOPP_BINS) b = ASTRO_DOPP_BINS - 1;
            lv_color_t *dst = astro_px + y * gw;
            for (int x = 0; x < gw; x++) {
                int c = (x * ASTRO_DOPP_COLS) / gw;
                dst[x] = plasma_lut[gram[c][b]];
            }
        }
        lv_draw_img_dsc_t id;
        lv_draw_img_dsc_init(&id);
        lv_img_dsc_t img = {
            .header.always_zero = 0,
            .header.cf          = LV_IMG_CF_TRUE_COLOR,
            .header.w           = (uint32_t)gw,
            .header.h           = (uint32_t)gh,
            .data_size          = (uint32_t)(gw * gh * (int)sizeof(lv_color_t)),
            .data               = (const uint8_t *)astro_px,
        };
        lv_area_t ia = {gx, gy, gx + gw - 1, gy + gh - 1};
        lv_draw_img(ctx, &id, &ia, &img);

        /* Frequency gridlines & Y-axis labels (+3, +1.5, 0, -1.5, -3 Hz) */
        static const float yticks[] = {3.0f, 1.5f, 0.0f, -1.5f, -3.0f};
        for (int t = 0; t < 5; t++) {
            float      n  = (3.5f - yticks[t]) / 7.0f;
            lv_coord_t ty = gy + (lv_coord_t)(n * (float)gh);
            draw_seg(ctx, gx, ty, gx + gw - 1, ty,
                     yticks[t] == 0.0f ? lv_color_hex(0x00E5FF) : lv_color_hex(0xFFFFFF),
                     1, yticks[t] == 0.0f ? LV_OPA_60 : LV_OPA_20);
            char lbl[12];
            if (yticks[t] == 0.0f) snprintf(lbl, sizeof(lbl), "0.0");
            else                   snprintf(lbl, sizeof(lbl), "%+.1f", yticks[t]);
            draw_txt(ctx, &sony_14, yticks[t] == 0.0f ? lv_color_hex(0x00E5FF) : dim,
                     x0 + 2, ty - 7, 36, LV_TEXT_ALIGN_RIGHT, lbl);
        }

        /* Tracked Doppler peak trajectory overlay (bright cyan line) */
        if (rep.dopp_valid) {
            lv_coord_t ox = gx, oy = gy + gh / 2;
            for (int c = 0; c < ASTRO_DOPP_COLS; c++) {
                lv_coord_t sx = gx + (c * (gw - 1)) / (ASTRO_DOPP_COLS - 1);
                float      n  = (3.5f - rep.dopp_trace_hz[c]) / 7.0f;
                if (n < 0.0f) n = 0.0f; else if (n > 1.0f) n = 1.0f;
                lv_coord_t sy = gy + (lv_coord_t)(n * (float)(gh - 1));
                if (c > 0) draw_seg(ctx, ox, oy, sx, sy, lv_color_hex(0x00E5FF), 1, LV_OPA_90);
                ox = sx; oy = sy;
            }
        }
    }

    char hdr[80];
    snprintf(hdr, sizeof(hdr), "IONOSPHERIC DOPPLERGRAM (84 mHz/bin | +/-3.5 Hz)");
    draw_txt(ctx, &sony_14, lv_color_hex(0xB39DDB), x0 + 8, y0 + 3, 360, LV_TEXT_ALIGN_LEFT, hdr);
    snprintf(hdr, sizeof(hdr), "SNR %+.0f dB", rep.carrier_snr_db);
    draw_txt(ctx, &sony_14, rep.carrier_snr_db >= 8.0f ? lv_color_hex(0x69F0AE) : dim,
             x0 + w - 110, y0 + 3, 102, LV_TEXT_ALIGN_RIGHT, hdr);

    snprintf(hdr, sizeof(hdr), "Beat: %.0f Hz   |   Zero: %+.2f Hz   |   Time --> (~2.4 min)",
             cur_beat_hz, rep.zero_offset_hz);
    draw_txt(ctx, &sony_14, dim, x0 + 8, y0 + h - 19, w - 16, LV_TEXT_ALIGN_LEFT, hdr);
}

/* ---- View 1: Radio JOVE 20.1 MHz Continuum Chart Recorder + Dynamic Spectrogram ---- */

static void draw_view_jove(lv_draw_ctx_t *ctx, lv_coord_t x0, lv_coord_t y0, lv_coord_t w, lv_coord_t h) {
    lv_coord_t ch_h = (h * 48) / 100;
    lv_coord_t gap  = 6;
    lv_coord_t sp_y = y0 + ch_h + gap;
    lv_coord_t sp_h = h - ch_h - gap;

    lv_color_t bg     = lv_color_hex(0x070914);
    lv_color_t grid   = lv_color_hex(0x1B233A);
    lv_color_t border = lv_color_hex(0x2E3B59);
    lv_color_t dim    = lv_color_hex(0x8A9BB8);

    /* ---- Top box: Continuum Flux Chart Recorder (-2 .. +18 dB) ---- */
    draw_box(ctx, x0, y0, w, ch_h, bg, LV_OPA_COVER, border, LV_OPA_COVER, 4);
    lv_coord_t px = x0 + 36, py = y0 + 18, pw = w - 42, ph = ch_h - 24;

    /* Grid: 0 dB baseline, +3 dB burst trigger, +10 dB, +15 dB */
    static const float fticks[] = {0.0f, 3.0f, 10.0f, 15.0f};
    for (int t = 0; t < 4; t++) {
        float      n  = (fticks[t] + 2.0f) / 20.0f;
        lv_coord_t gy = py + ph - (lv_coord_t)(n * (float)ph);
        bool       tr = (fticks[t] == 3.0f);
        draw_seg(ctx, px, gy, px + pw, gy, tr ? lv_color_hex(0xFF5252) : grid, 1, tr ? LV_OPA_70 : LV_OPA_90);
        char lbl[12];
        snprintf(lbl, sizeof(lbl), "%+.0f", fticks[t]);
        draw_txt(ctx, &sony_14, tr ? lv_color_hex(0xFF8A80) : dim, x0 + 2, gy - 7, 30, LV_TEXT_ALIGN_RIGHT, lbl);
    }

    if (rep.jove_valid) {
        lv_coord_t ox = px, oy = py + ph;
        for (int i = 0; i < ASTRO_FLUX_PTS; i++) {
            lv_coord_t sx = px + (i * pw) / (ASTRO_FLUX_PTS - 1);
            float      n  = (rep.flux_hist[i] + 2.0f) / 20.0f;
            if (n < 0.0f) n = 0.0f; else if (n > 1.0f) n = 1.0f;
            lv_coord_t sy = py + ph - (lv_coord_t)(n * (float)ph);
            if (i > 0) {
                lv_color_t c = rep.flux_hist[i] >= 3.0f ? lv_color_hex(0xFF5252) : lv_color_hex(0xFFD54F);
                draw_seg(ctx, ox, oy, sx, sy, c, 2, LV_OPA_COVER);
            }
            ox = sx; oy = sy;
        }
    }

    char hdr[64];
    snprintf(hdr, sizeof(hdr), "JOVE CONTINUUM RADIOMETER (Trimmed-Mean dB)");
    draw_txt(ctx, &sony_14, lv_color_hex(0xFFD54F), x0 + 8, y0 + 2, 340, LV_TEXT_ALIGN_LEFT, hdr);
    snprintf(hdr, sizeof(hdr), "Pk %+.1f dB | %d burst%s", rep.flux_peak_db, rep.burst_count, rep.burst_count == 1 ? "" : "s");
    draw_txt(ctx, &sony_14, lv_color_hex(0xFF8A80), x0 + w - 165, y0 + 2, 157, LV_TEXT_ALIGN_RIGHT, hdr);

    /* ---- Bottom box: 100 kHz Dynamic Radio-Astronomy Spectrogram ---- */
    draw_box(ctx, x0, sp_y, w, sp_h, bg, LV_OPA_COVER, border, LV_OPA_COVER, 4);
    draw_txt(ctx, &sony_14, lv_color_hex(0xEA80FC), x0 + 8, sp_y + 2, w - 16, LV_TEXT_ALIGN_LEFT,
             "100 kHz DYNAMIC SPECTROGRAM  (Solar Type III / JOVE)");

    lv_coord_t sx = x0 + 6, sy = sp_y + 18, sw = w - 12, sh = sp_h - 24;
    if (sw > IMG_MAX_W) sw = IMG_MAX_W;
    if (sh > IMG_MAX_H) sh = IMG_MAX_H;
    if (sw > 8 && sh > 8) {
        static uint8_t spec[ASTRO_SPEC_ROWS][ASTRO_SPEC_BINS];
        astro_copy_jove_spec(spec);
        for (int y = 0; y < sh; y++) {
            int            r   = (y * ASTRO_SPEC_ROWS) / sh;
            const uint8_t *row = spec[r];
            lv_color_t    *dst = astro_px + y * sw;
            for (int x = 0; x < sw; x++) {
                int b = (x * ASTRO_SPEC_BINS) / sw;
                dst[x] = plasma_lut[row[b]];
            }
        }
        lv_draw_img_dsc_t id;
        lv_draw_img_dsc_init(&id);
        lv_img_dsc_t img = {
            .header.always_zero = 0,
            .header.cf          = LV_IMG_CF_TRUE_COLOR,
            .header.w           = (uint32_t)sw,
            .header.h           = (uint32_t)sh,
            .data_size          = (uint32_t)(sw * sh * (int)sizeof(lv_color_t)),
            .data               = (const uint8_t *)astro_px,
        };
        lv_area_t ia = {sx, sy, sx + sw - 1, sy + sh - 1};
        lv_draw_img(ctx, &id, &ia, &img);
    }
}

/* ---- View 2: NASA Radio JOVE 2D CML III vs Io-Phase Storm Probability Map ---- */

static void draw_storm_box(lv_draw_ctx_t *ctx, lv_coord_t px, lv_coord_t py, lv_coord_t pw, lv_coord_t ph,
                           float cml0, float cml1, float io0, float io1, const char *name, lv_color_t col) {
    lv_coord_t x1 = px + (lv_coord_t)((cml0 / 360.0f) * (float)pw);
    lv_coord_t x2 = px + (lv_coord_t)((cml1 / 360.0f) * (float)pw);
    lv_coord_t y1 = py + ph - (lv_coord_t)((io1 / 360.0f) * (float)ph);
    lv_coord_t y2 = py + ph - (lv_coord_t)((io0 / 360.0f) * (float)ph);
    if (x2 > x1 && y2 > y1) {
        draw_box(ctx, x1, y1, x2 - x1, y2 - y1, col, LV_OPA_30, col, LV_OPA_90, 2);
        draw_txt(ctx, &sony_14, col, x1, (y1 + y2) / 2 - 7, x2 - x1, LV_TEXT_ALIGN_CENTER, name);
    }
}

static void draw_view_ephem(lv_draw_ctx_t *ctx, lv_coord_t x0, lv_coord_t y0, lv_coord_t w, lv_coord_t h) {
    lv_color_t bg     = lv_color_hex(0x070914);
    lv_color_t grid   = lv_color_hex(0x1B233A);
    lv_color_t border = lv_color_hex(0x2E3B59);
    lv_color_t dim    = lv_color_hex(0x8A9BB8);

    draw_box(ctx, x0, y0, w, h, bg, LV_OPA_COVER, border, LV_OPA_COVER, 4);

    lv_coord_t px = x0 + 38, py = y0 + 20, pw = w - 46, ph = h - 56;

    /* 90-deg gridlines on 0..360 CML (X) and 0..360 Io Phase (Y) */
    for (int d = 90; d <= 270; d += 90) {
        lv_coord_t gx = px + (d * pw) / 360;
        lv_coord_t gy = py + ph - (d * ph) / 360;
        draw_seg(ctx, gx, py, gx, py + ph, grid, 1, LV_OPA_90);
        draw_seg(ctx, px, gy, px + pw, gy, grid, 1, LV_OPA_90);
        char lbl[12];
        snprintf(lbl, sizeof(lbl), "%d", d);
        draw_txt(ctx, &sony_14, dim, gx - 18, py + ph + 1, 36, LV_TEXT_ALIGN_CENTER, lbl);
        draw_txt(ctx, &sony_14, dim, x0 + 2, gy - 7, 32, LV_TEXT_ALIGN_RIGHT, lbl);
    }
    draw_txt(ctx, &sony_14, dim, px - 4, py + ph + 1, 24, LV_TEXT_ALIGN_LEFT, "0");
    draw_txt(ctx, &sony_14, dim, px + pw - 28, py + ph + 1, 32, LV_TEXT_ALIGN_RIGHT, "360");

    /* NASA Radio JOVE storm zones (Io-B, Io-A, Io-C split across 360/0, Io-D) */
    draw_storm_box(ctx, px, py, pw, ph, 105, 185, 75,  110, "Io-B", lv_color_hex(0x00E676));
    draw_storm_box(ctx, px, py, pw, ph, 200, 275, 205, 260, "Io-A", lv_color_hex(0xFFD54F));
    draw_storm_box(ctx, px, py, pw, ph, 295, 360, 225, 260, "Io-C", lv_color_hex(0xEA80FC));
    draw_storm_box(ctx, px, py, pw, ph, 0,   60,  225, 260, "Io-C", lv_color_hex(0xEA80FC));
    draw_storm_box(ctx, px, py, pw, ph, 20,  105, 95,  125, "Io-D", lv_color_hex(0x4FC3F7));

    /* 24-hour trajectory (break segments cleanly when CML or Io wraps 360 -> 0!) */
    for (int s = 1; s < ASTRO_EPHEM_STEPS; s++) {
        float c0 = rep.track_cml[s - 1], c1 = rep.track_cml[s];
        float i0 = rep.track_io[s - 1],  i1 = rep.track_io[s];
        if (fabsf(c1 - c0) > 120.0f || fabsf(i1 - i0) > 120.0f) continue;
        lv_coord_t sx0 = px + (lv_coord_t)((c0 / 360.0f) * (float)pw);
        lv_coord_t sy0 = py + ph - (lv_coord_t)((i0 / 360.0f) * (float)ph);
        lv_coord_t sx1 = px + (lv_coord_t)((c1 / 360.0f) * (float)pw);
        lv_coord_t sy1 = py + ph - (lv_coord_t)((i1 / 360.0f) * (float)ph);
        draw_seg(ctx, sx0, sy0, sx1, sy1, lv_color_hex(0x4FC3F7), 1, s < 36 ? LV_OPA_90 : LV_OPA_40);
    }

    /* LIVE Jupiter + Io crosshair */
    lv_coord_t jx = px + (lv_coord_t)((rep.cml_deg / 360.0f) * (float)pw);
    lv_coord_t jy = py + ph - (lv_coord_t)((rep.io_phase_deg / 360.0f) * (float)ph);
    draw_seg(ctx, jx - 10, jy, jx + 10, jy, lv_color_hex(0xFFEE58), 2, LV_OPA_COVER);
    draw_seg(ctx, jx, jy - 10, jx, jy + 10, lv_color_hex(0xFFEE58), 2, LV_OPA_COVER);
    draw_box(ctx, jx - 4, jy - 4, 9, 9, lv_color_hex(0xFF5252), LV_OPA_COVER, lv_color_white(), LV_OPA_COVER, 4);

    draw_txt(ctx, &sony_14, lv_color_hex(0xFFD54F), x0 + 8, y0 + 2, 340, LV_TEXT_ALIGN_LEFT,
             "JUPITER CML III (X) vs IO PHASE (Y)  [+24h Track]");

    char foot[96];
    snprintf(foot, sizeof(foot), "Jup Alt %+.0f Az %.0f (%.2f AU)  |  Sun Alt %+.0f (%s)",
             rep.jup_alt_deg, rep.jup_az_deg, rep.jup_dist_au, rep.sun_alt_deg,
             rep.sun_alt_deg > 0.0f ? "Day" : "Night");
    draw_txt(ctx, &sony_14, lv_color_hex(0xCFD8DC), x0 + 8, y0 + h - 18, w - 16, LV_TEXT_ALIGN_LEFT, foot);
}

/* ---- Right-Hand Observatory Telemetry Table (10 crisp dynamic rows + footer) ---- */

static void draw_row(lv_draw_ctx_t *ctx, lv_coord_t x, lv_coord_t y, lv_coord_t w, lv_coord_t step,
                     const char *k, const char *v, lv_color_t vc) {
    draw_txt(ctx, &sony_14, lv_color_hex(0x8FA3B8), x + 8, y + 2, 82, LV_TEXT_ALIGN_LEFT, k);
    draw_txt(ctx, &sony_14, vc, x + 90, y + 2, w - 98, LV_TEXT_ALIGN_RIGHT, v);
    draw_seg(ctx, x + 6, y + step - 1, x + w - 6, y + step - 1, lv_color_hex(0x18222E), 1, LV_OPA_80);
}

static void draw_table(lv_draw_ctx_t *ctx, lv_coord_t x0, lv_coord_t y0, lv_coord_t w, lv_coord_t h) {
    lv_color_t bg     = lv_color_hex(0x0D101E);
    lv_color_t border = lv_color_hex(0x2E3B59);
    lv_color_t white  = lv_color_hex(0xECEFF1);
    lv_color_t cyan   = lv_color_hex(0x4FC3F7);
    lv_color_t dim    = lv_color_hex(0x78909C);

    draw_box(ctx, x0, y0, w, h, bg, LV_OPA_COVER, border, LV_OPA_COVER, 4);

    lv_coord_t footer_h = 19;
    lv_coord_t step     = (h - footer_h - 6) / 10;
    if (step < 17) step = 17;
    lv_coord_t ry = y0 + 3;
    char       val[40];

    /* 1. Millihertz Doppler shift */
    if (rep.dopp_valid && rep.carrier_snr_db >= 6.0f) {
        snprintf(val, sizeof(val), "%+.3f Hz", rep.doppler_hz);
        lv_color_t dc = fabsf(rep.doppler_hz) >= 1.2f ? lv_color_hex(0xFF5252) :
                        fabsf(rep.doppler_hz) >= 0.25f ? lv_color_hex(0xFFD54F) : lv_color_hex(0x00E5FF);
        draw_row(ctx, x0, ry, w, step, "DOPPLER", val, dc);
    } else {
        draw_row(ctx, x0, ry, w, step, "DOPPLER", "No carrier", dim);
    }
    ry += step;

    /* 2. Apparent F2 Layer Vertical Velocity */
    if (rep.dopp_valid && rep.carrier_snr_db >= 6.0f) {
        snprintf(val, sizeof(val), "%+.1f m/s", rep.layer_vel_ms);
        draw_row(ctx, x0, ry, w, step, "F2 VEL", val, cyan);
    } else {
        draw_row(ctx, x0, ry, w, step, "F2 VEL", "---", dim);
    }
    ry += step;

    /* 3. Doppler Spread (Multipath / Flutter) */
    snprintf(val, sizeof(val), "%.2f Hz", rep.doppler_spread_hz);
    draw_row(ctx, x0, ry, w, step, "SPREAD", val, white); ry += step;

    /* 4. SID Absorption Drop */
    if (rep.sid_drop_db < 0.05f) snprintf(val, sizeof(val), "0.0 dB");
    else                         snprintf(val, sizeof(val), "-%.1f dB", rep.sid_drop_db);
    lv_color_t sc = rep.sid_drop_db >= 6.0f ? lv_color_hex(0xFF5252) :
                    rep.sid_drop_db >= 3.0f ? lv_color_hex(0xFFD54F) : lv_color_hex(0x69F0AE);
    draw_row(ctx, x0, ry, w, step, "SID DROP", val, sc); ry += step;

    /* 5. JOVE Continuum Flux Delta */
    snprintf(val, sizeof(val), "%+.1f dB", rep.flux_delta_db);
    draw_row(ctx, x0, ry, w, step, "JOVE dB", val, rep.flux_delta_db >= 3.0f ? lv_color_hex(0xFF5252) : lv_color_hex(0xFFD54F));
    ry += step;

    /* 6. Bursts / Kurtosis */
    snprintf(val, sizeof(val), "%d (K=%.1f)", rep.burst_count, rep.burst_kurt);
    draw_row(ctx, x0, ry, w, step, "BURSTS", val, white); ry += step;

    /* 7. Jupiter CML III */
    snprintf(val, sizeof(val), "%.1f deg", rep.cml_deg);
    draw_row(ctx, x0, ry, w, step, "JUP CML", val, lv_color_hex(0xEA80FC)); ry += step;

    /* 8. Io Orbital Phase */
    snprintf(val, sizeof(val), "%.1f deg", rep.io_phase_deg);
    draw_row(ctx, x0, ry, w, step, "IO PHASE", val, lv_color_hex(0x00E676)); ry += step;

    /* 9. Jupiter / Sun Elevation */
    snprintf(val, sizeof(val), "%+.0f / %+.0f d", rep.jup_alt_deg, rep.sun_alt_deg);
    draw_row(ctx, x0, ry, w, step, "JUP/SUN", val, rep.jup_alt_deg > 0.0f ? cyan : dim); ry += step;

    /* 10. Active or Next Jupiter Storm */
    if (strcmp(rep.active_storm, "None") != 0) {
        snprintf(val, sizeof(val), "%s NOW!", rep.active_storm);
        draw_row(ctx, x0, ry, w, step, "STORM", val, lv_color_hex(0x00E676));
    } else if (rep.next_storm_min >= 0) {
        snprintf(val, sizeof(val), "%s %dh%02dm", rep.next_storm, rep.next_storm_min / 60, rep.next_storm_min % 60);
        draw_row(ctx, x0, ry, w, step, "NEXT STM", val, lv_color_hex(0xFFD54F));
    } else {
        draw_row(ctx, x0, ry, w, step, "NEXT STM", ">24h", dim);
    }

    draw_txt(ctx, &sony_14, dim, x0 + 4, y0 + h - footer_h + 1, w - 8, LV_TEXT_ALIGN_CENTER,
             "MFK:Beat  Click:Zero  VFO:Tune");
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
                 "Astro / Iono: Initializing Doppler & JOVE ephemeris...");
        return;
    }

    /* ---- Top Banner (50 px) ---- */
    lv_coord_t top_h = 50;
    lv_color_t sc    = state_color(rep.state);

    draw_box(ctx, x0, y0, 466, top_h, lv_color_hex(0x0D101E), LV_OPA_COVER, sc, LV_OPA_80, 5);
    draw_box(ctx, x0 + 3, y0 + 3, 6, top_h - 6, sc, LV_OPA_COVER, sc, 0, 2);
    draw_txt(ctx, &sony_22, sc, x0 + 16, y0 + 3, 444, LV_TEXT_ALIGN_LEFT, rep.state_name);
    draw_txt(ctx, &sony_16, lv_color_hex(0xB0BEC5), x0 + 16, y0 + 28, 444, LV_TEXT_ALIGN_LEFT, rep.state_detail);

    /* Right summary box: Live Doppler mHz or JOVE CML + Target */
    lv_coord_t rx = x0 + 474, rw = w - 474;
    draw_box(ctx, rx, y0, rw, top_h, lv_color_hex(0x0D101E), LV_OPA_COVER, lv_color_hex(0x2E3B59), LV_OPA_COVER, 5);

    char top_val[32];
    if (cur_view == AVIEW_EPHEM) {
        snprintf(top_val, sizeof(top_val), "CML %.0f  Io %.0f", rep.cml_deg, rep.io_phase_deg);
    } else if (cur_view == AVIEW_JOVE) {
        snprintf(top_val, sizeof(top_val), "FLUX %+.1f dB", rep.flux_delta_db);
    } else {
        snprintf(top_val, sizeof(top_val), "%+.3f Hz", rep.doppler_hz);
    }
    draw_txt(ctx, &sony_22, lv_color_hex(0xFFEE58), rx + 10, y0 + 3, 210, LV_TEXT_ALIGN_LEFT, top_val);

    char sub[48];
    snprintf(sub, sizeof(sub), "%s  |  Jup %+.0fd", astro_target_get(target_idx)->name, rep.jup_alt_deg);
    draw_txt(ctx, &sony_16, lv_color_hex(0xB0BEC5), rx + 10, y0 + 28, rw - 20, LV_TEXT_ALIGN_LEFT, sub);

    if (astro_get_hold()) {
        draw_box(ctx, rx + rw - 68, y0 + 5, 60, 20, lv_color_hex(0xFF5252), LV_OPA_COVER, lv_color_hex(0xFF8A80), LV_OPA_COVER, 3);
        draw_txt(ctx, &sony_14, lv_color_white(), rx + rw - 68, y0 + 6, 60, LV_TEXT_ALIGN_CENTER, "HOLD");
    } else {
        draw_txt(ctx, &sony_14, lv_color_hex(0x69F0AE), rx + rw - 68, y0 + 6, 60, LV_TEXT_ALIGN_RIGHT, "OBS");
    }

    /* ---- Body: Left Scope + Right Table ---- */
    lv_coord_t body_y = y0 + top_h + 6;
    lv_coord_t body_h = h - top_h - 6;
    lv_coord_t tbl_w  = 256;
    lv_coord_t sc_w   = w - tbl_w - 8;

    switch (cur_view) {
        case AVIEW_DOPPLER: draw_view_doppler(ctx, x0, body_y, sc_w, body_h); break;
        case AVIEW_JOVE:    draw_view_jove(ctx, x0, body_y, sc_w, body_h);    break;
        case AVIEW_EPHEM:   draw_view_ephem(ctx, x0, body_y, sc_w, body_h);   break;
        default:            break;
    }
    draw_table(ctx, x0 + sc_w + 8, body_y, tbl_w, body_h);
}

/* ---- Refresh timer (10 Hz; ephemeris refreshes every 10 s) ---- */

static void refresh_cb(lv_timer_t *t) {
    (void)t;
    if (!dialog.run || !plot) return;
    if (++ephem_tick >= 100) {
        ephem_tick = 0;
        astro_update_ephem();
    }
    if (astro_get_report(&rep)) have_rep = true;
    lv_obj_invalidate(plot);
}

/* ---- Input & Button Handlers ---- */

static void mfk_move(int dir) {
    cur_beat_hz += (float)dir * 10.0f;
    if (cur_beat_hz < 300.0f)  cur_beat_hz = 300.0f;
    if (cur_beat_hz > 2600.0f) cur_beat_hz = 2600.0f;
    astro_set_target_beat(cur_beat_hz, (uint32_t)cparam_i_get(cfg_fg_freq));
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
        zero_cb(NULL);
    }
}

static void pressed_cb(lv_event_t *e) {
    (void)e;
    zero_cb(NULL);
}

static void rotary_cb(int32_t steps) {
    int32_t cur_f = cparam_i_get(cfg_fg_freq);
    int32_t step  = param_i_get(cfg_mode_freq_step);
    if (step <= 0) step = 100;
    main_screen_set_freq(cur_f + steps * step);
}

static const char *view_label(void) {
    switch (cur_view) {
        case AVIEW_DOPPLER: return "View:\nDoppler";
        case AVIEW_JOVE:    return "View:\nJOVE";
        case AVIEW_EPHEM:   return "View:\nEphem";
        default:            return "View";
    }
}

static const char *target_label(void) {
    static char s[28];
    snprintf(s, sizeof(s), "Target:\n%s", astro_target_get(target_idx)->name);
    return s;
}

static const char *hold_label(void) {
    return astro_get_hold() ? "Hold:\nFROZEN" : "Hold:\nLive";
}

static void view_cb(button_data_t *b) {
    (void)b;
    cur_view = (astro_view_t)((cur_view + 1) % AVIEW_COUNT);
    buttons_refresh(&btn_view);
    lv_obj_invalidate(plot);
}

static void target_cb(button_data_t *b) {
    (void)b;
    target_idx = (target_idx + 1) % astro_target_count();
    const astro_target_t *t = astro_target_get(target_idx);
    if (t->vfo_hz > 0) {
        main_screen_set_freq(t->vfo_hz);
        cparam_i_set(cfg_cur_mode, radio_mode_usb);
        astro_reset_baseline();
        if (t->beat_hz > 0.0f) {
            cur_beat_hz = t->beat_hz;
            astro_set_target_beat(cur_beat_hz, (uint32_t)t->carrier_hz);
        }
        if (t->is_jove) {
            cur_view = AVIEW_JOVE;
            buttons_refresh(&btn_view);
        }
    }
    buttons_refresh(&btn_target);
    lv_obj_invalidate(plot);
}

static void zero_cb(button_data_t *b) {
    (void)b;
    astro_zero_doppler();
    lv_obj_invalidate(plot);
}

static void base_cb(button_data_t *b) {
    (void)b;
    astro_reset_baseline();
    lv_obj_invalidate(plot);
}

static void hold_cb(button_data_t *b) {
    (void)b;
    astro_set_hold(!astro_get_hold());
    buttons_refresh(&btn_hold);
    lv_obj_invalidate(plot);
}

/* ---- Dialog lifecycle ---- */

static void open_cb(lv_obj_t *parent) {
    init_plasma_lut();
    dialog.obj = dialog_init(parent);
    have_rep   = false;
    ephem_tick = 0;

    double lat = 40.7934, lon = -77.8600;
    if (qth_grid_check(params.qth.x)) {
        qth_str_to_pos(params.qth.x, &lat, &lon);
    }
    astro_open(lat, lon);
    astro_set_target_beat(cur_beat_hz, (uint32_t)cparam_i_get(cfg_fg_freq));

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

    refresh_tmr = lv_timer_create(refresh_cb, 100, NULL); /* 10 Hz UI refresh */
}

static void close_cb(void) {
    if (refresh_tmr) {
        lv_timer_del(refresh_tmr);
        refresh_tmr = NULL;
    }
    astro_close();
    plot = NULL;
}
