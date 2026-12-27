/*
 *  SPDX-License-Identifier: LGPL-2.1-or-later
 *
 *  OpenX6X00 Turbo - HF Recon: Autonomous Band-Survey & Waterfall Mod Tags UI
 *
 *  800x480 custom-drawn instrumentation screen:
 *    - Top Banner: Survey state badge, active scope, live VFO, live verdict, tag count
 *    - Band / Span Map: Live ±48 kHz RF spectrum (or full band census map) with
 *      color-coded modulation pins, VFO bracket, MFK target reticle, and progress bar
 *    - Left Table: Scrollable MFK-navigable emitter census (Freq, Mod, Conf, SNR, OBW, Intel)
 *    - Right Card: Selected target dossier, provenance badges, modulation mix bar & export note
 *
 *  Soft Buttons (F1..F5):
 *    F1: Survey Start / Stop   (Hold: Pause / Resume)
 *    F2: Scope (±48k / Band / SW Util / MW BC / Watch)
 *    F3: QSY Target            (Hold: QSY + Open Signal Lab)
 *    F4: WF Tags ON / OFF      (Hold: Clear all tags)
 *    F5: Export JSON+CSV       (Hold: Clear all tags)
 */

#include "dialog_hfrecon.h"
#include "hfrecon.h"
#include "siglab_dsp.h"

#include "buttons.h"
#include "cfg/cfg_api.h"
#include "events.h"
#include "fonts/font_select.h"
#include "gui_styles.h"
#include "keyboard.h"
#include "key_input.h"
#include "main_screen.h"
#include "params/params.h"
#include "radio.h"
#include "screen_main.h"
#include "styles.h"
#include "theme.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void open_cb(lv_obj_t *parent);
static void close_cb(void);
static void rotary_cb(int32_t steps);

static void survey_cb(button_data_t *b);
static void survey_hold_cb(button_data_t *b);
static void scope_cb(button_data_t *b);
static void qsy_cb(button_data_t *b);
static void qsy_hold_cb(button_data_t *b);
static void wftags_cb(button_data_t *b);
static void wftags_hold_cb(button_data_t *b);
static void export_cb(button_data_t *b);
static void export_hold_cb(button_data_t *b);

static const char *survey_label(void);
static const char *scope_label(void);
static const char *qsy_label(void);
static const char *wftags_label(void);
static const char *export_label(void);

static button_data_t btn_survey = {.type = BTN_TEXT_FN, .label_fn = survey_label, .press = survey_cb, .hold = survey_hold_cb};
static button_data_t btn_scope  = {.type = BTN_TEXT_FN, .label_fn = scope_label,  .press = scope_cb};
static button_data_t btn_qsy    = {.type = BTN_TEXT_FN, .label_fn = qsy_label,    .press = qsy_cb,    .hold = qsy_hold_cb};
static button_data_t btn_wftags = {.type = BTN_TEXT_FN, .label_fn = wftags_label, .press = wftags_cb, .hold = wftags_hold_cb};
static button_data_t btn_export = {.type = BTN_TEXT_FN, .label_fn = export_label, .press = export_cb, .hold = export_hold_cb};

static buttons_page_t page = {{&btn_survey, &btn_scope, &btn_qsy, &btn_wftags, &btn_export}};

static dialog_t dialog = {
    .run          = false,
    .construct_cb = open_cb,
    .destruct_cb  = close_cb,
    .btn_page     = &page,
    .rotary_cb    = rotary_cb,
};

dialog_t *dialog_hfrecon = &dialog;

static lv_obj_t        *plot;
static lv_timer_t      *refresh_tmr;
static siglab_report_t  rep;
static bool             have_rep = false;
static hfrecon_status_t st;
static hfrecon_tag_t    tags[HFRECON_MAX_TAGS];
static int              tag_n = 0;
static int              sel_idx = 0;
static int              scroll_top = 0;
static hfrecon_state_t  last_btn_state = HFRECON_IDLE;

/* ---- Formatting & Drawing Primitives ---- */

static float clean_z(float v, float eps) {
    return fabsf(v) < eps ? 0.0f : v;
}

static void fmt_bw(char *buf, size_t sz, float hz) {
    if (hz >= 1000.0f) snprintf(buf, sz, "%.2fk", hz * 1e-3f);
    else               snprintf(buf, sz, "%.0fHz", hz);
}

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
    if (w <= 0 || h <= 0) return;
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

static bool survey_is_active(hfrecon_state_t s) {
    return s == HFRECON_TILE_SCAN || s == HFRECON_HOP_SETTLE ||
           s == HFRECON_DWELL || s == HFRECON_PAUSED;
}

static lv_color_t state_color(hfrecon_state_t s) {
    switch (s) {
        case HFRECON_TILE_SCAN:  return lv_color_hex(0x00E5FF);
        case HFRECON_HOP_SETTLE: return lv_color_hex(0xFFD54F);
        case HFRECON_DWELL:      return lv_color_hex(0x00E676);
        case HFRECON_PAUSED:     return lv_color_hex(0xFF9800);
        case HFRECON_DONE:       return lv_color_hex(0x69F0AE);
        default:                 return lv_color_hex(0x78909C);
    }
}

static const char *state_badge(hfrecon_state_t s) {
    switch (s) {
        case HFRECON_TILE_SCAN:  return "SCAN";
        case HFRECON_HOP_SETTLE: return "HOP";
        case HFRECON_DWELL:      return "DWELL";
        case HFRECON_PAUSED:     return "PAUSE";
        case HFRECON_DONE:       return "DONE";
        default:                 return "IDLE";
    }
}

/* ---- Top Map / Spectrum Strip ---- */

static void draw_map_strip(lv_draw_ctx_t *ctx, lv_coord_t x0, lv_coord_t y0, lv_coord_t w, lv_coord_t h) {
    draw_box(ctx, x0, y0, w, h, lv_color_hex(0x080E16), LV_OPA_COVER,
             lv_color_hex(0x233548), LV_OPA_COVER, 4);

    int32_t live_vfo = (have_rep && rep.center_hz) ? (int32_t)rep.center_hz : cparam_i_get(cfg_fg_freq);
    int32_t live_span = (have_rep && rep.span_hz >= 4000) ? (int32_t)rep.span_hz : 100000;

    /* Decide between Live ±48k Spectrum view and Wide Band Census Map */
    bool wide_map = (st.scope == HFRECON_SCOPE_BAND ||
                     st.scope == HFRECON_SCOPE_SW_UTIL ||
                     st.scope == HFRECON_SCOPE_MW_BC);
    if (!wide_map && tag_n >= 2 && (tags[tag_n - 1].freq_hz - tags[0].freq_hz) > 110000)
        wide_map = true;

    int32_t lo_hz = live_vfo - live_span / 2;
    int32_t hi_hz = live_vfo + live_span / 2;
    if (wide_map) {
        if (st.survey_hi_hz > st.survey_lo_hz + 10000) {
            lo_hz = st.survey_lo_hz;
            hi_hz = st.survey_hi_hz;
        } else if (tag_n >= 2) {
            lo_hz = tags[0].freq_hz - 20000;
            hi_hz = tags[tag_n - 1].freq_hz + 20000;
        } else {
            lo_hz = live_vfo - 150000;
            hi_hz = live_vfo + 150000;
        }
        /* Expand to encompass all discovered tags if outside planned window */
        if (tag_n > 0) {
            if (tags[0].freq_hz - 10000 < lo_hz) lo_hz = tags[0].freq_hz - 10000;
            if (tags[tag_n - 1].freq_hz + 10000 > hi_hz) hi_hz = tags[tag_n - 1].freq_hz + 10000;
        }
    }
    if (hi_hz <= lo_hz + 1000) hi_hz = lo_hz + 100000;

    lv_coord_t px0 = x0 + 8;
    lv_coord_t py0 = y0 + 20;
    lv_coord_t pw  = w - 16;
    lv_coord_t ph  = h - 38;

    /* Title line inside strip */
    char hdr[96];
    if (wide_map) {
        snprintf(hdr, sizeof(hdr), "BAND CENSUS MAP  %.1f - %.1f kHz", lo_hz * 1e-3, hi_hz * 1e-3);
    } else if (live_span < 20000) {
        snprintf(hdr, sizeof(hdr), "LIVE SPAN ±%.1f kHz  @ %.2f kHz", live_span * 5e-4, live_vfo * 1e-3);
    } else {
        snprintf(hdr, sizeof(hdr), "LIVE SPAN ±%.0f kHz  @ %.2f kHz", live_span * 5e-4, live_vfo * 1e-3);
    }
    draw_txt(ctx, &sony_14, lv_color_hex(0x90CAF9), x0 + 8, y0 + 3, w - 320, LV_TEXT_ALIGN_LEFT, hdr);

    if (st.status_note[0]) {
        draw_txt(ctx, &sony_14, state_color(st.state), x0 + w - 310, y0 + 3, 300, LV_TEXT_ALIGN_RIGHT, st.status_note);
    }

    /* Subtle horizontal grid */
    for (int g = 0; g <= 2; g++) {
        lv_coord_t gy = py0 + (ph * g) / 2;
        draw_seg(ctx, px0, gy, px0 + pw, gy, lv_color_hex(0x162230), 1, LV_OPA_80);
    }

    /* Live ±48k spectrum trace when showing span view */
    if (!wide_map && have_rep && rep.valid) {
        float min_db = rep.noise_db - 6.0f;
        float max_db = rep.noise_db + 54.0f;
        float rng    = max_db - min_db;
        if (rng < 20.0f) rng = 20.0f;

        /* Noise floor dashed reference */
        float nf_f = (rep.noise_db - min_db) / rng;
        if (nf_f < 0.0f) nf_f = 0.0f;
        if (nf_f > 1.0f) nf_f = 1.0f;
        lv_coord_t nf_y = py0 + ph - (lv_coord_t)(nf_f * (float)ph);
        draw_seg(ctx, px0, nf_y, px0 + pw, nf_y, lv_color_hex(0x2E4A62), 1, LV_OPA_70);

        lv_coord_t prev_x = px0, prev_y = py0 + ph;
        for (int i = 0; i < SIGLAB_RF_BINS; i += 2) {
            lv_coord_t x = px0 + (lv_coord_t)((i * pw) / (SIGLAB_RF_BINS - 1));
            float v = (rep.rf_db[i] - min_db) / rng;
            if (v < 0.0f) v = 0.0f;
            if (v > 1.0f) v = 1.0f;
            lv_coord_t y = py0 + ph - (lv_coord_t)(v * (float)ph);
            if (i > 0) {
                draw_seg(ctx, prev_x, prev_y, x, y, lv_color_hex(0x29B6F6), 1, LV_OPA_90);
            }
            prev_x = x;
            prev_y = y;
        }
    } else if (wide_map) {
        /* Highlight the active ±48 kHz VFO window inside the wide band map */
        int64_t span_tot = (int64_t)hi_hz - (int64_t)lo_hz;
        int64_t wx0 = ((int64_t)(live_vfo - live_span / 2) - lo_hz) * pw / span_tot;
        int64_t wx1 = ((int64_t)(live_vfo + live_span / 2) - lo_hz) * pw / span_tot;
        if (wx0 < 0) wx0 = 0;
        if (wx1 > pw) wx1 = pw;
        if (wx1 > wx0 + 2) {
            draw_box(ctx, px0 + (lv_coord_t)wx0, py0, (lv_coord_t)(wx1 - wx0), ph,
                     lv_color_hex(0x1E3A5F), LV_OPA_40, lv_color_hex(0x4FC3F7), LV_OPA_60, 0);
        }
    }

    /* Live VFO center line */
    int64_t span_tot = (int64_t)hi_hz - (int64_t)lo_hz;
    if (live_vfo >= lo_hz && live_vfo <= hi_hz) {
        lv_coord_t vx = px0 + (lv_coord_t)(((int64_t)(live_vfo - lo_hz) * pw) / span_tot);
        draw_seg(ctx, vx, py0, vx, py0 + ph, lv_color_hex(0xFFFFFF), 1, LV_OPA_50);
    }

    /* Active Dwell target reticle */
    if (st.state == HFRECON_HOP_SETTLE || st.state == HFRECON_DWELL) {
        if (st.cur_target_hz >= lo_hz && st.cur_target_hz <= hi_hz) {
            lv_coord_t tx = px0 + (lv_coord_t)(((int64_t)(st.cur_target_hz - lo_hz) * pw) / span_tot);
            draw_seg(ctx, tx, py0, tx, py0 + ph, lv_color_hex(0x00E676), 2, LV_OPA_COVER);
        }
    }

    /* Draw discovered tag pins across the map */
    lv_coord_t last_lbl_x = -999;
    for (int i = 0; i < tag_n; i++) {
        const hfrecon_tag_t *t = &tags[i];
        if (t->freq_hz < lo_hz || t->freq_hz > hi_hz) continue;
        lv_coord_t tx = px0 + (lv_coord_t)(((int64_t)(t->freq_hz - lo_hz) * pw) / span_tot);
        float frac = t->snr_db / 48.0f;
        if (frac < 0.22f) frac = 0.22f;
        if (frac > 1.0f)  frac = 1.0f;
        lv_coord_t bh = (lv_coord_t)(frac * (float)(ph - 12));
        lv_color_t col = lv_color_hex(t->color_hex);
        bool is_sel = (i == sel_idx);

        draw_seg(ctx, tx, py0 + ph, tx, py0 + ph - bh, col, is_sel ? 3 : 2, LV_OPA_COVER);
        draw_box(ctx, tx - (is_sel ? 3 : 2), py0 + ph - bh - (is_sel ? 3 : 2),
                 is_sel ? 7 : 5, is_sel ? 7 : 5,
                 is_sel ? lv_color_hex(0xFFFF00) : col, LV_OPA_COVER,
                 lv_color_hex(0x000000), LV_OPA_COVER, 2);

        /* Non-overlapping mini tag label (selected target always drawn) */
        if (is_sel || tx - last_lbl_x >= 56) {
            lv_coord_t lx = tx - 26;
            if (lx < px0) lx = px0;
            if (lx + 54 > px0 + pw) lx = px0 + pw - 54;
            draw_txt(ctx, &sony_14, is_sel ? lv_color_hex(0xFFFF00) : col,
                     lx, py0 + 1, 54, LV_TEXT_ALIGN_CENTER, t->label);
            last_lbl_x = tx;
        }
    }

    /* Bottom frequency axis ticks (5 evenly spaced, guaranteed >= 140px apart -> zero collision) */
    for (int k = 0; k <= 4; k++) {
        int32_t f = lo_hz + (int32_t)(((int64_t)(hi_hz - lo_hz) * k) / 4);
        lv_coord_t tx = px0 + (pw * k) / 4;
        char fbuf[20];
        snprintf(fbuf, sizeof(fbuf), "%.1f", f * 1e-3);
        lv_text_align_t al = (k == 0) ? LV_TEXT_ALIGN_LEFT : (k == 4 ? LV_TEXT_ALIGN_RIGHT : LV_TEXT_ALIGN_CENTER);
        lv_coord_t lx = (k == 0) ? px0 : (k == 4 ? px0 + pw - 76 : tx - 36);
        draw_txt(ctx, &sony_14, lv_color_hex(0x78909C), lx, py0 + ph + 1, 72, al, fbuf);
    }

    /* Progress bar along very bottom edge of strip */
    lv_coord_t by = y0 + h - 4;
    draw_box(ctx, x0 + 2, by, w - 4, 3, lv_color_hex(0x132030), LV_OPA_COVER,
             lv_color_hex(0x000000), LV_OPA_TRANSP, 0);
    if (st.progress_pct > 0) {
        lv_coord_t fill_w = (lv_coord_t)(((w - 4) * st.progress_pct) / 100);
        draw_box(ctx, x0 + 2, by, fill_w, 3, state_color(st.state), LV_OPA_COVER,
                 lv_color_hex(0x000000), LV_OPA_TRANSP, 0);
    }
}

/* ---- Left Target Census Table ---- */

static void draw_target_table(lv_draw_ctx_t *ctx, lv_coord_t x0, lv_coord_t y0, lv_coord_t w, lv_coord_t h) {
    draw_box(ctx, x0, y0, w, h, lv_color_hex(0x0A1018), LV_OPA_COVER,
             lv_color_hex(0x233548), LV_OPA_COVER, 4);

    /* Column X offsets inside table (total width ~504 px) */
    lv_coord_t cx_freq = x0 + 8;
    lv_coord_t cx_mod  = x0 + 96;
    lv_coord_t cx_conf = x0 + 172;
    lv_coord_t cx_snr  = x0 + 220;
    lv_coord_t cx_obw  = x0 + 278;
    lv_coord_t cx_det  = x0 + 344;
    lv_coord_t cw_det  = (x0 + w - 8) - cx_det;

    /* Table Header */
    draw_box(ctx, x0 + 1, y0 + 1, w - 2, 20, lv_color_hex(0x121E2D), LV_OPA_COVER,
             lv_color_hex(0x000000), LV_OPA_TRANSP, 0);
    draw_txt(ctx, &sony_14, lv_color_hex(0x90A4AE), cx_freq, y0 + 3, 84, LV_TEXT_ALIGN_LEFT,  "FREQ kHz");
    draw_txt(ctx, &sony_14, lv_color_hex(0x90A4AE), cx_mod,  y0 + 3, 72, LV_TEXT_ALIGN_LEFT,  "MOD");
    draw_txt(ctx, &sony_14, lv_color_hex(0x90A4AE), cx_conf, y0 + 3, 44, LV_TEXT_ALIGN_RIGHT, "CONF");
    draw_txt(ctx, &sony_14, lv_color_hex(0x90A4AE), cx_snr,  y0 + 3, 52, LV_TEXT_ALIGN_RIGHT, "SNR");
    draw_txt(ctx, &sony_14, lv_color_hex(0x90A4AE), cx_obw,  y0 + 3, 52, LV_TEXT_ALIGN_RIGHT, "OBW");
    draw_txt(ctx, &sony_14, lv_color_hex(0x90A4AE), cx_det,  y0 + 3, cw_det, LV_TEXT_ALIGN_LEFT, "INTEL");

    if (tag_n <= 0) {
        const char *msg = survey_is_active(st.state)
                        ? "Surveying span - classifying emitters..."
                        : "No tagged emitters yet. Press F1 [Survey: Start].";
        draw_txt(ctx, &sony_16, lv_color_hex(0x78909C), x0 + 12, y0 + h / 2 - 12, w - 24,
                 LV_TEXT_ALIGN_CENTER, msg);
        return;
    }

    lv_coord_t body_y = y0 + 23;
    lv_coord_t body_h = h - 26;
    int vis_rows = body_h / 23;
    if (vis_rows < 5) vis_rows = 5;
    if (vis_rows > 8) vis_rows = 8;
    lv_coord_t row_h = body_h / vis_rows;

    if (sel_idx < 0) sel_idx = 0;
    if (sel_idx >= tag_n) sel_idx = tag_n - 1;
    if (sel_idx < scroll_top) scroll_top = sel_idx;
    if (sel_idx >= scroll_top + vis_rows) scroll_top = sel_idx - vis_rows + 1;
    if (scroll_top < 0) scroll_top = 0;

    for (int r = 0; r < vis_rows; r++) {
        int idx = scroll_top + r;
        if (idx >= tag_n) break;
        const hfrecon_tag_t *t = &tags[idx];
        lv_coord_t ry = body_y + r * row_h;
        bool is_sel = (idx == sel_idx);

        if (is_sel) {
            draw_box(ctx, x0 + 3, ry, w - 6, row_h - 1, lv_color_hex(0x16304A), LV_OPA_COVER,
                     lv_color_hex(0x4FC3F7), LV_OPA_COVER, 2);
        } else if (r & 1) {
            draw_box(ctx, x0 + 3, ry, w - 6, row_h - 1, lv_color_hex(0x0E1620), LV_OPA_COVER,
                     lv_color_hex(0x000000), LV_OPA_TRANSP, 0);
        }

        lv_color_t mcol = lv_color_hex(t->color_hex);
        lv_coord_t ty = ry + (row_h - 15) / 2;
        char b_freq[20], b_conf[12], b_snr[16], b_obw[16];

        snprintf(b_freq, sizeof(b_freq), "%.2f", t->freq_hz * 1e-3);
        snprintf(b_conf, sizeof(b_conf), "%d%%", t->confidence);
        snprintf(b_snr,  sizeof(b_snr),  "+%.0fdB", clean_z(t->snr_db, 0.05f));
        fmt_bw(b_obw, sizeof(b_obw), t->obw_hz);

        draw_txt(ctx, &sony_14, is_sel ? lv_color_hex(0xFFFFFF) : lv_color_hex(0xCFD8DC),
                 cx_freq, ty, 84, LV_TEXT_ALIGN_LEFT, b_freq);
        draw_txt(ctx, &sony_14, mcol,
                 cx_mod,  ty, 72, LV_TEXT_ALIGN_LEFT, t->label);
        draw_txt(ctx, &sony_14, t->confidence >= 75 ? lv_color_hex(0x69F0AE) : lv_color_hex(0xFFD54F),
                 cx_conf, ty, 44, LV_TEXT_ALIGN_RIGHT, b_conf);
        draw_txt(ctx, &sony_14, lv_color_hex(0xB0BEC5),
                 cx_snr,  ty, 52, LV_TEXT_ALIGN_RIGHT, b_snr);
        draw_txt(ctx, &sony_14, lv_color_hex(0x90A4AE),
                 cx_obw,  ty, 52, LV_TEXT_ALIGN_RIGHT, b_obw);
        draw_txt(ctx, &sony_14, is_sel ? lv_color_hex(0xE0F7FA) : lv_color_hex(0x90A4AE),
                 cx_det,  ty, cw_det, LV_TEXT_ALIGN_LEFT, t->detail);
    }

    /* Scroll indicator on right edge if more rows exist */
    if (tag_n > vis_rows) {
        lv_coord_t track_h = body_h - 4;
        lv_coord_t bar_h   = (track_h * vis_rows) / tag_n;
        if (bar_h < 14) bar_h = 14;
        lv_coord_t bar_y   = body_y + 2 + ((track_h - bar_h) * scroll_top) / (tag_n - vis_rows);
        draw_box(ctx, x0 + w - 4, bar_y, 2, bar_h, lv_color_hex(0x4FC3F7), LV_OPA_80,
                 lv_color_hex(0x000000), LV_OPA_TRANSP, 1);
    }
}

/* ---- Right Target Dossier & Band Composition Card ---- */

static void draw_intel_card(lv_draw_ctx_t *ctx, lv_coord_t x0, lv_coord_t y0, lv_coord_t w, lv_coord_t h) {
    draw_box(ctx, x0, y0, w, h, lv_color_hex(0x0A1018), LV_OPA_COVER,
             lv_color_hex(0x233548), LV_OPA_COVER, 4);

    draw_box(ctx, x0 + 1, y0 + 1, w - 2, 20, lv_color_hex(0x121E2D), LV_OPA_COVER,
             lv_color_hex(0x000000), LV_OPA_TRANSP, 0);
    draw_txt(ctx, &sony_14, lv_color_hex(0x90CAF9), x0 + 8, y0 + 3, w - 16, LV_TEXT_ALIGN_LEFT,
             tag_n > 0 ? "TARGET DOSSIER" : "SURVEY ENGINE");

    /* Compute modulation composition counts */
    int n_cw = 0, n_digi = 0, n_voice = 0, n_am = 0, n_rfi = 0;
    for (int i = 0; i < tag_n; i++) {
        switch (tags[i].mod) {
            case SIGLAB_MOD_CW:
            case SIGLAB_MOD_CARRIER:
            case SIGLAB_MOD_TIME:
                n_cw++; break;
            case SIGLAB_MOD_USB:
            case SIGLAB_MOD_LSB:
            case SIGLAB_MOD_NFM:
                n_voice++; break;
            case SIGLAB_MOD_AM:
                n_am++; break;
            case SIGLAB_MOD_RFI_COMB:
            case SIGLAB_MOD_RFI_IMP:
            case SIGLAB_MOD_FMCW:
                n_rfi++; break;
            default:
                n_digi++; break;
        }
    }

    lv_coord_t footer_h = 44;
    lv_coord_t fy       = y0 + h - footer_h;
    lv_coord_t body_y0  = y0 + 25;
    lv_coord_t avail_h  = fy - body_y0 - 4;
    lv_coord_t step     = avail_h / 5;
    if (step < 17) step = 17;
    lv_coord_t ry = body_y0;
    lv_coord_t lw = 76;
    lv_coord_t vx = x0 + 82;
    lv_coord_t vw = w - 92;

    if (tag_n > 0 && sel_idx >= 0 && sel_idx < tag_n) {
        const hfrecon_tag_t *t = &tags[sel_idx];
        char buf[64];

        /* Row 1: Mod + Conf */
        draw_txt(ctx, &sony_14, lv_color_hex(0x78909C), x0 + 8, ry, lw, LV_TEXT_ALIGN_LEFT, "CLASS");
        snprintf(buf, sizeof(buf), "%s  %d%%", t->label, t->confidence);
        draw_txt(ctx, &sony_14, lv_color_hex(t->color_hex), vx, ry, vw, LV_TEXT_ALIGN_RIGHT, buf);
        ry += step;

        /* Row 2: RF Freq */
        draw_txt(ctx, &sony_14, lv_color_hex(0x78909C), x0 + 8, ry, lw, LV_TEXT_ALIGN_LEFT, "RF FREQ");
        snprintf(buf, sizeof(buf), "%.3f kHz", t->freq_hz * 1e-3);
        draw_txt(ctx, &sony_14, lv_color_hex(0xFFFFFF), vx, ry, vw, LV_TEXT_ALIGN_RIGHT, buf);
        ry += step;

        /* Row 3: Dial QSY */
        draw_txt(ctx, &sony_14, lv_color_hex(0x78909C), x0 + 8, ry, lw, LV_TEXT_ALIGN_LEFT, "QSY DIAL");
        snprintf(buf, sizeof(buf), "%.3f kHz", t->tune_hz * 1e-3);
        draw_txt(ctx, &sony_14, lv_color_hex(0xB0BEC5), vx, ry, vw, LV_TEXT_ALIGN_RIGHT, buf);
        ry += step;

        /* Row 4: SNR / OBW */
        char obw_s[16];
        fmt_bw(obw_s, sizeof(obw_s), t->obw_hz);
        draw_txt(ctx, &sony_14, lv_color_hex(0x78909C), x0 + 8, ry, lw, LV_TEXT_ALIGN_LEFT, "SNR / BW");
        snprintf(buf, sizeof(buf), "+%.0fdB  %s", clean_z(t->snr_db, 0.5f), obw_s);
        draw_txt(ctx, &sony_14, lv_color_hex(0xCFD8DC), vx, ry, vw, LV_TEXT_ALIGN_RIGHT, buf);
        ry += step;

        /* Row 5: Provenance + Hits */
        const char *prov = t->s2_locked ? "PHY+CNN+S2" : (t->cnn_used ? "PHY+CNN" : "PHY");
        draw_txt(ctx, &sony_14, lv_color_hex(0x78909C), x0 + 8, ry, lw, LV_TEXT_ALIGN_LEFT, "ENGINE");
        snprintf(buf, sizeof(buf), "%s (%u hit%s)", prov, (unsigned)t->hits, t->hits == 1 ? "" : "s");
        draw_txt(ctx, &sony_14, t->s2_locked ? lv_color_hex(0xEA80FC) : lv_color_hex(0x80CBC4),
                 vx, ry, vw, LV_TEXT_ALIGN_RIGHT, buf);
    } else {
        draw_txt(ctx, &sony_14, lv_color_hex(0x90A4AE), x0 + 8, ry, w - 16, LV_TEXT_ALIGN_LEFT,
                 "Scope: F2 cycles");
        ry += step;
        draw_txt(ctx, &sony_14, lv_color_hex(0xCFD8DC), x0 + 8, ry, w - 16, LV_TEXT_ALIGN_LEFT,
                 hfrecon_scope_name(st.scope));
        ry += step;
        draw_txt(ctx, &sony_14, lv_color_hex(0x90A4AE), x0 + 8, ry, w - 16, LV_TEXT_ALIGN_LEFT,
                 "F3: QSY  Hold: SigLab");
        ry += step;
        draw_txt(ctx, &sony_14, lv_color_hex(0x90A4AE), x0 + 8, ry, w - 16, LV_TEXT_ALIGN_LEFT,
                 "MFK: Browse targets");
        ry += step;
        draw_txt(ctx, &sony_14, lv_color_hex(0x69F0AE), x0 + 8, ry, w - 16, LV_TEXT_ALIGN_LEFT,
                 "Tags stay on Waterfall!");
    }

    /* Footer: Modulation Composition + Export status */
    draw_seg(ctx, x0 + 6, fy, x0 + w - 6, fy, lv_color_hex(0x1E2F42), 1, LV_OPA_COVER);

    char mix[64];
    snprintf(mix, sizeof(mix), "CW:%d DIG:%d VOX:%d AM:%d RFI:%d",
             n_cw, n_digi, n_voice, n_am, n_rfi);
    draw_txt(ctx, &sony_14, lv_color_hex(0xB0BEC5), x0 + 8, fy + 4, w - 16, LV_TEXT_ALIGN_LEFT, mix);

    const char *foot = st.last_export[0]
                     ? st.last_export
                     : (st.wf_tags_on ? "WF Tags: ON (magnetic snap)" : "WF Tags: OFF");
    draw_txt(ctx, &sony_14, st.last_export[0] ? lv_color_hex(0x69F0AE) : lv_color_hex(0x78909C),
             x0 + 8, fy + 22, w - 16, LV_TEXT_ALIGN_LEFT, foot);
}

/* ---- Master Draw Callback ---- */

static void draw_cb(lv_event_t *e) {
    lv_obj_t      *obj = lv_event_get_target(e);
    lv_draw_ctx_t *ctx = lv_event_get_draw_ctx(e);
    lv_area_t      a   = obj->coords;
    lv_coord_t     x0  = a.x1;
    lv_coord_t     y0  = a.y1;
    lv_coord_t     w   = a.x2 - a.x1 + 1;
    lv_coord_t     h   = a.y2 - a.y1 + 1;

    /* Background */
    draw_box(ctx, x0, y0, w, h, lv_color_hex(0x05090F), LV_OPA_COVER,
             lv_color_hex(0x1D2D3E), LV_OPA_COVER, 4);

    /* 1. Top Banner (34 px) */
    lv_coord_t bh = 34;
    draw_box(ctx, x0 + 2, y0 + 2, w - 4, bh, lv_color_hex(0x0D1724), LV_OPA_COVER,
             lv_color_hex(0x233548), LV_OPA_COVER, 3);

    /* State pill */
    lv_color_t scol = state_color(st.state);
    draw_box(ctx, x0 + 6, y0 + 6, 56, 24, scol, LV_OPA_20, scol, LV_OPA_COVER, 3);
    draw_txt(ctx, &sony_14, scol, x0 + 6, y0 + 10, 56, LV_TEXT_ALIGN_CENTER, state_badge(st.state));

    /* Title + Scope + VFO */
    int32_t vfo_hz = (have_rep && rep.center_hz) ? (int32_t)rep.center_hz : cparam_i_get(cfg_fg_freq);
    char b_left[72];
    snprintf(b_left, sizeof(b_left), "HF RECON  %s  %.2f kHz",
             hfrecon_scope_short(st.scope), vfo_hz * 1e-3);
    draw_txt(ctx, &sony_16, lv_color_hex(0xECEFF1), x0 + 68, y0 + 9, 310, LV_TEXT_ALIGN_LEFT, b_left);

    /* Center live Signal Lab classifier pill */
    if (have_rep && rep.valid) {
        char live_tag[16], live_det[48], b_mid[48];
        hfrecon_format_tag(&rep, live_tag, sizeof(live_tag), live_det, sizeof(live_det), NULL);
        lv_color_t mcol = lv_color_hex(hfrecon_mod_color_hex(rep.mod));
        snprintf(b_mid, sizeof(b_mid), "%s %d%%", live_tag, rep.confidence);
        draw_box(ctx, x0 + 382, y0 + 6, 150, 24, mcol, LV_OPA_20, mcol, LV_OPA_80, 3);
        draw_txt(ctx, &sony_14, mcol, x0 + 384, y0 + 10, 146, LV_TEXT_ALIGN_CENTER, b_mid);
    }

    /* Right tag counter + WF status */
    char b_right[48];
    snprintf(b_right, sizeof(b_right), "%d TAG%s · WF %s",
             tag_n, tag_n == 1 ? "" : "S", st.wf_tags_on ? "ON" : "OFF");
    draw_txt(ctx, &sony_14, st.wf_tags_on ? lv_color_hex(0x69F0AE) : lv_color_hex(0x90A4AE),
             x0 + w - 230, y0 + 10, 220, LV_TEXT_ALIGN_RIGHT, b_right);

    /* 2. Top Map / Spectrum Strip (94 px) */
    lv_coord_t my = y0 + bh + 6;
    lv_coord_t mh = 94;
    draw_map_strip(ctx, x0 + 2, my, w - 4, mh);

    /* 3. Bottom Split: Left Census Table (65%) + Right Target Dossier (35%) */
    lv_coord_t by = my + mh + 6;
    lv_coord_t rem_h = (y0 + h - 3) - by;
    lv_coord_t lw = ((w - 10) * 65) / 100;
    lv_coord_t rw = (w - 10) - lw;

    draw_target_table(ctx, x0 + 2, by, lw, rem_h);
    draw_intel_card(ctx, x0 + 2 + lw + 6, by, rw, rem_h);
}

/* ---- Refresh Timer & Input Handlers ---- */

static void refresh_buttons_all(void) {
    buttons_refresh(&btn_survey);
    buttons_refresh(&btn_scope);
    buttons_refresh(&btn_qsy);
    buttons_refresh(&btn_wftags);
    buttons_refresh(&btn_export);
}

static void refresh_cb(lv_timer_t *t) {
    (void)t;
    if (siglab_get_report(&rep)) {
        have_rep = true;
    }
    hfrecon_tick(&rep, have_rep);
    hfrecon_get_status(&st);
    tag_n = hfrecon_snapshot_all(tags, HFRECON_MAX_TAGS);
    if (tag_n > 0 && sel_idx >= tag_n) sel_idx = tag_n - 1;
    if (sel_idx < 0) sel_idx = 0;

    if (st.state != last_btn_state) {
        last_btn_state = st.state;
        buttons_refresh(&btn_survey);
    }
    if (plot) lv_obj_invalidate(plot);
}

static void mfk_move(int dir) {
    if (tag_n <= 0) return;
    sel_idx += dir;
    if (sel_idx < 0) sel_idx = tag_n - 1;
    if (sel_idx >= tag_n) sel_idx = 0;
    if (plot) lv_obj_invalidate(plot);
}

static void key_cb(lv_event_t *e) {
    uint32_t key = *((uint32_t *)lv_event_get_param(e));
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
        if (tag_n > 0) qsy_cb(NULL);
        else           survey_cb(NULL);
    }
}

static void pressed_cb(lv_event_t *e) {
    (void)e;
    if (tag_n > 0) qsy_cb(NULL);
    else           survey_cb(NULL);
}

static void rotary_cb(int32_t steps) {
    if (survey_is_active(st.state) && st.state != HFRECON_PAUSED) {
        hfrecon_toggle_pause();
        buttons_refresh(&btn_survey);
    }
    int32_t cur_f = cparam_i_get(cfg_fg_freq);
    int32_t step  = param_i_get(cfg_mode_freq_step);
    if (step <= 0) step = 100;
    main_screen_set_freq(cur_f + steps * step);
}

/* ---- Soft Button Callbacks (F1..F5) ---- */

static const char *survey_label(void) {
    if (st.state == HFRECON_PAUSED) return "Survey:\nPaused";
    if (survey_is_active(st.state)) return "Survey:\nStop";
    return "Survey:\nStart";
}

static const char *scope_label(void) {
    static char s[28];
    snprintf(s, sizeof(s), "Scope:\n%s", hfrecon_scope_short(hfrecon_get_scope()));
    return s;
}

static const char *qsy_label(void) {
    return "QSY\nTarget";
}

static const char *wftags_label(void) {
    return hfrecon_wf_tags_enabled() ? "WF Tags:\nON" : "WF Tags:\nOFF";
}

static const char *export_label(void) {
    return "Export\nLog";
}

static void survey_cb(button_data_t *b) {
    (void)b;
    hfrecon_get_status(&st);
    if (survey_is_active(st.state)) {
        hfrecon_stop(true);
    } else {
        hfrecon_start();
    }
    hfrecon_get_status(&st);
    last_btn_state = st.state;
    buttons_refresh(&btn_survey);
    buttons_refresh(&btn_wftags);
    if (plot) lv_obj_invalidate(plot);
}

static void survey_hold_cb(button_data_t *b) {
    (void)b;
    hfrecon_toggle_pause();
    hfrecon_get_status(&st);
    last_btn_state = st.state;
    buttons_refresh(&btn_survey);
    if (plot) lv_obj_invalidate(plot);
}

static void scope_cb(button_data_t *b) {
    (void)b;
    hfrecon_get_status(&st);
    if (survey_is_active(st.state)) {
        hfrecon_stop(false);
    }
    hfrecon_set_scope((hfrecon_scope_t)((hfrecon_get_scope() + 1) % HFRECON_SCOPE_COUNT));
    hfrecon_get_status(&st);
    last_btn_state = st.state;
    buttons_refresh(&btn_scope);
    buttons_refresh(&btn_survey);
    if (plot) lv_obj_invalidate(plot);
}

static void qsy_cb(button_data_t *b) {
    (void)b;
    if (tag_n <= 0 || sel_idx < 0 || sel_idx >= tag_n) return;
    hfrecon_stop(false);
    int32_t dial = tags[sel_idx].tune_hz;
    if (dial >= 500000 && dial <= 54000000) {
        main_screen_set_freq(dial);
    }
    hfrecon_get_status(&st);
    last_btn_state = st.state;
    buttons_refresh(&btn_survey);
    if (plot) lv_obj_invalidate(plot);
}

static void qsy_hold_cb(button_data_t *b) {
    (void)b;
    if (tag_n <= 0 || sel_idx < 0 || sel_idx >= tag_n) return;
    int32_t dial = tags[sel_idx].tune_hz;
    hfrecon_stop(false);
    if (dial >= 500000 && dial <= 54000000) {
        main_screen_set_freq(dial);
    }
    /* Hand straight off to Signal Lab on the selected emitter */
    main_screen_start_app(ACTION_APP_SIGLAB);
}

static void wftags_cb(button_data_t *b) {
    (void)b;
    hfrecon_set_wf_tags_enabled(!hfrecon_wf_tags_enabled());
    hfrecon_get_status(&st);
    buttons_refresh(&btn_wftags);
    if (plot) lv_obj_invalidate(plot);
}

static void wftags_hold_cb(button_data_t *b) {
    (void)b;
    hfrecon_clear_tags();
    tag_n = 0;
    sel_idx = 0;
    scroll_top = 0;
    hfrecon_get_status(&st);
    if (plot) lv_obj_invalidate(plot);
}

static void export_cb(button_data_t *b) {
    (void)b;
    hfrecon_export_log(NULL, 0);
    hfrecon_get_status(&st);
    if (plot) lv_obj_invalidate(plot);
}

static void export_hold_cb(button_data_t *b) {
    wftags_hold_cb(b);
}

/* ---- Dialog Lifecycle ---- */

static void open_cb(lv_obj_t *parent) {
    dialog.obj = dialog_init(parent);
    have_rep   = false;
    siglab_open();
    hfrecon_get_status(&st);
    tag_n = hfrecon_snapshot_all(tags, HFRECON_MAX_TAGS);
    if (sel_idx >= tag_n) sel_idx = 0;
    last_btn_state = st.state;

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

    refresh_buttons_all();
    refresh_tmr = lv_timer_create(refresh_cb, 50, NULL);
}

static void close_cb(void) {
    if (refresh_tmr) {
        lv_timer_del(refresh_tmr);
        refresh_tmr = NULL;
    }
    /* Stop active survey without reverting VFO if operator QSY'd to a target */
    hfrecon_get_status(&st);
    if (survey_is_active(st.state)) {
        hfrecon_stop(true);
    }
    siglab_close();
    plot = NULL;
}
