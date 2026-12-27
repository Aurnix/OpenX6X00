/*
 *  SPDX-License-Identifier: LGPL-2.1-or-later
 *
 *  OpenX6X00 Turbo - 60 Hz 3D Tactical Globe HUD
 *
 *  100% standalone, zero-internet 3D orbital RF situation display:
 *    - Left viewport (globe_obj, 60 Hz): Cortex-A7 3D orthographic Earth with
 *      live solar terminator (grayline), filled day/night continents, vector
 *      coastlines, elevated 3D great-circle skip arcs, animated RF packets,
 *      QTH F2 ionospheric pulse halo, and decluttered callsign pins.
 *    - Right HUD (hud_obj, 4 Hz + instant on input): Real-time UTC, QTH/GPS/solar
 *      telemetry, live S-meter & VFO, 100% offline 5-band NCDXF/IARU beacon
 *      tracker with 10 s slot countdown, and interactive selected-target dossier.
 *
 *  Controls:
 *    VFO Dial : Smooth manual longitude spin (switches Cam -> Free)
 *    MFK Knob : Cycle targets (press = toggle Auto / QTH)
 *    F1       : Camera (Auto / QTH / Target / Grayline / Free)
 *    F2       : Layer  (All / Beacons / QSO / Spots / Grayline)
 *    F3       : Shader (Cyber / NERV / Wire)
 *    F4       : Zoom   (1.0x / 1.4x / 1.8x)  [Hold: Short-Path / Long-Path]
 *    F5       : QSY to selected target       [Hold: Grid ON/OFF]
 */

#include "dialog_globe.h"
#include "globe_engine.h"

#include "beacons.h"
#include "buttons.h"
#include "cfg/cfg_api.h"
#include "cluster/client.h"
#include "conditions.h"
#include "dxcc.h"
#include "events.h"
#include "fonts/font_select.h"
#include "gps.h"
#include "gui_styles.h"
#include "keyboard.h"
#include "key_input.h"
#include "main_screen.h"
#include "map_geo.h"
#include "params/params.h"
#include "qso_log.h"
#include "qth/qth.h"
#include "radio.h"
#include "screen_main.h"
#include "smeter.h"
#include "styles.h"
#include "sun.h"
#include "theme.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <time.h>

#define GLOBE_MAX_W 464
#define GLOBE_MAX_H 360

typedef enum {
    GCAM_AUTO = 0,
    GCAM_QTH,
    GCAM_TARGET,
    GCAM_SUN,
    GCAM_FREE,
    GCAM_COUNT,
} globe_cam_t;

typedef enum {
    GLAYER_ALL = 0,
    GLAYER_BEACONS,
    GLAYER_QSO,
    GLAYER_SPOTS,
    GLAYER_GRAYLINE,
    GLAYER_COUNT,
} globe_layer_t;

/* Curated offline strategic HF time/reference transmitters (100% zero-internet!) */
typedef struct {
    const char *call;
    const char *where;
    double      lat, lon;
    int32_t     freq_hz;
} ref_station_t;

static const ref_station_t REF_STATIONS[] = {
    {"WWV",   "Ft Collins, CO",  40.678, -105.040, 10000000},
    {"WWVH",  "Kauai, Hawaii",   21.988, -159.764, 15000000},
    {"CHU",   "Ottawa, Canada",  45.295,  -75.754,  7850000},
    {"RWM",   "Moscow, Russia",  55.730,   38.200,  9996000},
    {"BPM",   "Pucheng, China",  34.950,  109.550, 10000000},
    {"NMC",   "Pt Reyes, CA",    38.100, -122.950,  8682000},
};
#define REF_STATIONS_N ((int)(sizeof(REF_STATIONS) / sizeof(REF_STATIONS[0])))

static void open_cb(lv_obj_t *parent);
static void close_cb(void);
static void rotary_cb(int32_t steps);

static void cam_cb(button_data_t *b);
static void layer_cb(button_data_t *b);
static void style_cb(button_data_t *b);
static void zoom_cb(button_data_t *b);
static void zoom_hold_cb(button_data_t *b);
static void qsy_cb(button_data_t *b);
static void qsy_hold_cb(button_data_t *b);

static const char *cam_label(void);
static const char *layer_label(void);
static const char *style_label(void);
static const char *zoom_label(void);
static const char *qsy_label(void);

static button_data_t btn_cam    = {.type = BTN_TEXT_FN, .label_fn = cam_label,   .press = cam_cb};
static button_data_t btn_layer  = {.type = BTN_TEXT_FN, .label_fn = layer_label, .press = layer_cb};
static button_data_t btn_shader = {.type = BTN_TEXT_FN, .label_fn = style_label, .press = style_cb};
static button_data_t btn_zoom   = {.type = BTN_TEXT_FN, .label_fn = zoom_label,  .press = zoom_cb, .hold = zoom_hold_cb};
static button_data_t btn_qsy    = {.type = BTN_TEXT_FN, .label_fn = qsy_label,   .press = qsy_cb,  .hold = qsy_hold_cb};

static buttons_page_t page = {{&btn_cam, &btn_layer, &btn_shader, &btn_zoom, &btn_qsy}};

static dialog_t dialog = {
    .run          = false,
    .construct_cb = open_cb,
    .destruct_cb  = close_cb,
    .btn_page     = &page,
    .rotary_cb    = rotary_cb,
};

dialog_t *dialog_globe = &dialog;

/* Static 32-bit ARGB8888 pixel buffer for the 3D globe viewport */
static uint32_t globe_fb[GLOBE_MAX_W * GLOBE_MAX_H];

static lv_obj_t       *globe_obj;   /* Left 3D Earth viewport (invalidated at 60 Hz) */
static lv_obj_t       *hud_obj;     /* Right tactical HUD (invalidated at 4 Hz + on input) */
static lv_timer_t     *anim_tmr;

static globe_cam_t     cur_cam      = GCAM_AUTO;
static globe_layer_t   cur_layer    = GLAYER_ALL;
static globe_style_t   cur_style    = GLOBE_STYLE_CYBER;
static int             zoom_idx     = 0;
static const float     ZOOM_STEPS[] = {1.0f, 1.4f, 1.8f};
static bool            long_path    = false;
static bool            show_grid    = true;

static double          qth_lat      = 40.7934;
static double          qth_lon      = -77.8600;
static char            qth_grid[10] = "FN10";
static bool            qth_from_gps = false;

static float           cam_lat      = 24.0f;
static float           cam_lon      = -77.86f;
static float           cam_vel_lon  = 0.0f;
static float           zoom_cur     = 1.0f;

static globe_target_t  targets[GLOBE_MAX_TARGETS];
static int             n_targets    = 0;
static int             sel_idx      = 0;

/* Cached offline QSO DXCCs + DX cluster spots */
typedef struct {
    char   call[16];
    char   country[28];
    double lat, lon;
} cached_qso_t;

#define MAX_CACHED_QSOS 24
static cached_qso_t    cached_qsos[MAX_CACHED_QSOS];
static int             n_cached_qsos = 0;

static cluster_spot_t  spot_buf[64];
static int             n_spots       = 0;
static uint32_t        spot_gen      = 0;

static conditions_t    cond;
static char            qsy_note[36]  = "";
static int64_t         qsy_note_ms   = 0;

/* Last-frame globe projection state (rendered ONCE per tick in anim_cb, NOT once per 64-line LVGL strip!) */
static globe_state_t   last_st;
static bool            have_fb       = false;
static double          last_slat     = 0.0;
static double          last_slon     = 0.0;
static int             cur_gw        = 448;
static int             cur_gh        = 316;

/* Timing & FPS telemetry */
static int64_t         t0_ms         = 0;
static int64_t         last_frame_ms = 0;
static int64_t         last_hud_ms   = 0;
static int64_t         last_data_ms  = 0;
static float           fps_ema       = 60.0f;
static float           render_ms_ema = 4.0f;
static int             last_bcn_slot = -1;

/* ---- Monotonic & Wall Clock Helpers ---- */

static int64_t mono_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000LL + (int64_t)(ts.tv_nsec / 1000000L);
}

static int64_t wall_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (int64_t)ts.tv_sec * 1000LL + (int64_t)(ts.tv_nsec / 1000000L);
}

static float wrap_lon(float lon) {
    while (lon >  180.0f) lon -= 360.0f;
    while (lon < -180.0f) lon += 360.0f;
    return lon;
}

static float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

/* Strip ", Country" suffix cleanly so short table cells never clip mid-word */
static void short_place(const char *src, char *dst, size_t dst_sz) {
    if (!src || !dst || dst_sz == 0) return;
    const char *comma = strchr(src, ',');
    size_t len = comma ? (size_t)(comma - src) : strlen(src);
    if (len >= dst_sz) len = dst_sz - 1;
    memcpy(dst, src, len);
    dst[len] = '\0';
}

/* ---- Raw LVGL Drawing Helpers ---- */

static void draw_box(lv_draw_ctx_t *ctx, lv_coord_t x, lv_coord_t y, lv_coord_t w, lv_coord_t h,
                     lv_color_t bg, lv_opa_t bg_opa, lv_color_t border, lv_opa_t bd_opa, lv_coord_t rad) {
    lv_draw_rect_dsc_t d;
    lv_draw_rect_dsc_init(&d);
    d.bg_color     = bg;
    d.bg_opa       = bg_opa;
    d.border_color = border;
    d.border_opa   = bd_opa;
    d.border_width = bd_opa > 0 ? 1 : 0;
    d.radius       = rad;
    lv_area_t a    = {x, y, x + w - 1, y + h - 1};
    lv_draw_rect(ctx, &d, &a);
}

static void draw_txt(lv_draw_ctx_t *ctx, const lv_font_t *font, lv_color_t col,
                     lv_coord_t x, lv_coord_t y, lv_coord_t w, lv_text_align_t align, const char *txt) {
    lv_draw_label_dsc_t d;
    lv_draw_label_dsc_init(&d);
    d.font  = font;
    d.color = col;
    d.align = align;
    lv_area_t a = {x, y, x + w - 1, y + font->line_height + 2};
    lv_draw_label(ctx, &d, &a, txt, NULL);
}

/* ---- Offline Data Harvesting ---- */

static void refresh_qth(void) {
    double glat = 0.0, glon = 0.0;
    int    gage = 0;
    if (gps_last_fix(&glat, &glon, &gage) && gage < 600) {
        qth_lat      = glat;
        qth_lon      = glon;
        qth_from_gps = true;
        char g8[12]  = "";
        qth_pos_to_str(qth_lat, qth_lon, g8);
        snprintf(qth_grid, sizeof(qth_grid), "%.6s", g8);
        return;
    }
    qth_from_gps = false;
    if (qth_grid_check(params.qth.x)) {
        qth_str_to_pos(params.qth.x, &qth_lat, &qth_lon);
        snprintf(qth_grid, sizeof(qth_grid), "%.6s", params.qth.x);
    }
}

static void qso_collect_cb(const char *call, void *ud) {
    (void)ud;
    if (!call || !call[0] || n_cached_qsos >= MAX_CACHED_QSOS) return;
    double lat = 0.0, lon = 0.0;
    if (!dxcc_pos(call, &lat, &lon)) return;
    for (int i = 0; i < n_cached_qsos; i++) {
        if (fabs(cached_qsos[i].lat - lat) < 1.5 && fabs(cached_qsos[i].lon - lon) < 1.5) return;
    }
    cached_qso_t *q = &cached_qsos[n_cached_qsos++];
    snprintf(q->call, sizeof(q->call), "%.15s", call);
    const char *cname = NULL;
    if (dxcc_lookup(call, &cname, NULL) && cname)
        snprintf(q->country, sizeof(q->country), "%.27s", cname);
    else
        snprintf(q->country, sizeof(q->country), "QSO Log");
    q->lat = lat;
    q->lon = lon;
}

static uint32_t beacon_band_color(int b) {
    switch (b) {
        case 0: return 0x00E5FFu; /* 20m cyan */
        case 1: return 0x69F0AEu; /* 17m emerald */
        case 2: return 0xFFD54Fu; /* 15m gold */
        case 3: return 0xFF9100u; /* 12m orange */
        case 4: return 0xFF4081u; /* 10m magenta */
        default: return 0x607D8Bu;
    }
}

static void add_target(const char *call, const char *detail, double lat, double lon,
                       int32_t freq_hz, int8_t snr_db, uint8_t band_idx,
                       globe_tgt_kind_t kind, uint32_t color, bool draw_arc, bool pulse) {
    if (n_targets >= GLOBE_MAX_TARGETS) return;
    globe_target_t *t = &targets[n_targets++];
    memset(t, 0, sizeof(*t));
    t->lat_deg      = lat;
    t->lon_deg      = lon;
    globe_ll_to_xyz(lat, lon, &t->ux, &t->uy, &t->uz);
    snprintf(t->call, sizeof(t->call), "%.15s", call);
    snprintf(t->detail, sizeof(t->detail), "%.35s", detail);
    t->freq_hz      = freq_hz;
    t->snr_db       = snr_db;
    t->band_idx     = band_idx;
    t->kind         = kind;
    t->color        = color;
    t->draw_arc     = draw_arc;
    t->active_pulse = pulse;
}

static void rebuild_targets(time_t now_utc) {
    char prev_call[16] = "";
    if (sel_idx >= 0 && sel_idx < n_targets) {
        snprintf(prev_call, sizeof(prev_call), "%s", targets[sel_idx].call);
    }

    n_targets = 0;

    if (cur_layer == GLAYER_ALL || cur_layer == GLAYER_BEACONS) {
        for (int b = 0; b < BEACON_BANDS; b++) {
            int bi = beacon_on(b, now_utc);
            if (bi < 0 || bi >= BEACONS_N) continue;
            double blat = 0.0, blon = 0.0;
            if (!qth_grid_check(beacons[bi].grid)) continue;
            qth_str_to_pos(beacons[bi].grid, &blat, &blon);
            const beacon_heard_t *h = beacons_heard(bi, b);
            int8_t snr = (h && h->snr != BEACON_NONE) ? h->snr : INT8_MIN;
            char det[36];
            snprintf(det, sizeof(det), "%s %s", beacon_band_name[b], beacons[bi].where);
            add_target(beacons[bi].call, det, blat, blon, beacon_freq[b], snr, (uint8_t)b,
                       GLOBE_TGT_BEACON_LIVE, beacon_band_color(b), true, true);
        }
        if (cur_layer == GLAYER_BEACONS) {
            for (int bi = 0; bi < BEACONS_N; bi++) {
                if (beacon_band_of(bi, now_utc) >= 0) continue;
                double blat = 0.0, blon = 0.0;
                if (!qth_grid_check(beacons[bi].grid)) continue;
                qth_str_to_pos(beacons[bi].grid, &blat, &blon);
                add_target(beacons[bi].call, beacons[bi].where, blat, blon, beacon_freq[0],
                           INT8_MIN, 255, GLOBE_TGT_BEACON_IDLE, 0x456B82u, false, false);
            }
        }
    }

    if (cur_layer == GLAYER_ALL) {
        for (int i = 0; i < REF_STATIONS_N; i++) {
            add_target(REF_STATIONS[i].call, REF_STATIONS[i].where,
                       REF_STATIONS[i].lat, REF_STATIONS[i].lon,
                       REF_STATIONS[i].freq_hz, INT8_MIN, 255,
                       GLOBE_TGT_REF, 0xB388FFu, true, false);
        }
    }

    if (cur_layer == GLAYER_ALL || cur_layer == GLAYER_QSO) {
        int cap = (cur_layer == GLAYER_ALL) ? 10 : MAX_CACHED_QSOS;
        for (int i = 0; i < n_cached_qsos && i < cap; i++) {
            add_target(cached_qsos[i].call, cached_qsos[i].country,
                       cached_qsos[i].lat, cached_qsos[i].lon,
                       0, INT8_MIN, 255,
                       GLOBE_TGT_QSO, 0x69F0AEu, true, false);
        }
        if (cur_layer == GLAYER_QSO && n_cached_qsos == 0) {
            for (int i = 0; i < REF_STATIONS_N; i++) {
                add_target(REF_STATIONS[i].call, REF_STATIONS[i].where,
                           REF_STATIONS[i].lat, REF_STATIONS[i].lon,
                           REF_STATIONS[i].freq_hz, INT8_MIN, 255,
                           GLOBE_TGT_REF, 0xB388FFu, true, false);
            }
        }
    }

    if (cur_layer == GLAYER_ALL || cur_layer == GLAYER_SPOTS) {
        int sp_n = cluster_client_snapshot(spot_buf, 64, &spot_gen);
        if (sp_n >= 0) n_spots = sp_n;
        int added  = 0;
        int max_sp = (cur_layer == GLAYER_ALL) ? 8 : 24;
        for (int i = n_spots - 1; i >= 0 && added < max_sp; i--) {
            double slat = 0.0, slon = 0.0;
            if (!dxcc_pos(spot_buf[i].dx, &slat, &slon)) continue;
            const char *cname = NULL;
            dxcc_lookup(spot_buf[i].dx, &cname, NULL);
            char det[36];
            snprintf(det, sizeof(det), "%.3f %s",
                     (double)spot_buf[i].freq_hz / 1e6, cname ? cname : "DX Spot");
            add_target(spot_buf[i].dx, det, slat, slon, spot_buf[i].freq_hz,
                       INT8_MIN, 255, GLOBE_TGT_SPOT, 0xFFAB40u, true, (added < 3));
            added++;
        }
    }

    if (prev_call[0] && n_targets > 0) {
        bool found = false;
        for (int i = 0; i < n_targets; i++) {
            if (strcmp(targets[i].call, prev_call) == 0) {
                sel_idx = i;
                found   = true;
                break;
            }
        }
        if (!found && sel_idx >= n_targets) sel_idx = 0;
    } else if (sel_idx >= n_targets) {
        sel_idx = 0;
    }
}

/* ---- Illumination & Skywave Helpers ---- */

static const char *light_word(sun_light_t l) {
    switch (l) {
        case SUN_DAY:   return "DAY";
        case SUN_GREY:  return "GREY";
        default:        return "NIGHT";
    }
}

static lv_color_t light_col(sun_light_t l) {
    switch (l) {
        case SUN_DAY:   return lv_color_hex(0xFFD54F);
        case SUN_GREY:  return lv_color_hex(0xFF9100);
        default:        return lv_color_hex(0x64B5F6);
    }
}

static const char *hop_estimate(double km) {
    if (km < 90.0)    return "GW";
    if (km < 450.0)   return "NVIS";
    if (km < 3400.0)  return "1-HOP";
    if (km < 7000.0)  return "2-HOP";
    if (km < 11000.0) return "3-HOP";
    return "M-HOP";
}

static void style_colors(lv_color_t *accent, lv_color_t *border, lv_color_t *panel_bg) {
    *accent   = (cur_style == GLOBE_STYLE_NERV) ? lv_color_hex(0xFF7043) :
                (cur_style == GLOBE_STYLE_WIRE) ? lv_color_hex(0x00E676) :
                                                  lv_color_hex(0x00D8FF);
    *border   = (cur_style == GLOBE_STYLE_NERV) ? lv_color_hex(0x5A2320) :
                (cur_style == GLOBE_STYLE_WIRE) ? lv_color_hex(0x16522C) :
                                                  lv_color_hex(0x1E3A58);
    *panel_bg = (cur_style == GLOBE_STYLE_NERV) ? lv_color_hex(0x11070A) :
                (cur_style == GLOBE_STYLE_WIRE) ? lv_color_hex(0x040E07) :
                                                  lv_color_hex(0x080F1D);
}

/* ---- Decluttered On-Globe Callsign Label Overlay (exact LVGL text-width measurement!) ---- */

typedef struct { int x0, y0, x1, y1; } rect_t;

static bool rect_overlaps(const rect_t *rs, int n, int x0, int y0, int x1, int y1) {
    for (int i = 0; i < n; i++) {
        if (x0 <= rs[i].x1 && x1 >= rs[i].x0 && y0 <= rs[i].y1 && y1 >= rs[i].y0) return true;
    }
    return false;
}

static void draw_globe_pin_label(lv_draw_ctx_t *ctx, lv_coord_t gx, lv_coord_t gy, lv_coord_t gw, lv_coord_t gh,
                                 int sx, int sy, const char *txt, lv_color_t col,
                                 bool bold_box, bool prefer_left_below,
                                 rect_t *placed, int *n_placed, int max_placed) {
    if (*n_placed >= max_placed || !txt || !txt[0]) return;
    lv_coord_t tw = lv_txt_get_width(txt, (uint32_t)strlen(txt), &sony_14, 0, LV_TEXT_FLAG_NONE);
    int lw = (int)tw + 10;
    int lh = 16;
    int lx = prefer_left_below ? (sx - lw - 7) : (sx + 9);
    int ly = prefer_left_below ? (sy + 4)      : (sy - lh - 2);

    if (lx + lw > gw - 6) lx = sx - lw - 7;
    if (lx < 4)           lx = sx + 9;
    if (lx + lw > gw - 6) lx = gw - 6 - lw;
    if (lx < 4)           lx = 4;
    if (ly < 20)          ly = sy + 6;
    if (ly + lh > gh - 20) ly = gh - 20 - lh;

    if (rect_overlaps(placed, *n_placed, lx - 2, ly - 1, lx + lw + 2, ly + lh + 1)) {
        /* Try alternate vertical offset if bold_box (target / QTH) */
        if (!bold_box) return;
        int alt_ly = prefer_left_below ? (sy - lh - 4) : (sy + 6);
        if (alt_ly >= 20 && alt_ly + lh <= gh - 20 &&
            !rect_overlaps(placed, *n_placed, lx - 2, alt_ly - 1, lx + lw + 2, alt_ly + lh + 1)) {
            ly = alt_ly;
        }
    }
    placed[(*n_placed)++] = (rect_t){lx, ly, lx + lw, ly + lh};

    draw_box(ctx, gx + lx, gy + ly, lw, lh,
             lv_color_hex(0x060C18), bold_box ? LV_OPA_90 : LV_OPA_70,
             col, bold_box ? LV_OPA_90 : LV_OPA_50, 2);
    draw_txt(ctx, &sony_14, col, gx + lx + 4, gy + ly + 1, lw - 6, LV_TEXT_ALIGN_LEFT, txt);
}

/* ---- Left Viewport Draw Callback (runs per LVGL 64-line strip: ONLY blits pre-rendered globe_fb!) ---- */

static void draw_globe_cb(lv_event_t *e) {
    lv_obj_t      *obj = lv_event_get_target(e);
    lv_draw_ctx_t *ctx = lv_event_get_draw_ctx(e);
    lv_area_t      ca;
    lv_obj_get_coords(obj, &ca);

    lv_coord_t x0 = ca.x1, y0 = ca.y1;
    lv_coord_t gw = lv_area_get_width(&ca);
    lv_coord_t gh = lv_area_get_height(&ca);
    if (gw > GLOBE_MAX_W) gw = GLOBE_MAX_W;
    if (gh > GLOBE_MAX_H) gh = GLOBE_MAX_H;
    cur_gw = gw;
    cur_gh = gh;

    if (!have_fb) return;

    const globe_state_t *st = &last_st;
    int64_t t_now = mono_ms();

    lv_draw_img_dsc_t id;
    lv_draw_img_dsc_init(&id);
    lv_img_dsc_t img = {
        .header.always_zero = 0,
        .header.cf          = LV_IMG_CF_TRUE_COLOR,
        .header.w           = (uint32_t)st->w,
        .header.h           = (uint32_t)st->h,
        .data_size          = (uint32_t)(st->w * st->h * (int)sizeof(uint32_t)),
        .data               = (const uint8_t *)globe_fb,
    };
    lv_area_t ia = {x0, y0, x0 + st->w - 1, y0 + st->h - 1};
    lv_draw_img(ctx, &id, &ia, &img);

    lv_color_t accent, border, panel_bg;
    style_colors(&accent, &border, &panel_bg);
    lv_color_t dim = lv_color_hex(0x8A9BB8);

    draw_box(ctx, x0, y0, gw, gh, panel_bg, LV_OPA_TRANSP, border, LV_OPA_COVER, 4);

    /* Decluttered callsign tags: selected target above-right, QTH below-left so nearby pins never hide each other */
    rect_t placed[12];
    int    n_placed = 0;

    if (st->selected_idx >= 0 && st->selected_idx < n_targets && targets[st->selected_idx].visible) {
        const globe_target_t *t = &targets[st->selected_idx];
        draw_globe_pin_label(ctx, x0, y0, gw, gh, t->scr_x, t->scr_y,
                             t->call, lv_color_hex(0xFFFFFF), true, false, placed, &n_placed, 12);
    }
    if (st->qth_vis) {
        draw_globe_pin_label(ctx, x0, y0, gw, gh, st->qth_sx, st->qth_sy,
                             qth_grid, lv_color_hex(0x69F0AE), true, true, placed, &n_placed, 12);
    }
    if (cur_layer != GLAYER_GRAYLINE) {
        for (int i = 0; i < n_targets && n_placed < 9; i++) {
            if (i == st->selected_idx || !targets[i].visible) continue;
            if (!targets[i].active_pulse && targets[i].kind == GLOBE_TGT_BEACON_IDLE) continue;
            draw_globe_pin_label(ctx, x0, y0, gw, gh, targets[i].scr_x, targets[i].scr_y,
                                 targets[i].call, lv_color_hex(targets[i].color), false, false,
                                 placed, &n_placed, 12);
        }
    }
    if (st->sun_vis && n_placed < 11) {
        draw_globe_pin_label(ctx, x0, y0, gw, gh, st->sun_sx, st->sun_sy,
                             "SUN", lv_color_hex(0xFFD54F), false, false, placed, &n_placed, 12);
    }

    /* Corner tactical telemetry inside globe bay */
    char buf[80];
    float clat_disp = fabsf(cam_lat) < 0.05f ? 0.0f : cam_lat;
    float clon_disp = fabsf(cam_lon) < 0.05f ? 0.0f : cam_lon;
    snprintf(buf, sizeof(buf), "CAM %.0f%c %.0f%c",
             fabsf(clat_disp), clat_disp >= 0.0f ? 'N' : 'S',
             fabsf(clon_disp), clon_disp >= 0.0f ? 'E' : 'W');
    draw_txt(ctx, &sony_14, dim, x0 + 12, y0 + 5, 160, LV_TEXT_ALIGN_LEFT, buf);

    snprintf(buf, sizeof(buf), "%s  %.1fx  %s",
             cur_style == GLOBE_STYLE_NERV ? "NERV" :
             cur_style == GLOBE_STYLE_WIRE ? "WIRE" : "CYBER",
             zoom_cur, long_path ? "LP" : "SP");
    draw_txt(ctx, &sony_14, accent, x0 + gw - 166, y0 + 5, 154, LV_TEXT_ALIGN_RIGHT, buf);

    snprintf(buf, sizeof(buf), "%.0f fps  R:%.1fms", fps_ema, render_ms_ema);
    draw_txt(ctx, &sony_14, fps_ema >= 45.0f ? lv_color_hex(0x69F0AE) : lv_color_hex(0xFFD54F),
             x0 + 12, y0 + gh - 19, 185, LV_TEXT_ALIGN_LEFT, buf);

    if (qsy_note[0] && (t_now - qsy_note_ms) < 2800) {
        draw_txt(ctx, &sony_14, lv_color_hex(0x69F0AE),
                 x0 + gw - 210, y0 + gh - 19, 198, LV_TEXT_ALIGN_RIGHT, qsy_note);
    } else {
        snprintf(buf, sizeof(buf), "SUN %.0f%c %.0f%c",
                 fabs(last_slat), last_slat >= 0.0 ? 'N' : 'S',
                 fabs(last_slon), last_slon >= 0.0 ? 'E' : 'W');
        draw_txt(ctx, &sony_14, lv_color_hex(0xFFD54F),
                 x0 + gw - 160, y0 + gh - 19, 148, LV_TEXT_ALIGN_RIGHT, buf);
    }
}

/* ---- Right Tactical Telemetry HUD Draw Callback (4 Hz + instant on input!) ---- */

static void draw_hud_cb(lv_event_t *e) {
    lv_obj_t      *obj = lv_event_get_target(e);
    lv_draw_ctx_t *ctx = lv_event_get_draw_ctx(e);
    lv_area_t      ca;
    lv_obj_get_coords(obj, &ca);

    lv_coord_t rx = ca.x1, ry = ca.y1;
    lv_coord_t rw = lv_area_get_width(&ca);
    lv_coord_t rh = lv_area_get_height(&ca);

    lv_color_t accent, border, panel_bg;
    style_colors(&accent, &border, &panel_bg);
    lv_color_t dim = lv_color_hex(0x8A9BB8);

    time_t now_utc = time(NULL);
    double slat = 0.0, slon = 0.0;
    sun_subsolar(now_utc, &slat, &slon);

    float sm_db   = meter_get_db();
    float sm_norm = clampf((sm_db + 120.0f) / 70.0f, 0.0f, 1.0f);
    char  buf[80];

    /* ---- Card 1: Station, Solar & Live Radio Telemetry (height = 74 px) ---- */
    lv_coord_t c1_h = 74;
    draw_box(ctx, rx, ry, rw, c1_h, panel_bg, LV_OPA_COVER, border, LV_OPA_COVER, 4);

    struct tm utc_tm;
    gmtime_r(&now_utc, &utc_tm);
    draw_txt(ctx, &sony_14, accent, rx + 8, ry + 3, rw - 106, LV_TEXT_ALIGN_LEFT, "3D TACTICAL GLOBE");
    snprintf(buf, sizeof(buf), "%02d:%02d:%02dZ", utc_tm.tm_hour, utc_tm.tm_min, utc_tm.tm_sec);
    draw_txt(ctx, &sony_14, lv_color_hex(0xE0F2FE), rx + rw - 96, ry + 3, 88, LV_TEXT_ALIGN_RIGHT, buf);

    double q_elev = sun_elevation(slat, slon, qth_lat, qth_lon);
    sun_light_t q_lgt = sun_light(q_elev);
    double qe_disp = fabs(q_elev) < 0.05 ? 0.0 : q_elev;
    snprintf(buf, sizeof(buf), "%s %s  %.1f%c %.1f%c",
             qth_from_gps ? "GPS" : "QTH", qth_grid,
             fabs(qth_lat), qth_lat >= 0.0 ? 'N' : 'S',
             fabs(qth_lon), qth_lon >= 0.0 ? 'E' : 'W');
    draw_txt(ctx, &sony_14, lv_color_hex(0xD8E8F8), rx + 8, ry + 20, rw - 108, LV_TEXT_ALIGN_LEFT, buf);
    snprintf(buf, sizeof(buf), "%s %+.0f°", light_word(q_lgt), qe_disp);
    draw_txt(ctx, &sony_14, light_col(q_lgt), rx + rw - 98, ry + 20, 90, LV_TEXT_ALIGN_RIGHT, buf);

    int32_t vfo_hz = cparam_i_get(cfg_fg_freq);
    snprintf(buf, sizeof(buf), "VFO %.3f MHz", (double)vfo_hz / 1e6);
    draw_txt(ctx, &sony_14, lv_color_hex(0x69F0AE), rx + 8, ry + 37, 132, LV_TEXT_ALIGN_LEFT, buf);

    lv_coord_t bx = rx + 144, by = ry + 40, bw = rw - 210, bh = 8;
    if (bw > 24) {
        draw_box(ctx, bx, by, bw, bh, lv_color_hex(0x101C2E), LV_OPA_COVER, border, LV_OPA_70, 2);
        lv_coord_t fw = (lv_coord_t)(sm_norm * (float)(bw - 2));
        if (fw > 1) {
            lv_color_t sc = sm_norm > 0.72f ? lv_color_hex(0xFF5252) :
                            sm_norm > 0.42f ? lv_color_hex(0xFFD54F) : lv_color_hex(0x00E5FF);
            draw_box(ctx, bx + 1, by + 1, fw, bh - 2, sc, LV_OPA_COVER, sc, LV_OPA_TRANSP, 1);
        }
    }
    snprintf(buf, sizeof(buf), "%.0f dB", sm_db);
    draw_txt(ctx, &sony_14, dim, rx + rw - 62, ry + 37, 54, LV_TEXT_ALIGN_RIGHT, buf);

    if (cond.have && cond.sfi > 0) {
        snprintf(buf, sizeof(buf), "SFI %d  K %d  A %d  %s", cond.sfi, cond.k, cond.a, cond.geomag);
        draw_txt(ctx, &sony_14, lv_color_hex(0xFFD54F), rx + 8, ry + 55, rw - 16, LV_TEXT_ALIGN_LEFT, buf);
    } else {
        const char *lname = cur_layer == GLAYER_BEACONS  ? "BEACONS"  :
                            cur_layer == GLAYER_QSO      ? "QSO LOG"  :
                            cur_layer == GLAYER_SPOTS    ? "DX SPOTS" :
                            cur_layer == GLAYER_GRAYLINE ? "GRAYLINE" : "ALL";
        snprintf(buf, sizeof(buf), "LAYER:%s  QSO:%d  SPOTS:%d", lname, n_cached_qsos, n_spots);
        draw_txt(ctx, &sony_14, dim, rx + 8, ry + 55, rw - 16, LV_TEXT_ALIGN_LEFT, buf);
    }

    /* ---- Card 2: Live 5-Band NCDXF/IARU Global Beacons (height = 100 px) ---- */
    lv_coord_t c2_y = ry + c1_h + 4;
    lv_coord_t c2_h = 100;
    draw_box(ctx, rx, c2_y, rw, c2_h, panel_bg, LV_OPA_COVER, border, LV_OPA_COVER, 4);

    int slot_rem = 10 - (int)((now_utc % 10 + 10) % 10);
    draw_txt(ctx, &sony_14, accent, rx + 8, c2_y + 3, 175, LV_TEXT_ALIGN_LEFT, "LIVE NCDXF BEACONS");
    snprintf(buf, sizeof(buf), "SLOT %02ds", slot_rem);
    draw_txt(ctx, &sony_14, lv_color_hex(0xFFD54F), rx + rw - 126, c2_y + 3, 66, LV_TEXT_ALIGN_RIGHT, buf);

    lv_coord_t px = rx + rw - 56, py = c2_y + 6, pw = 46, ph = 8;
    draw_box(ctx, px, py, pw, ph, lv_color_hex(0x101C2E), LV_OPA_COVER, border, LV_OPA_70, 2);
    float slot_frac = (float)(wall_ms() % 10000LL) / 10000.0f;
    lv_coord_t pfw  = (lv_coord_t)((1.0f - slot_frac) * (float)(pw - 2));
    if (pfw > 1) draw_box(ctx, px + 1, py + 1, pfw, ph - 2, lv_color_hex(0xFFD54F), LV_OPA_COVER, lv_color_hex(0xFFD54F), LV_OPA_TRANSP, 1);

    int tuned_band = beacon_band_at(vfo_hz);
    for (int b = 0; b < BEACON_BANDS; b++) {
        lv_coord_t by_row = c2_y + 20 + b * 15;
        int bi = beacon_on(b, now_utc);
        if (bi < 0 || bi >= BEACONS_N) continue;
        double blat = 0.0, blon = 0.0;
        qth_str_to_pos(beacons[bi].grid, &blat, &blon);
        double dist_km = qth_pos_dist(qth_lat, qth_lon, blat, blon);
        double brg_deg = map_geo_bearing(qth_lat, qth_lon, blat, blon);
        const beacon_heard_t *bh_info = beacons_heard(bi, b);
        bool is_tuned = (b == tuned_band);

        if (is_tuned) {
            draw_box(ctx, rx + 4, by_row - 1, rw - 8, 15, lv_color_hex(0x143248), LV_OPA_80,
                     lv_color_hex(beacon_band_color(b)), LV_OPA_60, 2);
        }

        draw_txt(ctx, &sony_14, lv_color_hex(beacon_band_color(b)),
                 rx + 8, by_row, 34, LV_TEXT_ALIGN_LEFT, beacon_band_name[b]);
        draw_txt(ctx, &sony_14, is_tuned ? lv_color_hex(0xFFFFFF) : lv_color_hex(0xE0F2FE),
                 rx + 42, by_row, 62, LV_TEXT_ALIGN_LEFT, beacons[bi].call);

        if (bh_info && bh_info->heard) {
            snprintf(buf, sizeof(buf), "+%ddB", bh_info->snr);
            draw_txt(ctx, &sony_14, lv_color_hex(0x69F0AE), rx + 106, by_row, 52, LV_TEXT_ALIGN_LEFT, buf);
        } else {
            char city[20];
            short_place(beacons[bi].where, city, sizeof(city));
            draw_txt(ctx, &sony_14, dim, rx + 106, by_row, 102, LV_TEXT_ALIGN_LEFT, city);
        }

        snprintf(buf, sizeof(buf), "%03.0f° %5.0fkm", brg_deg, dist_km);
        draw_txt(ctx, &sony_14, is_tuned ? lv_color_hex(0xFFD54F) : lv_color_hex(0xB8CBE0),
                 rx + rw - 114, by_row, 106, LV_TEXT_ALIGN_RIGHT, buf);
    }

    /* ---- Card 3: Selected Target Dossier (fills remaining height with zero overlap!) ---- */
    lv_coord_t c3_y = c2_y + c2_h + 4;
    lv_coord_t c3_h = (ry + rh) - c3_y;
    draw_box(ctx, rx, c3_y, rw, c3_h, panel_bg, LV_OPA_COVER, border, LV_OPA_COVER, 4);

    if (n_targets > 0 && sel_idx >= 0 && sel_idx < n_targets && cur_layer != GLAYER_GRAYLINE) {
        const globe_target_t *t = &targets[sel_idx];
        const char *ktag = t->kind == GLOBE_TGT_BEACON_LIVE ? "LIVE BCN" :
                           t->kind == GLOBE_TGT_BEACON_IDLE ? "BEACON"   :
                           t->kind == GLOBE_TGT_REF         ? "HF REF"   :
                           t->kind == GLOBE_TGT_QSO         ? "QSO LOG"  : "DX SPOT";

        snprintf(buf, sizeof(buf), "TARGET: %s", t->call);
        draw_txt(ctx, &sony_14, lv_color_hex(t->color), rx + 8, c3_y + 3, rw - 94, LV_TEXT_ALIGN_LEFT, buf);
        draw_txt(ctx, &sony_14, accent, rx + rw - 86, c3_y + 3, 78, LV_TEXT_ALIGN_RIGHT, ktag);

        double sp_km   = qth_pos_dist(qth_lat, qth_lon, t->lat_deg, t->lon_deg);
        double lp_km   = 40075.0 - sp_km;
        double sp_brg  = map_geo_bearing(qth_lat, qth_lon, t->lat_deg, t->lon_deg);
        double lp_brg  = fmod(sp_brg + 180.0, 360.0);
        double path_km = long_path ? lp_km : sp_km;

        double mlat = 0.0, mlon = 0.0;
        globe_gc_point(qth_lat, qth_lon, t->lat_deg, t->lon_deg, 0.5, long_path, &mlat, &mlon);
        sun_light_t m_lgt = sun_light(sun_elevation(slat, slon, mlat, mlon));
        sun_light_t t_lgt = sun_light(sun_elevation(slat, slon, t->lat_deg, t->lon_deg));

        /* Dynamic row spacing that strictly respects footer margin (never collides!) */
        bool       show_foot = (c3_h >= 106);
        lv_coord_t body_y    = c3_y + 20;
        lv_coord_t foot_y    = c3_y + c3_h - 16;
        lv_coord_t body_h    = (show_foot ? foot_y : (c3_y + c3_h - 3)) - body_y;
        lv_coord_t step      = body_h / 4;
        if (step > 20) step = 20;
        if (step < 15) step = 15;

        draw_txt(ctx, &sony_14, dim, rx + 8, body_y, 44, LV_TEXT_ALIGN_LEFT, "Loc");
        draw_txt(ctx, &sony_14, lv_color_hex(0xE0F2FE), rx + 52, body_y, rw - 60, LV_TEXT_ALIGN_RIGHT, t->detail);

        draw_txt(ctx, &sony_14, dim, rx + 8, body_y + step, 62, LV_TEXT_ALIGN_LEFT, "Azimuth");
        snprintf(buf, sizeof(buf), "SP %03.0f° | LP %03.0f°", sp_brg, lp_brg);
        draw_txt(ctx, &sony_14, lv_color_hex(0xFFD54F), rx + 70, body_y + step, rw - 78, LV_TEXT_ALIGN_RIGHT, buf);

        draw_txt(ctx, &sony_14, dim, rx + 8, body_y + step * 2, 50, LV_TEXT_ALIGN_LEFT, long_path ? "LP km" : "Range");
        snprintf(buf, sizeof(buf), "%.0f km (%s)", path_km, hop_estimate(path_km));
        draw_txt(ctx, &sony_14, lv_color_hex(0x69F0AE), rx + 58, body_y + step * 2, rw - 66, LV_TEXT_ALIGN_RIGHT, buf);

        draw_txt(ctx, &sony_14, dim, rx + 8, body_y + step * 3, 46, LV_TEXT_ALIGN_LEFT, "Path");
        if (t->freq_hz > 0) {
            snprintf(buf, sizeof(buf), "%s>%s  %.3f MHz",
                     light_word(m_lgt), light_word(t_lgt), (double)t->freq_hz / 1e6);
        } else {
            snprintf(buf, sizeof(buf), "%s > %s > %s",
                     light_word(q_lgt), light_word(m_lgt), light_word(t_lgt));
        }
        draw_txt(ctx, &sony_14, light_col(m_lgt), rx + 54, body_y + step * 3, rw - 62, LV_TEXT_ALIGN_RIGHT, buf);

        if (show_foot && (body_y + step * 3 + 16) <= foot_y) {
            draw_txt(ctx, &sony_14, dim, rx + 8, foot_y, rw - 16, LV_TEXT_ALIGN_LEFT,
                     "VFO:Spin  MFK:Target  Hold-F4:LP/SP");
        }
    } else {
        draw_txt(ctx, &sony_14, accent, rx + 8, c3_y + 4, rw - 16, LV_TEXT_ALIGN_LEFT, "GRAYLINE SOLAR MODE");
        snprintf(buf, sizeof(buf), "Subsolar: %.1f%c  %.1f%c",
                 fabs(slat), slat >= 0.0 ? 'N' : 'S', fabs(slon), slon >= 0.0 ? 'E' : 'W');
        draw_txt(ctx, &sony_14, lv_color_hex(0xFFD54F), rx + 8, c3_y + 24, rw - 16, LV_TEXT_ALIGN_LEFT, buf);
        snprintf(buf, sizeof(buf), "Antipode: %.1f%c  %.1f%c",
                 fabs(qth_lat), qth_lat >= 0.0 ? 'S' : 'N',
                 fabs(wrap_lon((float)qth_lon + 180.0f)), wrap_lon((float)qth_lon + 180.0f) >= 0.0f ? 'E' : 'W');
        draw_txt(ctx, &sony_14, dim, rx + 8, c3_y + 43, rw - 16, LV_TEXT_ALIGN_LEFT, buf);
        if (c3_h >= 82) {
            draw_txt(ctx, &sony_14, lv_color_hex(0x69F0AE), rx + 8, c3_y + 62, rw - 16, LV_TEXT_ALIGN_LEFT,
                     "Golden band = D-layer twilight");
        }
    }
}

/* ---- 60 Hz Animation & Camera Physics Tick ---- */

static void anim_cb(lv_timer_t *t) {
    (void)t;
    if (!globe_obj) return;

    int64_t now = mono_ms();
    float dt = (last_frame_ms > 0) ? (float)(now - last_frame_ms) * 0.001f : 0.0167f;
    if (dt < 0.004f) dt = 0.004f;
    if (dt > 0.150f) dt = 0.150f;
    last_frame_ms = now;

    float inst_fps = 1.0f / dt;
    if (inst_fps > 65.0f) inst_fps = 65.0f;
    fps_ema = fps_ema * 0.88f + inst_fps * 0.12f;

    int tuned_b = beacon_band_at(cparam_i_get(cfg_fg_freq));
    if (tuned_b >= 0) {
        beacons_sample(wall_ms(), tuned_b, meter_get_db());
    }

    time_t now_utc = time(NULL);
    int bcn_slot   = (int)((now_utc % BEACON_ROUND_S + BEACON_ROUND_S) % BEACON_ROUND_S) / 10;
    bool hud_dirty = false;
    if (bcn_slot != last_bcn_slot || (now - last_data_ms) > 2000) {
        last_bcn_slot = bcn_slot;
        last_data_ms  = now;
        refresh_qth();
        conditions_get(&cond);
        rebuild_targets(now_utc);
        hud_dirty = true;
    }

    float z_goal = ZOOM_STEPS[zoom_idx % 3];
    zoom_cur += (z_goal - zoom_cur) * clampf(dt * 8.0f, 0.0f, 1.0f);
    if (fabsf(zoom_cur - z_goal) < 0.003f) zoom_cur = z_goal;

    float goal_lat = cam_lat, goal_lon = cam_lon;
    bool  slew = false;

    if (cur_cam == GCAM_AUTO) {
        cam_lon = wrap_lon(cam_lon + 11.0f * dt);
        float tilt_goal = clampf((float)qth_lat * 0.55f, -35.0f, 35.0f);
        cam_lat += (tilt_goal - cam_lat) * clampf(dt * 2.5f, 0.0f, 1.0f);
    } else if (cur_cam == GCAM_QTH) {
        goal_lat = clampf((float)qth_lat, -70.0f, 70.0f);
        goal_lon = (float)qth_lon;
        slew     = true;
    } else if (cur_cam == GCAM_TARGET && n_targets > 0 && sel_idx >= 0 && sel_idx < n_targets) {
        double mlat = 0.0, mlon = 0.0;
        globe_gc_point(qth_lat, qth_lon, targets[sel_idx].lat_deg, targets[sel_idx].lon_deg,
                       0.45, long_path, &mlat, &mlon);
        goal_lat = clampf((float)mlat, -68.0f, 68.0f);
        goal_lon = (float)mlon;
        slew     = true;
    } else if (cur_cam == GCAM_SUN) {
        double slat = 0.0, slon = 0.0;
        sun_subsolar(now_utc, &slat, &slon);
        goal_lat = clampf((float)slat * 0.6f, -45.0f, 45.0f);
        goal_lon = wrap_lon((float)slon + 82.0f);
        slew     = true;
    } else {
        cam_lon     = wrap_lon(cam_lon + cam_vel_lon * dt);
        cam_vel_lon *= expf(-5.5f * dt);
        if (fabsf(cam_vel_lon) < 0.1f) cam_vel_lon = 0.0f;
    }

    if (slew) {
        float dlon = wrap_lon(goal_lon - cam_lon);
        float k    = clampf(dt * 5.0f, 0.0f, 1.0f);
        cam_lon    = wrap_lon(cam_lon + dlon * k);
        cam_lat   += (goal_lat - cam_lat) * k;
    }

    /* Render 3D Earth ONCE per frame here (outside LVGL's 64-line strip callback!) */
    sun_subsolar(now_utc, &last_slat, &last_slon);
    float sm_norm = clampf((meter_get_db() + 120.0f) / 70.0f, 0.0f, 1.0f);
    memset(&last_st, 0, sizeof(last_st));
    last_st.w            = cur_gw;
    last_st.h            = cur_gh;
    last_st.cam_lat_deg  = cam_lat;
    last_st.cam_lon_deg  = cam_lon;
    last_st.zoom         = zoom_cur;
    last_st.style        = cur_style;
    last_st.long_path    = long_path;
    last_st.show_arcs    = (cur_layer != GLAYER_GRAYLINE);
    last_st.show_grid    = show_grid;
    last_st.qth_lat_deg  = qth_lat;
    last_st.qth_lon_deg  = qth_lon;
    last_st.sun_lat_deg  = last_slat;
    last_st.sun_lon_deg  = last_slon;
    last_st.phase_s      = (float)(now - t0_ms) * 0.001f;
    last_st.smeter_norm  = sm_norm;
    last_st.selected_idx = (n_targets > 0 && cur_layer != GLAYER_GRAYLINE) ? sel_idx : -1;

    int64_t r0 = mono_ms();
    globe_engine_render(globe_fb, &last_st, targets, n_targets);
    int64_t r1 = mono_ms();
    render_ms_ema = render_ms_ema * 0.88f + (float)(r1 - r0) * 0.12f;
    have_fb = true;

    /* Always invalidate the 3D globe at 60 Hz; throttle the right text HUD to 4 Hz! */
    lv_obj_invalidate(globe_obj);
    if (hud_obj && (hud_dirty || (now - last_hud_ms) >= 250)) {
        last_hud_ms = now;
        lv_obj_invalidate(hud_obj);
    }
}

/* ---- Input & Soft-Button Handlers ---- */

static void invalidate_all(void) {
    if (globe_obj) lv_obj_invalidate(globe_obj);
    if (hud_obj)   lv_obj_invalidate(hud_obj);
}

static void cycle_target(int dir) {
    if (n_targets <= 0) return;
    sel_idx = (sel_idx + dir + n_targets) % n_targets;
    if (cur_cam == GCAM_AUTO || cur_cam == GCAM_FREE) {
        cur_cam = GCAM_TARGET;
        buttons_refresh(&btn_cam);
    }
    invalidate_all();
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
        cycle_target(-1);
    } else if (key == LV_KEY_RIGHT || key == LV_KEY_DOWN) {
        cycle_target(1);
    } else if (key == LV_KEY_ENTER) {
        cur_cam = (cur_cam == GCAM_AUTO) ? GCAM_QTH : GCAM_AUTO;
        buttons_refresh(&btn_cam);
        invalidate_all();
    }
}

static void pressed_cb(lv_event_t *e) {
    (void)e;
    cur_cam = (cur_cam == GCAM_AUTO) ? GCAM_QTH : GCAM_AUTO;
    buttons_refresh(&btn_cam);
    invalidate_all();
}

static void rotary_cb(int32_t steps) {
    if (cur_cam != GCAM_FREE) {
        cur_cam = GCAM_FREE;
        buttons_refresh(&btn_cam);
    }
    cam_lon     = wrap_lon(cam_lon + (float)steps * 6.0f);
    cam_vel_lon = clampf(cam_vel_lon + (float)steps * 26.0f, -180.0f, 180.0f);
}

static const char *cam_label(void) {
    switch (cur_cam) {
        case GCAM_AUTO:   return "Cam:\nAuto";
        case GCAM_QTH:    return "Cam:\nQTH";
        case GCAM_TARGET: return "Cam:\nTarget";
        case GCAM_SUN:    return "Cam:\nGrayline";
        default:          return "Cam:\nFree";
    }
}

static const char *layer_label(void) {
    switch (cur_layer) {
        case GLAYER_ALL:      return "Layer:\nAll";
        case GLAYER_BEACONS:  return "Layer:\nBeacons";
        case GLAYER_QSO:      return "Layer:\nQSO Log";
        case GLAYER_SPOTS:    return "Layer:\nSpots";
        default:              return "Layer:\nGrayline";
    }
}

static const char *style_label(void) {
    switch (cur_style) {
        case GLOBE_STYLE_CYBER: return "Style:\nCyber";
        case GLOBE_STYLE_NERV:  return "Style:\nNERV";
        default:                return "Style:\nWire";
    }
}

static const char *zoom_label(void) {
    static char s[24];
    snprintf(s, sizeof(s), "Zoom:\n%.1fx %s", ZOOM_STEPS[zoom_idx % 3], long_path ? "LP" : "SP");
    return s;
}

static const char *qsy_label(void) {
    return show_grid ? "QSY\nTarget" : "QSY\n(NoGrid)";
}

static void cam_cb(button_data_t *b) {
    (void)b;
    cur_cam = (globe_cam_t)((cur_cam + 1) % GCAM_COUNT);
    cam_vel_lon = 0.0f;
    buttons_refresh(&btn_cam);
    invalidate_all();
}

static void layer_cb(button_data_t *b) {
    (void)b;
    cur_layer = (globe_layer_t)((cur_layer + 1) % GLAYER_COUNT);
    sel_idx   = 0;
    rebuild_targets(time(NULL));
    buttons_refresh(&btn_layer);
    invalidate_all();
}

static void style_cb(button_data_t *b) {
    (void)b;
    cur_style = (globe_style_t)((cur_style + 1) % GLOBE_STYLE_COUNT);
    buttons_refresh(&btn_shader);
    invalidate_all();
}

static void zoom_cb(button_data_t *b) {
    (void)b;
    zoom_idx = (zoom_idx + 1) % 3;
    buttons_refresh(&btn_zoom);
    invalidate_all();
}

static void zoom_hold_cb(button_data_t *b) {
    (void)b;
    long_path = !long_path;
    buttons_refresh(&btn_zoom);
    invalidate_all();
}

static void qsy_cb(button_data_t *b) {
    (void)b;
    if (n_targets <= 0 || sel_idx < 0 || sel_idx >= n_targets) return;
    const globe_target_t *t = &targets[sel_idx];
    if (t->freq_hz > 0) {
        main_screen_set_freq(t->freq_hz);
        if (t->kind == GLOBE_TGT_BEACON_LIVE || t->kind == GLOBE_TGT_BEACON_IDLE) {
            cparam_i_set(cfg_cur_mode, radio_mode_cw);
        } else if (t->kind == GLOBE_TGT_REF) {
            cparam_i_set(cfg_cur_mode, radio_mode_am);
        }
        snprintf(qsy_note, sizeof(qsy_note), "QSY %s %.3f MHz", t->call, (double)t->freq_hz / 1e6);
        qsy_note_ms = mono_ms();
    } else {
        snprintf(qsy_note, sizeof(qsy_note), "%s: no freq", t->call);
        qsy_note_ms = mono_ms();
    }
    invalidate_all();
}

static void qsy_hold_cb(button_data_t *b) {
    (void)b;
    show_grid = !show_grid;
    buttons_refresh(&btn_qsy);
    invalidate_all();
}

/* ---- Dialog Lifecycle ---- */

static void open_cb(lv_obj_t *parent) {
    globe_engine_init();

    /* Match the radio's active theme automatically & sync F3 button text */
    if (strcasecmp(theme_shape.name, "NERV") == 0 || strcasecmp(theme_shape.name, "Night") == 0) {
        cur_style = GLOBE_STYLE_NERV;
    }

    dialog.obj = dialog_init(parent);
    buttons_refresh(&btn_shader);

    refresh_qth();
    conditions_get(&cond);

    n_cached_qsos = 0;
    qso_log_each_call(qso_collect_cb, NULL);

    cam_lat       = clampf((float)qth_lat * 0.6f, -35.0f, 35.0f);
    cam_lon       = (float)qth_lon;
    cam_vel_lon   = 0.0f;
    zoom_cur      = ZOOM_STEPS[zoom_idx % 3];
    t0_ms         = mono_ms();
    last_frame_ms = t0_ms;
    last_hud_ms   = 0;
    last_data_ms  = t0_ms;
    last_bcn_slot = -1;
    fps_ema       = 60.0f;
    qsy_note[0]   = '\0';

    rebuild_targets(time(NULL));

    lv_coord_t inner_w = DIALOG_W - 16;
    lv_coord_t inner_h = DIALOG_H - 12;
    lv_coord_t gw      = 448;
    if (gw > GLOBE_MAX_W) gw = GLOBE_MAX_W;
    if (gw > inner_w - 316) gw = inner_w - 316;
    lv_coord_t gap = 8;
    lv_coord_t rw  = inner_w - gw - gap;
    cur_gw  = gw;
    cur_gh  = inner_h > GLOBE_MAX_H ? GLOBE_MAX_H : inner_h;
    have_fb = false;

    /* Separate sibling objects: globe_obj invalidates at 60 Hz; hud_obj only at 4 Hz! */
    globe_obj = lv_obj_create(dialog.obj);
    lv_obj_remove_style_all(globe_obj);
    lv_obj_set_pos(globe_obj, 8, 6);
    lv_obj_set_size(globe_obj, gw, inner_h);
    lv_obj_set_style_bg_opa(globe_obj, LV_OPA_TRANSP, 0);
    lv_obj_add_event_cb(globe_obj, draw_globe_cb, LV_EVENT_DRAW_MAIN_END, NULL);
    lv_obj_add_event_cb(globe_obj, key_cb, LV_EVENT_KEY, NULL);
    lv_obj_add_event_cb(globe_obj, pressed_cb, LV_EVENT_PRESSED, NULL);

    hud_obj = lv_obj_create(dialog.obj);
    lv_obj_remove_style_all(hud_obj);
    lv_obj_set_pos(hud_obj, 8 + gw + gap, 6);
    lv_obj_set_size(hud_obj, rw, inner_h);
    lv_obj_set_style_bg_opa(hud_obj, LV_OPA_TRANSP, 0);
    lv_obj_add_event_cb(hud_obj, draw_hud_cb, LV_EVENT_DRAW_MAIN_END, NULL);

    lv_group_add_obj(keyboard_group, globe_obj);
    lv_group_focus_obj(globe_obj);
    lv_group_set_editing(keyboard_group, true);

    anim_tmr = lv_timer_create(anim_cb, 16, NULL);
}

static void close_cb(void) {
    if (anim_tmr) {
        lv_timer_del(anim_tmr);
        anim_tmr = NULL;
    }
    globe_engine_free_lut();
    globe_obj = NULL;
    hud_obj   = NULL;
}
