/*
 *  SPDX-License-Identifier: LGPL-2.1-or-later
 *
 *  OpenX6X00 Turbo - 60 Hz 3D Tactical Globe Engine
 *
 *  Pure-C, zero-LVGL orthographic 3D Earth renderer designed for Cortex-A7 NEON:
 *    - Pre-rasterized 720x360 land mask from Natural Earth 110m (world_map.h)
 *    - Precomputed sphere normal LUT (zero sqrtf per pixel at 60 Hz)
 *    - Live UTC solar terminator (golden grayline) + day/night land & ocean shading
 *    - 3D vector coastlines, 30 deg graticule, glowing Equator & Fresnel atmosphere rim
 *    - Elevated 3D great-circle RF skip arcs (short-path & long-path) with animated pulses
 *    - 3 shader themes: CYBER (tactical cyan/emerald), NERV (stealth crimson/amber), WIRE (holographic green)
 */

#pragma once

#include <stdbool.h>
#include <stdint.h>
#include <time.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GLOBE_MAX_TARGETS 64

typedef enum {
    GLOBE_STYLE_CYBER = 0,   /* Tactical deep navy, emerald land, electric cyan coasts, gold grayline */
    GLOBE_STYLE_NERV,        /* Stealth obsidian, crimson-charcoal land, blazing amber/red HUD */
    GLOBE_STYLE_WIRE,        /* Pure holographic neon-green 3D wireframe + vector coasts */
    GLOBE_STYLE_COUNT,
} globe_style_t;

typedef enum {
    GLOBE_TGT_QTH = 0,
    GLOBE_TGT_BEACON_LIVE,   /* NCDXF beacon TX right now in this 10s slot */
    GLOBE_TGT_BEACON_IDLE,   /* Other NCDXF beacon */
    GLOBE_TGT_REF,           /* Strategic HF reference station (WWV, WWVH, CHU, etc.) */
    GLOBE_TGT_QSO,           /* Logged QSO from qso_log.db */
    GLOBE_TGT_SPOT,          /* DX cluster spot */
} globe_tgt_kind_t;

typedef struct {
    double           lat_deg;
    double           lon_deg;
    float            ux, uy, uz;      /* precomputed unit sphere vector */
    char             call[16];
    char             detail[36];      /* country / location / band */
    int32_t          freq_hz;         /* 0 if not tunable */
    int8_t           snr_db;          /* INT8_MIN if unknown */
    uint8_t          band_idx;        /* 0..4 for NCDXF band, or 255 */
    globe_tgt_kind_t kind;
    uint32_t         color;           /* 0x00RRGGBB */
    bool             draw_arc;
    bool             active_pulse;    /* high-priority pulsing pin & fast packet */
    /* Screen projection output (updated every render frame for label overlay) */
    int16_t          scr_x;
    int16_t          scr_y;
    float            scr_z;           /* > 0 = front hemisphere visible */
    bool             visible;
} globe_target_t;

typedef struct {
    int            w;
    int            h;
    float          cam_lat_deg;       /* camera sub-point latitude (-80..+80) */
    float          cam_lon_deg;       /* camera sub-point longitude (-180..+180) */
    float          zoom;              /* 1.0 .. 2.0 */
    globe_style_t  style;
    bool           long_path;         /* draw long-path arcs instead of short-path */
    bool           show_arcs;
    bool           show_grid;
    double         qth_lat_deg;
    double         qth_lon_deg;
    double         sun_lat_deg;
    double         sun_lon_deg;
    float          phase_s;           /* monotonic animation time in seconds */
    float          smeter_norm;       /* 0..1 live S-meter activity for QTH F2 halo pulse */
    int            selected_idx;      /* index into targets[] (-1 = none) */
    /* Projected QTH & Sun screen coords (output) */
    int16_t        qth_sx, qth_sy;
    bool           qth_vis;
    int16_t        sun_sx, sun_sy;
    bool           sun_vis;
    float          sphere_r;
} globe_state_t;

/* Initialize land mask, starfield, and precomputed 3D coastline vectors (idempotent, ~3 ms once) */
void globe_engine_init(void);

/* Free cached sphere LUT (optional, e.g., on close) */
void globe_engine_free_lut(void);

/* Convert lat/lon degrees to unit sphere vector (Y=North, Z=0°lon, X=90°E) */
void globe_ll_to_xyz(double lat_deg, double lon_deg, float *x, float *y, float *z);

/* Great-circle midpoint lat/lon (fraction f in 0..1; long_path flips direction) */
void globe_gc_point(double lat1, double lon1, double lat2, double lon2,
                    double f, bool long_path, double *out_lat, double *out_lon);

/* Render one complete 3D globe frame into ARGB8888 buffer (0xFFRRGGBB, w*h uint32_t pixels).
 * Updates visible/scr_x/scr_y/scr_z on targets[] and qth_vis/sun_vis on st. */
void globe_engine_render(uint32_t *fb, globe_state_t *st,
                         globe_target_t *targets, int n_targets);

#ifdef __cplusplus
}
#endif
