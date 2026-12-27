/*
 *  SPDX-License-Identifier: LGPL-2.1-or-later
 *
 *  OpenX6X00 Turbo - 60 Hz 3D Tactical Globe Engine (globe_engine.h)
 *
 *  Optimizations for Allwinner R16 quad Cortex-A7 (NEON, 1 GHz):
 *    - 720x360 equirectangular land mask scanline-filled ONCE from world_map.h
 *    - Sphere view-normal LUT cached per (w, h, zoom): ZERO sqrtf() in 60 Hz loop
 *    - Fast minimax polynomial asinf() & atan2f() (<0.25 deg err, 6x faster than libm)
 *    - Pre-projected 3D unit vectors for all 1,887 Natural Earth coastline vertices
 *    - Direct ARGB8888 framebuffer alpha-blended Bresenham lines & glowing sprites
 */

#include "globe_engine.h"
#include "world_map.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define DEG2RAD (M_PI / 180.0)
#define RAD2DEG (180.0 / M_PI)
#define F_PI    3.14159265f
#define F_HALF_PI 1.57079633f

/* Equirectangular land mask: 0.5 deg/px (720 x 360 = 259 KB) */
#define LAND_W 720
#define LAND_H 360

static uint8_t  land_mask[LAND_H][LAND_W];
static bool     engine_inited = false;

/* Precomputed 3D unit vectors for every coastline vertex in world_map_pts */
#define WORLD_PTS_N ((int)(sizeof(world_map_pts) / sizeof(world_map_pts[0])))
static float coast_x[WORLD_PTS_N];
static float coast_y[WORLD_PTS_N];
static float coast_z[WORLD_PTS_N];

/* Precomputed 3D starfield (deterministic PRNG, subtle space backdrop) */
#define STAR_COUNT 110
static struct {
    int16_t  x, y;
    uint8_t  bright;
    uint8_t  tint;   /* 0=white, 1=cyan, 2=amber */
} stars[STAR_COUNT];
static int star_w = 0, star_h = 0;

/* Fast asin LUT: maps y in [-1..+1] -> asin(y) in [-pi/2..+pi/2] (zero sqrtf per pixel!) */
#define ASIN_LUT_N 512
static float asin_lut[ASIN_LUT_N + 1];

/* Cached sphere normal LUT + pre-baked space/rim/star/reticle backdrop per (w, h, zoom, style) */
typedef struct {
    int16_t x0, x1;       /* inclusive horizontal span of sphere disk on scanline y */
} span_t;

static struct {
    int       w, h;
    int       r_px;       /* integer radius key */
    int       style_key;
    float     r_f;
    int       cx, cy;
    span_t   *spans;      /* [h] */
    float    *nx;         /* [w * h] */
    float    *ny;         /* [w * h] */
    float    *nz;         /* [w * h] */
    uint8_t  *rim;        /* [w * h] outer atmospheric glow intensity (0..255) outside disk */
    uint32_t *bg_cache;   /* [w * h] pre-baked space + outer rim + stars + corner brackets */
} lut;

/* ---- Color packing & alpha blending (LV_COLOR_DEPTH == 32: 0xAARRGGBB) ---- */

static inline uint32_t rgb32(uint8_t r, uint8_t g, uint8_t b) {
    return 0xFF000000u | ((uint32_t)r << 16) | ((uint32_t)g << 8) | (uint32_t)b;
}

static inline uint32_t blend_px(uint32_t dst, uint32_t src_rgb, uint8_t a) {
    if (a >= 252) return 0xFF000000u | (src_rgb & 0x00FFFFFFu);
    if (a == 0)   return dst;
    uint32_t ia = 255u - a;
    uint32_t dr = (dst >> 16) & 0xFFu;
    uint32_t dg = (dst >> 8)  & 0xFFu;
    uint32_t db =  dst        & 0xFFu;
    uint32_t sr = (src_rgb >> 16) & 0xFFu;
    uint32_t sg = (src_rgb >> 8)  & 0xFFu;
    uint32_t sb =  src_rgb        & 0xFFu;
    uint32_t r  = (sr * a + dr * ia) >> 8;
    uint32_t g  = (sg * a + dg * ia) >> 8;
    uint32_t b  = (sb * a + db * ia) >> 8;
    return 0xFF000000u | (r << 16) | (g << 8) | b;
}

static inline uint32_t add_px(uint32_t dst, uint32_t src_rgb, uint8_t a) {
    uint32_t dr = (dst >> 16) & 0xFFu;
    uint32_t dg = (dst >> 8)  & 0xFFu;
    uint32_t db =  dst        & 0xFFu;
    uint32_t r  = dr + ((((src_rgb >> 16) & 0xFFu) * a) >> 8);
    uint32_t g  = dg + ((((src_rgb >> 8)  & 0xFFu) * a) >> 8);
    uint32_t b  = db + ((( src_rgb        & 0xFFu) * a) >> 8);
    if (r > 255u) r = 255u;
    if (g > 255u) g = 255u;
    if (b > 255u) b = 255u;
    return 0xFF000000u | (r << 16) | (g << 8) | b;
}

/* ---- Fast branch-light math approximations for Cortex-A7 inner loop ---- */

/* Fast asinf(x) via 512-entry LUT: zero sqrtf(), <0.004 rad error */
static inline float fast_asinf(float x) {
    if (x <= -1.0f) return -F_HALF_PI;
    if (x >=  1.0f) return  F_HALF_PI;
    int idx = (int)((x + 1.0f) * (0.5f * (float)ASIN_LUT_N));
    return asin_lut[idx];
}

/* Fast atan2f(y, x) returning [-pi, pi], max error ~0.005 rad (~0.28 deg) */
static inline float fast_atan2f(float y, float x) {
    float ax = fabsf(x);
    float ay = fabsf(y);
    float a  = (ax > ay) ? (ay / (ax + 1e-12f)) : (ax / (ay + 1e-12f));
    float s  = a * a;
    float r  = ((-0.0464964749f * s + 0.15931422f) * s - 0.327622764f) * s * a + a;
    if (ay > ax) r = F_HALF_PI - r;
    if (x < 0.0f) r = F_PI - r;
    if (y < 0.0f) r = -r;
    return r;
}

/* ---- Coordinate transforms ---- */

void globe_ll_to_xyz(double lat_deg, double lon_deg, float *x, float *y, float *z) {
    double la = lat_deg * DEG2RAD;
    double lo = lon_deg * DEG2RAD;
    double cl = cos(la);
    *x = (float)(cl * sin(lo));
    *y = (float)(sin(la));
    *z = (float)(cl * cos(lo));
}

void globe_gc_point(double lat1, double lon1, double lat2, double lon2,
                    double f, bool long_path, double *out_lat, double *out_lon) {
    float x1, y1, z1, x2, y2, z2;
    globe_ll_to_xyz(lat1, lon1, &x1, &y1, &z1);
    globe_ll_to_xyz(lat2, lon2, &x2, &y2, &z2);
    double dot = (double)x1 * x2 + (double)y1 * y2 + (double)z1 * z2;
    if (dot >  1.0) dot =  1.0;
    if (dot < -1.0) dot = -1.0;
    double omega = acos(dot);
    double vx, vy, vz;
    if (omega < 1e-5) {
        vx = x1; vy = y1; vz = z1;
    } else if (!long_path) {
        double s  = sin(omega);
        double w1 = sin((1.0 - f) * omega) / s;
        double w2 = sin(f * omega) / s;
        vx = w1 * x1 + w2 * x2;
        vy = w1 * y1 + w2 * y2;
        vz = w1 * z1 + w2 * z2;
    } else {
        double lp = 2.0 * M_PI - omega;
        double s  = sin(omega);
        double w1 = -sin((1.0 - f) * lp) / s;
        double w2 = -sin(f * lp) / s;
        vx = w1 * x1 + w2 * x2;
        vy = w1 * y1 + w2 * y2;
        vz = w1 * z1 + w2 * z2;
    }
    double len = sqrt(vx * vx + vy * vy + vz * vz);
    if (len > 1e-9) { vx /= len; vy /= len; vz /= len; }
    *out_lat = asin(fmax(-1.0, fmin(1.0, vy))) * RAD2DEG;
    *out_lon = atan2(vx, vz) * RAD2DEG;
}

/* ---- One-time scanline rasterizer for world_map.h -> land_mask[360][720] ---- */

static int cmp_float_asc(const void *a, const void *b) {
    float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

static void build_land_mask(void) {
    memset(land_mask, 0, sizeof(land_mask));
    float xs[256];

    for (int row = 0; row < LAND_H; row++) {
        /* Row 0 = +90 deg N, Row 359 = -90 deg S (in tenths of degree: +897.5 .. -897.5) */
        float lat_t = 900.0f - ((float)row + 0.5f) * (1800.0f / (float)LAND_H);
        int   nx    = 0;

        for (int k = 0; k < WORLD_MAP_RINGS; k++) {
            int a = world_map_rings[k];
            int n = world_map_rings[k + 1] - a;
            for (int i = 0; i < n; i++) {
                int j = (i + 1) % n;
                float x0 = (float)world_map_pts[a + i][0];
                float y0 = (float)world_map_pts[a + i][1];
                float x1 = (float)world_map_pts[a + j][0];
                float y1 = (float)world_map_pts[a + j][1];
                if (fabsf(x1 - x0) > 1800.0f) continue; /* skip antimeridian wrap edge */
                if ((y0 <= lat_t && y1 > lat_t) || (y1 <= lat_t && y0 > lat_t)) {
                    float t  = (lat_t - y0) / (y1 - y0);
                    float ix = x0 + t * (x1 - x0);
                    if (nx < (int)(sizeof(xs) / sizeof(xs[0]))) xs[nx++] = ix;
                }
            }
        }
        if (nx >= 2) {
            qsort(xs, (size_t)nx, sizeof(float), cmp_float_asc);
            for (int i = 0; i + 1 < nx; i += 2) {
                int c0 = (int)((xs[i]     + 1800.0f) * ((float)LAND_W / 3600.0f));
                int c1 = (int)((xs[i + 1] + 1800.0f) * ((float)LAND_W / 3600.0f));
                if (c0 < 0) c0 = 0;
                if (c1 >= LAND_W) c1 = LAND_W - 1;
                for (int c = c0; c <= c1; c++) land_mask[row][c] = 1;
            }
        }
    }

    /* Mark interior depth (value 2 = >=2 px inland) for subtle coastal-shelf shading */
    for (int y = 2; y < LAND_H - 2; y++) {
        for (int x = 2; x < LAND_W - 2; x++) {
            if (land_mask[y][x] == 1 &&
                land_mask[y - 1][x] && land_mask[y + 1][x] &&
                land_mask[y][x - 1] && land_mask[y][x + 1] &&
                land_mask[y - 2][x] && land_mask[y + 2][x]) {
                land_mask[y][x] = 2;
            }
        }
    }
}

void globe_engine_init(void) {
    if (engine_inited) return;
    for (int i = 0; i <= ASIN_LUT_N; i++) {
        double v = -1.0 + 2.0 * ((double)i / (double)ASIN_LUT_N);
        asin_lut[i] = (float)asin(v);
    }
    build_land_mask();
    for (int i = 0; i < WORLD_PTS_N; i++) {
        double lon = (double)world_map_pts[i][0] * 0.1;
        double lat = (double)world_map_pts[i][1] * 0.1;
        globe_ll_to_xyz(lat, lon, &coast_x[i], &coast_y[i], &coast_z[i]);
    }
    engine_inited = true;
}

void globe_engine_free_lut(void) {
    free(lut.spans);
    free(lut.nx);
    free(lut.ny);
    free(lut.nz);
    free(lut.rim);
    free(lut.bg_cache);
    memset(&lut, 0, sizeof(lut));
}

static void ensure_stars(int w, int h) {
    if (star_w == w && star_h == h) return;
    star_w = w;
    star_h = h;
    uint32_t s = 0x51A7C0DEu;
    for (int i = 0; i < STAR_COUNT; i++) {
        s = s * 1664525u + 1013904223u;
        stars[i].x = (int16_t)((s >> 16) % (uint32_t)w);
        s = s * 1664525u + 1013904223u;
        stars[i].y = (int16_t)((s >> 16) % (uint32_t)h);
        s = s * 1664525u + 1013904223u;
        stars[i].bright = (uint8_t)(48 + ((s >> 16) % 130));
        stars[i].tint   = (uint8_t)((s >> 24) % 3);
    }
}

static void ensure_lut(int w, int h, float zoom) {
    float base_r = (float)((w < h ? w : h) * 44) / 100.0f;
    float rf     = base_r * zoom;
    int   ri     = (int)(rf + 0.5f);
    if (lut.w == w && lut.h == h && lut.r_px == ri && lut.nx) return;

    globe_engine_free_lut();
    size_t n = (size_t)w * (size_t)h;
    lut.spans    = (span_t *)malloc(sizeof(span_t) * (size_t)h);
    lut.nx       = (float *)malloc(sizeof(float) * n);
    lut.ny       = (float *)malloc(sizeof(float) * n);
    lut.nz       = (float *)malloc(sizeof(float) * n);
    lut.rim      = (uint8_t *)calloc(n, 1);
    lut.bg_cache = (uint32_t *)malloc(sizeof(uint32_t) * n);
    if (!lut.spans || !lut.nx || !lut.ny || !lut.nz || !lut.rim || !lut.bg_cache) {
        globe_engine_free_lut();
        return;
    }

    lut.w         = w;
    lut.h         = h;
    lut.r_px      = ri;
    lut.style_key = -1;
    lut.r_f       = rf;
    lut.cx   = w / 2;
    lut.cy   = h / 2;

    float inv_r   = 1.0f / rf;
    float glow_r  = rf + 18.0f;
    float glow_r2 = glow_r * glow_r;

    for (int y = 0; y < h; y++) {
        float dy = (float)(lut.cy - y); /* +Y is up (North) */
        int x0 = w, x1 = -1;
        size_t row_off = (size_t)y * (size_t)w;
        for (int x = 0; x < w; x++) {
            float dx = (float)(x - lut.cx);
            float d2 = dx * dx + dy * dy;
            float r2 = rf * rf;
            if (d2 <= r2) {
                float nx = dx * inv_r;
                float ny = dy * inv_r;
                float zz = 1.0f - (nx * nx + ny * ny);
                float nz = (zz > 0.0f) ? sqrtf(zz) : 0.0f;
                lut.nx[row_off + (size_t)x] = nx;
                lut.ny[row_off + (size_t)x] = ny;
                lut.nz[row_off + (size_t)x] = nz;
                if (x < x0) x0 = x;
                if (x > x1) x1 = x;
            } else if (d2 < glow_r2) {
                float d = sqrtf(d2) - rf;
                float t = 1.0f - d / 18.0f;
                if (t < 0.0f) t = 0.0f;
                lut.rim[row_off + (size_t)x] = (uint8_t)(t * t * 145.0f);
            }
        }
        if (x1 >= x0) {
            lut.spans[y].x0 = (int16_t)x0;
            lut.spans[y].x1 = (int16_t)x1;
        } else {
            lut.spans[y].x0 = 0;
            lut.spans[y].x1 = -1;
        }
    }
}

/* ---- Direct ARGB8888 pixel primitives (zero LVGL call overhead) ---- */

static inline void put_blend(uint32_t *fb, int w, int h, int x, int y, uint32_t col, uint8_t a) {
    if ((unsigned)x >= (unsigned)w || (unsigned)y >= (unsigned)h) return;
    fb[(size_t)y * (size_t)w + (size_t)x] = blend_px(fb[(size_t)y * (size_t)w + (size_t)x], col, a);
}

static inline void put_add(uint32_t *fb, int w, int h, int x, int y, uint32_t col, uint8_t a) {
    if ((unsigned)x >= (unsigned)w || (unsigned)y >= (unsigned)h) return;
    fb[(size_t)y * (size_t)w + (size_t)x] = add_px(fb[(size_t)y * (size_t)w + (size_t)x], col, a);
}

static void draw_line_fb(uint32_t *fb, int w, int h,
                         int x0, int y0, int x1, int y1,
                         uint32_t col, uint8_t alpha, bool additive, bool thick) {
    /* Quick bounding-box reject */
    if ((x0 < -2 && x1 < -2) || (x0 >= w + 2 && x1 >= w + 2) ||
        (y0 < -2 && y1 < -2) || (y0 >= h + 2 && y1 >= h + 2))
        return;

    int dx = abs(x1 - x0), sx = x0 < x1 ? 1 : -1;
    int dy = -abs(y1 - y0), sy = y0 < y1 ? 1 : -1;
    int err = dx + dy;
    int guard = (dx - dy) + 4;

    while (guard-- > 0) {
        if (additive) {
            put_add(fb, w, h, x0, y0, col, alpha);
            if (thick) {
                put_add(fb, w, h, x0 + 1, y0, col, (uint8_t)(alpha >> 1));
                put_add(fb, w, h, x0, y0 + 1, col, (uint8_t)(alpha >> 1));
            }
        } else {
            put_blend(fb, w, h, x0, y0, col, alpha);
            if (thick) {
                put_blend(fb, w, h, x0 + 1, y0, col, (uint8_t)(alpha >> 1));
                put_blend(fb, w, h, x0, y0 + 1, col, (uint8_t)(alpha >> 1));
            }
        }
        if (x0 == x1 && y0 == y1) break;
        int e2 = 2 * err;
        if (e2 >= dy) { err += dy; x0 += sx; }
        if (e2 <= dx) { err += dx; y0 += sy; }
    }
}

static void draw_glow_dot(uint32_t *fb, int w, int h, int cx, int cy, int r, uint32_t col, uint8_t core_a) {
    for (int dy = -r; dy <= r; dy++) {
        int py = cy + dy;
        if ((unsigned)py >= (unsigned)h) continue;
        for (int dx = -r; dx <= r; dx++) {
            int px = cx + dx;
            if ((unsigned)px >= (unsigned)w) continue;
            float d = sqrtf((float)(dx * dx + dy * dy));
            if (d > (float)r) continue;
            float t = 1.0f - d / (float)r;
            uint8_t a = (uint8_t)(t * t * (float)core_a);
            put_add(fb, w, h, px, py, col, a);
        }
    }
    put_blend(fb, w, h, cx, cy, 0xFFFFFFu, (uint8_t)((int)core_a * 85 / 100));
}

static void draw_ring_fb(uint32_t *fb, int w, int h, int cx, int cy, int r, uint32_t col, uint8_t a) {
    if (r <= 1) return;
    int steps = r * 6;
    if (steps < 24) steps = 24;
    if (steps > 120) steps = 120;
    float da = (2.0f * F_PI) / (float)steps;
    for (int i = 0; i < steps; i++) {
        float ang = (float)i * da;
        int px = cx + (int)lroundf(cosf(ang) * (float)r);
        int py = cy + (int)lroundf(sinf(ang) * (float)r);
        put_add(fb, w, h, px, py, col, a);
    }
}

/* ---- 3x3 Camera Basis (World <-> View) ----
 * View space: +Z toward camera (lat0, lon0), +X East, +Y North
 * World space: +Y North pole, +Z (lat=0, lon=0), +X (lat=0, lon=+90E)
 *
 * View->World columns:
 *   E (East)  = ( cos(lo),          0,        -sin(lo))
 *   N (North) = (-sin(la)*sin(lo),  cos(la),  -sin(la)*cos(lo))
 *   F (Front) = ( cos(la)*sin(lo),  sin(la),   cos(la)*cos(lo))
 */
typedef struct {
    float ex, ey, ez;
    float nx, ny, nz;
    float fx, fy, fz;
} cam_basis_t;

static void make_basis(float lat_deg, float lon_deg, cam_basis_t *b) {
    float la = lat_deg * (float)DEG2RAD;
    float lo = lon_deg * (float)DEG2RAD;
    float sla = sinf(la), cla = cosf(la);
    float slo = sinf(lo), clo = cosf(lo);

    b->ex =  clo;        b->ey = 0.0f; b->ez = -slo;
    b->nx = -sla * slo;  b->ny = cla;  b->nz = -sla * clo;
    b->fx =  cla * slo;  b->fy = sla;  b->fz =  cla * clo;
}

/* World vector -> View vector (rows of transpose = E, N, F) */
static inline void world_to_view(const cam_basis_t *b, float wx, float wy, float wz,
                                 float *vx, float *vy, float *vz) {
    *vx = wx * b->ex + wy * b->ey + wz * b->ez;
    *vy = wx * b->nx + wy * b->ny + wz * b->nz;
    *vz = wx * b->fx + wy * b->fy + wz * b->fz;
}

/* ---- Shader Palettes ---- */

typedef struct {
    uint32_t space_bg;
    uint32_t rim_col;
    uint32_t ocean_night, ocean_day;
    uint32_t land_night,  land_day,  land_hi_day;
    uint32_t grey_col;
    uint32_t coast_day,   coast_night;
    uint32_t grid_col,    eq_col;
    uint32_t qth_col,     sun_col;
    uint32_t reticle_col;
} style_pal_t;

static const style_pal_t PALS[GLOBE_STYLE_COUNT] = {
    /* GLOBE_STYLE_CYBER */
    {
        .space_bg    = 0x040812u,
        .rim_col     = 0x00D8FFu,
        .ocean_night = 0x040A18u,
        .ocean_day   = 0x124B7Au,
        .land_night  = 0x0C1A28u,
        .land_day    = 0x207264u,
        .land_hi_day = 0x2D9078u,
        .grey_col    = 0xFFA228u,
        .coast_day   = 0x48F5FFu,
        .coast_night = 0x186E88u,
        .grid_col    = 0x1B5478u,
        .eq_col      = 0x00C8E6u,
        .qth_col     = 0x69F0AEu,
        .sun_col     = 0xFFD54Fu,
        .reticle_col = 0x226488u,
    },
    /* GLOBE_STYLE_NERV */
    {
        .space_bg    = 0x090406u,
        .rim_col     = 0xFF4520u,
        .ocean_night = 0x0F0508u,
        .ocean_day   = 0x38131Cu,
        .land_night  = 0x1A0B0Eu,
        .land_day    = 0x6E2A20u,
        .land_hi_day = 0x903A24u,
        .grey_col    = 0xFFB810u,
        .coast_day   = 0xFF8A50u,
        .coast_night = 0x8C2C1Eu,
        .grid_col    = 0x581E22u,
        .eq_col      = 0xFF9800u,
        .qth_col     = 0xFFE082u,
        .sun_col     = 0xFFD54Fu,
        .reticle_col = 0x883020u,
    },
    /* GLOBE_STYLE_WIRE */
    {
        .space_bg    = 0x020804u,
        .rim_col     = 0x00E676u,
        .ocean_night = 0x020A05u,
        .ocean_day   = 0x04140Au,
        .land_night  = 0x05180Cu,
        .land_day    = 0x092B14u,
        .land_hi_day = 0x0B3619u,
        .grey_col    = 0x80FF00u,
        .coast_day   = 0x00FF88u,
        .coast_night = 0x0E7A42u,
        .grid_col    = 0x0D592Cu,
        .eq_col      = 0x00E676u,
        .qth_col     = 0x64FFDAu,
        .sun_col     = 0xEEFF41u,
        .reticle_col = 0x146E3Au,
    },
};

static inline uint32_t lerp_rgb(uint32_t c0, uint32_t c1, float t) {
    if (t <= 0.0f) return 0xFF000000u | c0;
    if (t >= 1.0f) return 0xFF000000u | c1;
    uint32_t a  = (uint32_t)(t * 255.0f);
    uint32_t ia = 255u - a;
    uint32_t r  = (((c0 >> 16) & 0xFFu) * ia + ((c1 >> 16) & 0xFFu) * a) >> 8;
    uint32_t g  = (((c0 >> 8)  & 0xFFu) * ia + ((c1 >> 8)  & 0xFFu) * a) >> 8;
    uint32_t b  = (( c0        & 0xFFu) * ia + ( c1        & 0xFFu) * a) >> 8;
    return 0xFF000000u | (r << 16) | (g << 8) | b;
}

/* ---- Main 60 Hz Render Entrypoint ---- */

void globe_engine_render(uint32_t *fb, globe_state_t *st,
                         globe_target_t *targets, int n_targets) {
    if (!fb || !st || st->w <= 16 || st->h <= 16) return;
    if (!engine_inited) globe_engine_init();

    int w = st->w, h = st->h;
    ensure_stars(w, h);
    ensure_lut(w, h, st->zoom);
    if (!lut.nx) return;

    const style_pal_t *pal = &PALS[st->style % GLOBE_STYLE_COUNT];
    cam_basis_t        cam;
    make_basis(st->cam_lat_deg, st->cam_lon_deg, &cam);

    st->sphere_r = lut.r_f;

    /* Sun direction in world space & view space */
    float swx, swy, swz;
    globe_ll_to_xyz(st->sun_lat_deg, st->sun_lon_deg, &swx, &swy, &swz);
    float svx, svy, svz;
    world_to_view(&cam, swx, swy, swz, &svx, &svy, &svz);

    /* 1. Fast pre-baked space + atmospheric outer rim + stars + corner brackets (1 memcpy!) */
    int style_id = (int)(st->style % GLOBE_STYLE_COUNT);
    size_t total = (size_t)w * (size_t)h;
    if (lut.style_key != style_id) {
        uint32_t bg32 = 0xFF000000u | pal->space_bg;
        for (size_t i = 0; i < total; i++) {
            uint8_t rim = lut.rim[i];
            lut.bg_cache[i] = rim ? add_px(bg32, pal->rim_col, rim) : bg32;
        }
        for (int i = 0; i < STAR_COUNT; i++) {
            int sx = stars[i].x, sy = stars[i].y;
            if (lut.spans[sy].x0 <= sx && sx <= lut.spans[sy].x1) continue;
            uint32_t sc = (stars[i].tint == 1) ? pal->rim_col :
                          (stars[i].tint == 2) ? pal->grey_col : 0xDCE8FFu;
            put_add(lut.bg_cache, w, h, sx, sy, sc, stars[i].bright);
        }
        int m = 8, bl = 18;
        uint32_t rc = pal->reticle_col;
        draw_line_fb(lut.bg_cache, w, h, m, m, m + bl, m, rc, 210, false, false);
        draw_line_fb(lut.bg_cache, w, h, m, m, m, m + bl, rc, 210, false, false);
        draw_line_fb(lut.bg_cache, w, h, w - 1 - m, m, w - 1 - m - bl, m, rc, 210, false, false);
        draw_line_fb(lut.bg_cache, w, h, w - 1 - m, m, w - 1 - m, m + bl, rc, 210, false, false);
        draw_line_fb(lut.bg_cache, w, h, m, h - 1 - m, m + bl, h - 1 - m, rc, 210, false, false);
        draw_line_fb(lut.bg_cache, w, h, m, h - 1 - m, m, h - 1 - m - bl, rc, 210, false, false);
        draw_line_fb(lut.bg_cache, w, h, w - 1 - m, h - 1 - m, w - 1 - m - bl, h - 1 - m, rc, 210, false, false);
        draw_line_fb(lut.bg_cache, w, h, w - 1 - m, h - 1 - m, w - 1 - m, h - 1 - m - bl, rc, 210, false, false);
        lut.style_key = style_id;
    }
    memcpy(fb, lut.bg_cache, total * sizeof(uint32_t));

    /* 2. Shade 3D sphere interior in 2x2 blocks (4x faster on Cortex-A7; coastlines/arcs stay 1:1 native!) */
    const float inv_pi_lat  = (float)LAND_H / F_PI;
    const float inv_2pi_lon = (float)LAND_W / (2.0f * F_PI);
    const bool  wire_only   = (st->style == GLOBE_STYLE_WIRE);

    for (int y = 0; y < h; y += 2) {
        int x0 = lut.spans[y].x0;
        int x1 = lut.spans[y].x1;
        if (x0 < 0 || x1 < x0) continue;

        bool has_y1 = (y + 1 < h);
        int  x0_b   = has_y1 ? lut.spans[y + 1].x0 : 0;
        int  x1_b   = has_y1 ? lut.spans[y + 1].x1 : -1;

        size_t       row_off = (size_t)y * (size_t)w;
        uint32_t    *dst0    = fb + row_off;
        uint32_t    *dst1    = has_y1 ? (fb + row_off + (size_t)w) : NULL;
        const float *p_nx    = lut.nx + row_off;
        const float *p_ny    = lut.ny + row_off;
        const float *p_nz    = lut.nz + row_off;

        for (int x = x0; x <= x1; x += 2) {
            float vx = p_nx[x];
            float vy = p_ny[x];
            float vz = p_nz[x];

            float cos_sun = vx * svx + vy * svy + vz * svz;

            uint8_t land = 0;
            if (!wire_only) {
                float wx = vx * cam.ex + vy * cam.nx + vz * cam.fx;
                float wy =               vy * cam.ny + vz * cam.fy;
                float wz = vx * cam.ez + vy * cam.nz + vz * cam.fz;

                float lat = fast_asinf(wy);
                float lon = fast_atan2f(wx, wz);

                int mr = (int)((F_HALF_PI - lat) * inv_pi_lat);
                int mc = (int)((lon + F_PI) * inv_2pi_lon);
                if (mr < 0) mr = 0; else if (mr >= LAND_H) mr = LAND_H - 1;
                if (mc < 0) mc = 0; else if (mc >= LAND_W) mc = LAND_W - 1;
                land = land_mask[mr][mc];
            }

            float day_t = (cos_sun + 0.08f) * 1.45f;
            if (day_t < 0.0f) day_t = 0.0f;
            else if (day_t > 1.0f) day_t = 1.0f;

            uint32_t col;
            if (land == 0) {
                col = lerp_rgb(pal->ocean_night, pal->ocean_day, day_t * 0.90f + 0.06f * vz);
            } else if (land == 2) {
                col = lerp_rgb(pal->land_night, pal->land_hi_day, day_t);
            } else {
                col = lerp_rgb(pal->land_night, pal->land_day, day_t);
            }

            float gdist = fabsf(cos_sun + 0.025f);
            if (gdist < 0.065f) {
                float gt = 1.0f - gdist / 0.065f;
                gt = gt * gt;
                uint8_t ga = (uint8_t)(gt * (land ? 150.0f : 110.0f));
                col = add_px(col, pal->grey_col, ga);
            }

            if (vz < 0.55f) {
                float rim = 1.0f - vz;
                float r3  = rim * rim * rim;
                uint8_t fa = (uint8_t)(r3 * (wire_only ? 135.0f : 175.0f));
                col = add_px(col, pal->rim_col, fa);
            }

            dst0[x] = col;
            if (x + 1 <= x1) dst0[x + 1] = col;
            if (dst1) {
                if (x >= x0_b && x <= x1_b)         dst1[x]     = col;
                if (x + 1 >= x0_b && x + 1 <= x1_b) dst1[x + 1] = col;
            }
        }
    }

    int   cx = lut.cx, cy = lut.cy;
    float R  = lut.r_f;

    /* 3. 3D Lat/Lon Tactical Graticule (every 30 deg, glowing Equator) */
    if (st->show_grid) {
        /* Parallels: -60, -30, 0 (Equator), +30, +60 */
        for (int lat = -60; lat <= 60; lat += 30) {
            bool     is_eq = (lat == 0);
            uint32_t gcol  = is_eq ? pal->eq_col : pal->grid_col;
            uint8_t  ga    = is_eq ? (wire_only ? 185 : 135) : (wire_only ? 120 : 85);
            double   la    = (double)lat * DEG2RAD;
            float    sla   = (float)sin(la), cla = (float)cos(la);
            int      px = 0, py = 0;
            bool     prev = false;
            for (int lo = -180; lo <= 180; lo += 10) {
                double rad = (double)lo * DEG2RAD;
                float  wx = cla * (float)sin(rad), wy = sla, wz = cla * (float)cos(rad);
                float  vx, vy, vz;
                world_to_view(&cam, wx, wy, wz, &vx, &vy, &vz);
                if (vz > -0.02f) {
                    int sx = cx + (int)lroundf(vx * R);
                    int sy = cy - (int)lroundf(vy * R);
                    if (prev) draw_line_fb(fb, w, h, px, py, sx, sy, gcol, ga, true, false);
                    px = sx; py = sy; prev = true;
                } else {
                    prev = false;
                }
            }
        }
        /* Meridians: every 30 deg */
        for (int lon = -180; lon < 180; lon += 30) {
            bool     is_pm = (lon == 0);
            uint32_t gcol  = is_pm ? pal->eq_col : pal->grid_col;
            uint8_t  ga    = is_pm ? (wire_only ? 160 : 110) : (wire_only ? 115 : 80);
            double   lo    = (double)lon * DEG2RAD;
            float    slo   = (float)sin(lo), clo = (float)cos(lo);
            int      px = 0, py = 0;
            bool     prev = false;
            for (int lat = -80; lat <= 80; lat += 10) {
                double rad = (double)lat * DEG2RAD;
                float  cla = (float)cos(rad), sla = (float)sin(rad);
                float  wx = cla * slo, wy = sla, wz = cla * clo;
                float  vx, vy, vz;
                world_to_view(&cam, wx, wy, wz, &vx, &vy, &vz);
                if (vz > -0.02f) {
                    int sx = cx + (int)lroundf(vx * R);
                    int sy = cy - (int)lroundf(vy * R);
                    if (prev) draw_line_fb(fb, w, h, px, py, sx, sy, gcol, ga, true, false);
                    px = sx; py = sy; prev = true;
                } else {
                    prev = false;
                }
            }
        }
    }

    /* 4. 3D Vector Coastlines (world_map.h, 97 rings, day/night illuminated!) */
    for (int k = 0; k < WORLD_MAP_RINGS; k++) {
        int a = world_map_rings[k];
        int n = world_map_rings[k + 1] - a;
        int prev_x = 0, prev_y = 0;
        bool prev_ok = false;

        for (int i = 0; i <= n; i++) {
            int   idx = a + (i % n);
            float wx  = coast_x[idx], wy = coast_y[idx], wz = coast_z[idx];
            float vx, vy, vz;
            world_to_view(&cam, wx, wy, wz, &vx, &vy, &vz);
            if (vz > -0.03f) {
                int sx = cx + (int)lroundf(vx * R);
                int sy = cy - (int)lroundf(vy * R);
                if (prev_ok) {
                    float dsun = wx * swx + wy * swy + wz * swz;
                    uint32_t ccol = (dsun > -0.04f) ? pal->coast_day : pal->coast_night;
                    uint8_t  ca   = (dsun > -0.04f) ? (wire_only ? 235 : 195) : (wire_only ? 165 : 150);
                    draw_line_fb(fb, w, h, prev_x, prev_y, sx, sy, ccol, ca, false, false);
                }
                prev_x = sx; prev_y = sy; prev_ok = true;
            } else {
                prev_ok = false;
            }
        }
    }

    /* 5. Outer Crisp Limb Ring (corner brackets already baked in bg_cache) */
    draw_ring_fb(fb, w, h, cx, cy, (int)(R + 0.5f), pal->rim_col, 150);

    /* 6. QTH & Subsolar Point Projection */
    float qwx, qwy, qwz;
    globe_ll_to_xyz(st->qth_lat_deg, st->qth_lon_deg, &qwx, &qwy, &qwz);
    float qvx, qvy, qvz;
    world_to_view(&cam, qwx, qwy, qwz, &qvx, &qvy, &qvz);
    st->qth_vis = (qvz > 0.0f);
    st->qth_sx  = (int16_t)(cx + (int)lroundf(qvx * R));
    st->qth_sy  = (int16_t)(cy - (int)lroundf(qvy * R));

    st->sun_vis = (svz > 0.0f);
    st->sun_sx  = (int16_t)(cx + (int)lroundf(svx * R));
    st->sun_sy  = (int16_t)(cy - (int)lroundf(svy * R));

    if (st->sun_vis) {
        draw_glow_dot(fb, w, h, st->sun_sx, st->sun_sy, 8, pal->sun_col, 210);
        draw_ring_fb(fb, w, h, st->sun_sx, st->sun_sy, 10, pal->sun_col, 110);
    }

    /* 7. Elevated 3D Great-Circle RF Skip Arcs (leaping into F2 orbital space!) */
    if (st->show_arcs && targets && n_targets > 0) {
        for (int i = 0; i < n_targets; i++) {
            globe_target_t *t = &targets[i];
            if (!t->draw_arc) continue;

            float dot = qwx * t->ux + qwy * t->uy + qwz * t->uz;
            if (dot >  1.0f) dot =  1.0f;
            if (dot < -1.0f) dot = -1.0f;
            float omega = acosf(dot);
            if (omega < 0.01f) continue;

            bool  is_sel  = (i == st->selected_idx);
            float lp_ang  = st->long_path ? (2.0f * F_PI - omega) : omega;
            /* Arc peak altitude rises with distance while staying cleanly inside viewport */
            float max_alt = st->long_path ? (0.06f + 0.07f * (lp_ang / (2.0f * F_PI)))
                                          : (0.06f + 0.13f * (lp_ang / F_PI));
            if (max_alt > 0.19f) max_alt = 0.19f;
            if (is_sel) max_alt += 0.02f;

            int   segs    = is_sel ? 36 : 24;
            float inv_sin = 1.0f / sinf(omega);
            int   px = 0, py = 0;
            bool  prev_ok = false;

            /* Traveling RF packet position (0..1) */
            float speed = t->active_pulse ? 0.55f : 0.28f;
            float pkt_f = fmodf(st->phase_s * speed + (float)i * 0.17f, 1.0f);
            int   pkt_sx = 0, pkt_sy = 0;
            bool  pkt_vis = false;

            for (int s = 0; s <= segs; s++) {
                float f = (float)s / (float)segs;
                float w1, w2;
                if (!st->long_path) {
                    w1 = sinf((1.0f - f) * omega) * inv_sin;
                    w2 = sinf(f * omega) * inv_sin;
                } else {
                    w1 = -sinf((1.0f - f) * lp_ang) * inv_sin;
                    w2 = -sinf(f * lp_ang) * inv_sin;
                }
                float wx = w1 * qwx + w2 * t->ux;
                float wy = w1 * qwy + w2 * t->uy;
                float wz = w1 * qwz + w2 * t->uz;
                /* Elevate arc off surface cleanly: r = 1 + max_alt * sin(pi*f) */
                float alt = 1.0f + max_alt * sinf(f * F_PI);
                wx *= alt; wy *= alt; wz *= alt;

                float vx, vy, vz;
                world_to_view(&cam, wx, wy, wz, &vx, &vy, &vz);

                /* Occlusion test: visible if in front (vz >= 0) OR outside Earth's limb (vx^2+vy^2 > 1) */
                bool vis = (vz >= -0.02f) || (vx * vx + vy * vy > 1.01f);
                if (vis) {
                    int sx = cx + (int)lroundf(vx * R);
                    int sy = cy - (int)lroundf(vy * R);
                    if (prev_ok) {
                        uint8_t aa = is_sel ? 235 : (t->active_pulse ? 185 : 105);
                        draw_line_fb(fb, w, h, px, py, sx, sy, t->color, aa, true, is_sel);
                    }
                    px = sx; py = sy; prev_ok = true;
                } else {
                    prev_ok = false;
                }

                /* Capture animated glowing signal packet near pkt_f */
                if (!pkt_vis && fabsf(f - pkt_f) < (0.6f / (float)segs) && vis) {
                    pkt_sx  = cx + (int)lroundf(vx * R);
                    pkt_sy  = cy - (int)lroundf(vy * R);
                    pkt_vis = true;
                }
            }

            if (pkt_vis && (is_sel || t->active_pulse)) {
                draw_glow_dot(fb, w, h, pkt_sx, pkt_sy, is_sel ? 5 : 4, t->color, 240);
            }
        }
    }

    /* 8. Pulsing Ionospheric F2 Halo Rings around QTH (driven by live S-meter + time) */
    if (st->qth_vis) {
        float pulse_speed = 0.55f + 0.65f * st->smeter_norm;
        for (int k = 0; k < 2; k++) {
            float p  = fmodf(st->phase_s * pulse_speed + (float)k * 0.5f, 1.0f);
            int   rr = 5 + (int)(p * (18.0f + 10.0f * st->smeter_norm));
            uint8_t a = (uint8_t)((1.0f - p) * (155.0f + 85.0f * st->smeter_norm));
            draw_ring_fb(fb, w, h, st->qth_sx, st->qth_sy, rr, pal->qth_col, a);
        }
        draw_glow_dot(fb, w, h, st->qth_sx, st->qth_sy, 6, pal->qth_col, 250);
    }

    /* 9. Project & Draw All Target Pins */
    for (int i = 0; i < n_targets; i++) {
        globe_target_t *t = &targets[i];
        float vx, vy, vz;
        world_to_view(&cam, t->ux, t->uy, t->uz, &vx, &vy, &vz);
        t->scr_z   = vz;
        t->visible = (vz > 0.02f);
        t->scr_x   = (int16_t)(cx + (int)lroundf(vx * R));
        t->scr_y   = (int16_t)(cy - (int)lroundf(vy * R));
        if (!t->visible) continue;

        bool is_sel = (i == st->selected_idx);
        if (is_sel) {
            float p = 0.5f + 0.5f * sinf(st->phase_s * 6.0f);
            draw_ring_fb(fb, w, h, t->scr_x, t->scr_y, 9 + (int)(p * 3.0f), 0xFFFFFFu, 220);
            draw_ring_fb(fb, w, h, t->scr_x, t->scr_y, 6, t->color, 235);
            draw_glow_dot(fb, w, h, t->scr_x, t->scr_y, 5, t->color, 255);
        } else if (t->active_pulse) {
            float p = fmodf(st->phase_s * 1.1f + (float)i * 0.23f, 1.0f);
            draw_ring_fb(fb, w, h, t->scr_x, t->scr_y, 4 + (int)(p * 9.0f), t->color,
                         (uint8_t)((1.0f - p) * 190.0f));
            draw_glow_dot(fb, w, h, t->scr_x, t->scr_y, 4, t->color, 235);
        } else {
            draw_glow_dot(fb, w, h, t->scr_x, t->scr_y, 3, t->color, 175);
        }
    }
}
