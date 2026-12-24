/**
 * @file drm.c
 *
 * DRM/KMS output on two planes:
 * - the overlay plane (ARGB) shows the GUI: LVGL renders landscape 800x480
 *   areas, they are rotated 90 ccw into a cached portrait shadow, and on the
 *   last area of a frame the dirty rectangles are copied to the back buffer;
 * - the primary plane (XRGB) under it shows what the GUI leaves transparent:
 *   the waterfall, drawn there directly (drm_wf_present), not by LVGL.
 * Both are double buffered and shown together with one atomic commit at
 * vblank (drm_commit, from the main loop): no tearing.
 *
 * A back buffer misses the previous frame too (it went to the other buffer),
 * so the rectangles of the previous frame are copied again: only dirty areas
 * are moved, never the whole screen.
 *
 * Without a usable overlay plane the GUI goes on the primary plane alone and
 * drm_planes() is false: the waterfall stays an LVGL image.
 */

/*********************
 *      INCLUDES
 *********************/
#include "drm.h"
#if USE_DRM

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

#include <xf86drm.h>
#include <xf86drmMode.h>
#include <drm_fourcc.h>

#ifndef BOARD_DISP_W
#include "src/board.h"
#endif

/*********************
 *      DEFINES
 *********************/
#define LAND_W      BOARD_DISP_W    /* LVGL, landscape */
#define LAND_H      BOARD_DISP_H
#if BOARD_FB_ROTATE_90
#define PANEL_W     LAND_H          /* panel, portrait */
#define PANEL_H     LAND_W
#else
#define PANEL_W     LAND_W
#define PANEL_H     LAND_H
#endif
#define MAX_RECTS   128             /* per frame, more: whole screen (the screensaver's rain: two a column) */
#define FLIP_TIMEOUT_MS 100

#define err(msg, ...) fprintf(stderr, "drm: " msg "\n", ##__VA_ARGS__)

/**********************
 *      TYPEDEFS
 **********************/
struct drm_buffer {
    uint32_t    handle;
    uint32_t    pitch;
    uint32_t    size;
    uint32_t    fb_id;
    uint8_t     *map;
};

typedef struct {
    lv_area_t   rects[MAX_RECTS];   /* portrait coordinates */
    uint32_t    cnt;
    bool        full;
} rects_t;

/* A plane with two buffers: back is the one not on screen */
typedef struct {
    uint32_t            id;
    struct drm_buffer   bufs[2];
    int                 back;
    bool                ready;      /* back buffer filled, to be shown */
    /* property ids */
    uint32_t            p_fb, p_crtc, p_sx, p_sy, p_sw, p_sh, p_cx, p_cy, p_cw, p_ch;
} plane_t;

/**********************
 *  STATIC VARIABLES
 **********************/
static int                  fd = -1;
static uint32_t             conn_id, crtc_id;
static int                  crtc_idx;
static drmModeModeInfo      mode;
static plane_t              primary, overlay;
static plane_t              wf_plane;       /* dedicated 2D waterfall plane (zpos=1, RGB565, 2x-wide SRC_X ring) */
static plane_t              *gui;           /* the plane LVGL draws to */
static bool                 planes;         /* the GUI on the overlay, the waterfall on the primary */
static bool                 primary_rgb565; /* primary waterfall plane uses 16-bit RGB565 (half DRAM bandwidth) */
static bool                 wf_pan_avail;   /* 3rd plane allocated for hardware SRC_X ring panning */
static bool                 wf_pan_active;  /* wf_plane is currently enabled on CRTC */
static bool                 wf_pan_disable; /* disable wf_plane on next atomic commit */
static bool                 wf_pan_tested;  /* ATOMIC_TEST_ONLY passed for SRC_X panning */
static int32_t              wf_pan_x, wf_pan_w, wf_pan_head;
static bool                 crtc_set;
static void                 (*modeset_cb)(void);    /* drm_set_modeset_cb() */
static volatile bool        flip_pending;
static uint64_t             drm_init_us;    /* CLOCK_MONOTONIC us at drm_init(): single continuous vblank epoch */
static uint64_t             vblank_seq;     /* 64-bit monotonic hardware vblank counter (continuous across 1st flip) */
static uint32_t             vblank_seq32;   /* last raw 32-bit DRM sequence */
static uint64_t             vblank_us;      /* CLOCK_MONOTONIC us of last hardware vblank IRQ */
static uint32_t             vblank_period = 16667;  /* exact panel vblank period in us (atomic-read by DSP) */
static bool                 vblank_have;
static uint32_t             *shadow;        /* portrait copy of the GUI, cached RAM */
static uint32_t             *wf_shadow;     /* portrait copy of the primary plane (screen dump) */
static rects_t              frame[2];       /* this frame, previous frame */
static int                  cur;
static bool                 portrait_mode;  /* LVGL renders 480x800: turned 180, not 90 */

/**********************
 *   STATIC FUNCTIONS
 **********************/

static bool find_output(void) {
    drmModeRes *res = drmModeGetResources(fd);

    if (!res) {
        return false;
    }

    bool ok = false;

    for (int i = 0; i < res->count_connectors && !ok; i++) {
        drmModeConnector *conn = drmModeGetConnector(fd, res->connectors[i]);

        if (!conn) {
            continue;
        }
        if (conn->connection == DRM_MODE_CONNECTED && conn->count_modes > 0) {
            int m = 0;

            for (int j = 0; j < conn->count_modes; j++) {
                if (conn->modes[j].type & DRM_MODE_TYPE_PREFERRED) {
                    m = j;
                    break;
                }
            }
            mode = conn->modes[m];

            /* CRTC: the one already driving the connector, else the first possible one */
            crtc_id = 0;
            for (int j = 0; j < conn->count_encoders && !crtc_id; j++) {
                drmModeEncoder *enc = drmModeGetEncoder(fd, conn->encoders[j]);

                if (!enc) {
                    continue;
                }
                if (enc->encoder_id == conn->encoder_id && enc->crtc_id) {
                    crtc_id = enc->crtc_id;
                }
                for (int k = 0; k < res->count_crtcs && !crtc_id; k++) {
                    if (enc->possible_crtcs & (1 << k)) {
                        crtc_id = res->crtcs[k];
                    }
                }
                drmModeFreeEncoder(enc);
            }
            for (int k = 0; k < res->count_crtcs; k++) {
                if (res->crtcs[k] == crtc_id) {
                    crtc_idx = k;
                }
            }
            conn_id = conn->connector_id;
            ok = crtc_id != 0;
        }
        drmModeFreeConnector(conn);
    }

    drmModeFreeResources(res);
    return ok;
}

static uint32_t prop_id(drmModeObjectProperties *props, const char *name) {
    for (uint32_t i = 0; i < props->count_props; i++) {
        drmModePropertyRes *p = drmModeGetProperty(fd, props->props[i]);
        uint32_t           id = 0;

        if (p && strcmp(p->name, name) == 0) {
            id = p->prop_id;
        }
        drmModeFreeProperty(p);
        if (id) {
            return id;
        }
    }
    return 0;
}

/* The first plane of this type on our CRTC that takes the format */
static bool find_plane(plane_t *pl, uint64_t type, uint32_t fourcc, uint32_t skip) {
    drmModePlaneRes *res = drmModeGetPlaneResources(fd);
    bool            ok = false;

    if (!res) {
        return false;
    }
    for (uint32_t i = 0; i < res->count_planes && !ok; i++) {
        drmModePlane            *p = drmModeGetPlane(fd, res->planes[i]);
        drmModeObjectProperties *props;
        bool                    fmt = false;

        if (!p) {
            continue;
        }
        for (uint32_t f = 0; f < p->count_formats; f++) {
            fmt |= p->formats[f] == fourcc;
        }
        props = drmModeObjectGetProperties(fd, p->plane_id, DRM_MODE_OBJECT_PLANE);
        if (props && fmt && p->plane_id != skip && (p->possible_crtcs & (1 << crtc_idx))) {
            uint32_t t = prop_id(props, "type");

            for (uint32_t j = 0; j < props->count_props; j++) {
                if (props->props[j] == t && props->prop_values[j] == type) {
                    pl->id = p->plane_id;
                    pl->p_fb = prop_id(props, "FB_ID");
                    pl->p_crtc = prop_id(props, "CRTC_ID");
                    pl->p_sx = prop_id(props, "SRC_X");
                    pl->p_sy = prop_id(props, "SRC_Y");
                    pl->p_sw = prop_id(props, "SRC_W");
                    pl->p_sh = prop_id(props, "SRC_H");
                    pl->p_cx = prop_id(props, "CRTC_X");
                    pl->p_cy = prop_id(props, "CRTC_Y");
                    pl->p_cw = prop_id(props, "CRTC_W");
                    pl->p_ch = prop_id(props, "CRTC_H");
                    ok = pl->p_fb && pl->p_crtc && pl->p_ch;
                }
            }
        }
        drmModeFreeObjectProperties(props);
        drmModeFreePlane(p);
    }
    drmModeFreePlaneResources(res);
    return ok;
}

static bool alloc_buf_wh(struct drm_buffer *buf, uint32_t width, uint32_t height, uint32_t fourcc) {
    uint32_t bpp = (fourcc == DRM_FORMAT_RGB565) ? 16 : 32;
    struct drm_mode_create_dumb creq = { .width = width, .height = height, .bpp = bpp };
    struct drm_mode_map_dumb    mreq = { 0 };
    uint32_t                    handles[4] = { 0 }, pitches[4] = { 0 }, offsets[4] = { 0 };

    if (drmIoctl(fd, DRM_IOCTL_MODE_CREATE_DUMB, &creq) < 0) {
        err("create dumb: %s", strerror(errno));
        return false;
    }
    buf->handle = creq.handle;
    buf->pitch = creq.pitch;
    buf->size = creq.size;

    mreq.handle = creq.handle;
    if (drmIoctl(fd, DRM_IOCTL_MODE_MAP_DUMB, &mreq) < 0) {
        err("map dumb: %s", strerror(errno));
        return false;
    }
    buf->map = mmap(0, creq.size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, mreq.offset);
    if (buf->map == MAP_FAILED) {
        buf->map = NULL;
        err("mmap: %s", strerror(errno));
        return false;
    }
    memset(buf->map, 0, creq.size);

    /* The byte order of lv_color32_t (B, G, R, A) */
    handles[0] = buf->handle;
    pitches[0] = buf->pitch;
    if (drmModeAddFB2(fd, width, height, fourcc, handles, pitches, offsets, &buf->fb_id, 0)) {
        err("add fb: %s", strerror(errno));
        return false;
    }
    return true;
}

static bool alloc_buf(struct drm_buffer *buf, uint32_t fourcc) {
    return alloc_buf_wh(buf, PANEL_W, PANEL_H, fourcc);
}

static bool alloc_plane(plane_t *pl, uint32_t fourcc) {
    return alloc_buf(&pl->bufs[0], fourcc) && alloc_buf(&pl->bufs[1], fourcc);
}

static void free_plane(plane_t *pl) {
    for (int i = 0; i < 2; i++) {
        if (pl->bufs[i].map) {
            munmap(pl->bufs[i].map, pl->bufs[i].size);
            pl->bufs[i].map = NULL;
        }
    }
}

static bool open_card(const char *path) {
    uint64_t has_dumb = 0;

    fd = open(path, O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }

    /* drmSetMaster: fails if another process owns the display */
    if (drmGetCap(fd, DRM_CAP_DUMB_BUFFER, &has_dumb) == 0 && has_dumb &&
        drmSetMaster(fd) == 0 && find_output())
    {
        if (mode.hdisplay == PANEL_W && mode.vdisplay == PANEL_H) {
            if (mode.clock > 0 && mode.htotal > 0 && mode.vtotal > 0) {
                uint32_t per = (uint32_t)(((uint64_t)mode.htotal * mode.vtotal * 1000ULL + mode.clock / 2) / mode.clock);
                if (per >= 10000 && per <= 30000) {
                    __atomic_store_n(&vblank_period, per, __ATOMIC_RELAXED);
                }
            }
            return true;
        }
        err("%s: mode %ux%u, %ux%u expected", path, mode.hdisplay, mode.vdisplay, PANEL_W, PANEL_H);
    }
    close(fd);
    fd = -1;
    return false;
}

static uint64_t drm_mono_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)(ts.tv_nsec / 1000);
}

static void page_flip_handler(int fd, unsigned int sequence, unsigned int tv_sec, unsigned int tv_usec, void *data) {
    (void)fd;
    (void)data;
    uint64_t now_us = drm_mono_us();
    uint64_t ev_us  = (uint64_t)tv_sec * 1000000ULL + (uint64_t)tv_usec;
    int64_t  skew   = (int64_t)(now_us - ev_us);
    uint64_t ts_us  = (skew >= -500000 && skew <= 500000) ? ev_us : now_us;

    if (!vblank_have) {
        uint32_t per = __atomic_load_n(&vblank_period, __ATOMIC_RELAXED);
        if (per < 1000) per = 16667;
        /* Keep vblank_seq strictly monotonic with drm_vblank_now() before the first flip IRQ:
         * sun4i-drm's raw sequence starts seconds after kernel boot, so assigning raw sequence
         * directly jumped vblank_seq backwards by ~550 vblanks (~9s) on every cold/warm start! */
        uint64_t base = (drm_init_us && ts_us > drm_init_us) ? (ts_us - drm_init_us) / per : 1;
        vblank_seq   = base > 0 ? base : 1;
        vblank_seq32 = sequence;
        vblank_us    = ts_us;
        vblank_have  = true;
    } else {
        uint32_t dseq = (uint32_t)(sequence - vblank_seq32);
        if (dseq > 0 && dseq < 600) {
            uint64_t dt = ts_us > vblank_us ? ts_us - vblank_us : 0;
            vblank_seq += dseq;
            vblank_seq32 = sequence;
            if (dseq <= 8 && dt > 0) {
                uint32_t meas = (uint32_t)(dt / dseq);
                if (meas >= 10000 && meas <= 30000) {
                    uint32_t cur_p = __atomic_load_n(&vblank_period, __ATOMIC_RELAXED);
                    uint32_t next_p = (cur_p * 15u + meas + 8u) >> 4;
                    __atomic_store_n(&vblank_period, next_p, __ATOMIC_RELAXED);
                }
            }
        }
        vblank_us = ts_us;
    }
    flip_pending = false;
}

void drm_poll_events(void) {
    if (fd < 0) return;
    drmEventContext ctx = { .version = 2, .page_flip_handler = page_flip_handler };
    struct pollfd   pfd = { .fd = fd, .events = POLLIN };
    while (poll(&pfd, 1, 0) > 0 && (pfd.revents & POLLIN)) {
        if (drmHandleEvent(fd, &ctx) < 0) break;
    }
}

int drm_fd(void) {
    return fd;
}

bool drm_flip_pending(void) {
    return flip_pending;
}

uint32_t drm_vblank_period_us(void) {
    return __atomic_load_n(&vblank_period, __ATOMIC_RELAXED);
}

uint64_t drm_vblank_now(uint64_t *next_edge_us) {
    uint64_t now_us = drm_mono_us();
    uint32_t per    = __atomic_load_n(&vblank_period, __ATOMIC_RELAXED);
    if (per < 1000) per = 16667;
    if (!vblank_have) {
        if (!drm_init_us) drm_init_us = now_us;
        uint64_t elapsed = now_us > drm_init_us ? now_us - drm_init_us : 0;
        uint64_t seq     = elapsed / per;
        if (next_edge_us) *next_edge_us = drm_init_us + (seq + 1) * per;
        return seq;
    }
    uint64_t elapsed = now_us > vblank_us ? now_us - vblank_us : 0;
    uint64_t adv     = elapsed / per;
    if (next_edge_us) {
        *next_edge_us = vblank_us + (adv + 1) * per;
    }
    return vblank_seq + adv;
}

static void wait_flip(void) {
    drmEventContext ctx = { .version = 2, .page_flip_handler = page_flip_handler };
    struct pollfd   pfd = { .fd = fd, .events = POLLIN };

    while (flip_pending) {
        if (poll(&pfd, 1, FLIP_TIMEOUT_MS) <= 0) {
            err("page flip timeout");
            flip_pending = false;       /* never hang the GUI on a lost event */
            break;
        }
        drmHandleEvent(fd, &ctx);
    }
}

#if !BOARD_FB_ROTATE_90
/* Landscape area -> shadow at the same coordinates (no rotation) */
static void copy_area(const lv_area_t *a, const uint32_t *src) {
    int32_t w = lv_area_get_width(a);
    int32_t h = lv_area_get_height(a);

    for (int32_t y = 0; y < h; y++) {
        memcpy(shadow + (a->y1 + y) * PANEL_W + a->x1, src + y * w, (size_t) w * 4);
    }
}
#endif

#if BOARD_FB_ROTATE_90
/* Landscape area (w x h pixels, packed) -> portrait shadow, 90 ccw:
 * landscape (x, y) goes to portrait column y, row LAND_W - 1 - x */
static void rotate_area(const lv_area_t *a, const uint32_t *src) {
    int32_t w = lv_area_get_width(a);
    int32_t h = lv_area_get_height(a);
    int32_t x = 0, y = 0;

#ifdef __ARM_NEON
    /* 16x16 L1-tiled 4x4 NEON transpose: improves cache locality across the 1,920-byte portrait
     * row stride on the Cortex-A7's 32 KB 4-way L1D cache. */
    const int32_t w4 = w & ~3;
    const int32_t h4 = h & ~3;
    for (int32_t y0 = 0; y0 < h4; y0 += 16) {
        int32_t y1 = y0 + 16 < h4 ? y0 + 16 : h4;
        for (int32_t x0 = 0; x0 < w4; x0 += 16) {
            int32_t x1 = x0 + 16 < w4 ? x0 + 16 : w4;
            for (int32_t yy = y0; yy < y1; yy += 4) {
                for (int32_t xx = x0; xx < x1; xx += 4) {
                    const uint32_t *s = src + yy * w + xx;
                    uint32_t *d = shadow + (LAND_W - 1 - (a->x1 + xx)) * PANEL_W + a->y1 + yy;

                    __builtin_prefetch(s + 4 * w, 0, 1);
                    uint32x4x2_t t0 = vtrnq_u32(vld1q_u32(s), vld1q_u32(s + w));
                    uint32x4x2_t t1 = vtrnq_u32(vld1q_u32(s + 2 * w), vld1q_u32(s + 3 * w));

                    vst1q_u32(d, vcombine_u32(vget_low_u32(t0.val[0]), vget_low_u32(t1.val[0])));
                    vst1q_u32(d - PANEL_W, vcombine_u32(vget_low_u32(t0.val[1]), vget_low_u32(t1.val[1])));
                    vst1q_u32(d - 2 * PANEL_W, vcombine_u32(vget_high_u32(t0.val[0]), vget_high_u32(t1.val[0])));
                    vst1q_u32(d - 3 * PANEL_W, vcombine_u32(vget_high_u32(t0.val[1]), vget_high_u32(t1.val[1])));
                }
            }
        }
    }
    /* right edge of the NEON-covered rows */
    for (int32_t yy = 0; yy < h4; yy++) {
        for (int32_t xx = w4; xx < w; xx++) {
            shadow[(LAND_W - 1 - (a->x1 + xx)) * PANEL_W + a->y1 + yy] = src[yy * w + xx];
        }
    }
    y = h4;
#endif

    /* bottom rows (all rows without NEON) */
    for (; y < h; y++) {
        for (x = 0; x < w; x++) {
            shadow[(LAND_W - 1 - (a->x1 + x)) * PANEL_W + a->y1 + y] = src[y * w + x];
        }
    }
}
#endif /* BOARD_FB_ROTATE_90 */

static void rects_add(rects_t *r, const lv_area_t *portrait) {
    if (r->cnt < MAX_RECTS) {
        r->rects[r->cnt++] = *portrait;
    } else {
        r->full = true;
    }
}

static void copy_rect(struct drm_buffer *buf, const lv_area_t *p) {
    size_t n = lv_area_get_width(p) * 4;

    for (int32_t y = p->y1; y <= p->y2; y++) {
        memcpy(buf->map + y * buf->pitch + p->x1 * 4, shadow + y * PANEL_W + p->x1, n);
    }
}

static void copy_rects(struct drm_buffer *buf, const rects_t *r) {
    static const lv_area_t all = { 0, 0, PANEL_W - 1, PANEL_H - 1 };

    if (r->full) {
        copy_rect(buf, &all);
    } else {
        for (uint32_t i = 0; i < r->cnt; i++) {
            copy_rect(buf, &r->rects[i]);
        }
    }
}

static void add_prop(drmModeAtomicReq *req, uint32_t obj, uint32_t prop, uint64_t val) {
    if (prop) {
        drmModeAtomicAddProperty(req, obj, prop, val);
    }
}

/* Full-screen plane on our CRTC (first commit only) */
static void add_plane_setup(drmModeAtomicReq *req, plane_t *pl) {
    add_prop(req, pl->id, pl->p_crtc, crtc_id);
    add_prop(req, pl->id, pl->p_sx, 0);
    add_prop(req, pl->id, pl->p_sy, 0);
    add_prop(req, pl->id, pl->p_sw, (uint64_t) PANEL_W << 16);
    add_prop(req, pl->id, pl->p_sh, (uint64_t) PANEL_H << 16);
    add_prop(req, pl->id, pl->p_cx, 0);
    add_prop(req, pl->id, pl->p_cy, 0);
    add_prop(req, pl->id, pl->p_cw, PANEL_W);
    add_prop(req, pl->id, pl->p_ch, PANEL_H);
}

/* The first frame: modeset with the primary plane (synchronous), then the overlay on */
static int first_commit(void) {
    int ret = drmModeSetCrtc(fd, crtc_id, primary.bufs[primary.back].fb_id, 0, 0, &conn_id, 1, &mode);

    if (ret || !planes) {
        return ret;
    }

    drmModeAtomicReq *req = drmModeAtomicAlloc();

    add_plane_setup(req, &overlay);
    add_prop(req, overlay.id, overlay.p_fb, overlay.bufs[overlay.back].fb_id);
    ret = drmModeAtomicCommit(fd, req, 0, NULL);
    drmModeAtomicFree(req);
    return ret;
}

/**********************
 *   GLOBAL FUNCTIONS
 **********************/

bool drm_init(void) {
    /* Landscape blit (BOARD_FB_ROTATE_90=0) is only finished for fbdev: the
     * primary-plane waterfall and Walkie's portrait path still assume a
     * portrait panel. Fall back so panel_open() uses fbdev instead. */
#if !BOARD_FB_ROTATE_90
    err("BOARD_FB_ROTATE_90=0 needs fbdev, DRM is unused");
    return false;
#else
    drm_init_us = drm_mono_us();
    const char *path = getenv("DRM_CARD");

    if (path ? !open_card(path) : !open_card("/dev/dri/card0") && !open_card("/dev/dri/card1")) {
        err("no usable device, fbdev is used");
        return false;
    }

    drmSetClientCap(fd, DRM_CLIENT_CAP_UNIVERSAL_PLANES, 1);
    bool atomic_ok = drmSetClientCap(fd, DRM_CLIENT_CAP_ATOMIC, 1) == 0;
    primary_rgb565 = false;
    wf_pan_avail = false;
    wf_pan_active = false;
    wf_pan_disable = false;
    wf_pan_tested = false;
    planes = false;
    /* Probe 3-plane layout first: primary (zpos=0, RGB565), wf_plane (zpos=1, RGB565 2x-wide SRC_X ring),
     * overlay (zpos=2, ARGB8888 GUI — 1 alpha layer, honoring Allwinner DE1.0 NUM_ALPHA_LAYERS=1). */
    if (atomic_ok && find_plane(&primary, DRM_PLANE_TYPE_PRIMARY, DRM_FORMAT_RGB565, 0)) {
        if (find_plane(&wf_plane, DRM_PLANE_TYPE_OVERLAY, DRM_FORMAT_RGB565, primary.id) &&
            find_plane(&overlay, DRM_PLANE_TYPE_OVERLAY, DRM_FORMAT_ARGB8888, wf_plane.id))
        {
            planes = true;
            primary_rgb565 = true;
            wf_pan_avail = true;
        } else if (find_plane(&overlay, DRM_PLANE_TYPE_OVERLAY, DRM_FORMAT_ARGB8888, primary.id)) {
            planes = true;
            primary_rgb565 = true;
        }
    }
    if (!planes && atomic_ok &&
        find_plane(&primary, DRM_PLANE_TYPE_PRIMARY, DRM_FORMAT_XRGB8888, 0) &&
        find_plane(&overlay, DRM_PLANE_TYPE_OVERLAY, DRM_FORMAT_ARGB8888, primary.id))
    {
        planes = true;
    }

    uint32_t primary_fmt = primary_rgb565 ? DRM_FORMAT_RGB565 : DRM_FORMAT_XRGB8888;
    shadow = calloc(PANEL_W * PANEL_H, 4);
    wf_shadow = planes ? calloc(PANEL_W * PANEL_H, 4) : NULL;

    if (!shadow || (planes && !wf_shadow) || !alloc_plane(&primary, primary_fmt) ||
        (planes && !alloc_plane(&overlay, DRM_FORMAT_ARGB8888)))
    {
        err("buffers not allocated, fbdev is used");
        free_plane(&primary);
        free_plane(&overlay);
        free_plane(&wf_plane);
        free(shadow);
        free(wf_shadow);
        shadow = wf_shadow = NULL;
        primary_rgb565 = false;
        wf_pan_avail = false;
        close(fd);              /* also frees the dumb buffers and their fbs */
        fd = -1;
        return false;
    }
    if (wf_pan_avail && !alloc_buf_wh(&wf_plane.bufs[0], PANEL_W * 2, PANEL_H, DRM_FORMAT_RGB565)) {
        err("wf_plane 2x buffer alloc failed, falling back to 2-plane RGB565");
        free_plane(&wf_plane);
        wf_pan_avail = false;
    }
    gui = planes ? &overlay : &primary;

    /* Both buffers are empty: the first two frames copy the whole screen */
    frame[0].full = true;
    frame[1].full = true;

    fprintf(stderr, "drm: %ux%u, connector %u, crtc %u, %s (pri=%u ovl=%u wf=%u)\n",
            mode.hdisplay, mode.vdisplay, conn_id, crtc_id,
            planes ? (wf_pan_avail ? "3-plane: GUI(ARGB8888) + WF(RGB565 HW-pan) + PRI(RGB565)"
                      : primary_rgb565 ? "GUI on overlay (ARGB8888), waterfall on primary (RGB565 zero-copy)"
                                       : "GUI on overlay (ARGB8888), waterfall on primary (XRGB8888 zero-copy)")
                   : "one plane",
            primary.id, planes ? overlay.id : 0, wf_pan_avail ? wf_plane.id : 0);
    return true;
#endif /* BOARD_FB_ROTATE_90 */
}

bool drm_planes(void) {
    return planes;
}

bool drm_primary_is_rgb565(void) {
    return planes && primary_rgb565;
}

void drm_set_portrait(bool on) {
    portrait_mode = on;
    if (on && wf_pan_active) {
        wf_pan_disable = true;
    }
    frame[0].full = true;       /* both buffers get the whole GUI again */
    frame[1].full = true;
}

void drm_flush(lv_disp_drv_t * drv, const lv_area_t * area, lv_color_t * color_p) {
    if (portrait_mode) {
        /* Turned 180: the panel's native top is the side away from the knobs */
        if (area->x1 >= 0 && area->y1 >= 0 && area->x2 < PANEL_W && area->y2 < PANEL_H) {
            lv_area_t      p = { PANEL_W - 1 - area->x2, PANEL_H - 1 - area->y2,
                                 PANEL_W - 1 - area->x1, PANEL_H - 1 - area->y1 };
            const uint32_t *src = (const uint32_t *) color_p;

            for (int32_t y = area->y1; y <= area->y2; y++) {
                uint32_t *d = shadow + (PANEL_H - 1 - y) * PANEL_W + PANEL_W - 1 - area->x1;

                for (int32_t x = area->x1; x <= area->x2; x++) {
                    *d-- = *src++;
                }
            }
            rects_add(&frame[cur], &p);
        }
    } else if (area->x1 >= 0 && area->y1 >= 0 && area->x2 < LAND_W && area->y2 < LAND_H) {
#if BOARD_FB_ROTATE_90
        lv_area_t p = { area->y1, LAND_W - 1 - area->x2, area->y2, LAND_W - 1 - area->x1 };

        rotate_area(area, (const uint32_t *) color_p);
        rects_add(&frame[cur], &p);
#else
        copy_area(area, (const uint32_t *) color_p);
        rects_add(&frame[cur], area);
#endif
    }

    if (lv_disp_flush_is_last(drv)) {
        wait_flip();                    /* the back buffer was on screen until this flip */
        copy_rects(&gui->bufs[gui->back], &frame[cur ^ 1]);
        copy_rects(&gui->bufs[gui->back], &frame[cur]);
        gui->ready = true;
    }
    lv_disp_flush_ready(drv);
}

void drm_wf_present(const uint32_t *src, int32_t x, int32_t w) {
    drm_wf_present_ring(src, x, w, 0);
}

/* The strips presented (waterfall, spectrum) and the buffers that miss their latest
 * columns: those get them from wf_shadow just before they are shown (drm_commit),
 * unless the strip was presented again meanwhile. A range for all of them, copied
 * at the next present, also copied again the strips that present was redrawing. */
#define MAX_STRIPS 4
static struct {
    int32_t x, w;
    bool    stale[2];
} strips[MAX_STRIPS];
static int nstrips;

static inline void copy_xrgb_to_rgb565(uint16_t *dst, const uint32_t *src, int32_t n) {
    int32_t i = 0;
#ifdef __ARM_NEON
    /* lv_color32_t is (B, G, R, A) in memory -> DRM_FORMAT_RGB565 (R5<<11 | G6<<5 | B5) */
    for (; i + 8 <= n; i += 8) {
        uint8x8x4_t px  = vld4_u8((const uint8_t *)(src + i));
        uint16x8_t  out = vshll_n_u8(px.val[2], 8);
        out = vsriq_n_u16(out, vshll_n_u8(px.val[1], 8), 5);
        out = vsriq_n_u16(out, vshll_n_u8(px.val[0], 8), 11);
        vst1q_u16(dst + i, out);
    }
#endif
    for (; i < n; i++) {
        uint32_t c = src[i];
        dst[i] = (uint16_t)(((c >> 8) & 0xF800u) | ((c >> 5) & 0x07E0u) | ((c >> 3) & 0x001Fu));
    }
}

static void copy_cols_between(struct drm_buffer *dst, const struct drm_buffer *src, int32_t x, int32_t w) {
    size_t bpp = primary_rgb565 ? 2 : 4;
    size_t n   = (size_t)w * bpp;
    size_t off = (size_t)x * bpp;

    for (int32_t y = 0; y < PANEL_H; y++) {
        memcpy(dst->map + y * dst->pitch + off, src->map + y * src->pitch + off, n);
    }
}

/* Reconstruct cached 32-bit wf_shadow on demand (only for screenshots, screen rec, or remote browser) */
static void wf_shadow_sync(void) {
    if (!planes || !wf_shadow) {
        return;
    }
    const struct drm_buffer *buf = &primary.bufs[primary.ready ? primary.back : (primary.back ^ 1)];
    if (!primary_rgb565) {
        for (int32_t y = 0; y < PANEL_H; y++) {
            memcpy(wf_shadow + y * PANEL_W, buf->map + y * buf->pitch, PANEL_W * 4);
        }
    } else {
        for (int32_t y = 0; y < PANEL_H; y++) {
            const uint16_t *s = (const uint16_t *)(buf->map + y * buf->pitch);
            uint32_t       *d = wf_shadow + y * PANEL_W;
            for (int32_t x = 0; x < PANEL_W; x++) {
                uint16_t p = s[x];
                uint32_t r = ((p >> 11) & 0x1Fu); r = (r << 3) | (r >> 2);
                uint32_t g = ((p >> 5)  & 0x3Fu); g = (g << 2) | (g >> 4);
                uint32_t b = (p         & 0x1Fu); b = (b << 3) | (b >> 2);
                d[x] = 0xFF000000u | (r << 16) | (g << 8) | b;
            }
        }
    }
    if (wf_pan_active && wf_plane.bufs[0].map) {
        const struct drm_buffer *wb = &wf_plane.bufs[0];
        for (int32_t y = 0; y < PANEL_H; y++) {
            const uint16_t *s = (const uint16_t *)(wb->map + y * wb->pitch) + wf_pan_head;
            uint32_t       *d = wf_shadow + y * PANEL_W + wf_pan_x;
            for (int32_t x = 0; x < wf_pan_w; x++) {
                uint16_t p = s[x];
                uint32_t r = ((p >> 11) & 0x1Fu); r = (r << 3) | (r >> 2);
                uint32_t g = ((p >> 5)  & 0x3Fu); g = (g << 2) | (g >> 4);
                uint32_t b = (p         & 0x1Fu); b = (b << 3) | (b >> 2);
                d[x] = 0xFF000000u | (r << 16) | (g << 8) | b;
            }
        }
    }
}

void drm_wf_present_ring(const uint32_t *src, int32_t x, int32_t w, int32_t head) {
    int i, b;

    /* Portrait: no waterfall on the screen, the primary plane stays black */
    if (!planes || portrait_mode || x < 0 || w <= 0 || x + w > PANEL_W) {
        return;
    }
    /* If a 32-bit strip (e.g. 3D waterfall) draws into the wf_plane region, turn off wf_plane */
    if (wf_pan_active && x < wf_pan_x + wf_pan_w && x + w > wf_pan_x) {
        wf_pan_disable = true;
    }
    for (i = 0; i < nstrips && strips[i].x != x; i++) {}
    if (i == nstrips) {
        if (nstrips == MAX_STRIPS) {
            i = 0;              /* not expected: the oldest is forgotten */
        } else {
            nstrips++;
        }
        strips[i].x = x;
    }
    strips[i].w = w;

    /* Single-copy write directly from caller's ring into the primary back buffer (no wf_shadow copy) */
    wait_flip();
    b = primary.back;
    struct drm_buffer *buf = &primary.bufs[b];
    const int32_t tail = w - head;

    if (primary_rgb565) {
        for (int32_t y = 0; y < PANEL_H; y++) {
            const uint32_t *s = src + y * w;
            uint16_t       *d = (uint16_t *)(buf->map + y * buf->pitch) + x;
            if (tail > 0) copy_xrgb_to_rgb565(d, s + head, tail);
            if (head > 0) copy_xrgb_to_rgb565(d + tail, s, head);
        }
    } else {
        for (int32_t y = 0; y < PANEL_H; y++) {
            const uint32_t *s = src + y * w;
            uint32_t       *d = (uint32_t *)(buf->map + y * buf->pitch) + x;
            if (tail > 0) memcpy(d, s + head, (size_t)tail * 4);
            if (head > 0) memcpy(d + tail, s, (size_t)head * 4);
        }
    }
    strips[i].stale[b] = false;
    strips[i].stale[b ^ 1] = true;
    primary.ready = true;
}

void drm_wf_present_ring16(const uint16_t *src, int32_t x, int32_t w, int32_t head) {
    int i, b;

    if (!planes || !primary_rgb565 || portrait_mode || x < 0 || w <= 0 || x + w > PANEL_W) {
        return;
    }
    if (wf_pan_active && x < wf_pan_x + wf_pan_w && x + w > wf_pan_x) {
        wf_pan_disable = true;
    }
    for (i = 0; i < nstrips && strips[i].x != x; i++) {}
    if (i == nstrips) {
        if (nstrips == MAX_STRIPS) {
            i = 0;
        } else {
            nstrips++;
        }
        strips[i].x = x;
    }
    strips[i].w = w;

    wait_flip();
    b = primary.back;
    struct drm_buffer *buf = &primary.bufs[b];
    const int32_t tail = w - head;
    const size_t  tail_bytes = (size_t)tail * 2;
    const size_t  head_bytes = (size_t)head * 2;

    for (int32_t y = 0; y < PANEL_H; y++) {
        const uint16_t *s = src + y * w;
        uint16_t       *d = (uint16_t *)(buf->map + y * buf->pitch) + x;
        if (tail > 0) memcpy(d, s + head, tail_bytes);
        if (head > 0) memcpy(d + tail, s, head_bytes);
    }
    strips[i].stale[b] = false;
    strips[i].stale[b ^ 1] = true;
    primary.ready = true;
}

void drm_wf_present16(const uint16_t *src, int32_t x, int32_t w) {
    drm_wf_present_ring16(src, x, w, 0);
}

static void add_wf_pan_props(drmModeAtomicReq *req, int32_t x, int32_t w, int32_t head) {
    add_prop(req, wf_plane.id, wf_plane.p_crtc, crtc_id);
    add_prop(req, wf_plane.id, wf_plane.p_fb, wf_plane.bufs[0].fb_id);
    add_prop(req, wf_plane.id, wf_plane.p_sx, (uint64_t)head << 16);
    add_prop(req, wf_plane.id, wf_plane.p_sy, 0);
    add_prop(req, wf_plane.id, wf_plane.p_sw, (uint64_t)w << 16);
    add_prop(req, wf_plane.id, wf_plane.p_sh, (uint64_t)PANEL_H << 16);
    add_prop(req, wf_plane.id, wf_plane.p_cx, (uint64_t)x);
    add_prop(req, wf_plane.id, wf_plane.p_cy, 0);
    add_prop(req, wf_plane.id, wf_plane.p_cw, (uint64_t)w);
    add_prop(req, wf_plane.id, wf_plane.p_ch, (uint64_t)PANEL_H);
}

void drm_wf_pan_hide(void) {
    if (wf_pan_active) {
        wf_pan_disable = true;
    }
}

void drm_wf_pan_present16(const uint16_t *src, int32_t x, int32_t w, int32_t head, int32_t new_cols) {
    if (!wf_pan_avail || portrait_mode || x < 0 || w <= 0 || x + w > PANEL_W) {
        drm_wf_present_ring16(src, x, w, head);
        return;
    }

    /* On first use after modeset, probe hardware SRC_X panning via ATOMIC_TEST_ONLY so any
     * kernel/driver restriction degrades cleanly to 2-plane RGB565 without ever dropping a frame. */
    if (!wf_pan_tested && crtc_set) {
        drmModeAtomicReq *treq = drmModeAtomicAlloc();
        int32_t test_head = (w > 1) ? 1 : 0;
        add_wf_pan_props(treq, x, w, test_head);
        int tret = drmModeAtomicCommit(fd, treq, DRM_MODE_ATOMIC_TEST_ONLY, NULL);
        drmModeAtomicFree(treq);
        if (tret != 0) {
            err("wf_plane SRC_X rejected (%s), falling back to 2-plane RGB565", strerror(errno));
            wf_pan_avail = false;
            drm_wf_present_ring16(src, x, w, head);
            return;
        }
        wf_pan_tested = true;
        uint32_t per = drm_vblank_period_us();
        fprintf(stderr, "drm: wf_plane HW SRC_X panning verified on plane %u (x=%d w=%d), mode clock=%u htot=%u vtot=%u vblank=%u us (%.3f Hz)\n",
                wf_plane.id, x, w, mode.clock, mode.htotal, mode.vtotal, per, 1e6 / (double)per);
        /* Probe whether sun4i-drm accepts fractional 16.16 SRC_X on wf_plane (diagnostic) */
        drmModeAtomicReq *freq = drmModeAtomicAlloc();
        add_wf_pan_props(freq, x, w, test_head);
        add_prop(freq, wf_plane.id, wf_plane.p_sx, ((uint64_t)test_head << 16) | 0x8000ULL);
        int fret = drmModeAtomicCommit(fd, freq, DRM_MODE_ATOMIC_TEST_ONLY, NULL);
        drmModeAtomicFree(freq);
        fprintf(stderr, "drm: wf_plane fractional SRC_X probe: %s\n", fret == 0 ? "accepted" : "rejected");
    }

    wait_flip();
    struct drm_buffer *buf = &wf_plane.bufs[0];
    bool incremental = wf_pan_active && !wf_pan_disable && x == wf_pan_x && w == wf_pan_w &&
                       new_cols > 0 && new_cols < w;

    if (incremental) {
        /* Hot path (99% of frames): write ONLY the new column(s) mirrored at col and col+w (~3.2 KB vs 448 KB!) */
        for (int32_t c = 0; c < new_cols; c++) {
            int32_t col = (head + c) % w;
            int32_t col2 = col + w;
            for (int32_t y = 0; y < PANEL_H; y++) {
                uint16_t px = src[y * w + col];
                uint16_t *d = (uint16_t *)(buf->map + y * buf->pitch);
                d[col]  = px;
                d[col2] = px;
            }
        }
    } else {
        /* Full upload (first frame, VFO tune slide, zoom/palette/height change): mirror 0..w-1 at w..2w-1 */
        const size_t row_bytes = (size_t)w * 2;
        for (int32_t y = 0; y < PANEL_H; y++) {
            const uint16_t *s = src + y * w;
            uint16_t       *d = (uint16_t *)(buf->map + y * buf->pitch);
            memcpy(d, s, row_bytes);
            memcpy(d + w, s, row_bytes);
        }
        wf_pan_x = x;
        wf_pan_w = w;
    }

    wf_pan_head    = head;
    wf_pan_active  = true;
    wf_pan_disable = false;
    wf_plane.ready = true;
}

void drm_set_modeset_cb(void (*cb)(void)) {
    modeset_cb = cb;
}

uint32_t drm_frame_ms(void) {
    return mode.vrefresh ? (1000 + mode.vrefresh - 1) / mode.vrefresh : 17;
}

void drm_commit(void) {
    static bool failed;
    int         ret;

    if (fd < 0 || !(gui->ready || (planes && (primary.ready || wf_plane.ready || wf_pan_disable)))) {
        return;
    }
    wait_flip();
    if (planes && primary.ready) {
        for (int i = 0; i < nstrips; i++) {
            if (strips[i].stale[primary.back]) {
                copy_cols_between(&primary.bufs[primary.back], &primary.bufs[primary.back ^ 1],
                                  strips[i].x, strips[i].w);
                strips[i].stale[primary.back] = false;
            }
        }
    }

    bool was_set = crtc_set;
    if (!crtc_set) {
        ret = first_commit();
        crtc_set = ret == 0;
        if (crtc_set && modeset_cb) {
            modeset_cb();
        }
    } else if (planes) {
        drmModeAtomicReq *req = drmModeAtomicAlloc();

        if (overlay.ready) {
            add_prop(req, overlay.id, overlay.p_fb, overlay.bufs[overlay.back].fb_id);
        }
        if (primary.ready) {
            add_prop(req, primary.id, primary.p_fb, primary.bufs[primary.back].fb_id);
        }
        if (wf_pan_disable) {
            add_prop(req, wf_plane.id, wf_plane.p_fb, 0);
            add_prop(req, wf_plane.id, wf_plane.p_crtc, 0);
        } else if (wf_plane.ready) {
            add_wf_pan_props(req, wf_pan_x, wf_pan_w, wf_pan_head);
        }
        /* shown at the next vblank, the event clears flip_pending */
        ret = drmModeAtomicCommit(fd, req, DRM_MODE_ATOMIC_NONBLOCK | DRM_MODE_PAGE_FLIP_EVENT, NULL);
        drmModeAtomicFree(req);
        flip_pending = ret == 0;
    } else {
        ret = drmModePageFlip(fd, crtc_id, primary.bufs[primary.back].fb_id, DRM_MODE_PAGE_FLIP_EVENT, NULL);
        flip_pending = ret == 0;
    }

    if (ret) {
        if (!failed) {
            err("%s: %s", crtc_set ? "commit" : "set crtc", strerror(errno));
        }
        failed = true;
        /* Not shown, buffers not swapped: both get the whole GUI once commits work again */
        frame[0].full = true;
        frame[1].full = true;
        return;
    }
    failed = false;

    if (gui->ready) {
        gui->ready = false;
        gui->back ^= 1;
        /* this frame becomes the previous one */
        cur ^= 1;
        frame[cur].cnt = 0;
        frame[cur].full = false;
    }
    if (planes && primary.ready) {
        primary.ready = false;
        primary.back ^= 1;
    }
    if (planes && was_set) {
        if (wf_pan_disable) {
            wf_pan_active = false;
            wf_pan_disable = false;
        }
        wf_plane.ready = false;
    }
}

bool drm_dump(const char *path) {
    FILE *f;
    bool  ok;

    if (!shadow || !(f = fopen(path, "wb"))) {
        return false;
    }
    if (planes) {
        /* What the panel shows: the GUI over the waterfall */
        static uint32_t row[PANEL_W];

        wf_shadow_sync();
        ok = true;
        for (int32_t y = 0; y < PANEL_H && ok; y++) {
            drm_blend_under(row, shadow + y * PANEL_W, wf_shadow + y * PANEL_W, PANEL_W);
            ok = fwrite(row, 4, PANEL_W, f) == PANEL_W;
        }
    } else {
        ok = fwrite(shadow, 4, PANEL_W * PANEL_H, f) == PANEL_W * PANEL_H;
    }
    return fclose(f) == 0 && ok;
}

/* t (ARGB) over b (XRGB) */
static inline uint32_t blend_under(uint32_t t, uint32_t b) {
    uint32_t a = t >> 24;

    if (a == 255) {
        return t;
    }
    if (a == 0) {
        return b | 0xff000000;
    }
    uint32_t r = (((t >> 16) & 0xff) * a + ((b >> 16) & 0xff) * (255 - a) + 127) / 255;
    uint32_t g = (((t >> 8) & 0xff) * a + ((b >> 8) & 0xff) * (255 - a) + 127) / 255;
    uint32_t bl = ((t & 0xff) * a + (b & 0xff) * (255 - a) + 127) / 255;

    return 0xff000000 | (r << 16) | (g << 8) | bl;
}

void drm_blend_under(uint32_t *dst, const uint32_t *top, const uint32_t *bottom, int32_t n) {
    for (int32_t i = 0; i < n; i++) {
        dst[i] = blend_under(top[i], bottom[i]);
    }
}

const uint32_t * drm_wf_pixels(void) {
    if (!planes) {
        return NULL;
    }
    wf_shadow_sync();
    return wf_shadow;
}

bool drm_under_copy(uint32_t *under) {
    if (!planes) {
        return false;
    }
    wf_shadow_sync();
    memcpy(under, wf_shadow, (size_t) PANEL_W * PANEL_H * 4);
    return true;
}

/* Only where the GUI is see-through is the plane's picture read: its pixels along a landscape row are a panel row
 * apart, and most of the GUI is not see-through */
void drm_compose_landscape_from(uint32_t *px, const uint32_t *under) {
    for (int32_t y = 0; y < LAND_H; y++) {
        uint32_t *row = px + y * LAND_W;

        for (int32_t x = 0; x < LAND_W; x++) {
            uint32_t t = row[x];

            if ((t >> 24) == 255) {
                continue;
            }
#if BOARD_FB_ROTATE_90
            row[x] = blend_under(t, under[(LAND_W - 1 - x) * PANEL_W + y]);
#else
            row[x] = blend_under(t, under[y * PANEL_W + x]);
#endif
        }
    }
}

void drm_compose_landscape(uint32_t *px) {
    if (!planes) {
        return;
    }
    wf_shadow_sync();
    drm_compose_landscape_from(px, wf_shadow);
}

#endif
