/*
 *  SPDX-License-Identifier: LGPL-2.1-or-later
 *
 *  Mali-400 MP2 (lima) OpenGL ES 2.0 3D Waterfall renderer.
 *  Loads libgbm / libEGL / libGLESv2 dynamically via dlopen() so the same binary
 *  runs cleanly on both Mesa-enabled and non-Mesa SD cards (falling back to the
 *  native RGB565 CPU 3D renderer when Mesa/lima is unavailable).
 */
#pragma once

#include <stdbool.h>
#include <stdint.h>

#define WF3D_GL_MAX_TRACES 64
#define WF3D_GL_COLS       200  /* frequency vertices across 800 px (4 px/col, max-pooled so narrow carriers never alias) */
#define WF3D_GL_MAX_REFS   16

typedef struct {
    int32_t  h;                 /* 3D drawable height (height - strip) */
    int32_t  stride;            /* portrait row stride in uint16_t pixels (full waterfall height) */
    int32_t  strip;             /* close-up strip height at top of wfp16 */
    float    hv;                /* visible 3D height above bottom buttons/labels */
    float    amp;               /* front trace max height in px */
    float    rise;              /* back trace foot rise above front in px */
    float    shrink;            /* back trace horizontal scale factor */
    float    cx;                /* vanishing point x in landscape px (0..799) */
    float    phase;             /* sub-row glide phase 0..1 */
    int32_t  n_traces;          /* number of valid traces in levels[] (0 = newest/front) */
    int32_t  span;              /* total trace span (depth) */
    uint32_t panel_bg;          /* XRGB8888 panel background colour */
    uint32_t accent;            /* XRGB8888 newest-trace glow accent colour */
    const uint32_t *palette;    /* 256-entry XRGB8888 waterfall/3D colour LUT */
    const uint8_t  *levels[WF3D_GL_MAX_TRACES]; /* each points to 800 landscape level bytes (0..255) */
    const float    *peaks;      /* optional 800-entry held peak levels (0..255) or NULL */
    const int32_t  *ref_x;      /* frequency scale reference x positions (0..799) */
    int32_t         n_refs;
} wf3d_gl_frame_t;

/* Called on the wf_3d worker thread: initializes headless GBM+EGL+GLES2 on /dev/dri/renderD128 (lima).
 * Safe to call repeatedly; returns true if Mali-400 GLES2 acceleration is active. */
bool wf3d_gl_init(void);

/* True once Mali-400 GLES2 has initialized cleanly (thread-safe atomic read). */
bool wf3d_gl_active(void);

/* Render one perspective-shaded 3D waterfall frame on the Mali-400 MP2 into portrait RGB565 buf16.
 * Returns true on success; false falls back to CPU RGB565 d3_draw(). */
bool wf3d_gl_draw(uint16_t *buf16, const wf3d_gl_frame_t *f);
