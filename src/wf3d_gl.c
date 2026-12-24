/*
 *  SPDX-License-Identifier: LGPL-2.1-or-later
 *
 *  Mali-400 MP2 (lima) OpenGL ES 2.0 3D Waterfall Engine (src/wf3d_gl.c)
 *
 *  Renders a true perspective-shaded 3D RF terrain mesh with hardware depth testing,
 *  directional surface lighting, specular peak rim glow, exponential depth fog,
 *  translucent perspective grid/walls, and glowing front crest/peak traces directly
 *  into portrait RGB565 format (matching wfp16 with zero CPU rotation).
 *
 *  Designed specifically for ARM Mali-400 MP2 (Utgard / lima):
 *   - No vertex texture fetch (GL_MAX_VERTEX_TEXTURE_IMAGE_UNITS == 0 on Mali-400 GP)
 *   - Pure mediump fragment shaders for peak PP0+PP1 dual-core throughput
 *   - Headless surfaceless EGL + GBM on /dev/dri/renderD128 (zero X11/Wayland)
 *   - Runtime dlopen() with automatic fallback to CPU RGB565 if Mesa is absent
 */
#include "wf3d_gl.h"

#include <dlfcn.h>
#include <fcntl.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define LAND_W 800
#define MAX_H  480

/* ---- Minimal EGL / GLES2 / GBM ABI definitions (avoids build-time Mesa header requirement) ---- */
typedef int32_t  khronos_int32_t;
typedef uint32_t khronos_uint32_t;
typedef float    khronos_float_t;
typedef intptr_t khronos_ssize_t;

typedef void *EGLDisplay;
typedef void *EGLConfig;
typedef void *EGLContext;
typedef void *EGLSurface;
typedef void *EGLNativeDisplayType;
typedef unsigned int EGLBoolean;
typedef unsigned int EGLenum;
typedef int32_t EGLint;

#define EGL_FALSE                   0
#define EGL_TRUE                    1
#define EGL_NO_DISPLAY              ((EGLDisplay)0)
#define EGL_NO_CONTEXT              ((EGLContext)0)
#define EGL_NO_SURFACE              ((EGLSurface)0)
#define EGL_NONE                    0x3038
#define EGL_RENDERABLE_TYPE         0x3040
#define EGL_OPENGL_ES2_BIT          0x0004
#define EGL_OPENGL_ES_API           0x30A0
#define EGL_CONTEXT_CLIENT_VERSION  0x3098
#define EGL_RED_SIZE                0x3024
#define EGL_GREEN_SIZE              0x3023
#define EGL_BLUE_SIZE               0x3022
#define EGL_DEPTH_SIZE              0x3025
#define EGL_EXTENSIONS              0x3055

typedef unsigned int   GLenum;
typedef unsigned char  GLboolean;
typedef unsigned int   GLbitfield;
typedef int            GLint;
typedef unsigned int   GLuint;
typedef int            GLsizei;
typedef float          GLfloat;
typedef float          GLclampf;
typedef char           GLchar;
typedef khronos_ssize_t GLsizeiptr;

#define GL_FALSE                    0
#define GL_TRUE                     1
#define GL_DEPTH_BUFFER_BIT         0x00000100
#define GL_COLOR_BUFFER_BIT         0x00004000
#define GL_LINES                    0x0001
#define GL_LINE_STRIP               0x0003
#define GL_TRIANGLES                0x0004
#define GL_SRC_ALPHA                0x0302
#define GL_ONE                      1
#define GL_ONE_MINUS_SRC_ALPHA      0x0303
#define GL_DEPTH_TEST               0x0B71
#define GL_BLEND                    0x0BE2
#define GL_PACK_ALIGNMENT           0x0D05
#define GL_UNPACK_ALIGNMENT         0x0CF5
#define GL_TEXTURE_2D               0x0DE1
#define GL_UNSIGNED_BYTE            0x1401
#define GL_UNSIGNED_SHORT           0x1403
#define GL_FLOAT                    0x1406
#define GL_RGB                      0x1907
#define GL_RGBA                     0x1908
#define GL_UNSIGNED_SHORT_5_6_5     0x8363
#define GL_RGB565                   0x8D62
#define GL_DEPTH_COMPONENT16        0x81A5
#define GL_VENDOR                   0x1F00
#define GL_RENDERER                 0x1F01
#define GL_VERSION                  0x1F02
#define GL_NEAREST                  0x2600
#define GL_LINEAR                   0x2601
#define GL_TEXTURE_MAG_FILTER       0x2800
#define GL_TEXTURE_MIN_FILTER       0x2801
#define GL_TEXTURE_WRAP_S           0x2802
#define GL_TEXTURE_WRAP_T           0x2803
#define GL_CLAMP_TO_EDGE            0x812F
#define GL_TEXTURE0                 0x84C0
#define GL_ARRAY_BUFFER             0x8892
#define GL_ELEMENT_ARRAY_BUFFER     0x8893
#define GL_STATIC_DRAW              0x88E4
#define GL_STREAM_DRAW              0x88E0
#define GL_FRAGMENT_SHADER          0x8B30
#define GL_VERTEX_SHADER            0x8B31
#define GL_COMPILE_STATUS           0x8B81
#define GL_LINK_STATUS              0x8B82
#define GL_FRAMEBUFFER              0x8D40
#define GL_RENDERBUFFER             0x8D41
#define GL_COLOR_ATTACHMENT0        0x8CE0
#define GL_DEPTH_ATTACHMENT         0x8D00
#define GL_FRAMEBUFFER_COMPLETE     0x8CD5

struct gbm_device;

/* ---- Dynamically loaded entry points ---- */
static struct {
    struct gbm_device *(*gbm_create_device)(int fd);
    void (*gbm_device_destroy)(struct gbm_device *gbm);

    EGLDisplay (*eglGetDisplay)(EGLNativeDisplayType display_id);
    EGLBoolean (*eglInitialize)(EGLDisplay dpy, EGLint *major, EGLint *minor);
    EGLBoolean (*eglBindAPI)(EGLenum api);
    EGLBoolean (*eglChooseConfig)(EGLDisplay dpy, const EGLint *attrib_list, EGLConfig *configs, EGLint config_size, EGLint *num_config);
    EGLContext (*eglCreateContext)(EGLDisplay dpy, EGLConfig config, EGLContext share_context, const EGLint *attrib_list);
    EGLBoolean (*eglMakeCurrent)(EGLDisplay dpy, EGLSurface draw, EGLSurface read, EGLContext ctx);

    const unsigned char *(*glGetString)(GLenum name);
    void (*glViewport)(GLint x, GLint y, GLsizei width, GLsizei height);
    void (*glClearColor)(GLclampf red, GLclampf green, GLclampf blue, GLclampf alpha);
    void (*glClear)(GLbitfield mask);
    void (*glEnable)(GLenum cap);
    void (*glDisable)(GLenum cap);
    void (*glDepthMask)(GLboolean flag);
    void (*glBlendFunc)(GLenum sfactor, GLenum dfactor);
    void (*glLineWidth)(GLfloat width);
    void (*glPixelStorei)(GLenum pname, GLint param);
    void (*glReadPixels)(GLint x, GLint y, GLsizei width, GLsizei height, GLenum format, GLenum type, void *pixels);
    void (*glFinish)(void);

    void (*glGenFramebuffers)(GLsizei n, GLuint *framebuffers);
    void (*glBindFramebuffer)(GLenum target, GLuint framebuffer);
    void (*glFramebufferRenderbuffer)(GLenum target, GLenum attachment, GLenum renderbuffertarget, GLuint renderbuffer);
    GLenum (*glCheckFramebufferStatus)(GLenum target);
    void (*glGenRenderbuffers)(GLsizei n, GLuint *renderbuffers);
    void (*glBindRenderbuffer)(GLenum target, GLuint renderbuffer);
    void (*glRenderbufferStorage)(GLenum target, GLenum internalformat, GLsizei width, GLsizei height);

    void (*glGenTextures)(GLsizei n, GLuint *textures);
    void (*glBindTexture)(GLenum target, GLuint texture);
    void (*glActiveTexture)(GLenum texture);
    void (*glTexParameteri)(GLenum target, GLenum pname, GLint param);
    void (*glTexImage2D)(GLenum target, GLint level, GLint internalformat, GLsizei width, GLsizei height, GLint border, GLenum format, GLenum type, const void *pixels);

    void (*glGenBuffers)(GLsizei n, GLuint *buffers);
    void (*glBindBuffer)(GLenum target, GLuint buffer);
    void (*glBufferData)(GLenum target, GLsizeiptr size, const void *data, GLenum usage);

    GLuint (*glCreateShader)(GLenum type);
    void (*glShaderSource)(GLuint shader, GLsizei count, const GLchar *const *string, const GLint *length);
    void (*glCompileShader)(GLuint shader);
    void (*glGetShaderiv)(GLuint shader, GLenum pname, GLint *params);
    void (*glGetShaderInfoLog)(GLuint shader, GLsizei bufSize, GLsizei *length, GLchar *infoLog);
    GLuint (*glCreateProgram)(void);
    void (*glAttachShader)(GLuint program, GLuint shader);
    void (*glBindAttribLocation)(GLuint program, GLuint index, const GLchar *name);
    void (*glLinkProgram)(GLuint program);
    void (*glGetProgramiv)(GLuint program, GLenum pname, GLint *params);
    void (*glGetProgramInfoLog)(GLuint program, GLsizei bufSize, GLsizei *length, GLchar *infoLog);
    void (*glUseProgram)(GLuint program);
    GLint (*glGetUniformLocation)(GLuint program, const GLchar *name);
    void (*glUniform1i)(GLint location, GLint v0);
    void (*glUniform1f)(GLint location, GLfloat v0);
    void (*glUniform2f)(GLint location, GLfloat v0, GLfloat v1);
    void (*glUniform3f)(GLint location, GLfloat v0, GLfloat v1, GLfloat v2);
    void (*glUniform4f)(GLint location, GLfloat v0, GLfloat v1, GLfloat v2, GLfloat v3);
    void (*glEnableVertexAttribArray)(GLuint index);
    void (*glDisableVertexAttribArray)(GLuint index);
    void (*glVertexAttribPointer)(GLuint index, GLint size, GLenum type, GLboolean normalized, GLsizei stride, const void *pointer);
    void (*glDrawArrays)(GLenum mode, GLint first, GLsizei count);
    void (*glDrawElements)(GLenum mode, GLsizei count, GLenum type, const void *indices);
} gl;

/* ---- GLSL ES 1.00 Shaders (Mali-400 MP2 tuned, portrait 90 deg CCW built into vertex transform) ---- */

/* Terrain vertex shader:
 * a_pos = (u_norm [0..1 left->right], t_depth [0..1 front->back], lvl_norm [0..1], slope_x [-1..+1])
 * Projects into landscape (lx, ly) using exact OpenX6X00 perspective parameters, then rotates 90 CCW
 * straight into portrait FBO coordinates (ndc_x = ly_ndc, ndc_y = -lx_ndc). */
static const char *TERRAIN_VS =
    "attribute vec4 a_pos;\n"
    "uniform vec4 u_proj;\n"    /* x=cx_px, y=hv_px, z=rise_px, w=shrink */
    "uniform vec2 u_dim;\n"     /* x=amp_px, y=h_px */
    "varying mediump float v_lvl;\n"
    "varying mediump float v_t;\n"
    "varying mediump float v_slope;\n"
    "void main() {\n"
    "    float u = a_pos.x;\n"
    "    float t = a_pos.y;\n"
    "    float lv = a_pos.z;\n"
    "    float s = 1.0 - (1.0 - u_proj.w) * t;\n"
    "    float foot = u_proj.y - 2.0 - t * u_proj.z;\n"
    "    float lx = u_proj.x + (u * 799.0 - u_proj.x) * s;\n"
    "    float ly = foot - lv * u_dim.x * s;\n"
    "    float lx_ndc = (lx / 399.5) - 1.0;\n"
    "    float ly_ndc = (ly / (u_dim.y * 0.5)) - 1.0;\n"
    "    float z_ndc = t * 1.8 - 0.9;\n"
    "    gl_Position = vec4(ly_ndc, -lx_ndc, z_ndc, 1.0);\n"
    "    v_lvl = lv;\n"
    "    v_t = t;\n"
    "    v_slope = a_pos.w;\n"
    "}\n";

/* Terrain fragment shader (pure mediump for Mali-400 PP0+PP1):
 * Palette LUT lookup + directional key lighting + subtle cyan/gold rim + exponential depth fog */
static const char *TERRAIN_FS =
    "precision mediump float;\n"
    "uniform sampler2D u_pal;\n"
    "uniform vec3 u_bg;\n"
    "uniform vec3 u_accent;\n"
    "varying mediump float v_lvl;\n"
    "varying mediump float v_t;\n"
    "varying mediump float v_slope;\n"
    "void main() {\n"
    "    vec3 base = texture2D(u_pal, vec2(clamp(v_lvl, 0.0, 1.0), 0.5)).rgb;\n"
    "    float shade = clamp(0.76 + 0.34 * v_slope + 0.28 * v_lvl, 0.45, 1.35);\n"
    "    vec3 lit = base * shade;\n"
    "    float crest = smoothstep(0.62, 1.0, v_lvl) * (1.0 - 0.55 * v_t);\n"
    "    lit += u_accent * (crest * 0.22);\n"
    "    float fog = clamp(1.0 - v_t * 0.72, 0.20, 1.0);\n"
    "    vec3 col = mix(u_bg, lit, fog);\n"
    "    gl_FragColor = vec4(col, 1.0);\n"
    "}\n";

/* Line shader (grid floor, reference frequency lines, side/back walls, glowing front crest & peaks):
 * a_lpos = (lx_px, ly_px, z_ndc, alpha) */
static const char *LINE_VS =
    "attribute vec4 a_lpos;\n"
    "uniform float u_h;\n"
    "varying mediump float v_a;\n"
    "void main() {\n"
    "    float lx_ndc = (a_lpos.x / 399.5) - 1.0;\n"
    "    float ly_ndc = (a_lpos.y / (u_h * 0.5)) - 1.0;\n"
    "    gl_Position = vec4(ly_ndc, -lx_ndc, a_lpos.z, 1.0);\n"
    "    v_a = a_lpos.w;\n"
    "}\n";

static const char *LINE_FS =
    "precision mediump float;\n"
    "uniform vec3 u_color;\n"
    "varying mediump float v_a;\n"
    "void main() {\n"
    "    gl_FragColor = vec4(u_color, v_a);\n"
    "}\n";

/* ---- Renderer state (owned exclusively by wf_3d worker thread) ---- */
static atomic_bool gl_is_active = false;
static bool        gl_tried = false;
static int         render_fd = -1;
static struct gbm_device *gbm_dev = NULL;
static EGLDisplay  egl_dpy = EGL_NO_DISPLAY;
static EGLContext  egl_ctx = EGL_NO_CONTEXT;

static GLuint      fbo = 0, rbo_color = 0, rbo_depth = 0;
static int32_t     fbo_h = 0;
static GLuint      pal_tex = 0;
static const uint32_t *pal_src = NULL;
static uint32_t    pal_sig = 0;

static GLuint      prog_terrain = 0, prog_line = 0;
static GLint       u_t_proj, u_t_dim, u_t_pal, u_t_bg, u_t_accent;
static GLint       u_l_h, u_l_color;

static GLuint      vbo_terrain = 0, ibo_terrain = 0, vbo_lines = 0;
static int32_t     ibo_rows = 0;
static uint16_t   *read_tmp = NULL;

typedef struct { float x, y, z, w; } gl_vec4_t;
static gl_vec4_t   terrain_verts[WF3D_GL_MAX_TRACES * WF3D_GL_COLS];
static uint16_t    terrain_idx[(WF3D_GL_MAX_TRACES - 1) * (WF3D_GL_COLS - 1) * 6];
static gl_vec4_t   line_verts[WF3D_GL_COLS * 4 + 128];

static bool load_syms(void) {
    void *lgbm  = dlopen("libgbm.so.1", RTLD_LAZY | RTLD_LOCAL);
    void *legl  = dlopen("libEGL.so.1", RTLD_LAZY | RTLD_LOCAL);
    void *lgles = dlopen("libGLESv2.so.2", RTLD_LAZY | RTLD_LOCAL);
    if (!lgbm || !legl || !lgles) {
        fprintf(stderr, "wf3d_gl: Mesa/GBM/GLES2 not installed (using native RGB565 CPU 3D)\n");
        return false;
    }
#define LOAD(lib, sym) do { gl.sym = dlsym((lib), #sym); if (!gl.sym) { fprintf(stderr, "wf3d_gl: missing %s\n", #sym); return false; } } while (0)
    LOAD(lgbm,  gbm_create_device);
    LOAD(lgbm,  gbm_device_destroy);
    LOAD(legl,  eglGetDisplay);
    LOAD(legl,  eglInitialize);
    LOAD(legl,  eglBindAPI);
    LOAD(legl,  eglChooseConfig);
    LOAD(legl,  eglCreateContext);
    LOAD(legl,  eglMakeCurrent);
    LOAD(lgles, glGetString);
    LOAD(lgles, glViewport);
    LOAD(lgles, glClearColor);
    LOAD(lgles, glClear);
    LOAD(lgles, glEnable);
    LOAD(lgles, glDisable);
    LOAD(lgles, glDepthMask);
    LOAD(lgles, glBlendFunc);
    LOAD(lgles, glLineWidth);
    LOAD(lgles, glPixelStorei);
    LOAD(lgles, glReadPixels);
    LOAD(lgles, glFinish);
    LOAD(lgles, glGenFramebuffers);
    LOAD(lgles, glBindFramebuffer);
    LOAD(lgles, glFramebufferRenderbuffer);
    LOAD(lgles, glCheckFramebufferStatus);
    LOAD(lgles, glGenRenderbuffers);
    LOAD(lgles, glBindRenderbuffer);
    LOAD(lgles, glRenderbufferStorage);
    LOAD(lgles, glGenTextures);
    LOAD(lgles, glBindTexture);
    LOAD(lgles, glActiveTexture);
    LOAD(lgles, glTexParameteri);
    LOAD(lgles, glTexImage2D);
    LOAD(lgles, glGenBuffers);
    LOAD(lgles, glBindBuffer);
    LOAD(lgles, glBufferData);
    LOAD(lgles, glCreateShader);
    LOAD(lgles, glShaderSource);
    LOAD(lgles, glCompileShader);
    LOAD(lgles, glGetShaderiv);
    LOAD(lgles, glGetShaderInfoLog);
    LOAD(lgles, glCreateProgram);
    LOAD(lgles, glAttachShader);
    LOAD(lgles, glBindAttribLocation);
    LOAD(lgles, glLinkProgram);
    LOAD(lgles, glGetProgramiv);
    LOAD(lgles, glGetProgramInfoLog);
    LOAD(lgles, glUseProgram);
    LOAD(lgles, glGetUniformLocation);
    LOAD(lgles, glUniform1i);
    LOAD(lgles, glUniform1f);
    LOAD(lgles, glUniform2f);
    LOAD(lgles, glUniform3f);
    LOAD(lgles, glUniform4f);
    LOAD(lgles, glEnableVertexAttribArray);
    LOAD(lgles, glDisableVertexAttribArray);
    LOAD(lgles, glVertexAttribPointer);
    LOAD(lgles, glDrawArrays);
    LOAD(lgles, glDrawElements);
#undef LOAD
    return true;
}

static GLuint compile_shader(GLenum type, const char *src) {
    GLuint s = gl.glCreateShader(type);
    gl.glShaderSource(s, 1, &src, NULL);
    gl.glCompileShader(s);
    GLint ok = 0;
    gl.glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[512];
        gl.glGetShaderInfoLog(s, sizeof(log), NULL, log);
        fprintf(stderr, "wf3d_gl: shader compile error: %s\n", log);
        return 0;
    }
    return s;
}

static GLuint link_program(const char *vs_src, const char *fs_src, const char *attr0) {
    GLuint vs = compile_shader(GL_VERTEX_SHADER, vs_src);
    GLuint fs = compile_shader(GL_FRAGMENT_SHADER, fs_src);
    if (!vs || !fs) return 0;
    GLuint p = gl.glCreateProgram();
    gl.glAttachShader(p, vs);
    gl.glAttachShader(p, fs);
    gl.glBindAttribLocation(p, 0, attr0);
    gl.glLinkProgram(p);
    GLint ok = 0;
    gl.glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[512];
        gl.glGetProgramInfoLog(p, sizeof(log), NULL, log);
        fprintf(stderr, "wf3d_gl: program link error: %s\n", log);
        return 0;
    }
    return p;
}

static bool ensure_fbo(int32_t h) {
    if (h <= 0 || h > MAX_H) return false;
    if (fbo && fbo_h == h) return true;
    if (!fbo) {
        gl.glGenFramebuffers(1, &fbo);
        gl.glGenRenderbuffers(1, &rbo_color);
        gl.glGenRenderbuffers(1, &rbo_depth);
    }
    gl.glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    gl.glBindRenderbuffer(GL_RENDERBUFFER, rbo_color);
    gl.glRenderbufferStorage(GL_RENDERBUFFER, GL_RGB565, h, LAND_W);
    gl.glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rbo_color);

    gl.glBindRenderbuffer(GL_RENDERBUFFER, rbo_depth);
    gl.glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT16, h, LAND_W);
    gl.glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, rbo_depth);

    GLenum st = gl.glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if (st != GL_FRAMEBUFFER_COMPLETE) {
        fprintf(stderr, "wf3d_gl: FBO incomplete (0x%x) for %dx%d\n", st, h, LAND_W);
        return false;
    }
    fbo_h = h;
    return true;
}

static void sync_palette(const uint32_t *pal) {
    if (!pal) return;
    uint32_t sig = pal[0] ^ (pal[85] << 1) ^ (pal[170] << 2) ^ (pal[255] << 3);
    if (pal_src == pal && pal_sig == sig) return;
    uint8_t rgba[256 * 4];
    for (int i = 0; i < 256; i++) {
        uint32_t c = pal[i];
        rgba[i * 4 + 0] = (c >> 16) & 0xff;
        rgba[i * 4 + 1] = (c >> 8) & 0xff;
        rgba[i * 4 + 2] = c & 0xff;
        rgba[i * 4 + 3] = 255;
    }
    gl.glActiveTexture(GL_TEXTURE0);
    gl.glBindTexture(GL_TEXTURE_2D, pal_tex);
    gl.glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    gl.glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 256, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, rgba);
    pal_src = pal;
    pal_sig = sig;
}

static void ensure_ibo(int32_t n_rows) {
    if (n_rows < 2 || n_rows > WF3D_GL_MAX_TRACES || n_rows == ibo_rows) return;
    int32_t k = 0;
    for (int32_t r = 0; r < n_rows - 1; r++) {
        uint16_t a0 = (uint16_t)(r * WF3D_GL_COLS);
        uint16_t b0 = (uint16_t)((r + 1) * WF3D_GL_COLS);
        for (int32_t c = 0; c < WF3D_GL_COLS - 1; c++) {
            uint16_t i00 = (uint16_t)(a0 + c);
            uint16_t i01 = (uint16_t)(a0 + c + 1);
            uint16_t i10 = (uint16_t)(b0 + c);
            uint16_t i11 = (uint16_t)(b0 + c + 1);
            terrain_idx[k++] = i00;
            terrain_idx[k++] = i10;
            terrain_idx[k++] = i01;
            terrain_idx[k++] = i01;
            terrain_idx[k++] = i10;
            terrain_idx[k++] = i11;
        }
    }
    gl.glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo_terrain);
    gl.glBufferData(GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)(k * sizeof(uint16_t)), terrain_idx, GL_STATIC_DRAW);
    ibo_rows = n_rows;
}

bool wf3d_gl_init(void) {
    if (atomic_load_explicit(&gl_is_active, memory_order_relaxed)) return true;
    if (gl_tried) return false;
    gl_tried = true;

    if (!load_syms()) return false;

    render_fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
    if (render_fd < 0) {
        fprintf(stderr, "wf3d_gl: cannot open /dev/dri/renderD128\n");
        return false;
    }
    gbm_dev = gl.gbm_create_device(render_fd);
    if (!gbm_dev) {
        fprintf(stderr, "wf3d_gl: gbm_create_device failed\n");
        close(render_fd);
        render_fd = -1;
        return false;
    }
    egl_dpy = gl.eglGetDisplay((EGLNativeDisplayType)gbm_dev);
    EGLint maj = 0, min = 0;
    if (egl_dpy == EGL_NO_DISPLAY || !gl.eglInitialize(egl_dpy, &maj, &min)) {
        fprintf(stderr, "wf3d_gl: eglInitialize failed\n");
        return false;
    }
    if (!gl.eglBindAPI(EGL_OPENGL_ES_API)) {
        fprintf(stderr, "wf3d_gl: eglBindAPI failed\n");
        return false;
    }
    const EGLint cfg_attr[] = {
        EGL_RENDERABLE_TYPE, EGL_OPENGL_ES2_BIT,
        EGL_RED_SIZE, 5,
        EGL_GREEN_SIZE, 6,
        EGL_BLUE_SIZE, 5,
        EGL_DEPTH_SIZE, 16,
        EGL_NONE
    };
    EGLConfig cfg = NULL;
    EGLint ncfg = 0;
    if (!gl.eglChooseConfig(egl_dpy, cfg_attr, &cfg, 1, &ncfg) || ncfg < 1) {
        fprintf(stderr, "wf3d_gl: eglChooseConfig failed\n");
        return false;
    }
    const EGLint ctx_attr[] = { EGL_CONTEXT_CLIENT_VERSION, 2, EGL_NONE };
    egl_ctx = gl.eglCreateContext(egl_dpy, cfg, EGL_NO_CONTEXT, ctx_attr);
    if (egl_ctx == EGL_NO_CONTEXT || !gl.eglMakeCurrent(egl_dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, egl_ctx)) {
        fprintf(stderr, "wf3d_gl: surfaceless EGL context failed\n");
        return false;
    }

    prog_terrain = link_program(TERRAIN_VS, TERRAIN_FS, "a_pos");
    prog_line    = link_program(LINE_VS, LINE_FS, "a_lpos");
    if (!prog_terrain || !prog_line) return false;

    u_t_proj   = gl.glGetUniformLocation(prog_terrain, "u_proj");
    u_t_dim    = gl.glGetUniformLocation(prog_terrain, "u_dim");
    u_t_pal    = gl.glGetUniformLocation(prog_terrain, "u_pal");
    u_t_bg     = gl.glGetUniformLocation(prog_terrain, "u_bg");
    u_t_accent = gl.glGetUniformLocation(prog_terrain, "u_accent");
    u_l_h      = gl.glGetUniformLocation(prog_line, "u_h");
    u_l_color  = gl.glGetUniformLocation(prog_line, "u_color");

    gl.glGenTextures(1, &pal_tex);
    gl.glActiveTexture(GL_TEXTURE0);
    gl.glBindTexture(GL_TEXTURE_2D, pal_tex);
    gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

    gl.glGenBuffers(1, &vbo_terrain);
    gl.glGenBuffers(1, &ibo_terrain);
    gl.glGenBuffers(1, &vbo_lines);

    read_tmp = malloc((size_t)LAND_W * MAX_H * sizeof(uint16_t));
    if (!read_tmp) return false;

    fprintf(stderr, "wf3d_gl: Mali-400 GLES2 active! vendor='%s' renderer='%s' version='%s' (EGL %d.%d)\n",
            (const char *)gl.glGetString(GL_VENDOR),
            (const char *)gl.glGetString(GL_RENDERER),
            (const char *)gl.glGetString(GL_VERSION), maj, min);

    atomic_store_explicit(&gl_is_active, true, memory_order_release);
    return true;
}

bool wf3d_gl_active(void) {
    return atomic_load_explicit(&gl_is_active, memory_order_relaxed);
}

static inline float place_s(const wf3d_gl_frame_t *f, float t) {
    return 1.0f - (1.0f - f->shrink) * t;
}
static inline float place_foot(const wf3d_gl_frame_t *f, float t) {
    return f->hv - 2.0f - t * f->rise;
}
static inline float place_x(const wf3d_gl_frame_t *f, float fx, float s) {
    return f->cx + (fx - f->cx) * s;
}

bool wf3d_gl_draw(uint16_t *buf16, const wf3d_gl_frame_t *f) {
    if (!buf16 || !f || !f->palette || f->n_traces < 2 || f->h <= 0 || f->h > MAX_H)
        return false;
    if (!wf3d_gl_init())
        return false;
    if (!ensure_fbo(f->h))
        return false;

    sync_palette(f->palette);

    int32_t n_rows = f->n_traces;
    if (n_rows > WF3D_GL_MAX_TRACES) n_rows = WF3D_GL_MAX_TRACES;
    ensure_ibo(n_rows);

    float bgr = ((f->panel_bg >> 16) & 0xff) / 255.0f;
    float bgg = ((f->panel_bg >> 8) & 0xff) / 255.0f;
    float bgb = (f->panel_bg & 0xff) / 255.0f;
    float acr = ((f->accent >> 16) & 0xff) / 255.0f;
    float acg = ((f->accent >> 8) & 0xff) / 255.0f;
    float acb = (f->accent & 0xff) / 255.0f;

    gl.glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    gl.glViewport(0, 0, f->h, LAND_W);
    gl.glClearColor(bgr, bgg, bgb, 1.0f);
    gl.glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    /* ---- Pass 1: Perspective grid floor & reference walls (behind terrain) ---- */
    int32_t lv = 0;
    float s0 = place_s(f, 0.0f), f0 = place_foot(f, 0.0f);
    float s1 = place_s(f, 1.0f), f1 = place_foot(f, 1.0f);
    float l0 = place_x(f, 0.0f, s1), r0 = place_x(f, 799.0f, s1);

    for (int k = 0; k <= 4; k++) {
        float t = k * 0.25f;
        float s = place_s(f, t), ft = place_foot(f, t);
        float a = (k == 0 ? 0.55f : 0.35f) * (1.0f - 0.65f * t);
        float z = t * 1.8f - 0.89f;
        line_verts[lv++] = (gl_vec4_t){ place_x(f, 0.0f, s),   ft, z, a };
        line_verts[lv++] = (gl_vec4_t){ place_x(f, 799.0f, s), ft, z, a };
    }
    /* Side edges + frequency references along floor */
    line_verts[lv++] = (gl_vec4_t){ 0.0f,   f0, -0.89f, 0.50f };
    line_verts[lv++] = (gl_vec4_t){ l0,     f1,  0.91f, 0.16f };
    line_verts[lv++] = (gl_vec4_t){ 799.0f, f0, -0.89f, 0.50f };
    line_verts[lv++] = (gl_vec4_t){ r0,     f1,  0.91f, 0.16f };
    for (int i = 0; i < f->n_refs && i < WF3D_GL_MAX_REFS; i++) {
        float rx = (float)f->ref_x[i];
        line_verts[lv++] = (gl_vec4_t){ rx,                f0, -0.89f, 0.42f };
        line_verts[lv++] = (gl_vec4_t){ place_x(f, rx, s1), f1,  0.91f, 0.14f };
    }
    /* Back wall & side wall height scale */
    float top_b = f1 - f->amp * s1;
    for (int k = 1; k <= 4; k++) {
        float yb = f1 - f->amp * s1 * (k * 0.25f);
        float yf = f0 - f->amp * (k * 0.25f);
        line_verts[lv++] = (gl_vec4_t){ l0,     yb,  0.91f, 0.22f };
        line_verts[lv++] = (gl_vec4_t){ r0,     yb,  0.91f, 0.22f };
        line_verts[lv++] = (gl_vec4_t){ 0.0f,   yf, -0.89f, 0.22f };
        line_verts[lv++] = (gl_vec4_t){ l0,     yb,  0.91f, 0.08f };
        line_verts[lv++] = (gl_vec4_t){ 799.0f, yf, -0.89f, 0.22f };
        line_verts[lv++] = (gl_vec4_t){ r0,     yb,  0.91f, 0.08f };
    }
    line_verts[lv++] = (gl_vec4_t){ l0, f1,    0.91f, 0.30f };
    line_verts[lv++] = (gl_vec4_t){ l0, top_b, 0.91f, 0.30f };
    line_verts[lv++] = (gl_vec4_t){ r0, f1,    0.91f, 0.30f };
    line_verts[lv++] = (gl_vec4_t){ r0, top_b, 0.91f, 0.30f };

    gl.glDisable(GL_DEPTH_TEST);
    gl.glEnable(GL_BLEND);
    gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    gl.glLineWidth(1.0f);
    gl.glUseProgram(prog_line);
    gl.glUniform1f(u_l_h, (float)f->h);
    gl.glUniform3f(u_l_color, 0.30f, 0.56f, 0.78f);
    gl.glBindBuffer(GL_ARRAY_BUFFER, vbo_lines);
    gl.glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(lv * sizeof(gl_vec4_t)), line_verts, GL_STREAM_DRAW);
    gl.glEnableVertexAttribArray(0);
    gl.glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, 0, NULL);
    gl.glDrawArrays(GL_LINES, 0, lv);

    /* ---- Pass 2: Shaded 3D RF Terrain Surface (hardware Z-buffer!) ---- */
    float inv_span = f->span > 1 ? 1.0f / (float)(f->span - 1) : 1.0f;
    float inv_cols = 1.0f / (float)(WF3D_GL_COLS - 1);

    for (int32_t r = 0; r < n_rows; r++) {
        const uint8_t *src = f->levels[r];
        float t = ((float)r + (r > 0 ? f->phase : 0.0f)) * inv_span;
        if (t > 1.0f) t = 1.0f;
        gl_vec4_t *dst = &terrain_verts[r * WF3D_GL_COLS];

        /* Max-pool 4 landscape bins per vertex so narrow CW/FT8 peaks never disappear */
        for (int32_t c = 0; c < WF3D_GL_COLS; c++) {
            int32_t b0 = c * 4;
            uint8_t m = src[b0];
            if (src[b0 + 1] > m) m = src[b0 + 1];
            if (src[b0 + 2] > m) m = src[b0 + 2];
            if (src[b0 + 3] > m) m = src[b0 + 3];
            dst[c].x = (float)c * inv_cols;
            dst[c].y = t;
            dst[c].z = (float)m * (1.0f / 255.0f);
            dst[c].w = 0.0f;
        }
        /* Horizontal slope for directional lighting (lit from upper-left) */
        for (int32_t c = 0; c < WF3D_GL_COLS; c++) {
            float l = dst[c > 0 ? c - 1 : 0].z;
            float ri = dst[c + 1 < WF3D_GL_COLS ? c + 1 : WF3D_GL_COLS - 1].z;
            float sl = (ri - l) * 3.5f;
            dst[c].w = sl < -1.0f ? -1.0f : (sl > 1.0f ? 1.0f : sl);
        }
    }

    gl.glDisable(GL_BLEND);
    gl.glEnable(GL_DEPTH_TEST);
    gl.glDepthMask(GL_TRUE);
    gl.glUseProgram(prog_terrain);
    gl.glUniform4f(u_t_proj, f->cx, f->hv, f->rise, f->shrink);
    gl.glUniform2f(u_t_dim, f->amp, (float)f->h);
    gl.glUniform1i(u_t_pal, 0);
    gl.glUniform3f(u_t_bg, bgr, bgg, bgb);
    gl.glUniform3f(u_t_accent, acr, acg, acb);
    gl.glActiveTexture(GL_TEXTURE0);
    gl.glBindTexture(GL_TEXTURE_2D, pal_tex);

    gl.glBindBuffer(GL_ARRAY_BUFFER, vbo_terrain);
    gl.glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(n_rows * WF3D_GL_COLS * sizeof(gl_vec4_t)),
                    terrain_verts, GL_STREAM_DRAW);
    gl.glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo_terrain);
    gl.glEnableVertexAttribArray(0);
    gl.glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, 0, NULL);
    gl.glDrawElements(GL_TRIANGLES, (n_rows - 1) * (WF3D_GL_COLS - 1) * 6, GL_UNSIGNED_SHORT, NULL);

    /* ---- Pass 3: Glowing Front Crest Line & Optional Peak Hold (additive bloom) ---- */
    gl.glDisable(GL_DEPTH_TEST);
    gl.glEnable(GL_BLEND);
    gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE);
    gl.glUseProgram(prog_line);
    gl.glUniform1f(u_l_h, (float)f->h);

    /* Front trace crest (2 passes: wide soft glow + crisp bright core) */
    for (int32_t c = 0; c < WF3D_GL_COLS; c++) {
        float lx = terrain_verts[c].x * 799.0f;
        float ly = f0 - terrain_verts[c].z * f->amp;
        line_verts[c] = (gl_vec4_t){ lx, ly, -0.92f, 0.35f };
    }
    gl.glBindBuffer(GL_ARRAY_BUFFER, vbo_lines);
    gl.glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(WF3D_GL_COLS * sizeof(gl_vec4_t)), line_verts, GL_STREAM_DRAW);
    gl.glEnableVertexAttribArray(0);
    gl.glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, 0, NULL);
    gl.glUniform3f(u_l_color, acr, acg, acb);
    gl.glLineWidth(4.0f);
    gl.glDrawArrays(GL_LINE_STRIP, 0, WF3D_GL_COLS);

    for (int32_t c = 0; c < WF3D_GL_COLS; c++) line_verts[c].w = 0.95f;
    gl.glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(WF3D_GL_COLS * sizeof(gl_vec4_t)), line_verts, GL_STREAM_DRAW);
    gl.glUniform3f(u_l_color, fminf(acr + 0.35f, 1.0f), fminf(acg + 0.35f, 1.0f), fminf(acb + 0.35f, 1.0f));
    gl.glLineWidth(1.5f);
    gl.glDrawArrays(GL_LINE_STRIP, 0, WF3D_GL_COLS);

    /* Optional held peaks line */
    if (f->peaks) {
        for (int32_t c = 0; c < WF3D_GL_COLS; c++) {
            int32_t b0 = c * 4;
            float m = f->peaks[b0];
            if (f->peaks[b0 + 1] > m) m = f->peaks[b0 + 1];
            if (f->peaks[b0 + 2] > m) m = f->peaks[b0 + 2];
            if (f->peaks[b0 + 3] > m) m = f->peaks[b0 + 3];
            float lx = (float)c * inv_cols * 799.0f;
            float ly = f0 - (m / 255.0f) * f->amp;
            line_verts[c] = (gl_vec4_t){ lx, ly, -0.94f, 0.75f };
        }
        gl.glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(WF3D_GL_COLS * sizeof(gl_vec4_t)), line_verts, GL_STREAM_DRAW);
        gl.glUniform3f(u_l_color, 1.0f, 0.82f, 0.25f); /* RF.Guru gold peak envelope */
        gl.glLineWidth(1.5f);
        gl.glDrawArrays(GL_LINE_STRIP, 0, WF3D_GL_COLS);
    }

    /* ---- Readback RGB565 portrait directly into wfp16 ---- */
    gl.glPixelStorei(GL_PACK_ALIGNMENT, 2);
    if (f->strip == 0 && f->stride == f->h) {
        gl.glReadPixels(0, 0, f->h, LAND_W, GL_RGB, GL_UNSIGNED_SHORT_5_6_5, buf16);
    } else {
        gl.glReadPixels(0, 0, f->h, LAND_W, GL_RGB, GL_UNSIGNED_SHORT_5_6_5, read_tmp);
        const size_t row_bytes = (size_t)f->h * sizeof(uint16_t);
        for (int32_t py = 0; py < LAND_W; py++) {
            memcpy(buf16 + (size_t)py * f->stride + f->strip, read_tmp + (size_t)py * f->h, row_bytes);
        }
    }
    return true;
}
