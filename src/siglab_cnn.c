/*
 *  SPDX-License-Identifier: LGPL-2.1-or-later
 *
 *  OpenX6X00 Turbo - SigLab v3 Pure-C + ARM NEON INT8 2D-STFT CNN Engine
 *
 *  7-stage depthwise-separable Conv2D:
 *    Input:  64x64 uint8 dual-scale log-STFT tile (q = tile - 128, scale = 1/128)
 *    Stem:   Conv3x3 (1 -> 16, s=2, p=1, ReLU6)        -> 32x32x16 (16384 B)
 *    B1:     DW3x3 (16, s=2) + PW1x1 (16 -> 32)        -> 16x16x32 ( 8192 B)
 *    B2:     DW3x3 (32, s=1) + PW1x1 (32 -> 32) + res  -> 16x16x32 ( 8192 B)
 *    B3:     DW3x3 (32, s=2) + PW1x1 (32 -> 64)        ->  8x8x64  ( 4096 B)
 *    B4:     DW3x3 (64, s=1) + PW1x1 (64 -> 64) + res  ->  8x8x64  ( 4096 B)
 *    B5:     DW3x3 (64, s=2) + PW1x1 (64 -> 96)        ->  4x4x96  ( 1536 B)
 *    B6:     DW3x3 (96, s=1) + PW1x1 (96 -> 128)       ->  4x4x128 ( 2048 B)
 *    Head:   4x4 Global Avg Pool -> Linear (128 -> 18) -> Softmax
 *
 *  All hidden activations are ReLU6 quantized to int8 [0..127] (scale = 6/127, zp = 0).
 *  Zero heap allocation inside siglab_cnn_infer().
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "siglab_cnn.h"

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

#ifdef HAVE_FFTW3F
#include <fftw3.h>
#endif

#if defined(__has_include)
#  if __has_include("siglab_cnn_weights.h")
#    include "siglab_cnn_weights.h"
#    define SIGLAB_CNN_HAVE_BUILTIN 1
#  endif
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define CNN_DEFAULT_EXT_PATH "/mnt/siglab_cnn.bin"
#define CNN_HEADER_BYTES     16u
#define CNN_STEM_OUT_C       16
#define CNN_ACT_SCALE        (6.0f / 127.0f)
#define CNN_INV_ACT_SCALE    (127.0f / 6.0f)
#define CNN_IN_SCALE         (1.0f / 128.0f)
#define CNN_MAX_ACT_A        (32 * 32 * 16) /* 16384 B */
#define CNN_MAX_ACT_B        (16 * 16 * 32) /*  8192 B */
#define CNN_STFT_CELLS       (SIGLAB_STFT_T * SIGLAB_STFT_F)

/* Exact expected binary blob size in bytes */
#define CNN_STEM_BYTES  (144u + 128u)
#define CNN_B1_BYTES    (144u + 128u + 512u + 256u)
#define CNN_B2_BYTES    (288u + 256u + 1024u + 256u)
#define CNN_B3_BYTES    (288u + 256u + 2048u + 512u)
#define CNN_B4_BYTES    (576u + 512u + 4096u + 512u)
#define CNN_B5_BYTES    (576u + 512u + 6144u + 768u)
#define CNN_B6_BYTES    (864u + 768u + 12288u + 1024u)
#define CNN_FC_BYTES    ((uint32_t)SIGLAB_CNN_CLASSES * 128u * 4u + (uint32_t)SIGLAB_CNN_CLASSES * 4u)

#define CNN_BLOB_BYTES  (CNN_HEADER_BYTES + CNN_STEM_BYTES + \
                         CNN_B1_BYTES + CNN_B2_BYTES + CNN_B3_BYTES + \
                         CNN_B4_BYTES + CNN_B5_BYTES + CNN_B6_BYTES + CNN_FC_BYTES)

_Static_assert(CNN_BLOB_BYTES == 44184u, "siglab_cnn.bin layout must be exactly 44184 bytes");

typedef struct {
    /* Layer 0: Stem Conv3x3 (1 -> 16, s=2, p=1) */
    int8_t stem_w[16 * 3 * 3];
    float  stem_s[16];
    float  stem_b[16];

    /* Block 1: (16 -> 32, s=2, res=0) */
    int8_t b1_dw_w[16 * 9];
    float  b1_dw_s[16];
    float  b1_dw_b[16];
    int8_t b1_pw_w[32 * 16];
    float  b1_pw_s[32];
    float  b1_pw_b[32];

    /* Block 2: (32 -> 32, s=1, res=1) */
    int8_t b2_dw_w[32 * 9];
    float  b2_dw_s[32];
    float  b2_dw_b[32];
    int8_t b2_pw_w[32 * 32];
    float  b2_pw_s[32];
    float  b2_pw_b[32];

    /* Block 3: (32 -> 64, s=2, res=0) */
    int8_t b3_dw_w[32 * 9];
    float  b3_dw_s[32];
    float  b3_dw_b[32];
    int8_t b3_pw_w[64 * 32];
    float  b3_pw_s[64];
    float  b3_pw_b[64];

    /* Block 4: (64 -> 64, s=1, res=1) */
    int8_t b4_dw_w[64 * 9];
    float  b4_dw_s[64];
    float  b4_dw_b[64];
    int8_t b4_pw_w[64 * 64];
    float  b4_pw_s[64];
    float  b4_pw_b[64];

    /* Block 5: (64 -> 96, s=2, res=0) */
    int8_t b5_dw_w[64 * 9];
    float  b5_dw_s[64];
    float  b5_dw_b[64];
    int8_t b5_pw_w[96 * 64];
    float  b5_pw_s[96];
    float  b5_pw_b[96];

    /* Block 6: (96 -> 128, s=1, res=0) */
    int8_t b6_dw_w[96 * 9];
    float  b6_dw_s[96];
    float  b6_dw_b[96];
    int8_t b6_pw_w[128 * 96];
    float  b6_pw_s[128];
    float  b6_pw_b[128];

    /* Layer 7: Head Linear (128 -> 18) */
    float  fc_w[SIGLAB_CNN_CLASSES * 128];
    float  fc_b[SIGLAB_CNN_CLASSES];
} siglab_cnn_model_t;

static pthread_mutex_t    g_model_lock  = PTHREAD_MUTEX_INITIALIZER;
static siglab_cnn_model_t g_model;
static bool               g_model_ready = false;
static bool               g_loaded_ext  = false;

static pthread_mutex_t    g_fft_lock    = PTHREAD_MUTEX_INITIALIZER;
static bool               g_stft_init   = false;
static float              g_hann[SIGLAB_CNN_NFFT];

#ifdef HAVE_FFTW3F
static fftwf_complex     *g_fft_in      = NULL;
static fftwf_complex     *g_fft_out     = NULL;
static fftwf_plan         g_fft_plan    = NULL;
#else
static uint16_t           g_bitrev[SIGLAB_CNN_NFFT];
static float              g_tw_re[SIGLAB_CNN_NFFT / 2];
static float              g_tw_im[SIGLAB_CNN_NFFT / 2];
#endif

static inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline int8_t quant_relu6(float y) {
    float c = clampf(y, 0.0f, 6.0f);
    long  q = lrintf(c * CNN_INV_ACT_SCALE);
    if (q < 0) q = 0;
    if (q > 127) q = 127;
    return (int8_t)q;
}

static uint32_t rd_u32_le(const uint8_t *p) {
    return ((uint32_t)p[0]) |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static bool floats_finite(const float *arr, size_t count) {
    for (size_t i = 0; i < count; i++) {
        if (!isfinite(arr[i])) return false;
    }
    return true;
}

static void rd_bytes(const uint8_t **cur, void *dst, size_t nbytes) {
    memcpy(dst, *cur, nbytes);
    *cur += nbytes;
}

static bool load_block(const uint8_t **cur,
                       int8_t *dw_w, float *dw_s, float *dw_b,
                       int8_t *pw_w, float *pw_s, float *pw_b,
                       size_t in_c, size_t out_c) {
    rd_bytes(cur, dw_w, in_c * 9u);
    rd_bytes(cur, dw_s, in_c * sizeof(float));
    rd_bytes(cur, dw_b, in_c * sizeof(float));
    rd_bytes(cur, pw_w, out_c * in_c);
    rd_bytes(cur, pw_s, out_c * sizeof(float));
    rd_bytes(cur, pw_b, out_c * sizeof(float));

    if (!floats_finite(dw_s, in_c) || !floats_finite(dw_b, in_c) ||
        !floats_finite(pw_s, out_c) || !floats_finite(pw_b, out_c)) {
        return false;
    }
    return true;
}

static bool parse_model_blob(const uint8_t *blob, size_t len, siglab_cnn_model_t *dst) {
    if (!blob || len != CNN_BLOB_BYTES || !dst) return false;

    uint32_t magic       = rd_u32_le(blob + 0);
    uint32_t version     = rd_u32_le(blob + 4);
    uint32_t num_classes = rd_u32_le(blob + 8);
    /* uint32_t flags    = rd_u32_le(blob + 12); */

    if (magic != SIGLAB_CNN_MAGIC ||
        version != SIGLAB_CNN_VERSION ||
        num_classes != SIGLAB_CNN_CLASSES) {
        return false;
    }

    const uint8_t *cur = blob + CNN_HEADER_BYTES;

    rd_bytes(&cur, dst->stem_w, sizeof(dst->stem_w));
    rd_bytes(&cur, dst->stem_s, sizeof(dst->stem_s));
    rd_bytes(&cur, dst->stem_b, sizeof(dst->stem_b));
    if (!floats_finite(dst->stem_s, 16) || !floats_finite(dst->stem_b, 16)) {
        return false;
    }

    if (!load_block(&cur, dst->b1_dw_w, dst->b1_dw_s, dst->b1_dw_b,
                    dst->b1_pw_w, dst->b1_pw_s, dst->b1_pw_b, 16, 32)) return false;
    if (!load_block(&cur, dst->b2_dw_w, dst->b2_dw_s, dst->b2_dw_b,
                    dst->b2_pw_w, dst->b2_pw_s, dst->b2_pw_b, 32, 32)) return false;
    if (!load_block(&cur, dst->b3_dw_w, dst->b3_dw_s, dst->b3_dw_b,
                    dst->b3_pw_w, dst->b3_pw_s, dst->b3_pw_b, 32, 64)) return false;
    if (!load_block(&cur, dst->b4_dw_w, dst->b4_dw_s, dst->b4_dw_b,
                    dst->b4_pw_w, dst->b4_pw_s, dst->b4_pw_b, 64, 64)) return false;
    if (!load_block(&cur, dst->b5_dw_w, dst->b5_dw_s, dst->b5_dw_b,
                    dst->b5_pw_w, dst->b5_pw_s, dst->b5_pw_b, 64, 96)) return false;
    if (!load_block(&cur, dst->b6_dw_w, dst->b6_dw_s, dst->b6_dw_b,
                    dst->b6_pw_w, dst->b6_pw_s, dst->b6_pw_b, 96, 128)) return false;

    rd_bytes(&cur, dst->fc_w, sizeof(dst->fc_w));
    rd_bytes(&cur, dst->fc_b, sizeof(dst->fc_b));
    if (!floats_finite(dst->fc_w, (size_t)SIGLAB_CNN_CLASSES * 128u) ||
        !floats_finite(dst->fc_b, (size_t)SIGLAB_CNN_CLASSES)) {
        return false;
    }

    return ((size_t)(cur - blob) == CNN_BLOB_BYTES);
}

static bool load_model_file(const char *path, siglab_cnn_model_t *dst) {
    if (!path || !path[0] || !dst) return false;

    FILE *fp = fopen(path, "rb");
    if (!fp) return false;

    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return false;
    }
    long fsz = ftell(fp);
    if (fsz != (long)CNN_BLOB_BYTES) {
        fclose(fp);
        return false;
    }
    if (fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return false;
    }

    uint8_t *buf = (uint8_t *)malloc(CNN_BLOB_BYTES);
    if (!buf) {
        fclose(fp);
        return false;
    }

    size_t got = fread(buf, 1, CNN_BLOB_BYTES, fp);
    fclose(fp);

    bool ok = (got == CNN_BLOB_BYTES) && parse_model_blob(buf, CNN_BLOB_BYTES, dst);
    free(buf);
    return ok;
}

static void stft_init_locked(void) {
    if (g_stft_init) return;

    for (int i = 0; i < SIGLAB_CNN_NFFT; i++) {
        g_hann[i] = 0.5f * (1.0f - cosf(2.0f * (float)M_PI * (float)i / (float)(SIGLAB_CNN_NFFT - 1)));
    }

#ifdef HAVE_FFTW3F
    g_fft_in  = (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * SIGLAB_CNN_NFFT);
    g_fft_out = (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * SIGLAB_CNN_NFFT);
    if (g_fft_in && g_fft_out) {
        g_fft_plan = fftwf_plan_dft_1d(SIGLAB_CNN_NFFT, g_fft_in, g_fft_out, FFTW_FORWARD, FFTW_ESTIMATE);
    }
#else
    for (int i = 0; i < SIGLAB_CNN_NFFT; i++) {
        uint16_t r = 0;
        for (int b = 0; b < 9; b++) {
            r = (uint16_t)((r << 1) | ((i >> b) & 1));
        }
        g_bitrev[i] = r;
    }
    for (int k = 0; k < SIGLAB_CNN_NFFT / 2; k++) {
        double ang = -2.0 * M_PI * (double)k / (double)SIGLAB_CNN_NFFT;
        g_tw_re[k] = (float)cos(ang);
        g_tw_im[k] = (float)sin(ang);
    }
#endif

    g_stft_init = true;
}

bool siglab_cnn_init(const char *ext_path, bool *loaded_ext_out) {
    const char *path = (ext_path && ext_path[0]) ? ext_path : CNN_DEFAULT_EXT_PATH;

    pthread_mutex_lock(&g_fft_lock);
    stft_init_locked();
    pthread_mutex_unlock(&g_fft_lock);

    siglab_cnn_model_t tmp;
    bool loaded_ext = false;
    bool ready      = false;

    if (load_model_file(path, &tmp)) {
        loaded_ext = true;
        ready      = true;
    }
#ifdef SIGLAB_CNN_HAVE_BUILTIN
    else if (parse_model_blob(SIGLAB_CNN_WEIGHTS_BLOB, (size_t)SIGLAB_CNN_WEIGHTS_LEN, &tmp)) {
        loaded_ext = false;
        ready      = true;
    }
#endif

    pthread_mutex_lock(&g_model_lock);
    if (ready) {
        g_model       = tmp;
        g_model_ready = true;
        g_loaded_ext  = loaded_ext;
    } else {
        g_model_ready = false;
        g_loaded_ext  = false;
    }
    pthread_mutex_unlock(&g_model_lock);

    if (loaded_ext_out) *loaded_ext_out = loaded_ext;
    return ready;
}

#ifndef HAVE_FFTW3F
static void fft512_radix2(float re[SIGLAB_CNN_NFFT], float im[SIGLAB_CNN_NFFT]) {
    for (int i = 0; i < SIGLAB_CNN_NFFT; i++) {
        int j = g_bitrev[i];
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }

    for (int size = 2; size <= SIGLAB_CNN_NFFT; size <<= 1) {
        int half = size >> 1;
        int step = SIGLAB_CNN_NFFT / size;
        for (int base = 0; base < SIGLAB_CNN_NFFT; base += size) {
            int tw = 0;
            for (int k = 0; k < half; k++) {
                float wr = g_tw_re[tw];
                float wi = g_tw_im[tw];
                tw += step;

                int idx0 = base + k;
                int idx1 = idx0 + half;
                float tr = wr * re[idx1] - wi * im[idx1];
                float ti = wr * im[idx1] + wi * re[idx1];

                re[idx1] = re[idx0] - tr;
                im[idx1] = im[idx0] - ti;
                re[idx0] += tr;
                im[idx0] += ti;
            }
        }
    }
}
#endif

static float quickselect_f(float *arr, int lo, int hi, int k) {
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        /* Median-of-three pivot to avoid O(N^2) on constant/sorted tiles */
        if (arr[mid] < arr[lo]) { float t = arr[lo]; arr[lo] = arr[mid]; arr[mid] = t; }
        if (arr[hi]  < arr[lo]) { float t = arr[lo]; arr[lo] = arr[hi];  arr[hi]  = t; }
        if (arr[mid] < arr[hi]) { float t = arr[mid]; arr[mid] = arr[hi]; arr[hi] = t; }
        float pivot = arr[hi];

        int i = lo;
        int j = hi - 1;
        for (;;) {
            while (i <= j && arr[i] < pivot) i++;
            while (j >= i && arr[j] > pivot) j--;
            if (i >= j) break;
            float t = arr[i]; arr[i] = arr[j]; arr[j] = t;
            i++;
            j--;
        }
        float t = arr[i]; arr[i] = arr[hi]; arr[hi] = t;

        if (i == k) return arr[i];
        if (i < k) lo = i + 1;
        else       hi = i - 1;
    }
    return arr[lo];
}

void siglab_cnn_build_stft(const float *re, const float *im, int n,
                           uint8_t tile_out[SIGLAB_STFT_T][SIGLAB_STFT_F]) {
    if (!tile_out) return;
    if (!re || !im || n <= 0) {
        memset(tile_out, 0, CNN_STFT_CELLS);
        return;
    }

    float raw[SIGLAB_STFT_T][SIGLAB_STFT_F];
    float work[CNN_STFT_CELLS];

    /* Right-align into [0 .. SIGLAB_CNN_SAMPLES - 1], zero-pad prefix if n < SIGLAB_CNN_SAMPLES.
     * If n > SIGLAB_CNN_SAMPLES, take the newest SIGLAB_CNN_SAMPLES samples. */
    int pad_prefix = 0;
    int src_offset = 0;
    if (n < SIGLAB_CNN_SAMPLES) {
        pad_prefix = SIGLAB_CNN_SAMPLES - n;
    } else if (n > SIGLAB_CNN_SAMPLES) {
        src_offset = n - SIGLAB_CNN_SAMPLES;
    }

    pthread_mutex_lock(&g_fft_lock);
    stft_init_locked();

    float pwr[SIGLAB_CNN_NFFT];
#ifndef HAVE_FFTW3F
    float fre[SIGLAB_CNN_NFFT];
    float fim[SIGLAB_CNN_NFFT];
#endif

    for (int t = 0; t < SIGLAB_STFT_T; t++) {
        int win_start = t * SIGLAB_CNN_HOP;
        for (int i = 0; i < SIGLAB_CNN_NFFT; i++) {
            int virt = win_start + i;
            float vr = 0.0f;
            float vi = 0.0f;
            if (virt >= pad_prefix) {
                int sidx = src_offset + (virt - pad_prefix);
                if (sidx >= 0 && sidx < n) {
                    vr = re[sidx] * g_hann[i];
                    vi = im[sidx] * g_hann[i];
                }
            }
#ifdef HAVE_FFTW3F
            g_fft_in[i][0] = vr;
            g_fft_in[i][1] = vi;
#else
            fre[i] = vr;
            fim[i] = vi;
#endif
        }

#ifdef HAVE_FFTW3F
        if (g_fft_plan) {
            fftwf_execute(g_fft_plan);
            for (int k = 0; k < SIGLAB_CNN_NFFT; k++) {
                float r = g_fft_out[k][0];
                float m = g_fft_out[k][1];
                pwr[k] = r * r + m * m;
            }
        } else {
            memset(pwr, 0, sizeof(pwr));
        }
#else
        fft512_radix2(fre, fim);
        for (int k = 0; k < SIGLAB_CNN_NFFT; k++) {
            pwr[k] = fre[k] * fre[k] + fim[k] * fim[k];
        }
#endif

        /* Dual-scale freq mapping:
         *   f = 0..15:  4-bin max-pool over k = -80..-17
         *   f = 16..47: native 21.53 Hz/bin over k = -16..+15
         *   f = 48..63: 4-bin max-pool over k = +16..+79 */
        for (int f = 0; f < 16; f++) {
            int k0 = -80 + f * 4;
            float mx = 0.0f;
            for (int j = 0; j < 4; j++) {
                int idx = (k0 + j + SIGLAB_CNN_NFFT) & (SIGLAB_CNN_NFFT - 1);
                if (pwr[idx] > mx) mx = pwr[idx];
            }
            float db = 10.0f * log10f(mx + 1e-12f);
            raw[t][f] = db;
            work[t * SIGLAB_STFT_F + f] = db;
        }
        for (int f = 16; f < 48; f++) {
            int k = f - 32;
            int idx = (k + SIGLAB_CNN_NFFT) & (SIGLAB_CNN_NFFT - 1);
            float db = 10.0f * log10f(pwr[idx] + 1e-12f);
            raw[t][f] = db;
            work[t * SIGLAB_STFT_F + f] = db;
        }
        for (int f = 48; f < 64; f++) {
            int k0 = 16 + (f - 48) * 4;
            float mx = 0.0f;
            for (int j = 0; j < 4; j++) {
                int idx = (k0 + j) & (SIGLAB_CNN_NFFT - 1);
                if (pwr[idx] > mx) mx = pwr[idx];
            }
            float db = 10.0f * log10f(mx + 1e-12f);
            raw[t][f] = db;
            work[t * SIGLAB_STFT_F + f] = db;
        }
    }

    pthread_mutex_unlock(&g_fft_lock);

    /* O(N) percentile normalization: p20 .. min(p20+60, max(p20+24, p99.5)) -> uint8 [0..255] */
    int idx_p20  = (int)(0.20f  * (float)(CNN_STFT_CELLS - 1)); /* 819  */
    int idx_p995 = (int)(0.995f * (float)(CNN_STFT_CELLS - 1)); /* 4074 */

    float p20  = quickselect_f(work, 0, CNN_STFT_CELLS - 1, idx_p20);
    float p995 = quickselect_f(work, idx_p20 + 1, CNN_STFT_CELLS - 1, idx_p995);

    float hi = fminf(p20 + 60.0f, fmaxf(p20 + 24.0f, p995));
    float inv_rng = 255.0f / (hi - p20);

    for (int t = 0; t < SIGLAB_STFT_T; t++) {
        for (int f = 0; f < SIGLAB_STFT_F; f++) {
            float v = (raw[t][f] - p20) * inv_rng;
            long  q = lrintf(clampf(v, 0.0f, 255.0f));
            tile_out[t][f] = (uint8_t)q;
        }
    }
}

/* 1x1 pointwise INT8 dot product (n is always a multiple of 16: 16, 32, 64, 96) */
static inline int32_t dot_s8(const int8_t *a, const int8_t *b, int n) {
#ifdef __ARM_NEON
    int32x4_t acc = vdupq_n_s32(0);
    for (int i = 0; i < n; i += 16) {
        int8x16_t va = vld1q_s8(a + i);
        int8x16_t vb = vld1q_s8(b + i);
        int16x8_t p0 = vmull_s8(vget_low_s8(va),  vget_low_s8(vb));
        int16x8_t p1 = vmull_s8(vget_high_s8(va), vget_high_s8(vb));
        acc = vpadalq_s16(acc, p0);
        acc = vpadalq_s16(acc, p1);
    }
    int32x2_t s2 = vadd_s32(vget_low_s32(acc), vget_high_s32(acc));
    s2 = vpadd_s32(s2, s2);
    return vget_lane_s32(s2, 0);
#else
    int32_t acc = 0;
    for (int i = 0; i < n; i++) {
        acc += (int32_t)a[i] * (int32_t)b[i];
    }
    return acc;
#endif
}

static void conv_stem(const int8_t in[SIGLAB_STFT_T][SIGLAB_STFT_F],
                      const int8_t *w, const float *s, const float *b,
                      int8_t *out) {
    /* Input: 64x64x1, Output: 32x32x16, stride=2, pad=1, ReLU6 */
    for (int oy = 0; oy < 32; oy++) {
        int iy0 = oy * 2 - 1;
        for (int ox = 0; ox < 32; ox++) {
            int ix0 = ox * 2 - 1;
            int8_t *dst = out + (oy * 32 + ox) * CNN_STEM_OUT_C;
            for (int oc = 0; oc < CNN_STEM_OUT_C; oc++) {
                const int8_t *wc = w + oc * 9;
                int32_t acc = 0;
                for (int kh = 0; kh < 3; kh++) {
                    int iy = iy0 + kh;
                    if ((unsigned)iy >= SIGLAB_STFT_T) continue;
                    for (int kw = 0; kw < 3; kw++) {
                        int ix = ix0 + kw;
                        if ((unsigned)ix >= SIGLAB_STFT_F) continue;
                        acc += (int32_t)in[iy][ix] * (int32_t)wc[kh * 3 + kw];
                    }
                }
                float y = (float)acc * CNN_IN_SCALE * s[oc] + b[oc];
                dst[oc] = quant_relu6(y);
            }
        }
    }
}

static void conv_dw3x3(const int8_t *in, int h, int w_in, int c, int stride,
                       const int8_t *wt, const float *sc, const float *bi,
                       int8_t *out) {
    int oh = h / stride;
    int ow = w_in / stride;
    for (int oy = 0; oy < oh; oy++) {
        int iy0 = oy * stride - 1;
        for (int ox = 0; ox < ow; ox++) {
            int ix0 = ox * stride - 1;
            int8_t *dst = out + (oy * ow + ox) * c;
            for (int ch = 0; ch < c; ch++) {
                const int8_t *wc = wt + ch * 9;
                int32_t acc = 0;
                for (int kh = 0; kh < 3; kh++) {
                    int iy = iy0 + kh;
                    if ((unsigned)iy >= (unsigned)h) continue;
                    for (int kw = 0; kw < 3; kw++) {
                        int ix = ix0 + kw;
                        if ((unsigned)ix >= (unsigned)w_in) continue;
                        acc += (int32_t)in[(iy * w_in + ix) * c + ch] * (int32_t)wc[kh * 3 + kw];
                    }
                }
                float y = (float)acc * CNN_ACT_SCALE * sc[ch] + bi[ch];
                dst[ch] = quant_relu6(y);
            }
        }
    }
}

static void conv_pw1x1(const int8_t *in, int hw, int in_c, int out_c,
                       const int8_t *wt, const float *sc, const float *bi,
                       const int8_t *res, int8_t *out) {
    for (int p = 0; p < hw; p++) {
        const int8_t *px = in + p * in_c;
        int8_t       *dx = out + p * out_c;
        const int8_t *rx = res ? (res + p * out_c) : NULL;
        for (int oc = 0; oc < out_c; oc++) {
            int32_t acc = dot_s8(px, wt + oc * in_c, in_c);
            float y = (float)acc * CNN_ACT_SCALE * sc[oc] + bi[oc];
            if (rx) {
                y += (float)rx[oc] * CNN_ACT_SCALE;
            }
            dx[oc] = quant_relu6(y);
        }
    }
}

bool siglab_cnn_infer(const uint8_t tile[SIGLAB_STFT_T][SIGLAB_STFT_F],
                      float probs_out[SIGLAB_CNN_CLASSES],
                      float logits_out[SIGLAB_CNN_CLASSES]) {
    if (!tile || !probs_out) return false;

    _Alignas(16) int8_t qin[SIGLAB_STFT_T][SIGLAB_STFT_F];
    _Alignas(16) int8_t buf_a[CNN_MAX_ACT_A];
    _Alignas(16) int8_t buf_b[CNN_MAX_ACT_B];

    for (int t = 0; t < SIGLAB_STFT_T; t++) {
        for (int f = 0; f < SIGLAB_STFT_F; f++) {
            qin[t][f] = (int8_t)((int)tile[t][f] - 128);
        }
    }

    pthread_mutex_lock(&g_model_lock);
    if (!g_model_ready) {
        pthread_mutex_unlock(&g_model_lock);
        return false;
    }

    const siglab_cnn_model_t *m = &g_model;

    /* Stage 0: Stem 64x64x1 -> 32x32x16 (buf_a) */
    conv_stem(qin, m->stem_w, m->stem_s, m->stem_b, buf_a);

    /* Block 1: 32x32x16 -> DW(s=2) 16x16x16 (buf_b) -> PW 16x16x32 (buf_a) */
    conv_dw3x3(buf_a, 32, 32, 16, 2, m->b1_dw_w, m->b1_dw_s, m->b1_dw_b, buf_b);
    conv_pw1x1(buf_b, 16 * 16, 16, 32, m->b1_pw_w, m->b1_pw_s, m->b1_pw_b, NULL, buf_a);

    /* Block 2: 16x16x32 -> DW(s=1) 16x16x32 (buf_b) -> PW + res(buf_a) -> buf_a (in-place per pixel/oc) */
    conv_dw3x3(buf_a, 16, 16, 32, 1, m->b2_dw_w, m->b2_dw_s, m->b2_dw_b, buf_b);
    conv_pw1x1(buf_b, 16 * 16, 32, 32, m->b2_pw_w, m->b2_pw_s, m->b2_pw_b, buf_a, buf_a);

    /* Block 3: 16x16x32 -> DW(s=2) 8x8x32 (buf_b) -> PW 8x8x64 (buf_a) */
    conv_dw3x3(buf_a, 16, 16, 32, 2, m->b3_dw_w, m->b3_dw_s, m->b3_dw_b, buf_b);
    conv_pw1x1(buf_b, 8 * 8, 32, 64, m->b3_pw_w, m->b3_pw_s, m->b3_pw_b, NULL, buf_a);

    /* Block 4: 8x8x64 -> DW(s=1) 8x8x64 (buf_b) -> PW + res(buf_a) -> buf_a */
    conv_dw3x3(buf_a, 8, 8, 64, 1, m->b4_dw_w, m->b4_dw_s, m->b4_dw_b, buf_b);
    conv_pw1x1(buf_b, 8 * 8, 64, 64, m->b4_pw_w, m->b4_pw_s, m->b4_pw_b, buf_a, buf_a);

    /* Block 5: 8x8x64 -> DW(s=2) 4x4x64 (buf_b) -> PW 4x4x96 (buf_a) */
    conv_dw3x3(buf_a, 8, 8, 64, 2, m->b5_dw_w, m->b5_dw_s, m->b5_dw_b, buf_b);
    conv_pw1x1(buf_b, 4 * 4, 64, 96, m->b5_pw_w, m->b5_pw_s, m->b5_pw_b, NULL, buf_a);

    /* Block 6: 4x4x96 -> DW(s=1) 4x4x96 (buf_b) -> PW 4x4x128 (buf_a) */
    conv_dw3x3(buf_a, 4, 4, 96, 1, m->b6_dw_w, m->b6_dw_s, m->b6_dw_b, buf_b);
    conv_pw1x1(buf_b, 4 * 4, 96, 128, m->b6_pw_w, m->b6_pw_s, m->b6_pw_b, NULL, buf_a);

    /* Stage 7: 4x4 Global Average Pool -> 128 floats */
    float gap[128];
    const float gap_scale = CNN_ACT_SCALE / 16.0f;
    for (int c = 0; c < 128; c++) {
        int32_t sum = 0;
        for (int p = 0; p < 16; p++) {
            sum += (int32_t)buf_a[p * 128 + c];
        }
        gap[c] = (float)sum * gap_scale;
    }

    float logits[SIGLAB_CNN_CLASSES];
    float max_l = -1e30f;
    for (int oc = 0; oc < SIGLAB_CNN_CLASSES; oc++) {
        const float *fw = m->fc_w + oc * 128;
        float acc = m->fc_b[oc];
        for (int ic = 0; ic < 128; ic++) {
            acc += gap[ic] * fw[ic];
        }
        logits[oc] = acc;
        if (acc > max_l) max_l = acc;
    }

    pthread_mutex_unlock(&g_model_lock);

    if (logits_out) {
        memcpy(logits_out, logits, sizeof(logits));
    }

    float sum_exp = 0.0f;
    for (int oc = 0; oc < SIGLAB_CNN_CLASSES; oc++) {
        float e = expf(logits[oc] - max_l);
        probs_out[oc] = e;
        sum_exp += e;
    }
    float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : (1.0f / (float)SIGLAB_CNN_CLASSES);
    for (int oc = 0; oc < SIGLAB_CNN_CLASSES; oc++) {
        probs_out[oc] *= inv_sum;
    }

    return true;
}
