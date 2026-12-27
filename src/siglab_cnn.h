/*
 *  SPDX-License-Identifier: LGPL-2.1-or-later
 *  OpenX6X00 Turbo - SigLab v3 Pure-C + ARM NEON INT8 2D-STFT CNN Engine
 *
 *  Input:  64x64 uint8 dual-scale log-STFT spectrogram tile (2.606 s x ±1.72 kHz):
 *            - Center 32 freq bins (f=16..47): native 21.53 Hz/bin (-345..+323 Hz)
 *            - Outer  32 freq bins (f=0..15, 48..63): 4-bin max-pool 86.13 Hz/bin
 *            - Percentile-normalized [p20 .. max(p20+24, p99.5)] -> uint8 [0..255]
 *  Model:  7-stage depthwise-separable Conv2D (1 -> 16 -> 32 -> 32 -> 64 -> 64 -> 96 -> 128 -> GAP -> 18)
 *          ReLU6 hidden activations quantized to int8 [0..127] (scale = 6/127, zp = 0).
 *          Symmetric per-channel INT8 weights, FP32 biases. ~50 KB total weights.
 *  File:   Loads optional external /mnt/siglab_cnn.bin (hot-swappable retrained model),
 *          falling back to compiled-in siglab_cnn_weights.h.
 */
#pragma once

#include "siglab_dsp.h"

#define SIGLAB_CNN_MAGIC   0x534C4333u  /* "SLC3" */
#define SIGLAB_CNN_VERSION 1u
#define SIGLAB_CNN_NFFT    512
#define SIGLAB_CNN_HOP     448
#define SIGLAB_CNN_SAMPLES ((SIGLAB_STFT_T - 1) * SIGLAB_CNN_HOP + SIGLAB_CNN_NFFT) /* 28736 = 2.606 s @ 11025 Hz */

/* Exact binary weight blob layout (little-endian, packed, 4-byte aligned floats):
 *   Header (16 bytes):
 *     uint32_t magic;       // SIGLAB_CNN_MAGIC
 *     uint32_t version;     // SIGLAB_CNN_VERSION
 *     uint32_t num_classes; // 18
 *     uint32_t flags;       // 0
 *   Followed sequentially by layer payloads (all NHWC/OIHW canonical order):
 *     0) Stem Conv3x3 (in=1, out=16, stride=2, pad=1, ReLU6):
 *        int8_t  w[16 * 3 * 3 * 1];   // [oc, kh, kw, ic]
 *        float   s[16];               // per-oc weight scale
 *        float   b[16];               // per-oc bias (after BN fold)
 *     1..6) 6 Depthwise-Separable blocks with (in_c, out_c, stride, has_res):
 *        Block 1: ( 16,  32, s=2, res=0)
 *        Block 2: ( 32,  32, s=1, res=1)
 *        Block 3: ( 32,  64, s=2, res=0)
 *        Block 4: ( 64,  64, s=1, res=1)
 *        Block 5: ( 64,  96, s=2, res=0)
 *        Block 6: ( 96, 128, s=1, res=0)
 *        Each block payload:
 *          DW 3x3 (channels=in_c, pad=1, ReLU6):
 *            int8_t  dw_w[in_c * 3 * 3];  // [c, kh, kw]
 *            float   dw_s[in_c];
 *            float   dw_b[in_c];
 *          PW 1x1 (in=in_c, out=out_c, ReLU6 after optional residual add):
 *            int8_t  pw_w[out_c * in_c];  // [oc, ic]  (ic contiguous for NEON!)
 *            float   pw_s[out_c];
 *            float   pw_b[out_c];
 *     7) Head Linear (in=128, out=18, after 4x4 Global Average Pool):
 *        float   fc_w[18 * 128];          // [oc, ic]
 *        float   fc_b[18];
 */

/* Initialize CNN engine (attempts /mnt/siglab_cnn.bin, falls back to compiled-in weights).
 * Returns true if valid weights are ready. */
bool siglab_cnn_init(const char *ext_path, bool *loaded_ext_out);

/* Build 64x64 dual-scale log-STFT uint8 tile from complex baseband @ 11025 Hz.
 * If n < SIGLAB_CNN_SAMPLES, samples are right-aligned and prefix is zero-padded. */
void siglab_cnn_build_stft(const float *re, const float *im, int n,
                           uint8_t tile_out[SIGLAB_STFT_T][SIGLAB_STFT_F]);

/* Run INT8 NEON forward pass on a 64x64 uint8 STFT tile.
 * Writes calibrated softmax probabilities [0..1] to probs_out[18] and optional raw logits.
 * Returns true on success. */
bool siglab_cnn_infer(const uint8_t tile[SIGLAB_STFT_T][SIGLAB_STFT_F],
                      float probs_out[SIGLAB_CNN_CLASSES],
                      float logits_out[SIGLAB_CNN_CLASSES]);
