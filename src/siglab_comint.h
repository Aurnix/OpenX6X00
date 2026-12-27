/*
 *  SPDX-License-Identifier: LGPL-2.1-or-later
 *  OpenX6X00 Turbo - SigLab v3 Pocket COMINT Background Engine (Core 2/3 Worker)
 *
 *  Runs completely off the Radio/Audio hot paths on a low-priority background pthread:
 *    - 5-second Energy-Gated Burst IQ Ring Buffer (11.025 kHz complex baseband)
 *    - Narrowband Audio Sub-Channelizer metadata & isolation
 *    - 15-tap Blind CMA Adaptive Equalizer (multipath collapse)
 *    - Stage-2 Blind Gardner/Costas/FM Demodulator + Bitstream Autocorrelation R_b(L)
 *    - Hybrid 2D-STFT INT8 NEON CNN inference (~10-20 ms)
 *    - On-Demand 2D Cyclostationary SCF (FAM) Deep Scan heatmap
 *    - On-Radio 5 s IQ + JSON Metadata Capture to /mnt/siglab_captures/
 */
#pragma once

#include "siglab_dsp.h"

/* Lifecycle (called by siglab_open / siglab_close) */
void siglab_comint_start(void);
void siglab_comint_stop(void);
void siglab_comint_reset(void);

/* Lock-free SPSC feed from siglab_audio.c (complex analytic baseband centered on target @ 11025 Hz) */
void siglab_comint_push_bb(const float *re, const float *im, int n,
                           float centroid_hz, float obw_hz, float cyc_rate_hz,
                           float cyc_snr_db, float hcyc_rate_hz, float hcyc_snr_db,
                           siglab_mod_t stage1_mod, uint32_t center_rf_hz, int radio_mode);

/* Copy latest COMINT report snapshot into *out (non-blocking / mutex-guarded) */
void siglab_comint_get_report(siglab_comint_rep_t *out);

/* Controls from GUI / DSP */
void siglab_comint_trigger_scf(bool high_rate);
void siglab_comint_request_capture(void);

/* Direct synchronous helpers for offline benchmarking (tools/siglab_bench.c) */
void siglab_comint_run_sync(siglab_comint_rep_t *out);
void siglab_comint_run_scf_sync(bool high_rate, siglab_comint_rep_t *out);
