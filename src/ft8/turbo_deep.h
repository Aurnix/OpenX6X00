/*
 *  SPDX-License-Identifier: LGPL-2.1-or-later
 *
 *  OpenX6X00 Turbo — Deep FT8 / FT4 / FT2 Decoder Engine
 *
 *  Six-layer mathematical upgrade over single-pass ft8_lib:
 *    0. Middleton Class-A / Cauchy heavy-tail impulsive QRN blanker
 *       + per-symbol noise-variance erasure weighting
 *    1. 1-shot slot R2C FFT -> 4096-pt complex baseband downsample
 *       with unwindowed rectangular matched filters, fine coherent
 *       Costas (df, dt) refinement, and 4 LLR extraction modes:
 *       1-sym noncoherent, 2-sym coherent, 3-sym coherent, and
 *       Costas phase-unwrapped fully coherent demodulation
 *    2. Trapping-set-breaking Normalized/Damped Min-Sum BP + dithered
 *       restarts + fast bitpacked Ordered Statistics Decoding (OSD-2)
 *       with strict CRC-14 + grammar + 79-symbol matched-filter gating
 *    3. Legendre-QSB (P0..P3) complex channel envelope tracking &
 *       Gauss-Seidel multi-user joint subtraction across up to 3 passes
 *    4. Blind passband-wide multi-slot LLR stacking (2-4 same-parity
 *       slots, +3.0 to +6.0 dB) for repeating weak DX (-26..-28 dB)
 *    5. Active passband filtering & dual-core budget-bounded execution
 */

#pragma once

#include <ft8lib/constants.h>
#include <ft8lib/decode.h>
#include <ft8lib/message.h>

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Feature / ablation flags (all enabled in TD_FLAGS_ALL) */
#define TD_FLAG_QRN_BLANK     (1u << 0)  /* Heavy-tail Cauchy QRN blanker + erasure weighting */
#define TD_FLAG_BASEBAND_COH  (1u << 1)  /* Complex baseband MF + 2/3-sym & Costas coherent LLRs */
#define TD_FLAG_DAMPED_BP     (1u << 2)  /* Normalized/damped min-sum BP + dithered restarts */
#define TD_FLAG_OSD2          (1u << 3)  /* Bitpacked Ordered Statistics Decoding (Order 0/1/2) */
#define TD_FLAG_SUBTRACT      (1u << 4)  /* Multi-pass Legendre-QSB GFSK subtraction (Passes 2-3) */
#define TD_FLAG_GAUSS_SEIDEL  (1u << 5)  /* Joint multi-user cluster refinement on overlapping signals */
#define TD_FLAG_MULTI_SLOT    (1u << 6)  /* Blind passband-wide 2-4 slot LLR stacking */

#define TD_FLAGS_ALL          (0x7Fu)

/* Decode origin tag for diagnostics / benchmarking */
typedef enum {
    TD_SRC_PASS1_STD   = 0,  /* Decoded in Pass 1 via standard BP */
    TD_SRC_BASEBAND_BP = 1,  /* Decoded via complex baseband coherent LLRs + BP */
    TD_SRC_DAMPED_BP   = 2,  /* Decoded via trapping-set-breaking damped/dithered BP */
    TD_SRC_OSD2        = 3,  /* Decoded via bitpacked OSD-0/1/2 */
    TD_SRC_SUBTRACT    = 4,  /* Decoded in Pass 2/3 after signal subtraction */
    TD_SRC_MULTI_SLOT  = 5,  /* Decoded via blind multi-slot LLR stacking */
} td_decode_src_t;

typedef struct {
    ftx_message_t msg;
    char          text[FTX_MAX_MESSAGE_LENGTH + 4];
    float         freq_hz;
    float         time_sec;
    int           snr_db;
    int           pass;        /* 1, 2, 3, or 4 (multi-slot stack) */
    int           stack_depth; /* 1 for single-slot, 2..4 for multi-slot stacked */
    td_decode_src_t src;
} td_decoded_t;

typedef struct {
    uint32_t pass1_decodes;
    uint32_t pass2_decodes;
    uint32_t pass3_decodes;
    uint32_t multislot_decodes;
    uint32_t via_bp;
    uint32_t via_damped_bp;
    uint32_t via_osd2;
    uint32_t via_coh_llr;
    uint32_t subtracted;
    uint32_t qrn_blanked_samples;
    uint32_t candidates_evaluated;
    float    wall_ms;
} td_stats_t;

typedef void (*td_msg_cb_t)(const td_decoded_t *dec, void *user_data);

typedef struct td_engine_s td_engine_t;

/* Create/destroy engine for a given audio sample rate & protocol (0=FT4, 1=FT8, 2=FT2).
 * max_samples should hold one full slot (e.g. max_blocks * block_size). */
td_engine_t *td_create(int sample_rate, int proto, int max_samples);
void         td_destroy(td_engine_t *e);

/* Configure active passband [low_hz, high_hz], feature flags, and wall-time budget (ms; 0 = unlimited). */
void td_set_filter(td_engine_t *e, float low_hz, float high_hz);
void td_set_flags(td_engine_t *e, uint32_t flags);
void td_set_budget_ms(td_engine_t *e, int budget_ms);
void td_set_max_passes(td_engine_t *e, int max_passes); /* 1..3, default 3 */

/* Special slot_id values for td_set_slot_timing() */
#define TD_SLOT_ID_AUTO     (-1LL)   /* Offline/sequential caller: auto-increment slot_id, 0 offset */
#define TD_SLOT_ID_INVALID  (-2LL)   /* Unknown/corrupted timing: skip multi-slot ring cache/stack */

/* Reset per-slot audio accumulator (preserves multi-slot LLR track history across slots). */
void td_slot_reset(td_engine_t *e);

/* Clear multi-slot history too (e.g. on band/frequency QSY, clock step, or mode change). */
void td_clear_history(td_engine_t *e);

/* Provide exact UTC slot index and raw_buf[0] offset (seconds from UTC slot boundary)
 * for live time-aligned multi-slot stacking and gap/TX-slot rejection.
 * Reset to TD_SLOT_ID_AUTO on td_slot_reset(). */
void td_set_slot_timing(td_engine_t *e, int64_t slot_id, float start_offset_sec);

/* Append raw RX audio samples for the current slot. */
void td_feed_samples(td_engine_t *e, const float *samples, int n_samples);

/* Notify engine of a message already decoded in Pass 1 (by ft8_lib's incremental pass)
 * so Turbo Deep subtracts it and never emits duplicates. */
void td_register_existing(td_engine_t *e, const ftx_message_t *msg,
                          float freq_hz, float time_sec);

/* Run the full Turbo Deep pipeline on the current slot's audio buffer.
 * slot_parity: 0 = even slot, 1 = odd slot (for multi-slot LLR stacking).
 * hash_if: ft8_lib callsign hash table interface (may be NULL to use default hash_if).
 * Returns number of NEW messages decoded and delivered via cb. */
int td_run_deep(td_engine_t *e, int slot_parity,
                ftx_callsign_hash_interface_t *hash_if,
                td_msg_cb_t cb, void *user_data,
                td_stats_t *stats_out);

/* Standalone heavy-tail QRN blanker helper (reusable by JS8/JTTY/Olivia/etc.).
 * Returns count of impulses attenuated. */
uint32_t td_qrn_blank_buffer(const float *in, float *out, int n_samples, int block_len);

#ifdef __cplusplus
}
#endif
