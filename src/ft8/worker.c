/*
 *  SPDX-License-Identifier: LGPL-2.1-or-later
 *
 *  Xiegu X6100 LVGL GUI
 *
 *  Copyright (c) 2024 Georgy Dyuldin aka R2RFE
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "worker.h"
#include "../board.h"

#include "../util.h"
#include "gfsk.h"
#include "ft2.h"
#include "hound.h"
#include "msg_encode.h"
#include "time_sync.h"
#ifdef HAVE_TURBO_DEEP_FT8
#include "turbo_deep.h"
#endif

#include "lvgl/lvgl.h"
#include <ft8lib/constants.h>
#include <ft8lib/decode.h>
#include <ft8lib/encode.h>
#include <ft8lib/hashtable.h>
#include <ft8lib/message.h>
#include <liquid/liquid.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <errno.h>
#include <ctype.h>
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

#define MAX_CANDIDATES 200
#define MAX_DECODED_MESSAGES 128
#define LDPC_ITERATIONS 25
#define TIME_OSR 4               // Time oversampling rate (symbol subdivision)
#define FREQ_OSR 2               // Frequency oversampling rate (bin subdivision)
#define FTXLIB_MIN_SCORE_DEFAULT 10
#define FTXLIB_MIN_SCORE_PATH BOARD_DATA "/ft8lib_min_score.txt"
#define DECODE_BLOCK_STRIDE 2    // Try to decode each N block
#define EARLY_LDPC_ITERATIONS 25 // LDPC iterations on early decoding

static float complex *time_buf;
static float complex *freq_buf;
static fftplan        fft;
static windowf        frame_window;
static float         *rx_window = NULL;

static float symbol_period;
static int   block_size;
static int   subblock_size;
static int   nfft;

static uint8_t n_tones;  // Number of tones for generate message and check minimal length for rx
static uint8_t sync_num; // Length of sync

/* Decode score threshold (minimum candidate score). Initialised from
 * FTXLIB_MIN_SCORE_PATH on first ftx_worker_init() so a power user can
 * tweak sensitivity vs false-positive rate without a rebuild. The file is
 * (re)created with the default value when missing or unparsable. */
static int             ft8lib_min_score = FTXLIB_MIN_SCORE_DEFAULT;

static void ftx_min_score_write_default(void) {
    FILE *wf = fopen(FTXLIB_MIN_SCORE_PATH, "w");
    if (!wf) return;
    fprintf(wf, "%d\n", FTXLIB_MIN_SCORE_DEFAULT);
    fclose(wf);
}

static void ftx_min_score_load_or_create(void) {
    FILE *f = fopen(FTXLIB_MIN_SCORE_PATH, "r");
    if (!f) {
        if (errno == ENOENT) {
            ftx_min_score_write_default();
        }
        ft8lib_min_score = FTXLIB_MIN_SCORE_DEFAULT;
        return;
    }
    int val = FTXLIB_MIN_SCORE_DEFAULT;
    if (fscanf(f, "%d", &val) != 1)
        val = FTXLIB_MIN_SCORE_DEFAULT;
    fclose(f);
    ft8lib_min_score = val;
    if (val == FTXLIB_MIN_SCORE_DEFAULT)
        ftx_min_score_write_default();
}

static int             num_candidates;
static ftx_candidate_t candidate_list[MAX_CANDIDATES];
static ftx_message_t   decoded[MAX_DECODED_MESSAGES];
static ftx_message_t  *decoded_hashtable[MAX_DECODED_MESSAGES];
static ftx_waterfall_t wf;
static int             find_candidates_at;
static char            own_call[12];   /* kept in the hash table: remember_own_call() */
static ftx_worker_stats_t stats;

#ifdef HAVE_TURBO_DEEP_FT8
static td_engine_t *td_eng                = NULL;
static bool         td_slot_odd           = false;
static int64_t      td_slot_id            = TD_SLOT_ID_AUTO;
static float        td_start_offset_sec   = 0.0f;
static bool         td_deep_ran           = false;
static int          td_deep_trigger_block = 0;
static float        td_filter_low_hz      = 150.0f;
static float        td_filter_high_hz     = 3200.0f;
#endif

void ftx_worker_set_filter(int32_t low_hz, int32_t high_hz) {
#ifdef HAVE_TURBO_DEEP_FT8
    if (high_hz > low_hz + 100) {
        td_filter_low_hz  = (float)low_hz;
        td_filter_high_hz = (float)high_hz;
        if (td_eng) td_set_filter(td_eng, td_filter_low_hz, td_filter_high_hz);
    }
#else
    (void)low_hz; (void)high_hz;
#endif
}

void ftx_worker_set_slot_parity(bool odd) {
#ifdef HAVE_TURBO_DEEP_FT8
    td_slot_odd = odd;
#else
    (void)odd;
#endif
}

void ftx_worker_set_slot_timing(int64_t slot_id, float start_offset_sec) {
#ifdef HAVE_TURBO_DEEP_FT8
    td_slot_id          = slot_id;
    td_start_offset_sec = start_offset_sec;
#else
    (void)slot_id; (void)start_offset_sec;
#endif
}

void ftx_worker_clear_history(void) {
#ifdef HAVE_TURBO_DEEP_FT8
    if (td_eng) td_clear_history(td_eng);
#endif
}

static void decode_messages(const ftx_waterfall_t *wf, int *num_candidates, ftx_candidate_t *candidate_list,
                            ftx_message_t *decoded, ftx_message_t **decoded_hashtable, int ldpc_iterations,
                            decoded_msg_cb msg_cb, void *user_data);

static int get_message_snr(const ftx_waterfall_t *wf, const ftx_candidate_t *candidate, ftx_message_t *msg);

/* A station answering a non-standard call of ours (KF0QGT/6Y) sends it as a hash, "<KF0QGT/6Y> W1ABC -05", which
 * decodes only with the hash in the table; the table had it only from our own transmissions and drops a call after
 * 10 quiet slots, so a call to us read "<...> W1ABC -05", not to us, before our first transmission and after a pause.
 * Encoding "CQ <our call>" puts it there; done at each slot (SP2KMO's upstream d10ae10) */
static void remember_own_call(void) {
    ftx_message_t msg;
    char          text[20];

    if (!own_call[0]) return;
    snprintf(text, sizeof(text), "CQ %s", own_call);
    ftx_message_init(&msg);
    ftx_message_encode(&msg, &hash_if, text);
}

void ftx_worker_set_own_call(const char *call) {
    if (!call || strlen(call) >= sizeof(own_call)) {
        own_call[0] = '\0';
        return;
    }
    strcpy(own_call, call);
}

/**
 * Init worker
 */
void ftx_worker_init(int sample_rate, ftx_protocol_t protocol) {
    ftx_min_score_load_or_create();
    memset(&stats, 0, sizeof(stats));   /* nothing of a decoder before */
    float slot_period;

    switch ((int)protocol) {
    case FTX_PROTOCOL_FT2:
        /* FT4 at twice the speed (ft2.h) */
        slot_period = FT2_SLOT_TIME;
        symbol_period = FT2_SYMBOL_PERIOD;
        n_tones = FT4_NN;
        sync_num = FT4_NUM_SYNC;
        break;
    case FTX_PROTOCOL_FT8:
        slot_period = FT8_SLOT_TIME;
        symbol_period = FT8_SYMBOL_PERIOD;
        n_tones = FT8_NN;
        sync_num = FT8_NUM_SYNC;
        break;
    case FTX_PROTOCOL_FT4:
        slot_period = FT4_SLOT_TIME;
        symbol_period = FT4_SYMBOL_PERIOD;
        n_tones = FT4_NN;
        sync_num = FT4_NUM_SYNC;
        break;
    default:
        LV_LOG_ERROR("Unsupported protocol: %lu", protocol);
        return;
    }
    int num_samples = slot_period * sample_rate;

    hashtable_init(1024);
    remember_own_call();

    /* FT8 decoder */

    block_size = (int)(sample_rate * symbol_period); // samples corresponding to one FSK symbol
    subblock_size = block_size / TIME_OSR;

    const int max_blocks = (int)(slot_period / symbol_period);
    // TODO: skip bins outside filter
    const int num_bins = sample_rate * symbol_period / 2;

    const size_t mag_stride = (size_t)TIME_OSR * (size_t)FREQ_OSR * (size_t)num_bins * sizeof(WF_ELEM_T);
    if (mag_stride == 0 || (size_t)max_blocks > SIZE_MAX / mag_stride) {
        LV_LOG_ERROR("FT8 worker: mag_size calculation overflow");
        goto error_cleanup;
    }

    size_t mag_size = (size_t)max_blocks * mag_stride;

    wf.max_blocks = max_blocks;
    wf.num_bins = num_bins;
    wf.time_osr = TIME_OSR;
    wf.freq_osr = FREQ_OSR;
    wf.block_stride = TIME_OSR * FREQ_OSR * num_bins;
    wf.mag = (uint8_t *)malloc(mag_size);
    if (!wf.mag) {
        LV_LOG_ERROR("FT8 worker: wf.mag malloc failed");
        goto error_cleanup;
    }
    wf.protocol = ftx_lib_protocol(protocol);   /* FT2 decodes as FT4 */

    find_candidates_at = n_tones - sync_num;

    /* FT8 DSP */
    nfft = block_size * FREQ_OSR;
    float fft_norm = 2.0f / nfft;
    time_buf = (float complex *)malloc(nfft * sizeof(float complex));
    freq_buf = (float complex *)malloc(nfft * sizeof(float complex));
    if (!time_buf || !freq_buf) {
        LV_LOG_ERROR("FT8 worker: time_buf/freq_buf malloc failed");
        goto error_cleanup;
    }
    fft = fft_create_plan(nfft, time_buf, freq_buf, LIQUID_FFT_FORWARD, 0);
    frame_window = windowf_create(nfft);

    rx_window = malloc(nfft * sizeof(float));
    if (!rx_window) {
        LV_LOG_ERROR("FT8 worker: rx_window malloc failed");
        goto error_cleanup;
    }
    float window_norm = 2.0f / nfft;

    for (uint16_t i = 0; i < nfft; i++) {
        rx_window[i] = liquid_hann(i, nfft) * window_norm;
    }

#ifdef HAVE_TURBO_DEEP_FT8
    if (td_eng) {
        td_destroy(td_eng);
        td_eng = NULL;
    }
    td_eng = td_create(sample_rate, (int)protocol, (max_blocks + 2) * block_size);
    if (td_eng) {
        td_set_filter(td_eng, td_filter_low_hz, td_filter_high_hz);
        if ((int)protocol == (int)FTX_PROTOCOL_FT2) {
            /* FT2: run on last pass only (after on_tick launched TX), strict 180 ms hard cap */
            td_deep_trigger_block = 0;
            td_set_budget_ms(td_eng, 180);
            td_set_max_passes(td_eng, 2);
        } else if ((int)protocol == (int)FTX_PROTOCOL_FT4) {
            /* FT4: 105 sym = 5.04 s; trigger at even block 134 (6.43 s, right after Pass-1 stride),
             * strict 550 ms hard cap finishes ~0.52 s before slot end */
            td_deep_trigger_block = 134;
            td_set_budget_ms(td_eng, 550);
            td_set_max_passes(td_eng, 3);
        } else {
            /* FT8: 79 sym = 12.64 s; trigger at even block 88 (14.08 s, right after Pass-1 stride),
             * strict 700 ms hard cap finishes ~0.22 s before slot end / TX start */
            td_deep_trigger_block = 88;
            td_set_budget_ms(td_eng, 700);
            td_set_max_passes(td_eng, 3);
        }
    }
#endif

    ftx_worker_reset();
    return;

error_cleanup:
    ftx_worker_free();
}

/**
 * Cleanup worker. Safe to call multiple times or on a half-initialised
 * worker (partial allocations are skipped via NULL checks).
 */
void ftx_worker_free() {
    if (wf.mag) {
        free(wf.mag);
        wf.mag = NULL;
    }
    if (frame_window) {
        windowf_destroy(frame_window);
        frame_window = NULL;
    }
    if (fft) {
        fft_destroy_plan(fft);
        fft = NULL;
    }
    if (time_buf) {
        free(time_buf);
        time_buf = NULL;
    }
    if (freq_buf) {
        free(freq_buf);
        freq_buf = NULL;
    }
    if (rx_window) {
        free(rx_window);
        rx_window = NULL;
    }
#ifdef HAVE_TURBO_DEEP_FT8
    if (td_eng) {
        td_destroy(td_eng);
        td_eng = NULL;
    }
#endif
    hashtable_delete();
}

/**
 * Reset worker
 */
void ftx_worker_reset() {
    hashtable_cleanup(10);
    remember_own_call();
    wf.num_blocks = 0;
    num_candidates = 0;
    // Initialize hash table pointers
    for (int i = 0; i < MAX_DECODED_MESSAGES; ++i) {
        decoded_hashtable[i] = NULL;
    }
#ifdef HAVE_TURBO_DEEP_FT8
    td_deep_ran         = false;
    td_slot_id          = TD_SLOT_ID_AUTO;
    td_start_offset_sec = 0.0f;
    if (td_eng) td_slot_reset(td_eng);
#endif
}

int16_t *ftx_worker_ft8_samples(const ftx_message_t *msg, uint16_t signal_freq, uint32_t sample_rate,
                                uint32_t *n_samples) {
    uint8_t tones[FT8_NN];

    ft8_encode(msg->payload, tones);
    return gfsk_synth(tones, FT8_NN, signal_freq, FT8_SYMBOL_BT, FT8_SYMBOL_PERIOD, sample_rate, n_samples);
}

bool ftx_worker_generate_tx_samples(const char *text, const uint16_t signal_freq, const uint32_t sample_rate,
                                    int16_t **samples, uint32_t *n_samples) {
    ftx_message_t    msg;
    ftx_message_rc_t rc = ftx_encode_text(&msg, &hash_if, text);   /* zeroes msg; "<W1ABC> KF0QGT/6Y" as type 4 */

    if (rc != FTX_MESSAGE_RC_OK) {
        LV_LOG_ERROR("Cannot parse message %i", rc);
        return false;
    }

    int16_t *out;

    if (wf.protocol == FTX_PROTOCOL_FT8) {
        out = ftx_worker_ft8_samples(&msg, signal_freq, sample_rate, n_samples);
    } else {
        uint8_t tones[FT4_NN];
        ft4_encode(msg.payload, tones);
        out = gfsk_synth(tones, FT4_NN, signal_freq, FT4_SYMBOL_BT, symbol_period, sample_rate, n_samples);
    }
    if (!out) {
        LV_LOG_ERROR("gfsk_synth allocation failed");
        return false;
    }
    *samples = out;
    return true;
}

/* Fast log10f-free power-to-dB (same degree-5 Chebyshev fit as dsp_math.h, <8e-5 dB error) */
static inline float ft8_pow_to_db(float p) {
    if (p < 1.1754944e-38f) p = 1.1754944e-38f;
    int32_t bits;
    memcpy(&bits, &p, 4);
    int32_t e = (bits >> 23) - 127;
    int32_t m = (bits & 0x7fffff) | 0x3f800000;
    float f;
    memcpy(&f, &m, 4);
    if (f > 1.41421356f) {
        f *= 0.5f;
        e++;
    }
    f -= 1.0f;
    float l = 0.24327277823433333f;
    l = l * f - 0.3936896830253101f;
    l = l * f + 0.48822569555232936f;
    l = l * f - 0.7202141342183704f;
    l = l * f + 1.442517608220981f;
    l = l * f - 6.308052795937077e-06f;
    return 3.0102999566398120f * ((float)e + l);
}

#ifdef __ARM_NEON
static inline float32x4_t ft8_pow_to_db_neon4(float32x4_t p) {
    p = vmaxq_f32(p, vdupq_n_f32(1.1754944e-38f));
    int32x4_t   bits = vreinterpretq_s32_f32(p);
    int32x4_t   e    = vsubq_s32(vshrq_n_s32(bits, 23), vdupq_n_s32(127));
    int32x4_t   m    = vorrq_s32(vandq_s32(bits, vdupq_n_s32(0x7fffff)), vdupq_n_s32(0x3f800000));
    float32x4_t f    = vreinterpretq_f32_s32(m);

    uint32x4_t gt = vcgtq_f32(f, vdupq_n_f32(1.41421356f));
    f = vbslq_f32(gt, vmulq_f32(f, vdupq_n_f32(0.5f)), f);
    e = vsubq_s32(e, vreinterpretq_s32_u32(gt));
    f = vsubq_f32(f, vdupq_n_f32(1.0f));

    float32x4_t l = vdupq_n_f32(0.24327277823433333f);
    l = vmlaq_f32(vdupq_n_f32(-0.3936896830253101f),    l, f);
    l = vmlaq_f32(vdupq_n_f32( 0.48822569555232936f),   l, f);
    l = vmlaq_f32(vdupq_n_f32(-0.7202141342183704f),    l, f);
    l = vmlaq_f32(vdupq_n_f32( 1.442517608220981f),     l, f);
    l = vmlaq_f32(vdupq_n_f32(-6.308052795937077e-06f), l, f);
    return vmulq_f32(vdupq_n_f32(3.0102999566398120f), vaddq_f32(vcvtq_f32_s32(e), l));
}

static inline void ft8_store_db_u8_neon4(uint8_t *dst, float32x4_t db) {
    float32x4_t sc = vmlaq_f32(vdupq_n_f32(240.0f), db, vdupq_n_f32(2.0f));
    sc = vmaxq_f32(sc, vdupq_n_f32(0.0f));
    sc = vminq_f32(sc, vdupq_n_f32(255.0f));
    uint32x4_t u32 = vcvtq_u32_f32(sc);
    dst[0] = (uint8_t)vgetq_lane_u32(u32, 0);
    dst[1] = (uint8_t)vgetq_lane_u32(u32, 1);
    dst[2] = (uint8_t)vgetq_lane_u32(u32, 2);
    dst[3] = (uint8_t)vgetq_lane_u32(u32, 3);
}
#endif

void ftx_worker_put_rx_samples(float *samples, uint32_t n_samples) {
    if (wf.num_blocks >= wf.max_blocks) {
        LV_LOG_ERROR("FT8 wf is full");
        return;
    }

    if (n_samples != (uint32_t)block_size) {
        LV_LOG_ERROR("n_samples(%u) is not equal expected block size(%d)", n_samples, block_size);
        return;
    }
#ifdef HAVE_TURBO_DEEP_FT8
    if (td_eng) {
        td_feed_samples(td_eng, samples, (int)n_samples);
    }
#endif

    float *frame_ptr;
    int    offset    = wf.num_blocks * wf.block_stride;
    int    frame_pos = 0;

    for (int time_sub = 0; time_sub < wf.time_osr; time_sub++) {
        windowf_write(frame_window, &samples[frame_pos], subblock_size);
        frame_pos += subblock_size;

        windowf_read(frame_window, &frame_ptr);

        size_t i = 0;
#ifdef __ARM_NEON
        float32x4_t vzero = vdupq_n_f32(0.0f);
        float *tb = (float *)time_buf;
        for (; i + 4 <= (size_t)nfft; i += 4) {
            float32x4x2_t cplx;
            cplx.val[0] = vmulq_f32(vld1q_f32(rx_window + i), vld1q_f32(frame_ptr + i));
            cplx.val[1] = vzero;
            vst2q_f32(tb + i * 2, cplx);
        }
#endif
        for (; i < (size_t)nfft; i++) {
            time_buf[i] = rx_window[i] * frame_ptr[i];
        }

        fft_execute(fft);

#ifdef __ARM_NEON
        if (wf.freq_osr == 2) {
            uint8_t *dst0 = &wf.mag[offset];
            uint8_t *dst1 = &wf.mag[offset + wf.num_bins];
            const float *fb = (const float *)freq_buf;
            int bin = 0;
            for (; bin + 4 <= wf.num_bins; bin += 4) {
                float32x4x4_t v = vld4q_f32(fb + bin * 4);
                float32x4_t mag2_0 = vmlaq_f32(vmulq_f32(v.val[0], v.val[0]), v.val[1], v.val[1]);
                float32x4_t mag2_1 = vmlaq_f32(vmulq_f32(v.val[2], v.val[2]), v.val[3], v.val[3]);
                ft8_store_db_u8_neon4(dst0 + bin, ft8_pow_to_db_neon4(mag2_0));
                ft8_store_db_u8_neon4(dst1 + bin, ft8_pow_to_db_neon4(mag2_1));
            }
            for (; bin < wf.num_bins; bin++) {
                for (int fs = 0; fs < 2; fs++) {
                    complex float f = freq_buf[bin * 2 + fs];
                    float re = crealf(f), im = cimagf(f);
                    int scaled = (int)(ft8_pow_to_db(re * re + im * im) * 2.0f + 240.0f);
                    if (scaled < 0) scaled = 0;
                    else if (scaled > 255) scaled = 255;
                    wf.mag[offset + fs * wf.num_bins + bin] = (uint8_t)scaled;
                }
            }
            offset += wf.num_bins * 2;
        } else
#endif
        {
            for (int freq_sub = 0; freq_sub < wf.freq_osr; freq_sub++)
                for (int bin = 0; bin < wf.num_bins; bin++) {
                    int           src_bin = (bin * wf.freq_osr) + freq_sub;
                    complex float freq = freq_buf[src_bin];
                    float         re = crealf(freq), im = cimagf(freq);
                    float         db = ft8_pow_to_db(re * re + im * im);
                    int           scaled = (int16_t)(db * 2.0f + 240.0f);

                    if (scaled < 0) {
                        scaled = 0;
                    } else if (scaled > 255) {
                        scaled = 255;
                    }

                    wf.mag[offset] = scaled;
                    offset++;
                }
        }
    }
    wf.num_blocks++;
}

#ifdef HAVE_TURBO_DEEP_FT8
typedef struct {
    decoded_msg_cb msg_cb;
    void          *user_data;
} td_deliver_ctx_t;

static void td_deliver_cb(const td_decoded_t *dec, void *ud) {
    td_deliver_ctx_t *ctx = (td_deliver_ctx_t *)ud;
    if (!dec || !ctx || !ctx->msg_cb) return;

    /* Dedup against Pass-1 decoded_hashtable so a message is never emitted twice */
    ftx_message_t message = dec->msg;
    int  idx_hash = message.hash % MAX_DECODED_MESSAGES;
    bool found_empty = false;
    bool found_dup = false;
    int  probes = 0;
    do {
        if (decoded_hashtable[idx_hash] == NULL) {
            found_empty = true;
        } else if (0 == memcmp(decoded_hashtable[idx_hash]->payload, message.payload, sizeof(message.payload))) {
            found_dup = true;
        } else {
            idx_hash = (idx_hash + 1) % MAX_DECODED_MESSAGES;
            probes++;
        }
    } while (!found_empty && !found_dup && probes < MAX_DECODED_MESSAGES);

    stats.decoded++;
    if (found_dup) {
        stats.duplicates++;
        return;
    }
    if (!found_empty) {
        stats.table_full++;
        return;
    }

    memcpy(&decoded[idx_hash], &message, sizeof(message));
    decoded_hashtable[idx_hash] = &decoded[idx_hash];
    stats.delivered++;

    /* Add FTX_SYNC_DECODER_LAG so Auto Time Sync sees exact same DT reference as Pass-1 decodes */
    float time_out = dec->time_sec + FTX_SYNC_DECODER_LAG * symbol_period;
    ctx->msg_cb(dec->text, dec->snr_db, dec->freq_hz, time_out, ctx->user_data);
}
#endif

void ftx_worker_decode(decoded_msg_cb msg_cb, bool last, void *user_data) {
    if (wf.num_blocks >= find_candidates_at) {
        if (num_candidates == 0) {
            num_candidates = ftx_find_candidates(&wf, MAX_CANDIDATES, candidate_list, ft8lib_min_score);
            stats.searches++;
            stats.candidates += num_candidates;
            if (last) {
                /* Decode freshly found last-pass candidates instead of dropping them */
                decode_messages(&wf, &num_candidates, candidate_list, decoded, decoded_hashtable, LDPC_ITERATIONS,
                                msg_cb, user_data);
            }
        } else if (last) {
            // Last decoding
            decode_messages(&wf, &num_candidates, candidate_list, decoded, decoded_hashtable, LDPC_ITERATIONS, msg_cb,
                            user_data);
        } else if (wf.num_blocks % DECODE_BLOCK_STRIDE == 0) {
            // incremental decoding
            decode_messages(&wf, &num_candidates, candidate_list, decoded, decoded_hashtable, EARLY_LDPC_ITERATIONS,
                            msg_cb, user_data);
        }
    }

#ifdef HAVE_TURBO_DEEP_FT8
    /* Run Turbo Deep multi-pass subtraction + coherent baseband + OSD-2 + multi-slot stacking
     * ONCE per slot inside the guard tail (block 87 for FT8 / 130 for FT4) or at slot end. */
    if (td_eng && !td_deep_ran && wf.num_blocks >= find_candidates_at &&
        (last || (td_deep_trigger_block > 0 && wf.num_blocks >= td_deep_trigger_block))) {
        td_deep_ran = true;
        td_set_slot_timing(td_eng, td_slot_id, td_start_offset_sec);
        td_deliver_ctx_t dctx = { .msg_cb = msg_cb, .user_data = user_data };
        td_stats_t dst;
        int extra = td_run_deep(td_eng, td_slot_odd ? 1 : 0, &hash_if, td_deliver_cb, &dctx, &dst);
        if (extra > 0) {
            LV_LOG_INFO("Turbo Deep FTx: +%d extra (P1=%u P2=%u P3=%u MS=%u OSD=%u sub=%u qrn=%u) %.0f ms",
                        extra, dst.pass1_decodes, dst.pass2_decodes, dst.pass3_decodes,
                        dst.multislot_decodes, dst.via_osd2, dst.subtracted,
                        dst.qrn_blanked_samples, dst.wall_ms);
        }
    }
#endif
}

int ftx_worker_get_block_size() {
    return block_size;
}

bool ftx_worker_is_full() {
    return wf.max_blocks <= wf.num_blocks;
}

void ftx_worker_take_stats(ftx_worker_stats_t *out) {
    *out = stats;
    memset(&stats, 0, sizeof(stats));
}

typedef struct {
    bool                ok;
    ftx_message_t       message;
    ftx_decode_status_t status;
} turbo_cand_res_t;

typedef struct {
    const ftx_waterfall_t *wf;
    const ftx_candidate_t *candidate_list;
    const int             *ready_idx;
    int                    n_ready;
    int                    ldpc_iterations;
    atomic_int             next;
    turbo_cand_res_t      *results;
} turbo_ft8_pool_t;

static void turbo_ft8_run_slice(turbo_ft8_pool_t *pool) {
    for (;;) {
        int k = atomic_fetch_add_explicit(&pool->next, 1, memory_order_relaxed);
        if (k >= pool->n_ready)
            break;
        const ftx_candidate_t *cand = &pool->candidate_list[pool->ready_idx[k]];
        pool->results[k].ok = ftx_decode_candidate(pool->wf, cand, pool->ldpc_iterations,
                                                   &pool->results[k].message, &pool->results[k].status);
    }
}

/* Persistent Core-3 LDPC helper thread: avoids pthread_create/join overhead on every decode stride */
static pthread_mutex_t   ft8_help_mux  = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t    ft8_help_cv   = PTHREAD_COND_INITIALIZER;
static pthread_cond_t    ft8_done_cv   = PTHREAD_COND_INITIALIZER;
static bool              ft8_help_up   = false;
static turbo_ft8_pool_t *ft8_help_job  = NULL;
static bool              ft8_help_busy = false;

static void *turbo_ft8_helper_loop(void *arg) {
    (void)arg;
#ifndef HOST_BUILD
    cpu_set_t cpus;
    CPU_ZERO(&cpus);
    CPU_SET(3, &cpus);
    sched_setaffinity(0, sizeof(cpus), &cpus);
#endif
    pthread_mutex_lock(&ft8_help_mux);
    for (;;) {
        while (!ft8_help_job) {
            pthread_cond_wait(&ft8_help_cv, &ft8_help_mux);
        }
        turbo_ft8_pool_t *job = ft8_help_job;
        ft8_help_job = NULL;
        pthread_mutex_unlock(&ft8_help_mux);

        turbo_ft8_run_slice(job);

        pthread_mutex_lock(&ft8_help_mux);
        ft8_help_busy = false;
        pthread_cond_signal(&ft8_done_cv);
    }
    return NULL;
}

static void turbo_ft8_ensure_helper(void) {
    if (ft8_help_up) return;
    pthread_t th;
    if (pthread_create(&th, NULL, turbo_ft8_helper_loop, NULL) == 0) {
        pthread_detach(th);
        ft8_help_up = true;
    }
}
static void decode_messages(const ftx_waterfall_t *wf, int *num_candidates, ftx_candidate_t *candidate_list,
                            ftx_message_t *decoded, ftx_message_t **decoded_hashtable, int ldpc_iterations,
                            decoded_msg_cb msg_cb, void *user_data) {
    // Go over candidates and attempt to decode messages

    if (!num_candidates || *num_candidates <= 0) return;

    /* Use fixed-size array sized to MAX_CANDIDATES instead of a VLA based
     * on *num_candidates so a zero value cannot create a zero-length VLA
     * (undefined behaviour). The early-return guard above makes this safe. */
    int              to_delete_idx[MAX_CANDIDATES];
    int              to_delete_size = 0;
    turbo_cand_res_t results[MAX_CANDIDATES];

    for (int idx = 0; idx < *num_candidates; ++idx) {
        const ftx_candidate_t *cand = &candidate_list[idx];
        if ((cand->time_offset + n_tones - sync_num) >= wf->num_blocks) {
            continue;
        }
        to_delete_idx[to_delete_size++] = idx;
    }

    if (to_delete_size == 0) return;
    stats.tried += to_delete_size;

    /* Parallelize pure LDPC candidate decoding across Cores 2 & 3 (~1.85x faster on busy bands) */
    turbo_ft8_pool_t pool = {
        .wf              = wf,
        .candidate_list  = candidate_list,
        .ready_idx       = to_delete_idx,
        .n_ready         = to_delete_size,
        .ldpc_iterations = ldpc_iterations,
        .results         = results,
    };
    atomic_init(&pool.next, 0);

    bool dispatched = false;
    if (to_delete_size >= 4) {
        pthread_mutex_lock(&ft8_help_mux);
        turbo_ft8_ensure_helper();
        if (ft8_help_up && !ft8_help_busy) {
            ft8_help_busy = true;
            ft8_help_job  = &pool;
            dispatched    = true;
            pthread_cond_signal(&ft8_help_cv);
        }
        pthread_mutex_unlock(&ft8_help_mux);
    }
    turbo_ft8_run_slice(&pool);
    if (dispatched) {
        pthread_mutex_lock(&ft8_help_mux);
        while (ft8_help_busy) {
            pthread_cond_wait(&ft8_done_cv, &ft8_help_mux);
        }
        pthread_mutex_unlock(&ft8_help_mux);
    }

    /* Serial hash-table dedup and callback delivery in exact deterministic candidate order */
    for (int k = 0; k < to_delete_size; ++k) {
        const ftx_candidate_t *cand = &candidate_list[to_delete_idx[k]];
        if (!results[k].ok) {
            if (results[k].status.ldpc_errors > 0) {
                LV_LOG_INFO("LDPC decode: %d errors", results[k].status.ldpc_errors);
            } else if (results[k].status.crc_calculated != results[k].status.crc_extracted) {
                LV_LOG_INFO("CRC mismatch!");
            }
            continue;
        }
        ftx_message_t message = results[k].message;
        stats.decoded++;

        float freq_hz = (cand->freq_offset + (float)cand->freq_sub / FREQ_OSR) / symbol_period;
        float time_sec = (cand->time_offset + (float)cand->time_sub / TIME_OSR) * symbol_period;

        LV_LOG_INFO("Checking hash table for %4.1fs / %4.1fHz [%d]...", time_sec, freq_hz, cand->score);
        int  idx_hash = message.hash % MAX_DECODED_MESSAGES;
        bool found_empty_slot = false;
        bool found_duplicate = false;
        int  probes = 0;
        do {
            if (decoded_hashtable[idx_hash] == NULL) {
                LV_LOG_INFO("Found an empty slot");
                found_empty_slot = true;
            } else if ((decoded_hashtable[idx_hash]->hash == message.hash) &&
                       (0 == memcmp(decoded_hashtable[idx_hash]->payload, message.payload, sizeof(message.payload)))) {
                LV_LOG_INFO("Found a duplicate!");
                found_duplicate = true;
            } else {
                LV_LOG_INFO("Hash table clash!");
                idx_hash = (idx_hash + 1) % MAX_DECODED_MESSAGES;
                probes++;
            }
        } while (!found_empty_slot && !found_duplicate && probes < MAX_DECODED_MESSAGES);
        if (found_duplicate) stats.duplicates++;
        else if (!found_empty_slot) stats.table_full++;     /* the slot's table of messages full: this one is lost */

        if (found_empty_slot) {
            // Fill the empty hashtable slot
            memcpy(&decoded[idx_hash], &message, sizeof(message));
            decoded_hashtable[idx_hash] = &decoded[idx_hash];

            char             text[FTX_MAX_MESSAGE_LENGTH];
            ftx_message_rc_t unpack_status = ftx_message_decode(&message, &hash_if, text);
            if (unpack_status == FTX_MESSAGE_RC_ERROR_TYPE && hound_unpack_dxpedition(&message, text))
                unpack_status = FTX_MESSAGE_RC_OK; /* a Fox's multi-stream message */
            if (unpack_status != FTX_MESSAGE_RC_OK) {
                LV_LOG_INFO("Error [%d] while unpacking!", (int)unpack_status);
                stats.unpack_errors++;
            } else {
                stats.delivered++;
                int snr = get_message_snr(wf, cand, &message);
#ifdef HAVE_TURBO_DEEP_FT8
                if (td_eng) {
                    /* Subtract FTX_SYNC_DECODER_LAG so Turbo Deep subtracts at exact true start time */
                    td_register_existing(td_eng, &message, freq_hz,
                                         time_sec - FTX_SYNC_DECODER_LAG * symbol_period);
                }
#endif
                msg_cb(text, snr, freq_hz, time_sec, user_data);
            }
        }
    }
    // Remove decoded candidate;
    ftx_delete_candidates(to_delete_idx, to_delete_size, candidate_list, num_candidates);
}

static int get_message_snr(const ftx_waterfall_t *wf, const ftx_candidate_t *candidate, ftx_message_t *msg) {
    uint8_t n_tones = (wf->protocol == FTX_PROTOCOL_FT4) ? FT4_NN : FT8_NN;
    uint8_t tones[n_tones];

    if (wf->protocol == FTX_PROTOCOL_FT4) {
        ft4_encode(msg->payload, tones);
    } else {
        ft8_encode(msg->payload, tones);
    }
    return ftx_get_snr(wf, candidate, tones, n_tones);
}
