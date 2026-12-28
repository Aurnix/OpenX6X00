/*
 *  SPDX-License-Identifier: LGPL-2.1-or-later
 *
 *  OpenX6X00 Turbo — Deep FT8 / FT4 / FT2 Decoder Engine
 *
 *  Six-layer mathematical upgrade over single-pass ft8_lib:
 *    0. Middleton Class-A / Cauchy heavy-tail impulsive QRN blanker
 *       + per-symbol noise-variance erasure weighting
 *    1. 1-shot slot R2C FFT -> 4096-pt brick-wall complex baseband
 *       with unwindowed rectangular matched filters, coherent Costas
 *       fine (df, dt) polish, and 4 LLR modes (1-sym, 2-sym coh,
 *       3-sym coh, and phase-unwrapped Costas fully coherent)
 *    2. Trapping-set-breaking Normalized/Damped Min-Sum BP + dithered
 *       restarts + fast bitpacked Ordered Statistics Decoding (OSD-2)
 *       with strict CRC-14 + grammar + 79-symbol tone-correlation gate
 *    3. Legendre-QSB (P0..P3) complex channel envelope tracking &
 *       Gauss-Seidel multi-user joint subtraction across up to 3 passes
 *    4. Blind passband-wide multi-slot LLR stacking (2-4 same-parity
 *       slots, +3.0 to +6.0 dB) for repeating weak DX (-26..-28 dB)
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "turbo_deep.h"
#include "ft2.h"

#include <ft8lib/constants.h>
#include <ft8lib/crc.h>
#include <ft8lib/decode.h>
#include <ft8lib/encode.h>
#include <ft8lib/hashtable.h>
#include <ft8lib/ldpc.h>
#include <ft8lib/message.h>

#include <fftw3.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ---------- Tunable Engine Constants ---------------------------------- */

#define TD_N_BB              4096   /* Complex baseband length (power of 2) */
#define TD_MAX_DECODED       96     /* Max unique decoded messages per slot */
#define TD_MAX_CANDS_SEARCH  128    /* Raw Costas heap size before sub-bin dedup */
#define TD_MAX_CANDS_PASS    48     /* Max unique Costas candidates evaluated per pass */
#define TD_MAX_SUBTRACT      64     /* Max signals subtracted per slot */
#define TD_LEGENDRE_ORDER    4      /* P0..P3 QSB envelope basis */

/* Multi-slot blind LLR stacking ring (per parity: even=0, odd=1) */
#define TD_RING_SLOTS        4      /* Keep last 4 slots per parity (up to 4-slot = +6 dB) */

/* GFSK constant K = pi * sqrt(2 / ln(2)) */
#define TD_GFSK_K            5.336446f

/* ---------- Internal Types -------------------------------------------- */

typedef struct {
    float re;
    float im;
} td_cpx_t;

typedef struct {
    uint8_t  tones[FT4_NN];         /* Max 105 (FT8 uses 79, FT4/FT2 use 105) */
    float    freq_hz;
    float    time_sec;
    double   c_re[TD_LEGENDRE_ORDER];
    double   c_im[TD_LEGENDRE_ORDER];
    bool     subtracted;
} td_sub_sig_t;

typedef struct {
    uint32_t       slot_seq;
    int64_t        slot_id;          /* Exact UTC slot index (or synthetic sequential when AUTO) */
    float          start_offset_sec; /* Offset of raw_buf[0] from UTC slot boundary (s) */
    int            wf_num_blocks;
    int            wf_num_bins;
    int            wf_block_stride;
    uint8_t       *wf_mag;          /* Cached clean post-subtraction waterfall (~180 KB) */
    size_t         wf_mag_cap;
    fftwf_complex *fft_out;         /* Cached clean post-subtraction slot R2C FFT (~786 KB) */
} td_ring_slot_t;

struct td_engine_s {
    /* Protocol & audio geometry */
    int            sample_rate;
    int            proto;           /* 0=FT4, 1=FT8, 2=FT2 */
    ftx_protocol_t lib_proto;       /* FTX_PROTOCOL_FT4 or FTX_PROTOCOL_FT8 */
    float          symbol_period;
    float          df_tone;         /* 1 / symbol_period (6.25, 20.833, 41.667 Hz) */
    float          symbol_bt;
    int            n_tones;         /* 79 (FT8) or 105 (FT4/FT2) */
    int            n_data;          /* 58 (FT8) or 87 (FT4/FT2) */
    int            n_sym_tones;     /* 8 (FT8) or 4 (FT4/FT2) */
    int            bits_per_sym;    /* 3 (FT8) or 2 (FT4/FT2) */
    int            block_size;      /* round(sample_rate * symbol_period) */
    double         exact_spsym;     /* Exact sample_rate * symbol_period (e.g. 529.2, 264.6) */
    float          wf_df;           /* Exact spectrogram bin spacing = sample_rate / block_size */
    float          wf_tukey_energy; /* sum(wf_tukey[i]^2) for exact in-band noise PSD calibration */
    int            max_samples;

    /* Configuration */
    float          filter_low_hz;
    float          filter_high_hz;
    uint32_t       flags;
    int            budget_ms;
    int            max_passes;
    int64_t        cur_slot_id;
    float          cur_start_offset_sec;

    /* Slot audio buffers */
    float         *raw_buf;         /* Original slot samples (untouched by QRN blanker) */
    float         *res_buf;         /* Working residual after subtraction */
    float         *clean_buf;       /* QRN-blanked copy of res_buf for FFT/demod */
    int            n_samples;

    /* 1-shot slot R2C FFT & 4096-pt candidate baseband IFFT */
    int            n_slot_fft;
    float         *slot_fft_in;
    fftwf_complex *slot_fft_out;
    fftwf_plan     slot_r2c_plan;

    fftwf_complex *bb_fft_in;
    fftwf_complex *bb_fft_out;
    fftwf_plan     bb_ifft_plan;
    double         fs_bb;
    double         spsym_bb;
    double         df_slot;

    /* Fast internal 1-symbol zero-padded spectrogram for Costas candidate search */
    int            wf_nfft;         /* 2 * block_size -> freq_osr = 2 */
    int            wf_time_osr;     /* 2 */
    int            wf_freq_osr;     /* 2 */
    float         *wf_fft_in;
    fftwf_complex *wf_fft_out;
    fftwf_plan     wf_r2c_plan;
    float         *wf_tukey;        /* Gentle Tukey-0.1 window (near-0 dB SNR loss) */
    ftx_waterfall_t wf;

    /* Precomputed GFSK Gaussian pulse (3 * pulse_spsym) & LDPC systematic G[91][3] */
    int            pulse_spsym;
    float         *gfsk_pulse;
    uint64_t       G_sys[FTX_LDPC_K][3]; /* 91 x 174 bitpacked generator matrix */
    uint8_t        nm_to_j[FTX_LDPC_M][7]; /* Direct edge index: for check m, edge k -> slot j in var v */
    uint8_t        mn_to_k[FTX_LDPC_N][3]; /* Direct edge index: for var n, slot j -> edge k in check m */

    /* Precomputed tone step phasors exp(-j*2*pi*m/spsym_bb) for m = -1..8 (indexed m+1) */
    float          tone_dw_re[10];
    float          tone_dw_im[10];

    /* Precomputed FT8/FT4 inverse Gray map & bit-mask tables */
    uint8_t        tone_to_bits[8];

    /* Per-slot decoded dedup & subtraction state */
    ftx_message_t  decoded_msgs[TD_MAX_DECODED];
    int            n_decoded;
    td_sub_sig_t   sub_sigs[TD_MAX_SUBTRACT];
    int            n_sub_sigs;

    /* Multi-slot LLR track history (parity 0 = even, 1 = odd) */
    td_ring_slot_t ring[2][TD_RING_SLOTS];
    uint32_t       slot_counter[2];
};

/* ---------- Timing & Small Math Helpers ------------------------------- */

static inline double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static inline float fast_pow_to_db(float p) {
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

static float quickselect_f(float *arr, int n, int k) {
    if (n <= 0) return 0.0f;
    if (k < 0) k = 0;
    if (k >= n) k = n - 1;
    int left = 0, right = n - 1;
    while (left < right) {
        float pivot = arr[(left + right) >> 1];
        int i = left, j = right;
        while (i <= j) {
            while (arr[i] < pivot) i++;
            while (arr[j] > pivot) j--;
            if (i <= j) {
                float t = arr[i]; arr[i] = arr[j]; arr[j] = t;
                i++; j--;
            }
        }
        if (k <= j) right = j;
        else if (k >= i) left = i;
        else break;
    }
    return arr[k];
}

/* ---------- Layer 0: Heavy-Tail Impulsive QRN Blanker ----------------- */

uint32_t td_qrn_blank_buffer(const float *in, float *out, int n_samples, int block_len) {
    if (!in || !out || n_samples <= 0) return 0;
    if (block_len < 64) block_len = 512;

    uint32_t blanked = 0;
    float    scratch[256];

    for (int base = 0; base < n_samples; base += block_len) {
        int len = n_samples - base;
        if (len > block_len) len = block_len;

        /* Subsample up to 256 |x| values spanning the whole block for O(1) MAD scale estimate */
        int step = (len > 256) ? ((len + 255) / 256) : 1;
        int m = 0;
        for (int i = 0; i < len && m < 256; i += step) {
            scratch[m++] = fabsf(in[base + i]);
        }
        float med = quickselect_f(scratch, m, m >> 1);
        float sigma = 1.4826f * med;

        if (sigma < 1e-8f) {
            if (out != in) memcpy(out + base, in + base, (size_t)len * sizeof(float));
            continue;
        }

        /* Threshold 4.2*sigma preserves 99.997% of Gaussian + multi-tone FT8 untouched,
         * while redescending Cauchy weight crushes +20..40 dB lightning spikes toward 0. */
        float thresh = 4.2f * sigma;
        float inv_sigma = 1.0f / sigma;

        for (int i = 0; i < len; i++) {
            float x = in[base + i];
            float ax = fabsf(x);
            if (ax > thresh) {
                float excess = (ax - thresh) * inv_sigma;
                float w = 1.0f / (1.0f + excess * excess);
                out[base + i] = x * w;
                blanked++;
            } else {
                out[base + i] = x;
            }
        }
    }
    return blanked;
}

/* ---------- Systematic Generator Matrix & Bit Helpers ----------------- */

static inline int bit_get174(const uint64_t w[3], int idx) {
    return (int)((w[idx >> 6] >> (idx & 63)) & 1ULL);
}

static inline void bit_set174(uint64_t w[3], int idx) {
    w[idx >> 6] |= (1ULL << (idx & 63));
}

static inline void xor174(uint64_t dst[3], const uint64_t src[3]) {
    dst[0] ^= src[0];
    dst[1] ^= src[1];
    dst[2] ^= src[2];
}

static void build_ldpc_generator(uint64_t G_sys[FTX_LDPC_K][3]) {
    memset(G_sys, 0, sizeof(uint64_t) * FTX_LDPC_K * 3);
    /* First 91 columns are identity I_91 */
    for (int i = 0; i < FTX_LDPC_K; i++) {
        bit_set174(G_sys[i], i);
    }
    /* Last 83 columns come from kFTX_LDPC_generator[j][b] (MSB-first bitpacked over 91 rows) */
    for (int j = 0; j < FTX_LDPC_M; j++) {
        for (int i = 0; i < FTX_LDPC_K; i++) {
            uint8_t bit = (kFTX_LDPC_generator[j][i >> 3] >> (7 - (i & 7))) & 1u;
            if (bit) {
                bit_set174(G_sys[i], FTX_LDPC_K + j);
            }
        }
    }
}

/* Verify parity checks of a 174-bit codeword (0 = valid codeword) */
static int check_ldpc_parity(const uint8_t cw[FTX_LDPC_N]) {
    int errs = 0;
    for (int m = 0; m < FTX_LDPC_M; m++) {
        uint8_t s = 0;
        int nr = kFTX_LDPC_Num_rows[m];
        for (int k = 0; k < nr; k++) {
            s ^= cw[kFTX_LDPC_Nm[m][k] - 1];
        }
        if (s) errs++;
    }
    return errs;
}

/* Read-only save_hash no-op: prevents speculative OSD-2 / LDPC grammar probes from
 * polluting ft8_lib's open-addressing callsign hashtable (which infinite-loops when 100% full!). */
static void td_noop_save_hash(const char *callsign, uint32_t n22) {
    (void)callsign;
    (void)n22;
}

static uint32_t td_get_bits(const uint8_t *p, int start, int len) {
    uint32_t v = 0;
    for (int i = start; i < start + len; i++) {
        v = (v << 1) | ((p[i >> 3] >> (7 - (i & 7))) & 1u);
    }
    return v;
}

static void td_put_bits(uint8_t *p, int start, int len, uint32_t v) {
    for (int i = start + len - 1; i >= start; i--, v >>= 1) {
        if (v & 1u) p[i >> 3] |= (uint8_t)(0x80u >> (i & 7));
    }
}

/* Unpack i3=0, n3=1 Fox/Hound DXpedition multi-stream message strictly via caller's hif
 * (matches hound_unpack_dxpedition(), but honors read-only hif during speculative OSD probes). */
static bool td_unpack_dxpedition(const ftx_message_t *msg,
                                 ftx_callsign_hash_interface_t *hif,
                                 char text_out[FTX_MAX_MESSAGE_LENGTH + 4]) {
    if (ftx_message_get_type(msg) != FTX_MESSAGE_TYPE_DXPEDITION) return false;

    uint32_t n28a = td_get_bits(msg->payload, 0, 28);
    uint32_t n28b = td_get_bits(msg->payload, 28, 28);
    uint32_t n10  = td_get_bits(msg->payload, 56, 10);
    uint32_t n5   = td_get_bits(msg->payload, 66, 5);
    if (n28a <= 2 || n28b <= 2) return false; /* DE, QRZ, CQ */

    ftx_message_t std;
    ftx_message_init(&std);
    td_put_bits(std.payload, 0, 29, n28a << 1);
    td_put_bits(std.payload, 29, 29, n28b << 1);
    td_put_bits(std.payload, 59, 16, 32400 + 1); /* ir=0, igrid4=MAXGRID4+1: no grid */
    td_put_bits(std.payload, 74, 3, 1);          /* i3=1 */

    char c1[16] = {0}, c2[16] = {0}, extra[12] = {0}, fox[16] = {0};
    if (ftx_message_decode_std(&std, hif, c1, c2, extra) != FTX_MESSAGE_RC_OK) return false;
    if (!c1[0] || !c2[0]) return false;
    if (!hif || !hif->lookup_hash || !hif->lookup_hash(FTX_CALLSIGN_HASH_10_BITS, n10, fox)) {
        strcpy(fox, "...");
    }
    snprintf(text_out, FTX_MAX_MESSAGE_LENGTH, "%s RR73; %s <%s> %+03d",
             c1, c2, fox, 2 * (int)n5 - 30);
    text_out[FTX_MAX_MESSAGE_LENGTH - 1] = '\0';
    return true;
}

/* Unified unpacker supporting all ft8_lib message types + DXpedition Fox/Hound (i3=0, n3=1). */
static bool td_decode_message_text(const ftx_message_t *msg,
                                   ftx_callsign_hash_interface_t *hif,
                                   char text_out[FTX_MAX_MESSAGE_LENGTH + 4]) {
    memset(text_out, 0, FTX_MAX_MESSAGE_LENGTH + 4);
    ftx_message_rc_t rc = ftx_message_decode(msg, hif, text_out);
    if (rc == FTX_MESSAGE_RC_OK && text_out[0] != '\0') return true;
    if (rc == FTX_MESSAGE_RC_ERROR_TYPE && td_unpack_dxpedition(msg, hif, text_out)) {
        return text_out[0] != '\0';
    }
    return false;
}

/* Pack 91 bits into a91[12], verify non-zero + CRC-14 + protocol un-XOR + message grammar (read-only). */
static bool verify_payload_crc_grammar(const uint8_t cw[FTX_LDPC_N],
                                       ftx_protocol_t lib_proto,
                                       ftx_callsign_hash_interface_t *hif,
                                       ftx_message_t *msg_out,
                                       char text_out[FTX_MAX_MESSAGE_LENGTH + 4]) {
    uint8_t a91[12];
    memset(a91, 0, sizeof(a91));
    for (int i = 0; i < FTX_LDPC_K; i++) {
        if (cw[i]) a91[i >> 3] |= (uint8_t)(0x80u >> (i & 7));
    }

    /* Reject all-zero codeword (trivially satisfies LDPC and CRC-14 = 0) */
    uint8_t any = 0;
    for (int i = 0; i < 10; i++) any |= a91[i];
    if (!any) return false;

    /* Extract 14-bit CRC and recompute over 77 payload bits + 5 zero bits = 82 bits */
    uint16_t crc_ext = ftx_extract_crc(a91);
    uint8_t  tmp[12];
    memcpy(tmp, a91, 12);
    tmp[9] &= 0xF8u;
    tmp[10] = 0;
    tmp[11] = 0;
    uint16_t crc_calc = ftx_compute_crc(tmp, 82);
    if (crc_ext != crc_calc) return false;

    /* Unpack message payload (FT4/FT2 applies kFT4_XOR_sequence) */
    ftx_message_t msg;
    ftx_message_init(&msg);
    msg.hash = crc_ext;
    if (lib_proto == FTX_PROTOCOL_FT4) {
        for (int i = 0; i < 10; i++) {
            msg.payload[i] = a91[i] ^ kFT4_XOR_sequence[i];
        }
        msg.payload[9] &= 0xF8u;
        uint8_t any4 = 0;
        for (int i = 0; i < 10; i++) any4 |= msg.payload[i];
        if (!any4) return false;
    } else {
        memcpy(msg.payload, a91, 10);
        msg.payload[9] &= 0xF8u;
    }

    /* Read-only grammar check via ft8_lib message unpacker (NEVER writes to hashtable!) */
    ftx_callsign_hash_interface_t *base_hif = hif ? hif : &hash_if;
    ftx_callsign_hash_interface_t  ro_hif   = {
        .lookup_hash = base_hif->lookup_hash,
        .save_hash   = td_noop_save_hash,
    };
    char txt[FTX_MAX_MESSAGE_LENGTH + 4];
    if (!td_decode_message_text(&msg, &ro_hif, txt)) return false;

    /* Reject message type 0.7/unknown or control chars */
    for (int i = 0; txt[i] != '\0'; i++) {
        unsigned char ch = (unsigned char)txt[i];
        if (ch < 0x20 || ch > 0x7E) return false;
    }

    if (msg_out) *msg_out = msg;
    if (text_out) {
        strncpy(text_out, txt, FTX_MAX_MESSAGE_LENGTH + 3);
        text_out[FTX_MAX_MESSAGE_LENGTH + 3] = '\0';
    }
    return true;
}

/* ---------- Layer 2A: Damped Normalized Min-Sum BP (Trapping-Set Breaker) -- */

/* LLR convention matching ft8_lib: positive LLR => bit 1, negative => bit 0 */
static int td_damped_minsum_bp(const td_engine_t *e, const float llr_in[FTX_LDPC_N],
                               int max_iters, float alpha, float damp,
                               uint8_t plain[FTX_LDPC_N]) {
    float tov[FTX_LDPC_M][7]; /* check -> var messages */
    float toc[FTX_LDPC_N][3]; /* var -> check messages */

    memset(tov, 0, sizeof(tov));
    for (int n = 0; n < FTX_LDPC_N; n++) {
        toc[n][0] = toc[n][1] = toc[n][2] = llr_in[n];
    }

    int best_errs = FTX_LDPC_M;
    uint8_t cur[FTX_LDPC_N];

    for (int iter = 0; iter < max_iters; iter++) {
        /* Check node update (normalized min-sum with damping, O(1) direct edge indexing) */
        for (int m = 0; m < FTX_LDPC_M; m++) {
            int nr = kFTX_LDPC_Num_rows[m];
            float min1 = 1e30f, min2 = 1e30f;
            int min1_k = 0;
            int sign_prod = 1;
            int signs[7];

            for (int k = 0; k < nr; k++) {
                int v = kFTX_LDPC_Nm[m][k] - 1;
                float msg = toc[v][e->nm_to_j[m][k]];
                int s = (msg < 0.0f) ? -1 : 1;
                signs[k] = s;
                sign_prod *= s;
                float am = fabsf(msg);
                if (am < min1) {
                    min2 = min1;
                    min1 = am;
                    min1_k = k;
                } else if (am < min2) {
                    min2 = am;
                }
            }

            int parity_flip = (nr & 1) ? -1 : 1;
            for (int k = 0; k < nr; k++) {
                float mag = (k == min1_k) ? min2 : min1;
                float new_msg = (float)(parity_flip * sign_prod * signs[k]) * alpha * mag;
                tov[m][k] = damp * tov[m][k] + (1.0f - damp) * new_msg;
            }
        }

        /* Variable node update & hard decision (O(1) direct edge indexing) */
        for (int n = 0; n < FTX_LDPC_N; n++) {
            float inc0 = tov[kFTX_LDPC_Mn[n][0] - 1][e->mn_to_k[n][0]];
            float inc1 = tov[kFTX_LDPC_Mn[n][1] - 1][e->mn_to_k[n][1]];
            float inc2 = tov[kFTX_LDPC_Mn[n][2] - 1][e->mn_to_k[n][2]];
            float sum = llr_in[n] + inc0 + inc1 + inc2;
            cur[n] = (sum > 0.0f) ? 1 : 0;
            toc[n][0] = sum - inc0;
            toc[n][1] = sum - inc1;
            toc[n][2] = sum - inc2;
        }

        int errs = check_ldpc_parity(cur);
        if (errs < best_errs) {
            best_errs = errs;
            memcpy(plain, cur, FTX_LDPC_N);
            if (errs == 0) return 0;
        }
    }
    return best_errs;
}

/* ---------- Layer 2B: Fast Bitpacked OSD-2 Decoder -------------------- */

/* Unpack bitpacked 174-bit permuted codeword back to natural bit order */
static inline void unpack_perm_cw(const uint64_t cw_p[3], const int perm[FTX_LDPC_N],
                                  uint8_t cw_nat[FTX_LDPC_N]) {
    for (int j = 0; j < FTX_LDPC_N; j++) {
        cw_nat[perm[j]] = (uint8_t)bit_get174(cw_p, j);
    }
}

/* Fast soft distance in permuted coordinates: sum of |llr_p[j]| where cw_p[j] != hard_p[j] */
static inline float soft_dist_perm(const uint64_t cw_p[3], const uint64_t hard_p[3],
                                   const float abs_llr_p[FTX_LDPC_N]) {
    uint64_t diff[3] = { cw_p[0] ^ hard_p[0], cw_p[1] ^ hard_p[1], cw_p[2] ^ hard_p[2] };
    float d = 0.0f;
    for (int w = 0; w < 3; w++) {
        uint64_t v = diff[w];
        int base = w << 6;
        while (v) {
            int b = __builtin_ctzll(v);
            d += abs_llr_p[base + b];
            v &= v - 1ULL;
        }
    }
    return d;
}

static bool td_osd2_decode(const td_engine_t *e,
                           const float llr[FTX_LDPC_N],
                           ftx_callsign_hash_interface_t *hif,
                           float min_agree_z,
                           uint8_t cw_out[FTX_LDPC_N],
                           ftx_message_t *msg_out,
                           char text_out[FTX_MAX_MESSAGE_LENGTH + 4],
                           float *best_dist_out) {
    /* 1. Sort bit positions 0..173 by descending |llr| */
    int perm[FTX_LDPC_N];
    float abs_l[FTX_LDPC_N];
    for (int i = 0; i < FTX_LDPC_N; i++) {
        perm[i] = i;
        abs_l[i] = fabsf(llr[i]);
    }
    for (int i = 1; i < FTX_LDPC_N; i++) {
        int pi = perm[i];
        float ai = abs_l[pi];
        int j = i - 1;
        while (j >= 0 && abs_l[perm[j]] < ai) {
            perm[j + 1] = perm[j];
            j--;
        }
        perm[j + 1] = pi;
    }

    /* 2. Build column-permuted generator matrix M[91][3] */
    uint64_t M[FTX_LDPC_K][3];
    memset(M, 0, sizeof(M));
    for (int r = 0; r < FTX_LDPC_K; r++) {
        for (int c = 0; c < FTX_LDPC_N; c++) {
            if (bit_get174(e->G_sys[r], perm[c])) {
                bit_set174(M[r], c);
            }
        }
    }

    /* 3. GF(2) Gaussian elimination on first 91 independent columns (MRIP) */
    for (int col = 0; col < FTX_LDPC_K; col++) {
        int piv = -1;
        for (int r = col; r < FTX_LDPC_K; r++) {
            if (bit_get174(M[r], col)) { piv = r; break; }
        }
        if (piv < 0) {
            /* Column `col` is linearly dependent on previous columns: swap with next independent col */
            int swap_col = -1;
            for (int c2 = col + 1; c2 < FTX_LDPC_N; c2++) {
                for (int r = col; r < FTX_LDPC_K; r++) {
                    if (bit_get174(M[r], c2)) { piv = r; swap_col = c2; break; }
                }
                if (swap_col >= 0) break;
            }
            if (swap_col < 0) return false;
            /* Swap column `col` and `swap_col` across all 91 rows and in `perm` */
            int tp = perm[col]; perm[col] = perm[swap_col]; perm[swap_col] = tp;
            for (int r = 0; r < FTX_LDPC_K; r++) {
                int b1 = bit_get174(M[r], col);
                int b2 = bit_get174(M[r], swap_col);
                if (b1 != b2) {
                    M[r][col >> 6] ^= (1ULL << (col & 63));
                    M[r][swap_col >> 6] ^= (1ULL << (swap_col & 63));
                }
            }
        }
        if (piv != col) {
            for (int w = 0; w < 3; w++) {
                uint64_t t = M[col][w]; M[col][w] = M[piv][w]; M[piv][w] = t;
            }
        }
        /* Eliminate column `col` from ALL other rows (Gauss-Jordan -> systematic [I_91 | P]) */
        for (int r = 0; r < FTX_LDPC_K; r++) {
            if (r != col && bit_get174(M[r], col)) {
                xor174(M[r], M[col]);
            }
        }
    }

    /* 4. Precompute LINEAR CRC-14 syndrome for each of the 91 rows of M!
     * Because FT8 CRC-14 is linear over GF(2), crc_syn(cw0 ^ M[i] ^ M[j]) == crc0 ^ row_crc[i] ^ row_crc[j].
     * This screens 99.994% of all 4,095 Order-2 pairs with a SINGLE 16-bit XOR (~12 us total)! */
    uint16_t row_crc[FTX_LDPC_K];
    for (int r = 0; r < FTX_LDPC_K; r++) {
        uint8_t a91[12];
        memset(a91, 0, sizeof(a91));
        for (int j = 0; j < FTX_LDPC_N; j++) {
            int nat = perm[j];
            if (nat < FTX_LDPC_K && bit_get174(M[r], j)) {
                a91[nat >> 3] |= (uint8_t)(0x80u >> (nat & 7));
            }
        }
        uint16_t ext = ftx_extract_crc(a91);
        a91[9] &= 0xF8u; a91[10] = 0; a91[11] = 0;
        row_crc[r] = ext ^ ftx_compute_crc(a91, 82);
    }

    /* 5. Hard decisions & reliabilities in permuted order */
    uint64_t hard_p[3] = {0, 0, 0};
    float    abs_llr_p[FTX_LDPC_N];
    for (int j = 0; j < FTX_LDPC_N; j++) {
        float l = llr[perm[j]];
        abs_llr_p[j] = fabsf(l);
        if (l > 0.0f) bit_set174(hard_p, j);
    }

    /* Order-0 base codeword & linear CRC-14 syndrome */
    uint64_t cw0[3] = {0, 0, 0};
    uint16_t crc0 = 0;
    for (int r = 0; r < FTX_LDPC_K; r++) {
        if (bit_get174(hard_p, r)) {
            xor174(cw0, M[r]);
            crc0 ^= row_crc[r];
        }
    }

    float best_d = 1e30f;
    float second_d = 1e30f;
    bool  found = false;
    uint8_t best_cw[FTX_LDPC_N];
    ftx_message_t best_msg;
    char best_txt[FTX_MAX_MESSAGE_LENGTH + 4];
    uint8_t cand_cw[FTX_LDPC_N];
    ftx_message_t cand_msg;
    char cand_txt[FTX_MAX_MESSAGE_LENGTH + 4];

    /* Only invoked when linear CRC-14 syndrome == 0 (1 in 16,384 patterns on noise!) */
    #define TRY_OSD_CRC_HIT(CW_P) do {                                    \
        float _d = soft_dist_perm((CW_P), hard_p, abs_llr_p);             \
        if (_d < second_d) {                                              \
            unpack_perm_cw((CW_P), perm, cand_cw);                        \
            if (verify_payload_crc_grammar(cand_cw, e->lib_proto, hif,    \
                                           &cand_msg, cand_txt)) {        \
                if (_d < best_d) {                                        \
                    second_d = best_d;                                    \
                    best_d = _d;                                          \
                    memcpy(best_cw, cand_cw, FTX_LDPC_N);                 \
                    best_msg = cand_msg;                                  \
                    memcpy(best_txt, cand_txt, sizeof(best_txt));         \
                    found = true;                                         \
                } else {                                                  \
                    second_d = _d;                                        \
                }                                                         \
            }                                                             \
        }                                                                 \
    } while (0)

    /* Order-0 */
    if (crc0 == 0) {
        TRY_OSD_CRC_HIT(cw0);
    }

    /* Order-1 (all 91 MRIP single-bit flips) */
    for (int i = 0; i < FTX_LDPC_K; i++) {
        if ((crc0 ^ row_crc[i]) == 0) {
            uint64_t cw1[3] = { cw0[0] ^ M[i][0], cw0[1] ^ M[i][1], cw0[2] ^ M[i][2] };
            TRY_OSD_CRC_HIT(cw1);
        }
    }

    /* Order-2 (ALL 4,095 pairs across all 91 MRIP bits — screened in ~12 us by 16-bit XOR!) */
    for (int i = 0; i < FTX_LDPC_K; i++) {
        uint16_t c1 = crc0 ^ row_crc[i];
        for (int j = i + 1; j < FTX_LDPC_K; j++) {
            if (c1 == row_crc[j]) {
                uint64_t cw2[3] = {
                    cw0[0] ^ M[i][0] ^ M[j][0],
                    cw0[1] ^ M[i][1] ^ M[j][1],
                    cw0[2] ^ M[i][2] ^ M[j][2]
                };
                TRY_OSD_CRC_HIT(cw2);
            }
        }
    }
    #undef TRY_OSD_CRC_HIT

    if (!found) return false;

    /* Out-of-sample false-decode guard: evaluate LLR agreement EXCLUSIVELY on the 83 NON-MRIP
     * parity positions perm[91..173], which were NEVER fitted by OSD-2!
     * Under pure noise (H0), z_non_mrip ~ N(0, 1); on a real signal, z_non_mrip >= +4.2..+8.5. */
    float dot_nm = 0.0f, n2_nm = 0.0f;
    for (int j = FTX_LDPC_K; j < FTX_LDPC_N; j++) {
        float l = llr[perm[j]];
        dot_nm += best_cw[perm[j]] ? l : -l;
        n2_nm  += l * l;
    }
    float z_nm = (n2_nm > 1e-12f) ? (dot_nm / sqrtf(n2_nm)) : 0.0f;
    if (z_nm < min_agree_z) return false;

    /* Also check Forney distance gap if a runner-up valid-CRC hit existed */
    if (second_d < 1e29f && (second_d - best_d) < 4.0f && z_nm < min_agree_z + 1.5f) {
        return false;
    }

    if (cw_out) memcpy(cw_out, best_cw, FTX_LDPC_N);
    if (msg_out) *msg_out = best_msg;
    if (text_out) memcpy(text_out, best_txt, FTX_MAX_MESSAGE_LENGTH + 4);
    if (best_dist_out) *best_dist_out = best_d;
    return true;
}

/* ---------- Layer 1: Slot FFT, Baseband Downsample & 4-Mode LLRs ------ */

static void compute_slot_fft(td_engine_t *e) {
    int n = e->n_samples;
    if (n > e->n_slot_fft) n = e->n_slot_fft;
    memcpy(e->slot_fft_in, e->clean_buf, (size_t)n * sizeof(float));
    if (n < e->n_slot_fft) {
        memset(e->slot_fft_in + n, 0, (size_t)(e->n_slot_fft - n) * sizeof(float));
    }
    fftwf_execute(e->slot_r2c_plan);
}

/* Extract brick-wall-filtered complex baseband from ANY cached slot R2C FFT spectrum
 * centered at f_base = k0 * df_slot (tones sit at [0..M-1]*df_tone). Returns exact f_base. */
static double extract_baseband_from(td_engine_t *e, const fftwf_complex *spec,
                                    float f0_hz, td_cpx_t bb_out[TD_N_BB]) {
    int n_half = e->n_slot_fft / 2;
    int k0 = (int)llround((double)f0_hz / e->df_slot);
    if (k0 < 0) k0 = 0;
    if (k0 > n_half) k0 = n_half;

    double bw_lo = -2.5 * (double)e->df_tone;
    double bw_hi = ((double)e->n_sym_tones + 1.5) * (double)e->df_tone;
    double taper = (double)e->df_tone;

    int i_pos_max = (int)ceil((bw_hi + taper) / e->df_slot);
    int i_neg_max = (int)ceil((-bw_lo + taper) / e->df_slot);
    if (i_pos_max >= TD_N_BB / 2) i_pos_max = TD_N_BB / 2 - 1;
    if (i_neg_max >= TD_N_BB / 2) i_neg_max = TD_N_BB / 2 - 1;

    memset(e->bb_fft_in, 0, (size_t)TD_N_BB * sizeof(fftwf_complex));

    float scale = 1.0f / (float)e->n_slot_fft;
    for (int i = 0; i <= i_pos_max; i++) {
        int k = k0 + i;
        if (k < 0 || k > n_half) continue;
        double f_rel = (double)i * e->df_slot;
        float w = 1.0f;
        if (f_rel > bw_hi) {
            double u = (f_rel - bw_hi) / taper;
            w = (u >= 1.0) ? 0.0f : (float)(0.5 * (1.0 + cos(M_PI * u)));
        }
        e->bb_fft_in[i][0] = spec[k][0] * (w * scale);
        e->bb_fft_in[i][1] = spec[k][1] * (w * scale);
    }
    for (int i = 1; i <= i_neg_max; i++) {
        int k = k0 - i;
        if (k < 0 || k > n_half) continue;
        double f_rel = -(double)i * e->df_slot;
        float w = 1.0f;
        if (f_rel < bw_lo) {
            double u = (bw_lo - f_rel) / taper;
            w = (u >= 1.0) ? 0.0f : (float)(0.5 * (1.0 + cos(M_PI * u)));
        }
        int dst = TD_N_BB - i;
        e->bb_fft_in[dst][0] = spec[k][0] * (w * scale);
        e->bb_fft_in[dst][1] = spec[k][1] * (w * scale);
    }

    fftwf_execute(e->bb_ifft_plan);
    for (int n = 0; n < TD_N_BB; n++) {
        bb_out[n].re = e->bb_fft_out[n][0];
        bb_out[n].im = e->bb_fft_out[n][1];
    }
    return (double)k0 * e->df_slot;
}

static inline double extract_baseband(td_engine_t *e, float f0_hz, td_cpx_t bb_out[TD_N_BB]) {
    return extract_baseband_from(e, e->slot_fft_out, f0_hz, bb_out);
}

/* Frequency-shift baseband `bb` by `-df_hz` over the active window [n_lo..n_hi] */
static void shift_baseband(const td_cpx_t *bb, td_cpx_t *bb_sh, int n_lo, int n_hi,
                           double df_hz, double fs_bb) {
    if (n_lo < 0) n_lo = 0;
    if (n_hi > TD_N_BB) n_hi = TD_N_BB;
    double dphi = -2.0 * M_PI * df_hz / fs_bb;
    double phi0 = dphi * (double)n_lo;
    float  w_re = (float)cos(phi0);
    float  w_im = (float)sin(phi0);
    float  dw_re = (float)cos(dphi);
    float  dw_im = (float)sin(dphi);

    for (int n = n_lo; n < n_hi; n++) {
        float xr = bb[n].re, xi = bb[n].im;
        bb_sh[n].re = xr * w_re - xi * w_im;
        bb_sh[n].im = xr * w_im + xi * w_re;
        float nr = w_re * dw_re - w_im * dw_im;
        float ni = w_re * dw_im + w_im * dw_re;
        w_re = nr; w_im = ni;
    }
}

/* Fast symbol correlator using precomputed tone step phasors (zero sin/cos per step) */
static inline td_cpx_t sym_correlate_fast(const td_engine_t *e, const td_cpx_t *bb_sh,
                                          double t_start_bb, int tone_m) {
    int n0 = (int)ceil(t_start_bb);
    int n1 = (int)floor(t_start_bb + e->spsym_bb);
    if (n0 < 0) n0 = 0;
    if (n1 >= TD_N_BB) n1 = TD_N_BB - 1;
    if (n1 < n0) return (td_cpx_t){0.0f, 0.0f};

    float dw_re = e->tone_dw_re[tone_m + 1];
    float dw_im = e->tone_dw_im[tone_m + 1];
    double frac = (double)n0 - t_start_bb;
    float w_re, w_im;
    if (tone_m == 0) {
        w_re = 1.0f; w_im = 0.0f;
    } else {
        double phi0 = -2.0 * M_PI * (double)tone_m * frac / e->spsym_bb;
        w_re = (float)cos(phi0);
        w_im = (float)sin(phi0);
    }

    float acc_re = 0.0f, acc_im = 0.0f;
    for (int n = n0; n <= n1; n++) {
        float xr = bb_sh[n].re, xi = bb_sh[n].im;
        acc_re += xr * w_re - xi * w_im;
        acc_im += xr * w_im + xi * w_re;
        float nr = w_re * dw_re - w_im * dw_im;
        float ni = w_re * dw_im + w_im * dw_re;
        w_re = nr; w_im = ni;
    }
    float inv = 1.0f / (float)e->spsym_bb;
    return (td_cpx_t){ acc_re * inv, acc_im * inv };
}

/* Shift ONLY the Costas symbol windows of `bb` by `-df_hz` into `bb_sh` (3.5x fewer samples than full slot!) */
static void shift_costas_windows(const td_engine_t *e, const td_cpx_t *bb, td_cpx_t *bb_sh,
                                 double t_center_sec, double df_hz) {
    double dphi = -2.0 * M_PI * df_hz / e->fs_bb;
    float dw_re = (float)cos(dphi);
    float dw_im = (float)sin(dphi);
    double pad = 0.65 * e->spsym_bb;

    int n_grp;
    int gpos[4];
    int glen;
    if (e->lib_proto == FTX_PROTOCOL_FT8) {
        n_grp = 3; gpos[0] = 0; gpos[1] = 36; gpos[2] = 72; glen = 7;
    } else {
        n_grp = 4; gpos[0] = 1; gpos[1] = 34; gpos[2] = 67; gpos[3] = 100; glen = 4;
    }

    double t0_bb = t_center_sec * e->fs_bb;
    for (int g = 0; g < n_grp; g++) {
        int n_lo = (int)floor(t0_bb + (double)gpos[g] * e->spsym_bb - pad);
        int n_hi = (int)ceil(t0_bb + (double)(gpos[g] + glen) * e->spsym_bb + pad);
        if (n_lo < 0) n_lo = 0;
        if (n_hi > TD_N_BB) n_hi = TD_N_BB;
        if (n_hi <= n_lo) continue;

        double phi0 = dphi * (double)n_lo;
        float w_re = (float)cos(phi0);
        float w_im = (float)sin(phi0);
        for (int n = n_lo; n < n_hi; n++) {
            float xr = bb[n].re, xi = bb[n].im;
            bb_sh[n].re = xr * w_re - xi * w_im;
            bb_sh[n].im = xr * w_im + xi * w_re;
            float nr = w_re * dw_re - w_im * dw_im;
            float ni = w_re * dw_im + w_im * dw_re;
            w_re = nr; w_im = ni;
        }
    }
}

/* Hybrid coherent+noncoherent Costas sync score on shifted Costas windows */
static float eval_costas_score(const td_engine_t *e, const td_cpx_t *bb_sh,
                               double t0_sec, float *sync_z_out) {
    double t0_bb = t0_sec * e->fs_bb;
    float  coh_sum = 0.0f;
    float  noncoh_sum = 0.0f;
    float  bg_sum = 0.0f;
    int    bg_cnt = 0;

    if (e->lib_proto == FTX_PROTOCOL_FT8) {
        static const int gpos[3] = { 0, 36, 72 };
        for (int g = 0; g < 3; g++) {
            float gr = 0.0f, gi = 0.0f;
            for (int j = 0; j < 7; j++) {
                int sym = gpos[g] + j;
                double ts = t0_bb + (double)sym * e->spsym_bb;
                int ct = kFT8_Costas_pattern[j];
                td_cpx_t z = sym_correlate_fast(e, bb_sh, ts, ct);
                gr += z.re;
                gi += z.im;
                noncoh_sum += z.re * z.re + z.im * z.im;
                if (sync_z_out) {
                    int nt1 = (ct + 3) & 7;
                    int nt2 = (ct + 5) & 7;
                    td_cpx_t b1 = sym_correlate_fast(e, bb_sh, ts, nt1);
                    td_cpx_t b2 = sym_correlate_fast(e, bb_sh, ts, nt2);
                    bg_sum += (b1.re*b1.re + b1.im*b1.im) + (b2.re*b2.re + b2.im*b2.im);
                    bg_cnt += 2;
                }
            }
            coh_sum += gr * gr + gi * gi;
        }
        if (sync_z_out && bg_cnt > 0) {
            float p_bg = bg_sum / (float)bg_cnt;
            float p_sig = (noncoh_sum / 21.0f);
            *sync_z_out = (p_bg > 1e-20f) ? (p_sig / p_bg) : 0.0f;
        }
        return coh_sum / 7.0f + 0.6f * noncoh_sum;
    } else {
        static const int gpos[4] = { 1, 34, 67, 100 };
        for (int g = 0; g < 4; g++) {
            float gr = 0.0f, gi = 0.0f;
            for (int j = 0; j < 4; j++) {
                int sym = gpos[g] + j;
                double ts = t0_bb + (double)sym * e->spsym_bb;
                int ct = kFT4_Costas_pattern[g][j];
                td_cpx_t z = sym_correlate_fast(e, bb_sh, ts, ct);
                gr += z.re;
                gi += z.im;
                noncoh_sum += z.re * z.re + z.im * z.im;
                if (sync_z_out) {
                    int nt = (ct + 2) & 3;
                    td_cpx_t b1 = sym_correlate_fast(e, bb_sh, ts, nt);
                    bg_sum += b1.re*b1.re + b1.im*b1.im;
                    bg_cnt++;
                }
            }
            coh_sum += gr * gr + gi * gi;
        }
        if (sync_z_out && bg_cnt > 0) {
            float p_bg = bg_sum / (float)bg_cnt;
            float p_sig = (noncoh_sum / 16.0f);
            *sync_z_out = (p_bg > 1e-20f) ? (p_sig / p_bg) : 0.0f;
        }
        return coh_sum / 4.0f + 0.6f * noncoh_sum;
    }
}

/* Refine (f_hz, t_sec) via 2-stage separable + local coherent Costas search on Costas slices */
static void refine_costas(const td_engine_t *e, const td_cpx_t *bb, double f_base,
                          float f_init, float t_init,
                          float *f_best_out, float *t_best_out, float *sync_ratio_out) {
    td_cpx_t bb_sh[TD_N_BB];
    double df_c = (double)f_init - f_base;
    double dt_c = (double)t_init;

    double f_step1 = 0.16 * (double)e->df_tone;
    double t_step1 = 0.16 * (double)e->symbol_period;
    double best_df = df_c, best_dt = dt_c;
    float  best_sc = -1.0f;

    /* Stage 1: 5 x 5 coarse grid on Costas windows only */
    for (int fi = -2; fi <= 2; fi++) {
        double df = df_c + (double)fi * f_step1;
        shift_costas_windows(e, bb, bb_sh, dt_c, df);
        for (int ti = -2; ti <= 2; ti++) {
            double dt = dt_c + (double)ti * t_step1;
            float sc = eval_costas_score(e, bb_sh, dt, NULL);
            if (sc > best_sc) {
                best_sc = sc;
                best_df = df;
                best_dt = dt;
            }
        }
    }

    /* Stage 2: 5 x 3 fine polish (~0.25 Hz, ~8 ms) */
    double f_step2 = f_step1 * 0.28;
    double t_step2 = t_step1 * 0.28;
    double df2_c = best_df, dt2_c = best_dt;
    for (int fi = -2; fi <= 2; fi++) {
        double df = df2_c + (double)fi * f_step2;
        shift_costas_windows(e, bb, bb_sh, dt2_c, df);
        for (int ti = -1; ti <= 1; ti++) {
            double dt = dt2_c + (double)ti * t_step2;
            float sc = eval_costas_score(e, bb_sh, dt, NULL);
            if (sc > best_sc) {
                best_sc = sc;
                best_df = df;
                best_dt = dt;
            }
        }
    }

    float ratio = 0.0f;
    shift_costas_windows(e, bb, bb_sh, best_dt, best_df);
    eval_costas_score(e, bb_sh, best_dt, &ratio);

    *f_best_out = (float)(f_base + best_df);
    *t_best_out = (float)best_dt;
    if (sync_ratio_out) *sync_ratio_out = ratio;
}

/* Extract full symbol x tone matched-filter matrix Z[n_tones][8] plus per-symbol
 * noise-variance erasure weight sym_inv_sigma[n_tones] (0.0 on clipped out-of-bounds symbols). */
static void extract_symbol_matrix(const td_engine_t *e, const td_cpx_t *bb, double f_base,
                                  float f_best, float t_best,
                                  td_cpx_t Z[FT4_NN][8],
                                  float sym_inv_sigma[FT4_NN],
                                  float *avg_noise_p_out) {
    td_cpx_t bb_sh[TD_N_BB];
    int n_lo = (int)floor(((double)t_best - (double)e->symbol_period) * e->fs_bb);
    int n_hi = (int)ceil(((double)t_best + (double)(e->n_tones + 1) * (double)e->symbol_period) * e->fs_bb);
    if (n_lo < 0) n_lo = 0;
    if (n_hi > TD_N_BB) n_hi = TD_N_BB;

    shift_baseband(bb, bb_sh, n_lo, n_hi, (double)f_best - f_base, e->fs_bb);

    double t0_bb = (double)t_best * e->fs_bb;
    int    M = e->n_sym_tones;
    float  slot_dur = (float)e->n_samples / (float)e->sample_rate;
    float  p_meds[FT4_NN];
    bool   sym_valid[FT4_NN];
    float  bin_p[10];
    float  valid_meds[FT4_NN];
    int    n_valid = 0;

    for (int k = 0; k < e->n_tones; k++) {
        float sym_t0 = t_best + (float)k * e->symbol_period;
        float sym_t1 = sym_t0 + e->symbol_period;
        float ov_lo = (sym_t0 > 0.0f) ? sym_t0 : 0.0f;
        float ov_hi = (sym_t1 < slot_dur) ? sym_t1 : slot_dur;
        sym_valid[k] = ((ov_hi - ov_lo) >= 0.5f * e->symbol_period);

        double ts = t0_bb + (double)k * e->spsym_bb;
        /* Signal tones 0..M-1 */
        for (int m = 0; m < M; m++) {
            Z[k][m] = sym_correlate_fast(e, bb_sh, ts, m);
            bin_p[m] = Z[k][m].re * Z[k][m].re + Z[k][m].im * Z[k][m].im;
        }
        /* Two flanking guard bins -1 and M for local noise baseline */
        td_cpx_t fl0 = sym_correlate_fast(e, bb_sh, ts, -1);
        td_cpx_t fl1 = sym_correlate_fast(e, bb_sh, ts, M);
        bin_p[M]     = fl0.re * fl0.re + fl0.im * fl0.im;
        bin_p[M + 1] = fl1.re * fl1.re + fl1.im * fl1.im;

        /* Robust off-tone noise power for symbol k: (M+2)/2 order statistic stays sensitive to
         * multi-bin QRM collisions in crowded pileups while rejecting the target signal tone. */
        float med_p = quickselect_f(bin_p, M + 2, (M + 2) / 2);
        /* Calibrated inverse mean of the (M+2)/2 Exp(1) order statistic (M=8: ~1.10, M=4: ~0.90) */
        p_meds[k] = med_p * ((M >= 8) ? 1.10f : 0.90f);
        if (sym_valid[k]) {
            valid_meds[n_valid++] = p_meds[k];
        }
    }

    float global_noise;
    if (n_valid > 0) {
        global_noise = quickselect_f(valid_meds, n_valid, n_valid / 2);
    } else {
        float tmp[FT4_NN];
        memcpy(tmp, p_meds, (size_t)e->n_tones * sizeof(float));
        global_noise = quickselect_f(tmp, e->n_tones, e->n_tones / 2);
    }
    if (global_noise < 1e-20f) global_noise = 1e-20f;
    if (avg_noise_p_out) *avg_noise_p_out = global_noise;

    /* Per-symbol erasure weight: out-of-bounds symbols become true erasures (0.0), and symbols
     * hit by a local QRN burst get attenuated toward 0 so they don't corrupt LDPC. */
    bool use_erasure = (e->flags & TD_FLAG_QRN_BLANK) != 0;
    float base_inv = 1.0f / sqrtf(global_noise);
    for (int k = 0; k < e->n_tones; k++) {
        if (!sym_valid[k]) {
            sym_inv_sigma[k] = 0.0f;
        } else if (!use_erasure) {
            sym_inv_sigma[k] = base_inv;
        } else {
            float ratio = p_meds[k] / global_noise;
            if (ratio < 0.6f) ratio = 0.6f;
            if (ratio > 25.0f) ratio = 25.0f;
            sym_inv_sigma[k] = base_inv / sqrtf(ratio);
        }
    }
}

/* Normalize LLR vector to target standard deviation (WSJT-X optimal ~2.83 for BP) */
static void normalize_llr(float llr[FTX_LDPC_N], float target_sd) {
    float mean = 0.0f;
    for (int i = 0; i < FTX_LDPC_N; i++) mean += llr[i];
    mean /= (float)FTX_LDPC_N;
    float var = 0.0f;
    for (int i = 0; i < FTX_LDPC_N; i++) {
        float d = llr[i] - mean;
        var += d * d;
    }
    var /= (float)FTX_LDPC_N;
    if (var < 1e-12f) return;
    float scale = target_sd / sqrtf(var);
    for (int i = 0; i < FTX_LDPC_N; i++) {
        float v = llr[i] * scale;
        if (v > 20.0f) v = 20.0f;
        else if (v < -20.0f) v = -20.0f;
        llr[i] = v;
    }
}

/* Helper: map data symbol index s (0..n_data-1) to channel symbol index k (0..n_tones-1) */
static inline int data_sym_pos(ftx_protocol_t lib_proto, int s) {
    if (lib_proto == FTX_PROTOCOL_FT8) {
        return (s < 29) ? (7 + s) : (14 + s);
    } else {
        int blk = s / 29;
        int rem = s % 29;
        return 1 + 4 * (blk + 1) + blk * 29 + rem;
    }
}

/* LLR Mode 0: 1-symbol noncoherent amplitude/energy max-log */
static void llr_mode_1sym(const td_engine_t *e, const td_cpx_t Z[FT4_NN][8],
                          const float inv_s[FT4_NN], float llr[FTX_LDPC_N]) {
    int M = e->n_sym_tones;
    int bps = e->bits_per_sym;
    for (int s = 0; s < e->n_data; s++) {
        int k = data_sym_pos(e->lib_proto, s);
        float w = inv_s[k];
        float metric[8];
        for (int m = 0; m < M; m++) {
            float xr = Z[k][m].re * w, xi = Z[k][m].im * w;
            /* Amplitude metric |Z| (matches WSJT-X soft metric empirically better than |Z|^2 at low SNR) */
            metric[m] = sqrtf(xr * xr + xi * xi);
        }
        for (int b = 0; b < bps; b++) {
            int mask = 1 << (bps - 1 - b);
            float max1 = -1e30f, max0 = -1e30f;
            for (int m = 0; m < M; m++) {
                if (e->tone_to_bits[m] & mask) {
                    if (metric[m] > max1) max1 = metric[m];
                } else {
                    if (metric[m] > max0) max0 = metric[m];
                }
            }
            llr[s * bps + b] = max1 - max0;
        }
    }
    normalize_llr(llr, 2.83f);
}

/* LLR Mode 1: 2-symbol phase-coherent block demodulation (|Z_k + Z_{k+1}|) */
static void llr_mode_2sym_coh(const td_engine_t *e, const td_cpx_t Z[FT4_NN][8],
                              const float inv_s[FT4_NN], float llr[FTX_LDPC_N]) {
    int M = e->n_sym_tones;
    int bps = e->bits_per_sym;
    int s = 0;

    while (s < e->n_data) {
        int k0 = data_sym_pos(e->lib_proto, s);
        /* Only pair symbols that are adjacent in channel time (don't bridge across a Costas block) */
        if (s + 1 < e->n_data && data_sym_pos(e->lib_proto, s + 1) == k0 + 1) {
            int k1 = k0 + 1;
            float w0 = inv_s[k0], w1 = inv_s[k1];
            float m1_max[6], m0_max[6];
            for (int b = 0; b < 2 * bps; b++) { m1_max[b] = -1e30f; m0_max[b] = -1e30f; }

            for (int t0 = 0; t0 < M; t0++) {
                float r0 = Z[k0][t0].re * w0, i0 = Z[k0][t0].im * w0;
                uint8_t b0 = e->tone_to_bits[t0];
                for (int t1 = 0; t1 < M; t1++) {
                    float sr = r0 + Z[k1][t1].re * w1;
                    float si = i0 + Z[k1][t1].im * w1;
                    float p2 = sr * sr + si * si;
                    uint8_t b1 = e->tone_to_bits[t1];
                    for (int b = 0; b < bps; b++) {
                        int mask = 1 << (bps - 1 - b);
                        if (b0 & mask) { if (p2 > m1_max[b]) m1_max[b] = p2; }
                        else           { if (p2 > m0_max[b]) m0_max[b] = p2; }
                        if (b1 & mask) { if (p2 > m1_max[bps + b]) m1_max[bps + b] = p2; }
                        else           { if (p2 > m0_max[bps + b]) m0_max[bps + b] = p2; }
                    }
                }
            }
            for (int b = 0; b < 2 * bps; b++) {
                llr[s * bps + b] = sqrtf(m1_max[b] > 0.0f ? m1_max[b] : 0.0f)
                                 - sqrtf(m0_max[b] > 0.0f ? m0_max[b] : 0.0f);
            }
            s += 2;
        } else {
            /* Trailing unpaired symbol (e.g. 29th symbol of each block in FT8/FT4) -> 1-sym
             * scaled by sqrt(2) to match noise SD of paired |Z0 + Z1| symbols */
            float w = inv_s[k0] * 1.41421356f;
            for (int b = 0; b < bps; b++) {
                int mask = 1 << (bps - 1 - b);
                float max1 = -1e30f, max0 = -1e30f;
                for (int m = 0; m < M; m++) {
                    float xr = Z[k0][m].re * w, xi = Z[k0][m].im * w;
                    float mag = sqrtf(xr * xr + xi * xi);
                    if (e->tone_to_bits[m] & mask) { if (mag > max1) max1 = mag; }
                    else                           { if (mag > max0) max0 = mag; }
                }
                llr[s * bps + b] = max1 - max0;
            }
            s += 1;
        }
    }
    normalize_llr(llr, 2.83f);
}

/* LLR Mode 2: 3-symbol phase-coherent block demodulation (|Z_k + Z_{k+1} + Z_{k+2}|) */
static void llr_mode_3sym_coh(const td_engine_t *e, const td_cpx_t Z[FT4_NN][8],
                              const float inv_s[FT4_NN], float llr[FTX_LDPC_N]) {
    int M = e->n_sym_tones;
    int bps = e->bits_per_sym;
    int s = 0;

    while (s < e->n_data) {
        int k0 = data_sym_pos(e->lib_proto, s);
        if (s + 2 < e->n_data &&
            data_sym_pos(e->lib_proto, s + 1) == k0 + 1 &&
            data_sym_pos(e->lib_proto, s + 2) == k0 + 2) {
            int k1 = k0 + 1, k2 = k0 + 2;
            float w0 = inv_s[k0], w1 = inv_s[k1], w2 = inv_s[k2];
            float m1_max[9], m0_max[9];
            for (int b = 0; b < 3 * bps; b++) { m1_max[b] = -1e30f; m0_max[b] = -1e30f; }

            for (int t0 = 0; t0 < M; t0++) {
                float r0 = Z[k0][t0].re * w0, i0 = Z[k0][t0].im * w0;
                uint8_t b0 = e->tone_to_bits[t0];
                for (int t1 = 0; t1 < M; t1++) {
                    float r01 = r0 + Z[k1][t1].re * w1;
                    float i01 = i0 + Z[k1][t1].im * w1;
                    uint8_t b1 = e->tone_to_bits[t1];
                    for (int t2 = 0; t2 < M; t2++) {
                        float sr = r01 + Z[k2][t2].re * w2;
                        float si = i01 + Z[k2][t2].im * w2;
                        float p2 = sr * sr + si * si;
                        uint8_t b2 = e->tone_to_bits[t2];
                        for (int b = 0; b < bps; b++) {
                            int mask = 1 << (bps - 1 - b);
                            if (b0 & mask) { if (p2 > m1_max[b]) m1_max[b] = p2; }
                            else           { if (p2 > m0_max[b]) m0_max[b] = p2; }
                            if (b1 & mask) { if (p2 > m1_max[bps + b]) m1_max[bps + b] = p2; }
                            else           { if (p2 > m0_max[bps + b]) m0_max[bps + b] = p2; }
                            if (b2 & mask) { if (p2 > m1_max[2*bps + b]) m1_max[2*bps + b] = p2; }
                            else           { if (p2 > m0_max[2*bps + b]) m0_max[2*bps + b] = p2; }
                        }
                    }
                }
            }
            for (int b = 0; b < 3 * bps; b++) {
                llr[s * bps + b] = sqrtf(m1_max[b] > 0.0f ? m1_max[b] : 0.0f)
                                 - sqrtf(m0_max[b] > 0.0f ? m0_max[b] : 0.0f);
            }
            s += 3;
        } else if (s + 1 < e->n_data && data_sym_pos(e->lib_proto, s + 1) == k0 + 1) {
            /* Trailing pair (29 = 9*3 + 2) */
            int k1 = k0 + 1;
            float w0 = inv_s[k0], w1 = inv_s[k1];
            float m1_max[6], m0_max[6];
            for (int b = 0; b < 2 * bps; b++) { m1_max[b] = -1e30f; m0_max[b] = -1e30f; }
            for (int t0 = 0; t0 < M; t0++) {
                float r0 = Z[k0][t0].re * w0, i0 = Z[k0][t0].im * w0;
                uint8_t b0 = e->tone_to_bits[t0];
                for (int t1 = 0; t1 < M; t1++) {
                    float sr = r0 + Z[k1][t1].re * w1;
                    float si = i0 + Z[k1][t1].im * w1;
                    float p2 = sr * sr + si * si;
                    uint8_t b1 = e->tone_to_bits[t1];
                    for (int b = 0; b < bps; b++) {
                        int mask = 1 << (bps - 1 - b);
                        if (b0 & mask) { if (p2 > m1_max[b]) m1_max[b] = p2; }
                        else           { if (p2 > m0_max[b]) m0_max[b] = p2; }
                        if (b1 & mask) { if (p2 > m1_max[bps + b]) m1_max[bps + b] = p2; }
                        else           { if (p2 > m0_max[bps + b]) m0_max[bps + b] = p2; }
                    }
                }
            }
            for (int b = 0; b < 2 * bps; b++) {
                llr[s * bps + b] = sqrtf(m1_max[b] > 0.0f ? m1_max[b] : 0.0f)
                                 - sqrtf(m0_max[b] > 0.0f ? m0_max[b] : 0.0f);
            }
            s += 2;
        } else {
            /* Defensive 1-symbol fallback so no LLR bit is ever left uninitialized */
            float w = inv_s[k0] * 1.7320508f;
            for (int b = 0; b < bps; b++) {
                int mask = 1 << (bps - 1 - b);
                float max1 = -1e30f, max0 = -1e30f;
                for (int m = 0; m < M; m++) {
                    float xr = Z[k0][m].re * w, xi = Z[k0][m].im * w;
                    float mag = sqrtf(xr * xr + xi * xi);
                    if (e->tone_to_bits[m] & mask) { if (mag > max1) max1 = mag; }
                    else                           { if (mag > max0) max0 = mag; }
                }
                llr[s * bps + b] = max1 - max0;
            }
            s += 1;
        }
    }
    normalize_llr(llr, 2.83f);
}

/* Estimate inverse-variance-weighted unwrapped Costas phases across the 3 (FT8) or 4 (FT4/FT2)
 * Costas sync groups, safely extrapolating/copying over any clipped or deep-faded Costas group. */
static void estimate_costas_phases(const td_engine_t *e, const td_cpx_t Z[FT4_NN][8],
                                   const float inv_s[FT4_NN],
                                   float h_ang[4], float h_pos[4], int *n_grp_out) {
    float h_mag[4] = {0, 0, 0, 0};
    bool  valid[4] = {false, false, false, false};
    int   n_grp;

    if (e->lib_proto == FTX_PROTOCOL_FT8) {
        n_grp = 3;
        static const int gpos[3] = { 0, 36, 72 };
        for (int g = 0; g < 3; g++) {
            float sr = 0.0f, si = 0.0f, wsum = 0.0f;
            for (int j = 0; j < 7; j++) {
                int sym = gpos[g] + j;
                int ct = kFT8_Costas_pattern[j];
                float w2 = inv_s[sym] * inv_s[sym];
                if (w2 <= 0.0f) continue;
                sr   += Z[sym][ct].re * w2;
                si   += Z[sym][ct].im * w2;
                wsum += w2;
            }
            h_pos[g] = (float)gpos[g] + 3.0f;
            if (wsum > 0.0f) {
                h_ang[g] = atan2f(si, sr);
                h_mag[g] = hypotf(sr, si) / wsum;
            } else {
                h_ang[g] = 0.0f;
                h_mag[g] = 0.0f;
            }
        }
    } else {
        n_grp = 4;
        static const int gpos[4] = { 1, 34, 67, 100 };
        for (int g = 0; g < 4; g++) {
            float sr = 0.0f, si = 0.0f, wsum = 0.0f;
            for (int j = 0; j < 4; j++) {
                int sym = gpos[g] + j;
                int ct = kFT4_Costas_pattern[g][j];
                float w2 = inv_s[sym] * inv_s[sym];
                if (w2 <= 0.0f) continue;
                sr   += Z[sym][ct].re * w2;
                si   += Z[sym][ct].im * w2;
                wsum += w2;
            }
            h_pos[g] = (float)gpos[g] + 1.5f;
            if (wsum > 0.0f) {
                h_ang[g] = atan2f(si, sr);
                h_mag[g] = hypotf(sr, si) / wsum;
            } else {
                h_ang[g] = 0.0f;
                h_mag[g] = 0.0f;
            }
        }
    }

    float max_mag = 0.0f;
    for (int g = 0; g < n_grp; g++) {
        if (h_mag[g] > max_mag) max_mag = h_mag[g];
    }
    int vidx[4];
    int n_val = 0;
    for (int g = 0; g < n_grp; g++) {
        if (max_mag > 0.0f && h_mag[g] >= 0.25f * max_mag) {
            valid[g] = true;
            vidx[n_val++] = g;
        }
    }

    /* Unwrap strictly across valid Costas groups */
    for (int i = 1; i < n_val; i++) {
        int g0 = vidx[i - 1], g1 = vidx[i];
        float d = h_ang[g1] - h_ang[g0];
        while (d >  (float)M_PI) d -= 2.0f * (float)M_PI;
        while (d < -(float)M_PI) d += 2.0f * (float)M_PI;
        h_ang[g1] = h_ang[g0] + d;
    }

    /* Replace any clipped/deep-faded group by linear extrapolation/interpolation from valid groups */
    if (n_val == 1) {
        for (int g = 0; g < n_grp; g++) h_ang[g] = h_ang[vidx[0]];
    } else if (n_val >= 2) {
        for (int g = 0; g < n_grp; g++) {
            if (valid[g]) continue;
            int a = vidx[0], b = vidx[1];
            if (g > vidx[n_val - 1]) {
                a = vidx[n_val - 2];
                b = vidx[n_val - 1];
            } else {
                for (int i = 0; i + 1 < n_val; i++) {
                    if (g > vidx[i] && g < vidx[i + 1]) {
                        a = vidx[i];
                        b = vidx[i + 1];
                        break;
                    }
                }
            }
            float t = (h_pos[g] - h_pos[a]) / (h_pos[b] - h_pos[a]);
            h_ang[g] = h_ang[a] + t * (h_ang[b] - h_ang[a]);
        }
    }

    *n_grp_out = n_grp;
}

/* LLR Mode 3: Costas Phase-Unwrapped Fully Coherent Demodulation
 * Estimates complex channel phasor h_g at each Costas block, slerps phase across
 * data symbols, and projects Re(Z[k][m] * conj(h(k))) -> Shannon-optimal coherent 8-FSK! */
static void llr_mode_costas_coh(const td_engine_t *e, const td_cpx_t Z[FT4_NN][8],
                                const float inv_s[FT4_NN], float llr[FTX_LDPC_N]) {
    int   M = e->n_sym_tones;
    int   bps = e->bits_per_sym;
    float h_ang[4], h_pos[4];
    int   n_grp = 0;

    estimate_costas_phases(e, Z, inv_s, h_ang, h_pos, &n_grp);

    for (int s = 0; s < e->n_data; s++) {
        int k = data_sym_pos(e->lib_proto, s);
        /* Find bracketing Costas groups */
        int g = 0;
        while (g + 2 < n_grp && (float)k > h_pos[g + 1]) g++;
        float alpha = ((float)k - h_pos[g]) / (h_pos[g + 1] - h_pos[g]);
        if (alpha < 0.0f) alpha = 0.0f;
        if (alpha > 1.0f) alpha = 1.0f;

        float ang = h_ang[g] + alpha * (h_ang[g + 1] - h_ang[g]);
        float hr = cosf(ang);
        float hi = sinf(ang);
        float w = inv_s[k];

        float metric[8];
        for (int m = 0; m < M; m++) {
            /* Coherent matched projection Re(Z * conj(h_unit)) weighted by 1/sigma_k */
            metric[m] = (Z[k][m].re * hr + Z[k][m].im * hi) * w;
        }

        for (int b = 0; b < bps; b++) {
            int mask = 1 << (bps - 1 - b);
            float max1 = -1e30f, max0 = -1e30f;
            for (int m = 0; m < M; m++) {
                if (e->tone_to_bits[m] & mask) {
                    if (metric[m] > max1) max1 = metric[m];
                } else {
                    if (metric[m] > max0) max0 = metric[m];
                }
            }
            llr[s * bps + b] = max1 - max0;
        }
    }
    normalize_llr(llr, 2.83f);
}

/* Compute verified 2500-Hz SNR (dB) AND 58/87-data-symbol tone correlation z-score
 * for a candidate decoded payload against raw matched-filter matrix Z[][]. */
static void eval_decoded_tone_metrics(const td_engine_t *e, const td_cpx_t Z[FT4_NN][8],
                                      float avg_noise_p, float t_best, const uint8_t payload[10],
                                      int *snr_db_out, float *data_z_out) {
    uint8_t tones[FT4_NN];
    if (e->lib_proto == FTX_PROTOCOL_FT8) ft8_encode(payload, tones);
    else                                  ft4_encode(payload, tones);

    int    M = e->n_sym_tones;
    double m_var = (double)M / (double)(M - 1); /* Exact Var(p_on - off_mean) = (1 + 1/(M-1))*mu^2 */
    double sum_on = 0.0, sum_off = 0.0;
    double z_num = 0.0, z_var = 0.0;
    int    cnt_on = 0;
    float  slot_dur = (float)e->n_samples / (float)e->sample_rate;

    for (int s = 0; s < e->n_data; s++) {
        int k = data_sym_pos(e->lib_proto, s);
        /* Skip symbols outside actual recorded audio (zero-padded edges inflate z-score!) */
        float sym_t = t_best + (float)k * e->symbol_period;
        if (sym_t < 0.0f || sym_t + e->symbol_period > slot_dur) continue;

        int t = tones[k];
        float p_on = Z[k][t].re * Z[k][t].re + Z[k][t].im * Z[k][t].im;
        float off_mean = 0.0f;
        for (int m = 0; m < M; m++) {
            if (m == t) continue;
            off_mean += Z[k][m].re * Z[k][m].re + Z[k][m].im * Z[k][m].im;
        }
        off_mean /= (float)(M - 1);
        /* Floor off_mean at 0.25*avg_noise_p so zeroed/quiet edge symbols never blow up z */
        float var_base = (off_mean > 0.25f * avg_noise_p) ? off_mean : (0.25f * avg_noise_p);
        sum_on  += (double)p_on;
        sum_off += (double)off_mean;
        cnt_on++;

        z_num += (double)(p_on - off_mean);
        z_var += m_var * (double)var_base * (double)var_base;
    }

    float p_n = (cnt_on > 0) ? (float)(sum_off / cnt_on) : avg_noise_p;
    if (p_n < 1e-20f) p_n = 1e-20f;
    float p_s = (cnt_on > 0 ? (float)(sum_on / cnt_on) : p_n) - p_n;
    if (p_s < 0.05f * p_n) p_s = 0.05f * p_n;

    float snr_2500 = 10.0f * log10f((p_s / p_n) * (e->df_tone / 2500.0f));
    if (snr_2500 < -32.0f) snr_2500 = -32.0f;
    if (snr_2500 >  30.0f) snr_2500 =  30.0f;

    if (snr_db_out) *snr_db_out = (int)llroundf(snr_2500);
    if (data_z_out) *data_z_out = (cnt_on >= e->n_data / 2 && z_var > 1e-30) ? (float)(z_num / sqrt(z_var)) : 0.0f;
}

/* ---------- Layer 2 Unified LDPC + Damped-BP + OSD-2 Solver ----------- */

static bool solve_llr_ladder(const td_engine_t *e,
                             const float llr[FTX_LDPC_N],
                             ftx_callsign_hash_interface_t *hif,
                             bool allow_heavy,
                             bool allow_osd,
                             float osd_min_z_nm,
                             uint8_t cw_out[FTX_LDPC_N],
                             ftx_message_t *msg_out,
                             char text_out[FTX_MAX_MESSAGE_LENGTH + 4],
                             td_decode_src_t *src_out) {
    uint8_t plain[FTX_LDPC_N];

    /* 1. FAST primary: O(1)-indexed Normalized/Damped Min-Sum BP (25 iters, ~1.2 ms, beats ft8_lib BP!) */
    int nerr = td_damped_minsum_bp(e, llr, 25, 0.76f, 0.35f, plain);
    if (nerr == 0 && verify_payload_crc_grammar(plain, e->lib_proto, hif, msg_out, text_out)) {
        if (cw_out) memcpy(cw_out, plain, FTX_LDPC_N);
        if (src_out) *src_out = TD_SRC_BASEBAND_BP;
        return true;
    }

    /* 2. Heavy trapping-set breakers ONLY for genuine sync candidates (allow_heavy == true) */
    if (allow_heavy && (e->flags & TD_FLAG_DAMPED_BP)) {
        /* 2a. Exact sum-product tanh BP (different trapping-set dynamics than min-sum) */
        int nerr_sp = FTX_LDPC_M;
        bp_decode((float *)llr, 30, plain, &nerr_sp);
        if (nerr_sp == 0 && verify_payload_crc_grammar(plain, e->lib_proto, hif, msg_out, text_out)) {
            if (cw_out) memcpy(cw_out, plain, FTX_LDPC_N);
            if (src_out) *src_out = TD_SRC_BASEBAND_BP;
            return true;
        }

        /* 2b. Deeper damped min-sum + 2 deterministic low-reliability dither restarts */
        if (nerr_sp <= 18) {
            int e2 = td_damped_minsum_bp(e, llr, 50, 0.72f, 0.50f, plain);
            if (e2 == 0 && verify_payload_crc_grammar(plain, e->lib_proto, hif, msg_out, text_out)) {
                if (cw_out) memcpy(cw_out, plain, FTX_LDPC_N);
                if (src_out) *src_out = TD_SRC_DAMPED_BP;
                return true;
            }
            int order[FTX_LDPC_N];
            for (int i = 0; i < FTX_LDPC_N; i++) order[i] = i;
            for (int i = 0; i < 16; i++) {
                int min_j = i;
                for (int j = i + 1; j < FTX_LDPC_N; j++) {
                    if (fabsf(llr[order[j]]) < fabsf(llr[order[min_j]])) min_j = j;
                }
                int t = order[i]; order[i] = order[min_j]; order[min_j] = t;
            }
            for (int r = 0; r < 2; r++) {
                float dllr[FTX_LDPC_N];
                memcpy(dllr, llr, sizeof(dllr));
                uint32_t seed = 0x9E3779B9u * (uint32_t)(r + 1);
                for (int k = 0; k < 16; k++) {
                    seed = seed * 1664525u + 1013904223u;
                    float sgn = (seed & 0x80000000u) ? 0.85f : -0.85f;
                    dllr[order[k]] += sgn;
                }
                int er = td_damped_minsum_bp(e, dllr, 35, 0.72f, 0.50f, plain);
                if (er == 0 && verify_payload_crc_grammar(plain, e->lib_proto, hif, msg_out, text_out)) {
                    if (cw_out) memcpy(cw_out, plain, FTX_LDPC_N);
                    if (src_out) *src_out = TD_SRC_DAMPED_BP;
                    return true;
                }
            }
        }
    }

    /* 3. Fast Bitpacked OSD-2 (~1.17 ms! Linear CRC-14 XOR screening + out-of-sample Z_non_MRIP guard!) */
    if (allow_osd && (e->flags & TD_FLAG_OSD2)) {
        float best_d = 0.0f;
        if (td_osd2_decode(e, llr, hif, osd_min_z_nm, plain, msg_out, text_out, &best_d)) {
            if (cw_out) memcpy(cw_out, plain, FTX_LDPC_N);
            if (src_out) *src_out = TD_SRC_OSD2;
            return true;
        }
    }

    return false;
}

/* ---------- Layer 3: GFSK Synthesis & Legendre-QSB Subtraction -------- */

static void precompute_gfsk_pulse(td_engine_t *e) {
    int n_sp = e->pulse_spsym;
    e->gfsk_pulse = (float *)malloc((size_t)(3 * n_sp) * sizeof(float));
    if (!e->gfsk_pulse) return;
    double exact_sp = e->exact_spsym;
    double sum_p = 0.0;
    for (int i = 0; i < 3 * n_sp; i++) {
        double t = ((double)i - 1.5 * (double)n_sp) / exact_sp;
        double a1 = (double)TD_GFSK_K * (double)e->symbol_bt * (t + 0.5);
        double a2 = (double)TD_GFSK_K * (double)e->symbol_bt * (t - 0.5);
        double p  = 0.5 * (erf(a1) - erf(a2));
        e->gfsk_pulse[i] = (float)p;
        sum_p += p;
    }
    /* Normalize integral to exact_spsym so peak_dphi * sum(pulse) == 2*pi identically
     * (fixes +86 deg FT2 & -21 deg FT4 cumulative phase drift at 11025 Hz!) */
    if (sum_p > 1e-9) {
        float norm = (float)(exact_sp / sum_p);
        for (int i = 0; i < 3 * n_sp; i++) e->gfsk_pulse[i] *= norm;
    }
}

/* Synthesize unit-amplitude complex GFSK waveform u[0..n_sig-1] = exp(j*phi)
 * at exact `sample_rate` for signal starting at `t_start_sec`, frequency `freq_hz`. */
static int synth_gfsk_unit(const td_engine_t *e, const uint8_t *tones,
                           float freq_hz, float t_start_sec,
                           int *out_n0, td_cpx_t *u_out, int u_cap) {
    double exact_spsym = e->exact_spsym;
    int    n_sp = e->pulse_spsym;
    int    n_sig = (int)llround((double)e->n_tones * exact_spsym);
    if (n_sig > u_cap) n_sig = u_cap;

    int n0 = (int)llround((double)t_start_sec * (double)e->sample_rate);
    *out_n0 = n0;

    /* Instantaneous frequency increment dphi[k] (in rad/sample) */
    int dphi_len = n_sig + 2 * n_sp;
    float *dphi = (float *)malloc((size_t)dphi_len * sizeof(float));
    if (!dphi) return 0;

    float base_dphi = (float)(2.0 * M_PI * (double)freq_hz / (double)e->sample_rate);
    float peak_dphi = (float)(2.0 * M_PI / exact_spsym); /* h = 1.0 */
    for (int k = 0; k < dphi_len; k++) dphi[k] = base_dphi;

    const float *pulse = e->gfsk_pulse;
    for (int sym = 0; sym < e->n_tones; sym++) {
        int ib = (int)llround((double)sym * exact_spsym);
        float tone_scale = peak_dphi * (float)tones[sym];
        if (tone_scale == 0.0f) continue;
        int lim = 3 * n_sp;
        if (ib + lim > dphi_len) lim = dphi_len - ib;
        for (int j = 0; j < lim; j++) {
            dphi[ib + j] += tone_scale * pulse[j];
        }
    }
    /* Edge dummy symbols matching gfsk.c */
    float s0 = peak_dphi * (float)tones[0];
    float sN = peak_dphi * (float)tones[e->n_tones - 1];
    for (int j = 0; j < 2 * n_sp; j++) {
        dphi[j] += s0 * pulse[j + n_sp];
        int idx = n_sig + j;
        if (idx < dphi_len) dphi[idx] += sN * pulse[j];
    }

    /* Double-precision phase accumulation -> zero phase drift over 140k samples */
    double phi = 0.0;
    const double two_pi = 2.0 * M_PI;
    int n_ramp = n_sp / 8;
    for (int k = 0; k < n_sig; k++) {
        float env = 1.0f;
        if (k < n_ramp) {
            env = 0.5f * (1.0f - cosf((float)M_PI * (float)k / (float)n_ramp));
        } else if (k >= n_sig - n_ramp) {
            int r = n_sig - 1 - k;
            env = 0.5f * (1.0f - cosf((float)M_PI * (float)r / (float)n_ramp));
        }
        u_out[k].re = (float)cos(phi) * env;
        u_out[k].im = (float)sin(phi) * env;
        phi += (double)dphi[k + n_sp];
        if (phi >= two_pi) phi -= two_pi;
        else if (phi < 0.0) phi += two_pi;
    }

    free(dphi);
    return n_sig;
}

/* Block-coherent correlation over known tones [k_start..k_end-1] in blocks of `blk_len` symbols:
 * wide unimodal mainlobe (no full-slot sinc sidelobe traps!) & QSB-phase resilient. */
static double eval_all_tone_block_coh(const td_engine_t *e, const td_cpx_t *bb_sh,
                                      double t0_bb, const uint8_t *tones,
                                      int k_start, int k_end, int blk_len) {
    double total = 0.0;
    for (int kb = k_start; kb < k_end; kb += blk_len) {
        int lim = kb + blk_len;
        if (lim > k_end) lim = k_end;
        double sr = 0.0, si = 0.0;
        for (int k = kb; k < lim; k++) {
            td_cpx_t z = sym_correlate_fast(e, bb_sh, t0_bb + (double)k * e->spsym_bb, tones[k]);
            sr += (double)z.re;
            si += (double)z.im;
        }
        total += sr * sr + si * si;
    }
    return total;
}

/* Polish (freq_hz, time_sec) over ALL 79/103 known tones using multi-scale block-coherent
 * baseband correlation -> locks frequency to <0.01 Hz & time to <1 ms without sinc sidelobe traps! */
static void polish_all_tones(const td_engine_t *e, const td_cpx_t *bb, double f_base,
                             const uint8_t *tones, bool run_coarse,
                             float *freq_hz, float *time_sec) {
    if (run_coarse) {
        /* Pass-1 ft8_lib decodes arrive quantized to +-0.25*df_tone & +-30 ms: refine Costas first */
        refine_costas(e, bb, f_base, *freq_hz, *time_sec, freq_hz, time_sec, NULL);
    }

    td_cpx_t bb_sh[TD_N_BB];
    double df_c = (double)(*freq_hz) - f_base;
    double dt_c = (double)(*time_sec);
    int n_lo = (int)floor((dt_c - (double)e->symbol_period) * e->fs_bb);
    int n_hi = (int)ceil((dt_c + (double)(e->n_tones + 1) * (double)e->symbol_period) * e->fs_bb);
    if (n_lo < 0) n_lo = 0;
    if (n_hi > TD_N_BB) n_hi = TD_N_BB;

    /* Skip FT4/FT2 dedicated ramp symbols 0 and 104 */
    int k_start = (e->lib_proto == FTX_PROTOCOL_FT8) ? 0 : 1;
    int k_end   = (e->lib_proto == FTX_PROTOCOL_FT8) ? e->n_tones : (e->n_tones - 1);

    /* Stage 1: Medium frequency search (16-sym blocks -> +-0.39 Hz FT8 mainlobe, covers +-0.15 Hz) */
    double f_step1 = 0.012 * (double)e->df_tone; /* 0.075 Hz FT8, 0.25 Hz FT4, 0.50 Hz FT2 */
    double best_df = df_c;
    double best_v  = -1.0;
    double t0_bb   = dt_c * e->fs_bb;
    for (int i = -2; i <= 2; i++) {
        double df = df_c + (double)i * f_step1;
        shift_baseband(bb, bb_sh, n_lo, n_hi, df, e->fs_bb);
        double v = eval_all_tone_block_coh(e, bb_sh, t0_bb, tones, k_start, k_end, 16);
        if (v > best_v) { best_v = v; best_df = df; }
    }
    df_c = best_df;

    /* Stage 2: Fine full-slot coherent frequency polish (0.019 Hz step well inside 0.079 Hz FT8 mainlobe!) */
    double f_step2 = 0.003 * (double)e->df_tone; /* 0.01875 Hz FT8, 0.0625 Hz FT4, 0.125 Hz FT2 */
    double f_val[5];
    int    best_fi = 2;
    for (int i = -2; i <= 2; i++) {
        shift_baseband(bb, bb_sh, n_lo, n_hi, df_c + (double)i * f_step2, e->fs_bb);
        f_val[i + 2] = eval_all_tone_block_coh(e, bb_sh, t0_bb, tones, k_start, k_end, 128);
        if (f_val[i + 2] > f_val[best_fi]) best_fi = i + 2;
    }
    double f_off = (double)(best_fi - 2);
    if (best_fi >= 1 && best_fi <= 3) {
        double denom = f_val[best_fi - 1] - 2.0 * f_val[best_fi] + f_val[best_fi + 1];
        if (denom < -1e-20) {
            double delta = 0.5 * (f_val[best_fi - 1] - f_val[best_fi + 1]) / denom;
            if (delta > -0.75 && delta < 0.75) f_off += delta;
        }
    }
    df_c += f_off * f_step2;

    /* Stage 3: Fine full-slot coherent time polish at locked frequency (step 0.035*T_sym = 5.6 ms FT8) */
    shift_baseband(bb, bb_sh, n_lo, n_hi, df_c, e->fs_bb);
    double t_step = 0.035 * (double)e->symbol_period;
    double t_val[5];
    int    best_ti = 2;
    for (int i = -2; i <= 2; i++) {
        double tb = (dt_c + (double)i * t_step) * e->fs_bb;
        t_val[i + 2] = eval_all_tone_block_coh(e, bb_sh, tb, tones, k_start, k_end, 128);
        if (t_val[i + 2] > t_val[best_ti]) best_ti = i + 2;
    }
    double t_off = (double)(best_ti - 2);
    if (best_ti >= 1 && best_ti <= 3) {
        double denom = t_val[best_ti - 1] - 2.0 * t_val[best_ti] + t_val[best_ti + 1];
        if (denom < -1e-20) {
            double delta = 0.5 * (t_val[best_ti - 1] - t_val[best_ti + 1]) / denom;
            if (delta > -0.75 && delta < 0.75) t_off += delta;
        }
    }
    dt_c += t_off * t_step;

    *freq_hz = (float)(f_base + df_c);
    *time_sec = (float)dt_c;
}

/* Add (+1.0) or subtract (-1.0) a Legendre-weighted GFSK signal into res_buf (and clean_buf
 * when QRN-blanked fitting is active so consecutive subtractions / Gauss-Seidel stay in sync). */
static void apply_legendre_signal(td_engine_t *e, const td_sub_sig_t *sig,
                                  const td_cpx_t *u, int n0, int n_sig, float sign,
                                  bool also_clean) {
    int k0 = (n0 < 0) ? -n0 : 0;
    int k1 = n_sig;
    if (n0 + k1 > e->n_samples) k1 = e->n_samples - n0;
    int count = k1 - k0;
    if (count < 2) return;

    /* Map tau strictly onto [-1, +1] over the in-bounds interval [k0, k1-1] so P0..P3
     * stay 100% orthogonal even on early/late-DT clipped signals! */
    double inv_c = 2.0 / (double)(count - 1);
    const double *cr = sig->c_re;
    const double *ci = sig->c_im;

    for (int k = k0; k < k1; k++) {
        double tau = (double)(k - k0) * inv_c - 1.0;
        double p0 = 1.0;
        double p1 = tau;
        double p2 = 0.5 * (3.0 * tau * tau - 1.0);
        double p3 = 0.5 * (5.0 * tau * tau * tau - 3.0 * tau);
        double hr = cr[0]*p0 + cr[1]*p1 + cr[2]*p2 + cr[3]*p3;
        double hi = ci[0]*p0 + ci[1]*p1 + ci[2]*p2 + ci[3]*p3;
        /* Re(h(t) * u(t)) = hr*ur - hi*ui */
        float delta = sign * (float)(hr * (double)u[k].re - hi * (double)u[k].im);
        e->res_buf[n0 + k] += delta;
        if (also_clean) e->clean_buf[n0 + k] += delta;
    }
}

/* Fit P0..P3 Legendre complex QSB envelope & subtract signal `sig`.
 * Projects against QRN-blanked clean_buf when TD_FLAG_QRN_BLANK is set so lightning spikes
 * never bias the envelope fit, while subtracting cleanly from both res_buf and clean_buf. */
static void fit_and_subtract_one(td_engine_t *e, td_sub_sig_t *sig,
                                 td_cpx_t *u_scratch, int u_cap, bool is_refit) {
    int n0 = 0;
    int n_sig = synth_gfsk_unit(e, sig->tones, sig->freq_hz, sig->time_sec,
                                &n0, u_scratch, u_cap);
    if (n_sig < 100) return;

    bool use_clean = (e->flags & TD_FLAG_QRN_BLANK) != 0;

    /* If Gauss-Seidel refit, temporarily restore previous estimate into residual */
    if (is_refit && sig->subtracted) {
        apply_legendre_signal(e, sig, u_scratch, n0, n_sig, +1.0f, use_clean);
    }

    int k0 = (n0 < 0) ? -n0 : 0;
    int k1 = n_sig;
    if (n0 + k1 > e->n_samples) k1 = e->n_samples - n0;
    int count = k1 - k0;
    if (count < n_sig / 2 || count < 2) {
        if (is_refit && sig->subtracted) {
            apply_legendre_signal(e, sig, u_scratch, n0, n_sig, -1.0f, use_clean);
        }
        return;
    }

    const float *fit_src = use_clean ? e->clean_buf : e->res_buf;
    double inv_c = 2.0 / (double)(count - 1);
    double sum_re[TD_LEGENDRE_ORDER] = {0};
    double sum_im[TD_LEGENDRE_ORDER] = {0};

    for (int k = k0; k < k1; k++) {
        double r = (double)fit_src[n0 + k];
        double ur = (double)u_scratch[k].re;
        double ui = (double)u_scratch[k].im;
        /* r * conj(u) = (r*ur, -r*ui) */
        double xr = r * ur;
        double xi = -r * ui;

        double tau = (double)(k - k0) * inv_c - 1.0;
        double p1 = tau;
        double p2 = 0.5 * (3.0 * tau * tau - 1.0);
        double p3 = 0.5 * (5.0 * tau * tau * tau - 3.0 * tau);

        sum_re[0] += xr;      sum_im[0] += xi;
        sum_re[1] += xr * p1; sum_im[1] += xi * p1;
        sum_re[2] += xr * p2; sum_im[2] += xi * p2;
        sum_re[3] += xr * p3; sum_im[3] += xi * p3;
    }

    /* Orthogonal Legendre projection: c_m = 2*(2m+1) / count * sum(r * P_m * conj(u)) */
    /* Light ridge regularization on higher QSB modes (P2, P3) prevents noise overfitting on weak signals */
    static const double shrink[TD_LEGENDRE_ORDER] = { 1.0, 0.96, 0.88, 0.80 };
    for (int m = 0; m < TD_LEGENDRE_ORDER; m++) {
        double scale = shrink[m] * 2.0 * (double)(2 * m + 1) / (double)count;
        sig->c_re[m] = sum_re[m] * scale;
        sig->c_im[m] = sum_im[m] * scale;
    }

    apply_legendre_signal(e, sig, u_scratch, n0, n_sig, -1.0f, use_clean);
    sig->subtracted = true;
}

/* ---------- Fast Internal 1-Symbol Zero-Padded Spectrogram ------------ */

/* Requires compute_slot_fft(e) to have been run on e->clean_buf first so in-band median
 * noise PSD calibrates wf.mag=60 cleanly (immune to SSB stopband, +30 dB blowtorches & QRM). */
static void rebuild_spectrogram(td_engine_t *e) {
    int max_blk = e->wf.max_blocks;
    int n_blocks = (int)floor(((double)(e->n_samples - e->block_size)) / e->exact_spsym) + 1;
    if (n_blocks < 0) n_blocks = 0;
    if (n_blocks > max_blk) n_blocks = max_blk;

    /* Calibrate wf.mag = 60 from the median in-band bin power of slot_fft_out (robust against
     * +30 dB local blowtorches, CW QRM, and band-limited SSB RX filter stopbands!) */
    int n_half = e->n_slot_fft / 2;
    int k_lo = (int)ceil((double)e->filter_low_hz / e->df_slot);
    int k_hi = (int)floor((double)e->filter_high_hz / e->df_slot);
    if (k_lo < 1) k_lo = 1;
    if (k_hi > n_half) k_hi = n_half;

    float psd_samp[256];
    int   n_samp = 0;
    if (k_hi > k_lo + 16) {
        int span = k_hi - k_lo;
        int step = (span > 256) ? (span / 256) : 1;
        for (int k = k_lo; k < k_hi && n_samp < 256; k += step) {
            float re = e->slot_fft_out[k][0];
            float im = e->slot_fft_out[k][1];
            psd_samp[n_samp++] = re * re + im * im;
        }
    }

    float wf_noise_p;
    if (n_samp >= 16) {
        float med_slot_p = quickselect_f(psd_samp, n_samp, n_samp >> 1) * 1.442695f;
        /* Convert slot FFT bin noise power (E = n_samples * sigma^2) to windowed 1-sym wf FFT
         * noise power (E = wf_tukey_energy * sigma^2). */
        wf_noise_p = med_slot_p * (e->wf_tukey_energy / (float)e->n_samples);
    } else {
        double sum_sq = 0.0;
        int stride = (e->n_samples > 4096) ? (e->n_samples / 4096) : 1;
        int cnt = 0;
        for (int i = 0; i < e->n_samples; i += stride) {
            float x = e->clean_buf[i];
            sum_sq += (double)x * (double)x;
            cnt++;
        }
        double var_x = (cnt > 0) ? (sum_sq / (double)cnt) : 1e-6;
        wf_noise_p = (float)(var_x * (double)e->wf_tukey_energy);
    }
    if (wf_noise_p < 1e-24f) wf_noise_p = 1e-24f;
    float db_bias = 60.0f - 2.0f * fast_pow_to_db(wf_noise_p);

    e->wf.num_blocks = 0;
    int max_bins = e->block_size / 2;
    int freq_osr = e->wf_freq_osr;
    int bin_lo = (int)floorf(e->filter_low_hz / e->wf_df);
    int bin_hi = (int)ceilf((e->filter_high_hz + (float)e->n_sym_tones * e->df_tone) / e->wf_df);
    if (bin_lo < 0) bin_lo = 0;
    if (bin_hi > max_bins) bin_hi = max_bins;
    if (bin_hi < 32) bin_hi = max_bins;
    /* Trim wf.num_bins to active passband -> cuts ftx_find_candidates & wf fill in HALF! */
    int num_bins = bin_hi;
    e->wf.num_bins     = num_bins;
    e->wf.block_stride = e->wf_time_osr * freq_osr * num_bins;

    for (int blk = 0; blk < n_blocks; blk++) {
        /* Verify ALL time_osr sub-blocks fit inside n_samples so no tail sub-block stays stale */
        int last_off = (int)llround(((double)blk + (double)(e->wf_time_osr - 1) / (double)e->wf_time_osr) * e->exact_spsym);
        if (last_off + e->block_size > e->n_samples) break;

        uint8_t *dst_blk = e->wf.mag + blk * e->wf.block_stride;
        for (int ts = 0; ts < e->wf_time_osr; ts++) {
            int offset = (int)llround(((double)blk + (double)ts / (double)e->wf_time_osr) * e->exact_spsym);

            for (int i = 0; i < e->block_size; i++) {
                e->wf_fft_in[i] = e->clean_buf[offset + i] * e->wf_tukey[i];
            }
            memset(e->wf_fft_in + e->block_size, 0,
                   (size_t)(e->wf_nfft - e->block_size) * sizeof(float));
            fftwf_execute(e->wf_r2c_plan);

            for (int fs = 0; fs < freq_osr; fs++) {
                uint8_t *dst = dst_blk + (ts * freq_osr + fs) * num_bins;
                /* Fill below-passband bins with nominal noise floor 60 (no artificial 0->60 step cliff!) */
                if (bin_lo > 0) memset(dst, 60, (size_t)bin_lo);
                if (bin_hi < num_bins) memset(dst + bin_hi, 60, (size_t)(num_bins - bin_hi));

                for (int b = bin_lo; b < bin_hi; b++) {
                    int k = b * freq_osr + fs;
                    float re = e->wf_fft_out[k][0];
                    float im = e->wf_fft_out[k][1];
                    float p = re * re + im * im;
                    float db = fast_pow_to_db(p);
                    int scaled = (int)(2.0f * db + db_bias);
                    if (scaled < 0) scaled = 0;
                    else if (scaled > 255) scaled = 255;
                    dst[b] = (uint8_t)scaled;
                }
            }
        }
        e->wf.num_blocks++;
    }
}

/* ---------- Dedup Helpers --------------------------------------------- */

static bool is_already_decoded(const td_engine_t *e, const ftx_message_t *msg) {
    for (int i = 0; i < e->n_decoded; i++) {
        if (memcmp(e->decoded_msgs[i].payload, msg->payload, FTX_PAYLOAD_LENGTH_BYTES) == 0) {
            return true;
        }
    }
    return false;
}

static void record_decoded(td_engine_t *e, const ftx_message_t *msg,
                           float freq_hz, float time_sec) {
    if (e->n_decoded < TD_MAX_DECODED) {
        e->decoded_msgs[e->n_decoded++] = *msg;
    }
    if (e->n_sub_sigs < TD_MAX_SUBTRACT) {
        td_sub_sig_t *s = &e->sub_sigs[e->n_sub_sigs++];
        memset(s, 0, sizeof(*s));
        if (e->lib_proto == FTX_PROTOCOL_FT8) ft8_encode(msg->payload, s->tones);
        else                                  ft4_encode(msg->payload, s->tones);
        s->freq_hz = freq_hz;
        s->time_sec = time_sec;
        s->subtracted = false;
    }
}

/* ---------- Layer 4: Blind Passband-Wide Stacked-Waterfall + Multi-Slot Coherent-Baseband ("Super-FT8") -- */

/* Refine (f_hz, t_sec) jointly across K same-parity slots' basebands (+3..+6 dB Costas lock!),
 * compensating each slot's exact raw-buffer start offset via dt_sec[s] = cur_off - slot_off. */
static void refine_costas_multislot(const td_engine_t *e, td_cpx_t *const bbs[TD_RING_SLOTS],
                                    const double dt_sec[TD_RING_SLOTS], int K,
                                    double f_base, float f_init, float t_init,
                                    float *f_best_out, float *t_best_out) {
    td_cpx_t bb_sh[TD_N_BB];
    double df_c = (double)f_init - f_base;
    double dt_c = (double)t_init;

    double f_step1 = 0.16 * (double)e->df_tone;
    double t_step1 = 0.16 * (double)e->symbol_period;
    double best_df = df_c, best_dt = dt_c;
    float  best_sc = -1.0f;

    /* Coarse 5 x 5 joint grid across all K slots */
    for (int fi = -2; fi <= 2; fi++) {
        double df = df_c + (double)fi * f_step1;
        float sc_t[5] = {0, 0, 0, 0, 0};
        for (int s = 0; s < K; s++) {
            double dt_s = dt_c + dt_sec[s];
            shift_costas_windows(e, bbs[s], bb_sh, dt_s, df);
            for (int ti = -2; ti <= 2; ti++) {
                sc_t[ti + 2] += eval_costas_score(e, bb_sh, dt_s + (double)ti * t_step1, NULL);
            }
        }
        for (int ti = -2; ti <= 2; ti++) {
            if (sc_t[ti + 2] > best_sc) {
                best_sc = sc_t[ti + 2];
                best_df = df;
                best_dt = dt_c + (double)ti * t_step1;
            }
        }
    }

    /* Fine 5 x 3 joint polish */
    double f_step2 = f_step1 * 0.28;
    double t_step2 = t_step1 * 0.28;
    double df2_c = best_df, dt2_c = best_dt;
    for (int fi = -2; fi <= 2; fi++) {
        double df = df2_c + (double)fi * f_step2;
        float sc_t[3] = {0, 0, 0};
        for (int s = 0; s < K; s++) {
            double dt_s = dt2_c + dt_sec[s];
            shift_costas_windows(e, bbs[s], bb_sh, dt_s, df);
            for (int ti = -1; ti <= 1; ti++) {
                sc_t[ti + 1] += eval_costas_score(e, bb_sh, dt_s + (double)ti * t_step2, NULL);
            }
        }
        for (int ti = -1; ti <= 1; ti++) {
            if (sc_t[ti + 1] > best_sc) {
                best_sc = sc_t[ti + 1];
                best_df = df;
                best_dt = dt2_c + (double)ti * t_step2;
            }
        }
    }

    *f_best_out = (float)(f_base + best_df);
    *t_best_out = (float)best_dt;
}

/* Compute exact stacked-power z-score & single-slot SNR on K-slot summed normalized tone energy P_acc[k][m].
 * sym_cnt[k] (optional; if NULL assumes K) gives how many slots had symbol k in-bounds. */
static void eval_stacked_tone_metrics(const td_engine_t *e, const float P_acc[FT4_NN][8],
                                      const uint8_t sym_cnt[FT4_NN], int K,
                                      float t_best, const uint8_t payload[10],
                                      int *snr_db_out, float *z_stack_out) {
    uint8_t tones[FT4_NN];
    if (e->lib_proto == FTX_PROTOCOL_FT8) ft8_encode(payload, tones);
    else                                  ft4_encode(payload, tones);

    int    M = e->n_sym_tones;
    double m_var = (double)M / (double)(M - 1); /* Exact Var(p_on - off_mean) factor */
    double sum_on = 0.0, sum_off = 0.0;
    double z_num = 0.0, z_var = 0.0;
    int    cnt = 0;
    float  slot_dur = (float)e->n_samples / (float)e->sample_rate;

    for (int s = 0; s < e->n_data; s++) {
        int k = data_sym_pos(e->lib_proto, s);
        float sym_t = t_best + (float)k * e->symbol_period;
        if (sym_t < 0.0f || sym_t + e->symbol_period > slot_dur) continue;

        int k_eff = sym_cnt ? (int)sym_cnt[k] : K;
        if (k_eff <= 0) continue;

        int t = tones[k];
        float p_on = P_acc[k][t];
        float off_mean = 0.0f;
        for (int m = 0; m < M; m++) {
            if (m == t) continue;
            off_mean += P_acc[k][m];
        }
        off_mean /= (float)(M - 1);
        sum_on  += (double)p_on;
        sum_off += (double)off_mean;
        cnt++;

        /* Floor off_mean at 0.25*k_eff so quiet/zeroed edge bins never inflate z */
        float var_base = (off_mean > 0.25f * (float)k_eff) ? off_mean : (0.25f * (float)k_eff);
        /* Sum of k_eff independent unit-scale Exp(1) bins: Var(p_on - off_mean) = (M/(M-1))*mu^2/k_eff */
        double var_k = m_var * ((double)var_base * (double)var_base) / (double)k_eff;
        if (var_k < 1e-12) var_k = 1e-12;
        z_num += (double)(p_on - off_mean);
        z_var += var_k;
    }

    float p_n = (cnt > 0) ? (float)(sum_off / cnt) : (float)K;
    if (p_n < 1e-9f) p_n = 1e-9f;
    float p_s = (cnt > 0 ? (float)(sum_on / cnt) : p_n) - p_n;
    if (p_s < 0.02f * p_n) p_s = 0.02f * p_n;

    /* Note: P_acc sums k_eff slots, so single-slot SNR ratio is (p_s / p_n) identically! */
    float snr_2500 = 10.0f * log10f((p_s / p_n) * (e->df_tone / 2500.0f));
    if (snr_2500 < -32.0f) snr_2500 = -32.0f;
    if (snr_2500 >  30.0f) snr_2500 =  30.0f;

    if (snr_db_out) *snr_db_out = (int)llroundf(snr_2500);
    if (z_stack_out) *z_stack_out = (cnt >= e->n_data / 2 && z_var > 1e-20) ? (float)(z_num / sqrt(z_var)) : 0.0f;
}

static bool has_prior_ring_slot(const td_engine_t *e, int parity) {
    parity &= 1;
    for (int j = 0; j < TD_RING_SLOTS; j++) {
        if (e->ring[parity][j].slot_seq != 0 && e->ring[parity][j].wf_mag && e->ring[parity][j].fft_out) {
            return true;
        }
    }
    return false;
}

static void run_multislot_stacking(td_engine_t *e, int parity,
                                   ftx_callsign_hash_interface_t *hif,
                                   td_msg_cb_t cb, void *user_data,
                                   td_stats_t *st, int *new_count,
                                   double deadline) {
    parity &= 1;

    /* Refuse to cache or stack degenerate, un-stamped, or mid-slot truncated buffers */
    if (e->wf.num_blocks < e->n_tones - 8) return;
    if (e->cur_slot_id == TD_SLOT_ID_INVALID) return;
    if (fabsf(e->cur_start_offset_sec) > 0.65f) return;

    uint32_t seq = ++e->slot_counter[parity];
    int64_t  cur_id = (e->cur_slot_id >= 0) ? e->cur_slot_id : ((int64_t)seq * 2LL + (int64_t)parity);

    /* 1. Cache current slot's clean post-subtraction residual waterfall & R2C FFT */
    td_ring_slot_t *cur = &e->ring[parity][seq % TD_RING_SLOTS];
    size_t wf_bytes = (size_t)e->wf.num_blocks * (size_t)e->wf.block_stride * sizeof(WF_ELEM_T);
    size_t fft_bins = (size_t)(e->n_slot_fft / 2 + 1);

    if (cur->wf_mag_cap < wf_bytes) {
        uint8_t *nw = (uint8_t *)realloc(cur->wf_mag, wf_bytes);
        if (!nw) return;
        cur->wf_mag = nw;
        cur->wf_mag_cap = wf_bytes;
    }
    if (!cur->fft_out) {
        cur->fft_out = (fftwf_complex *)fftwf_malloc(fft_bins * sizeof(fftwf_complex));
        if (!cur->fft_out) return;
    }
    memcpy(cur->wf_mag, e->wf.mag, wf_bytes);
    memcpy(cur->fft_out, e->slot_fft_out, fft_bins * sizeof(fftwf_complex));
    cur->slot_seq         = seq;
    cur->slot_id          = cur_id;
    cur->start_offset_sec = e->cur_start_offset_sec;
    cur->wf_num_blocks    = e->wf.num_blocks;
    cur->wf_num_bins      = e->wf.num_bins;
    cur->wf_block_stride  = e->wf.block_stride;

    if (now_ms() >= deadline) return;

    /* 2. Gather strictly consecutive same-parity UTC slots in ring (rejects TX gaps & stale slots!) */
    td_ring_slot_t *slots[TD_RING_SLOTS];
    slots[0] = cur;
    int n_avail = 1;
    for (int lag = 1; lag < TD_RING_SLOTS; lag++) {
        int64_t want_id = cur_id - 2LL * (int64_t)lag;
        td_ring_slot_t *found_rs = NULL;
        for (int j = 0; j < TD_RING_SLOTS; j++) {
            td_ring_slot_t *rs = &e->ring[parity][j];
            if (rs->slot_seq != 0 && rs->slot_id == want_id && rs->wf_mag && rs->fft_out &&
                rs->wf_num_bins == cur->wf_num_bins && rs->wf_block_stride == cur->wf_block_stride) {
                found_rs = rs;
                break;
            }
        }
        if (!found_rs) break;
        slots[n_avail++] = found_rs;
    }
    if (n_avail < 2) return;

    /* Allocate temporary stacked waterfall & K baseband scratch buffers */
    int min_blocks = cur->wf_num_blocks;
    for (int s = 1; s < n_avail; s++) {
        if (slots[s]->wf_num_blocks < min_blocks) min_blocks = slots[s]->wf_num_blocks;
    }
    if (min_blocks < e->n_tones - 8) return;

    size_t stack_bytes = (size_t)min_blocks * (size_t)cur->wf_block_stride;
    uint8_t *stack_mag = (uint8_t *)malloc(stack_bytes);
    td_cpx_t *bbs[TD_RING_SLOTS] = {NULL, NULL, NULL, NULL};
    bool alloc_ok = (stack_mag != NULL);
    for (int s = 0; s < n_avail; s++) {
        bbs[s] = (td_cpx_t *)malloc((size_t)TD_N_BB * sizeof(td_cpx_t));
        if (!bbs[s]) alloc_ok = false;
    }
    if (!alloc_ok) {
        free(stack_mag);
        for (int s = 0; s < n_avail; s++) free(bbs[s]);
        return;
    }

    /* Per-slot exact time shift (seconds & half-symbol sub-blocks) relative to current slot */
    double dt_sec[TD_RING_SLOTS] = {0, 0, 0, 0};
    int    du_sub[TD_RING_SLOTS] = {0, 0, 0, 0};
    for (int s = 0; s < n_avail; s++) {
        dt_sec[s] = (double)cur->start_offset_sec - (double)slots[s]->start_offset_sec;
        du_sub[s] = (int)llround(dt_sec[s] * (double)e->wf_time_osr / (double)e->symbol_period);
    }

    ftx_waterfall_t wf_stack = e->wf;
    wf_stack.num_blocks = min_blocks;
    wf_stack.mag = stack_mag;

    /* Evaluate deepest stack K = n_avail (e.g. 4 slots = +6 dB) PLUS 2-slot stack (for 2-cycle repeats).
     * Skipping redundant K=3 when K=4 is available cuts multi-slot CPU in HALF while keeping full gain! */
    int depths[2];
    int n_depths = 0;
    depths[n_depths++] = n_avail;
    if (n_avail > 2) depths[n_depths++] = 2;

    float slot_dur = (float)e->n_samples / (float)e->sample_rate;
    float t_min_ok = -5.0f * e->symbol_period;
    float t_max_ok = slot_dur - (float)(e->n_tones - 6) * e->symbol_period;
    int   time_osr = e->wf_time_osr;
    size_t sub_stride = (size_t)e->wf_freq_osr * (size_t)cur->wf_num_bins;
    int   n_sub_out = min_blocks * time_osr;

    for (int di = 0; di < n_depths; di++) {
        if (now_ms() >= deadline) break;
        int K = depths[di];

        /* Neyman-Pearson optimal time-aligned linear-power stacking across K same-parity residual slots */
        static float lin_lut[256];
        static bool  lut_ready = false;
        if (!lut_ready) {
            for (int v = 0; v < 256; v++) {
                lin_lut[v] = powf(10.0f, 0.05f * (float)(v - 60));
            }
            lut_ready = true;
        }
        float inv_k = 1.0f / (float)K;
        float gain  = sqrtf((float)K);

        bool all_aligned = true;
        for (int s = 1; s < K; s++) {
            if (du_sub[s] != 0) { all_aligned = false; break; }
        }

        if (all_aligned) {
            for (size_t idx = 0; idx < stack_bytes; idx++) {
                float psum = 0.0f;
                for (int s = 0; s < K; s++) psum += lin_lut[slots[s]->wf_mag[idx]];
                float db_rel = fast_pow_to_db(psum * inv_k);
                int sc = (int)(60.0f + 2.0f * gain * db_rel);
                if (sc < 0) sc = 0;
                else if (sc > 255) sc = 255;
                stack_mag[idx] = (uint8_t)sc;
            }
        } else {
            for (int u0 = 0; u0 < n_sub_out; u0++) {
                uint8_t *dst_u = stack_mag + (size_t)u0 * sub_stride;
                const uint8_t *src_u[TD_RING_SLOTS];
                for (int s = 0; s < K; s++) {
                    int us = u0 + du_sub[s];
                    int lim_u = slots[s]->wf_num_blocks * time_osr;
                    src_u[s] = (us >= 0 && us < lim_u) ? (slots[s]->wf_mag + (size_t)us * sub_stride) : NULL;
                }
                for (size_t j = 0; j < sub_stride; j++) {
                    float psum = 0.0f;
                    for (int s = 0; s < K; s++) {
                        psum += src_u[s] ? lin_lut[src_u[s][j]] : 1.0f;
                    }
                    float db_rel = fast_pow_to_db(psum * inv_k);
                    int sc = (int)(60.0f + 2.0f * gain * db_rel);
                    if (sc < 0) sc = 0;
                    else if (sc > 255) sc = 255;
                    dst_u[j] = (uint8_t)sc;
                }
            }
        }

        /* Find top Costas peaks on the K-slot stacked waterfall (oversized heap before sub-bin dedup) */
        ftx_candidate_t cands[96];
        int nc = ftx_find_candidates(&wf_stack, (K == n_avail) ? 96 : 48, cands, 5);
        if (nc <= 0) continue;

        for (int i = 1; i < nc; i++) {
            ftx_candidate_t key = cands[i];
            int j = i - 1;
            while (j >= 0 && cands[j].score < key.score) { cands[j + 1] = cands[j]; j--; }
            cands[j + 1] = key;
        }

        float tried_f[36], tried_t[36];
        int n_tried = 0;
        int max_eval = (K == n_avail) ? 26 : 10;

        for (int ci = 0; ci < nc && n_tried < max_eval; ci++) {
            if (now_ms() >= deadline) break;
            float f_init = ((float)cands[ci].freq_offset + (float)cands[ci].freq_sub / (float)e->wf.freq_osr) * e->wf_df;
            float t_init = ((float)cands[ci].time_offset + (float)cands[ci].time_sub / (float)e->wf.time_osr) * e->symbol_period;
            if (f_init < e->filter_low_hz || f_init > e->filter_high_hz) continue;
            if (t_init < t_min_ok || t_init > t_max_ok) continue;

            bool dup = false;
            for (int ti = 0; ti < n_tried; ti++) {
                if (fabsf(tried_f[ti] - f_init) < 0.5f * e->df_tone &&
                    fabsf(tried_t[ti] - t_init) < 0.5f * e->symbol_period) { dup = true; break; }
            }
            if (dup) continue;
            tried_f[n_tried] = f_init;
            tried_t[n_tried] = t_init;
            n_tried++;

            /* Extract complex baseband from ALL K slots' cached FFTs (0.08 ms each!) */
            double f_base = 0.0;
            for (int s = 0; s < K; s++) {
                f_base = extract_baseband_from(e, slots[s]->fft_out, f_init, bbs[s]);
            }

            /* Joint time-aligned K-slot Costas refinement */
            float f_best = f_init, t_best = t_init;
            refine_costas_multislot(e, bbs, dt_sec, K, f_base, f_init, t_init, &f_best, &t_best);

            /* Accumulate THREE pre-max sufficient statistics across ALL K slots BEFORE taking bit max-log
             * (eliminates single-slot nonlinear max-thresholding loss -> +1.5..+2.5 dB extra gain!):
             *   1. P_acc[k][m]:   sum of |Z_s[k][m]|^2 / sigma_s^2 (noncoherent sufficient stat)
             *   2. R_acc[k][m]:   sum of Re(Z_s[k][m] * conj(h_s(k))) / sigma_s (phase-aligned coherent stat)
             *   3. E2_acc[p][64]: sum of |Z_s[k0][t0] + Z_s[k1][t1]|^2 / sigma_s^2 (2-sym coherent stat!) */
            float   P_acc[FT4_NN][8];
            float   P_cur[FT4_NN][8];
            float   R_acc[FT4_NN][8];
            float   E2_acc[44][64];
            uint8_t sym_cnt[FT4_NN];
            memset(P_acc, 0, sizeof(P_acc));
            memset(P_cur, 0, sizeof(P_cur));
            memset(R_acc, 0, sizeof(R_acc));
            memset(E2_acc, 0, sizeof(E2_acc));
            memset(sym_cnt, 0, sizeof(sym_cnt));

            int M = e->n_sym_tones, bps = e->bits_per_sym;

            for (int s = 0; s < K; s++) {
                td_cpx_t Z[FT4_NN][8];
                float inv_s[FT4_NN], np = 1.0f;
                extract_symbol_matrix(e, bbs[s], f_base, f_best, t_best + (float)dt_sec[s], Z, inv_s, &np);

                /* Per-slot robust Costas channel phasors for phase-aligned coherent accumulation R_acc */
                float h_ang[4], h_pos[4];
                int n_grp = 0;
                estimate_costas_phases(e, Z, inv_s, h_ang, h_pos, &n_grp);

                for (int k = 0; k < e->n_tones; k++) {
                    float w = inv_s[k], w2 = w * w;
                    if (w <= 0.0f) continue;
                    sym_cnt[k]++;
                    int g = 0;
                    while (g + 2 < n_grp && (float)k > h_pos[g + 1]) g++;
                    float a = ((float)k - h_pos[g]) / (h_pos[g + 1] - h_pos[g]);
                    if (a < 0.0f) a = 0.0f; else if (a > 1.0f) a = 1.0f;
                    float ang = h_ang[g] + a * (h_ang[g + 1] - h_ang[g]);
                    float hr = cosf(ang), hi = sinf(ang);
                    for (int m = 0; m < M; m++) {
                        float pk = (Z[k][m].re * Z[k][m].re + Z[k][m].im * Z[k][m].im) * w2;
                        P_acc[k][m] += pk;
                        if (s == 0) P_cur[k][m] = pk;
                        R_acc[k][m] += (Z[k][m].re * hr + Z[k][m].im * hi) * w;
                    }
                }

                /* Pre-max 2-symbol coherent pair energy sum across K slots */
                int ds = 0, p_idx = 0;
                while (ds < e->n_data && p_idx < 44) {
                    int k0 = data_sym_pos(e->lib_proto, ds);
                    if (ds + 1 < e->n_data && data_sym_pos(e->lib_proto, ds + 1) == k0 + 1) {
                        int k1 = k0 + 1;
                        float w0 = inv_s[k0], w1 = inv_s[k1];
                        for (int t0 = 0; t0 < M; t0++) {
                            float r0 = Z[k0][t0].re * w0, i0 = Z[k0][t0].im * w0;
                            for (int t1 = 0; t1 < M; t1++) {
                                float sr = r0 + Z[k1][t1].re * w1;
                                float si = i0 + Z[k1][t1].im * w1;
                                E2_acc[p_idx][t0 * M + t1] += sr * sr + si * si;
                            }
                        }
                        ds += 2; p_idx++;
                    } else {
                        ds += 1;
                    }
                }
            }

            /* Extract 3 stacked LLR vectors directly from the pre-max K-slot sufficient statistics! */
            float llr_e2[FTX_LDPC_N];
            float llr_rcoh[FTX_LDPC_N];
            float llr_pwr[FTX_LDPC_N];

            for (int ds = 0; ds < e->n_data; ds++) {
                int k = data_sym_pos(e->lib_proto, ds);
                for (int b = 0; b < bps; b++) {
                    int mask = 1 << (bps - 1 - b);
                    float p1 = -1e30f, p0 = -1e30f, r1 = -1e30f, r0 = -1e30f;
                    for (int m = 0; m < M; m++) {
                        float vp = P_acc[k][m];
                        float vr = R_acc[k][m];
                        if (e->tone_to_bits[m] & mask) {
                            if (vp > p1) p1 = vp;
                            if (vr > r1) r1 = vr;
                        } else {
                            if (vp > p0) p0 = vp;
                            if (vr > r0) r0 = vr;
                        }
                    }
                    llr_pwr[ds * bps + b]  = p1 - p0;
                    llr_rcoh[ds * bps + b] = r1 - r0;
                }
            }

            {
                int ds = 0, p_idx = 0;
                while (ds < e->n_data) {
                    int k0 = data_sym_pos(e->lib_proto, ds);
                    if (ds + 1 < e->n_data && data_sym_pos(e->lib_proto, ds + 1) == k0 + 1 && p_idx < 44) {
                        float m1_max[6], m0_max[6];
                        for (int b = 0; b < 2 * bps; b++) { m1_max[b] = -1e30f; m0_max[b] = -1e30f; }
                        for (int t0 = 0; t0 < M; t0++) {
                            uint8_t b0 = e->tone_to_bits[t0];
                            for (int t1 = 0; t1 < M; t1++) {
                                float v = E2_acc[p_idx][t0 * M + t1];
                                uint8_t b1 = e->tone_to_bits[t1];
                                for (int b = 0; b < bps; b++) {
                                    int mask = 1 << (bps - 1 - b);
                                    if (b0 & mask) { if (v > m1_max[b]) m1_max[b] = v; }
                                    else           { if (v > m0_max[b]) m0_max[b] = v; }
                                    if (b1 & mask) { if (v > m1_max[bps + b]) m1_max[bps + b] = v; }
                                    else           { if (v > m0_max[bps + b]) m0_max[bps + b] = v; }
                                }
                            }
                        }
                        for (int b = 0; b < 2 * bps; b++) llr_e2[ds * bps + b] = m1_max[b] - m0_max[b];
                        ds += 2; p_idx++;
                    } else {
                        /* Scale unpaired 29th symbol by 2.0 to match E2_acc's 2x noise variance */
                        for (int b = 0; b < bps; b++) llr_e2[ds * bps + b] = llr_pwr[ds * bps + b] * 2.0f;
                        ds += 1;
                    }
                }
            }

            normalize_llr(llr_e2, 2.83f);
            normalize_llr(llr_rcoh, 2.83f);
            normalize_llr(llr_pwr, 2.83f);

            const float *stack_llrs[3] = { llr_e2, llr_rcoh, llr_pwr };
            bool decoded = false;
            uint8_t cw[FTX_LDPC_N];
            ftx_message_t msg;
            char txt[FTX_MAX_MESSAGE_LENGTH + 4];
            td_decode_src_t src;
            int snr_db = -26;

            /* Fast Min-Sum + Bitpacked OSD-2 across all 3 pre-max stacked sufficient statistics.
             * Also verify current-slot presence (z_cur >= 2.2) so a station that went QRT
             * never emits a ghost decode from older ring slots! */
            for (int m = 0; m < 3 && !decoded; m++) {
                if (now_ms() >= deadline) break;
                if (solve_llr_ladder(e, stack_llrs[m], hif, (m == 0), true, 4.35f, cw, &msg, txt, &src)) {
                    float z_stack = 0.0f, z_cur = 0.0f;
                    eval_stacked_tone_metrics(e, P_acc, sym_cnt, K, t_best, msg.payload, &snr_db, &z_stack);
                    eval_stacked_tone_metrics(e, P_cur, NULL,    1, t_best, msg.payload, NULL,    &z_cur);
                    float min_z = (src == TD_SRC_OSD2) ? 4.8f : 3.6f;
                    if (z_stack >= min_z && z_cur >= 2.2f) {
                        decoded = true;
                    }
                }
            }

            if (decoded && !is_already_decoded(e, &msg)) {
                /* Now that all verification gates passed, commit real callsigns to the live hash table */
                td_decode_message_text(&msg, hif ? hif : &hash_if, txt);
                record_decoded(e, &msg, f_best, t_best);
                td_decoded_t out;
                memset(&out, 0, sizeof(out));
                out.msg         = msg;
                memcpy(out.text, txt, sizeof(out.text));
                out.freq_hz     = f_best;
                out.time_sec    = t_best;
                out.snr_db      = snr_db;
                out.pass        = 4;
                out.stack_depth = K;
                out.src         = TD_SRC_MULTI_SLOT;

                if (cb) cb(&out, user_data);
                st->multislot_decodes++;
                (*new_count)++;
            }
        }
    }

    free(stack_mag);
    for (int s = 0; s < n_avail; s++) free(bbs[s]);
}

/* ---------- Public Lifecycle API -------------------------------------- */

td_engine_t *td_create(int sample_rate, int proto, int max_samples) {
    if (sample_rate <= 0 || max_samples <= 0) return NULL;

    td_engine_t *e = (td_engine_t *)calloc(1, sizeof(*e));
    if (!e) return NULL;

    e->sample_rate = sample_rate;
    e->proto       = proto;
    e->lib_proto   = ftx_lib_protocol(proto);

    if (proto == (int)FTX_PROTOCOL_FT2) {
        e->symbol_period = FT2_SYMBOL_PERIOD;
        e->symbol_bt     = 1.0f;
        e->n_tones       = FT4_NN;
        e->n_data        = FT4_ND;
        e->n_sym_tones   = 4;
        e->bits_per_sym  = 2;
        e->n_slot_fft    = 49152;
        e->budget_ms     = 220;
    } else if (proto == (int)FTX_PROTOCOL_FT4) {
        e->symbol_period = FT4_SYMBOL_PERIOD;
        e->symbol_bt     = 1.0f;
        e->n_tones       = FT4_NN;
        e->n_data        = FT4_ND;
        e->n_sym_tones   = 4;
        e->bits_per_sym  = 2;
        e->n_slot_fft    = 98304;
        e->budget_ms     = 450;
    } else {
        e->symbol_period = FT8_SYMBOL_PERIOD;
        e->symbol_bt     = 2.0f;
        e->n_tones       = FT8_NN;
        e->n_data        = FT8_ND;
        e->n_sym_tones   = 8;
        e->bits_per_sym  = 3;
        e->n_slot_fft    = 196608;
        e->budget_ms     = 900;
    }

    e->df_tone     = 1.0f / e->symbol_period;
    e->exact_spsym = (double)sample_rate * (double)e->symbol_period;
    e->block_size  = (int)llround(e->exact_spsym);
    e->wf_df       = (float)sample_rate / (float)e->block_size;
    e->pulse_spsym = e->block_size;
    e->max_samples = max_samples;
    e->cur_slot_id = TD_SLOT_ID_AUTO;
    e->cur_start_offset_sec = 0.0f;
    if (e->n_slot_fft < max_samples) {
        /* Grow to smooth size >= max_samples */
        int s = 49152;
        while (s < max_samples) s *= 2;
        e->n_slot_fft = s;
    }

    e->filter_low_hz  = 150.0f;
    e->filter_high_hz = (float)(sample_rate / 2 - 150);
    if (e->filter_high_hz > 3200.0f) e->filter_high_hz = 3200.0f;
    e->flags      = TD_FLAGS_ALL;
    e->max_passes = 3;

    /* Build inverse Gray map */
    if (e->lib_proto == FTX_PROTOCOL_FT8) {
        for (int bits = 0; bits < 8; bits++) e->tone_to_bits[kFT8_Gray_map[bits]] = (uint8_t)bits;
    } else {
        for (int bits = 0; bits < 4; bits++) e->tone_to_bits[kFT4_Gray_map[bits]] = (uint8_t)bits;
    }

    build_ldpc_generator(e->G_sys);
    /* Precompute O(1) bipartite graph edge lookup tables for fast damped min-sum BP */
    for (int m = 0; m < FTX_LDPC_M; m++) {
        int nr = kFTX_LDPC_Num_rows[m];
        for (int k = 0; k < nr; k++) {
            int v = kFTX_LDPC_Nm[m][k] - 1;
            e->nm_to_j[m][k] = 0;
            for (int j = 0; j < 3; j++) {
                if (kFTX_LDPC_Mn[v][j] == (uint8_t)(m + 1)) {
                    e->nm_to_j[m][k] = (uint8_t)j;
                    break;
                }
            }
        }
    }
    for (int n = 0; n < FTX_LDPC_N; n++) {
        for (int j = 0; j < 3; j++) {
            int m = kFTX_LDPC_Mn[n][j] - 1;
            int nr = kFTX_LDPC_Num_rows[m];
            e->mn_to_k[n][j] = 0;
            for (int k = 0; k < nr; k++) {
                if (kFTX_LDPC_Nm[m][k] == (uint8_t)(n + 1)) {
                    e->mn_to_k[n][j] = (uint8_t)k;
                    break;
                }
            }
        }
    }
    precompute_gfsk_pulse(e);

    /* Allocate slot audio buffers */
    e->raw_buf   = (float *)calloc((size_t)max_samples, sizeof(float));
    e->res_buf   = (float *)calloc((size_t)max_samples, sizeof(float));
    e->clean_buf = (float *)calloc((size_t)max_samples, sizeof(float));

    /* Allocate 1-shot slot R2C FFT & 4096-pt baseband IFFT */
    e->slot_fft_in  = (float *)fftwf_malloc((size_t)e->n_slot_fft * sizeof(float));
    e->slot_fft_out = (fftwf_complex *)fftwf_malloc((size_t)(e->n_slot_fft / 2 + 1) * sizeof(fftwf_complex));
    e->bb_fft_in    = (fftwf_complex *)fftwf_malloc((size_t)TD_N_BB * sizeof(fftwf_complex));
    e->bb_fft_out   = (fftwf_complex *)fftwf_malloc((size_t)TD_N_BB * sizeof(fftwf_complex));

    if (!e->raw_buf || !e->res_buf || !e->clean_buf || !e->gfsk_pulse ||
        !e->slot_fft_in || !e->slot_fft_out || !e->bb_fft_in || !e->bb_fft_out) {
        td_destroy(e);
        return NULL;
    }

    e->slot_r2c_plan = fftwf_plan_dft_r2c_1d(e->n_slot_fft, e->slot_fft_in, e->slot_fft_out, FFTW_ESTIMATE);
    e->bb_ifft_plan  = fftwf_plan_dft_1d(TD_N_BB, e->bb_fft_in, e->bb_fft_out, FFTW_BACKWARD, FFTW_ESTIMATE);
    if (!e->slot_r2c_plan || !e->bb_ifft_plan) {
        td_destroy(e);
        return NULL;
    }

    e->fs_bb    = (double)sample_rate * (double)TD_N_BB / (double)e->n_slot_fft;
    e->spsym_bb = e->fs_bb * (double)e->symbol_period;
    e->df_slot  = (double)sample_rate / (double)e->n_slot_fft;

    /* Precompute exact tone step phasors exp(-j*2*pi*m/spsym_bb) for m = -1..8 */
    for (int m = -1; m <= 8; m++) {
        double dphi = -2.0 * M_PI * (double)m / e->spsym_bb;
        e->tone_dw_re[m + 1] = (float)cos(dphi);
        e->tone_dw_im[m + 1] = (float)sin(dphi);
    }

    /* Internal fast 1-symbol zero-padded spectrogram */
    e->wf_time_osr = 2;
    e->wf_freq_osr = 2;
    e->wf_nfft     = e->wf_freq_osr * e->block_size;
    e->wf_fft_in   = (float *)fftwf_malloc((size_t)e->wf_nfft * sizeof(float));
    e->wf_fft_out  = (fftwf_complex *)fftwf_malloc((size_t)(e->wf_nfft / 2 + 1) * sizeof(fftwf_complex));
    e->wf_tukey    = (float *)malloc((size_t)e->block_size * sizeof(float));

    int num_bins = e->block_size / 2;
    int max_blk  = (max_samples / e->block_size) + 2;
    e->wf.max_blocks   = max_blk;
    e->wf.num_blocks   = 0;
    e->wf.num_bins     = num_bins;
    e->wf.time_osr     = e->wf_time_osr;
    e->wf.freq_osr     = e->wf_freq_osr;
    e->wf.block_stride = e->wf_time_osr * e->wf_freq_osr * num_bins;
    e->wf.protocol     = e->lib_proto;
    e->wf.mag          = (WF_ELEM_T *)calloc((size_t)max_blk * (size_t)e->wf.block_stride, sizeof(WF_ELEM_T));

    if (!e->wf_fft_in || !e->wf_fft_out || !e->wf_tukey || !e->wf.mag) {
        td_destroy(e);
        return NULL;
    }

    e->wf_r2c_plan = fftwf_plan_dft_r2c_1d(e->wf_nfft, e->wf_fft_in, e->wf_fft_out, FFTW_ESTIMATE);
    if (!e->wf_r2c_plan) {
        td_destroy(e);
        return NULL;
    }

    /* Tukey(alpha=0.12) window over 1 symbol: 99.6% matched-filter efficiency + crisp edges */
    int ramp = (int)(0.06f * (float)e->block_size);
    if (ramp < 1) ramp = 1;
    double tuk_e = 0.0;
    for (int i = 0; i < e->block_size; i++) {
        float w;
        if (i < ramp) {
            w = 0.5f * (1.0f - cosf((float)M_PI * (float)i / (float)ramp));
        } else if (i >= e->block_size - ramp) {
            int r = e->block_size - 1 - i;
            w = 0.5f * (1.0f - cosf((float)M_PI * (float)r / (float)ramp));
        } else {
            w = 1.0f;
        }
        e->wf_tukey[i] = w;
        tuk_e += (double)w * (double)w;
    }
    e->wf_tukey_energy = (float)tuk_e;

    return e;
}

void td_destroy(td_engine_t *e) {
    if (!e) return;
    if (e->slot_r2c_plan) fftwf_destroy_plan(e->slot_r2c_plan);
    if (e->bb_ifft_plan)  fftwf_destroy_plan(e->bb_ifft_plan);
    if (e->wf_r2c_plan)   fftwf_destroy_plan(e->wf_r2c_plan);
    if (e->slot_fft_in)   fftwf_free(e->slot_fft_in);
    if (e->slot_fft_out)  fftwf_free(e->slot_fft_out);
    if (e->bb_fft_in)     fftwf_free(e->bb_fft_in);
    if (e->bb_fft_out)    fftwf_free(e->bb_fft_out);
    if (e->wf_fft_in)     fftwf_free(e->wf_fft_in);
    if (e->wf_fft_out)    fftwf_free(e->wf_fft_out);
    free(e->wf_tukey);
    free(e->wf.mag);
    free(e->gfsk_pulse);
    free(e->raw_buf);
    free(e->res_buf);
    free(e->clean_buf);
    for (int p = 0; p < 2; p++) {
        for (int s = 0; s < TD_RING_SLOTS; s++) {
            free(e->ring[p][s].wf_mag);
            if (e->ring[p][s].fft_out) fftwf_free(e->ring[p][s].fft_out);
        }
    }
    free(e);
}

void td_set_filter(td_engine_t *e, float low_hz, float high_hz) {
    if (!e) return;
    if (low_hz < 50.0f) low_hz = 50.0f;
    float nyq = (float)e->sample_rate * 0.5f - 100.0f;
    if (high_hz > nyq) high_hz = nyq;
    if (high_hz <= low_hz + 100.0f) return;
    e->filter_low_hz  = low_hz;
    e->filter_high_hz = high_hz;
}

void td_set_flags(td_engine_t *e, uint32_t flags) {
    if (e) e->flags = flags;
}

void td_set_budget_ms(td_engine_t *e, int budget_ms) {
    if (e) e->budget_ms = budget_ms;
}

void td_set_max_passes(td_engine_t *e, int max_passes) {
    if (!e) return;
    if (max_passes < 1) max_passes = 1;
    if (max_passes > 3) max_passes = 3;
    e->max_passes = max_passes;
}

void td_slot_reset(td_engine_t *e) {
    if (!e) return;
    e->n_samples  = 0;
    e->n_decoded  = 0;
    e->n_sub_sigs = 0;
    e->wf.num_blocks = 0;
    e->cur_slot_id = TD_SLOT_ID_AUTO;
    e->cur_start_offset_sec = 0.0f;
}

void td_clear_history(td_engine_t *e) {
    if (!e) return;
    for (int p = 0; p < 2; p++) {
        for (int s = 0; s < TD_RING_SLOTS; s++) {
            e->ring[p][s].slot_seq = 0;
            e->ring[p][s].slot_id  = TD_SLOT_ID_INVALID;
            e->ring[p][s].start_offset_sec = 0.0f;
            e->ring[p][s].wf_num_blocks = 0;
        }
    }
    e->slot_counter[0] = 0;
    e->slot_counter[1] = 0;
}

void td_set_slot_timing(td_engine_t *e, int64_t slot_id, float start_offset_sec) {
    if (!e) return;
    e->cur_slot_id          = slot_id;
    e->cur_start_offset_sec = start_offset_sec;
}

void td_feed_samples(td_engine_t *e, const float *samples, int n_samples) {
    if (!e || !samples || n_samples <= 0) return;
    int room = e->max_samples - e->n_samples;
    if (room <= 0) return;
    if (n_samples > room) n_samples = room;
    memcpy(e->raw_buf + e->n_samples, samples, (size_t)n_samples * sizeof(float));
    e->n_samples += n_samples;
}

void td_register_existing(td_engine_t *e, const ftx_message_t *msg,
                          float freq_hz, float time_sec) {
    if (!e || !msg) return;
    if (is_already_decoded(e, msg)) return;
    record_decoded(e, msg, freq_hz, time_sec);
}

/* Gauss-Seidel refit over overlapping subtracted clusters (bandwidth scales with protocol:
 * ~62.5 Hz FT8, ~125 Hz FT4, ~250 Hz FT2). */
static void gauss_seidel_refit_clusters(td_engine_t *e, td_cpx_t *u_scratch, int u_cap,
                                        double deadline) {
    if (!(e->flags & TD_FLAG_GAUSS_SEIDEL) || e->n_sub_sigs < 2) return;
    float cluster_bw = (float)(e->n_sym_tones + 2) * e->df_tone;
    for (int i = 0; i < e->n_sub_sigs; i++) {
        if (now_ms() >= deadline) break;
        if (!e->sub_sigs[i].subtracted) continue;
        bool has_neighbor = false;
        for (int j = 0; j < e->n_sub_sigs; j++) {
            if (i != j && e->sub_sigs[j].subtracted &&
                fabsf(e->sub_sigs[i].freq_hz - e->sub_sigs[j].freq_hz) < cluster_bw) {
                has_neighbor = true;
                break;
            }
        }
        if (has_neighbor) {
            fit_and_subtract_one(e, &e->sub_sigs[i], u_scratch, u_cap, true);
        }
    }
}

/* ---------- Main Multi-Pass Turbo Deep Pipeline ----------------------- */

int td_run_deep(td_engine_t *e, int slot_parity,
                ftx_callsign_hash_interface_t *hif,
                td_msg_cb_t cb, void *user_data,
                td_stats_t *stats_out) {
    td_stats_t st;
    memset(&st, 0, sizeof(st));
    if (!e || e->n_samples < (e->n_tones - 6) * e->block_size) {
        if (stats_out) *stats_out = st;
        return 0;
    }

    double t_start  = now_ms();
    double deadline = (e->budget_ms > 0) ? (t_start + (double)e->budget_ms) : 1e30;
    /* Reserve a bounded slice INSIDE deadline for Layer 4 multi-slot stacking when prior slots exist
     * so total wall_ms NEVER overruns budget_ms! */
    double pass_deadline = deadline;
    if (e->budget_ms > 0 && (e->flags & TD_FLAG_MULTI_SLOT) && has_prior_ring_slot(e, slot_parity)) {
        double ms_reserve = (double)e->budget_ms * 0.25;
        if (ms_reserve < 45.0)  ms_reserve = 45.0;
        if (ms_reserve > 175.0) ms_reserve = 175.0;
        if (ms_reserve < (double)e->budget_ms * 0.5) {
            pass_deadline = deadline - ms_reserve;
        }
    }
    int new_total = 0;

    /* Working residual starts from raw audio */
    memcpy(e->res_buf, e->raw_buf, (size_t)e->n_samples * sizeof(float));

    /* Reusable scratch buffer for GFSK waveform synthesis during subtraction */
    int u_cap = (int)ceil((double)(e->n_tones + 2) * e->exact_spsym);
    td_cpx_t *u_scratch = (td_cpx_t *)malloc((size_t)u_cap * sizeof(td_cpx_t));
    td_cpx_t *bb = (td_cpx_t *)malloc((size_t)TD_N_BB * sizeof(td_cpx_t));
    if (!u_scratch || !bb) {
        free(u_scratch);
        free(bb);
        if (stats_out) *stats_out = st;
        return 0;
    }

    bool qrn_counted = false;

    /* If Pass-1 messages were already registered by ft8_lib incremental pass,
     * refine & subtract them right away (+ Gauss-Seidel on overlapping Pass-1 clusters)
     * so Pass 1 of Turbo Deep starts on a clean residual! */
    if ((e->flags & TD_FLAG_SUBTRACT) && e->n_sub_sigs > 0) {
        if (e->flags & TD_FLAG_QRN_BLANK) {
            st.qrn_blanked_samples = td_qrn_blank_buffer(e->res_buf, e->clean_buf, e->n_samples, e->block_size);
            qrn_counted = true;
        } else {
            memcpy(e->clean_buf, e->res_buf, (size_t)e->n_samples * sizeof(float));
        }
        compute_slot_fft(e);
        for (int i = 0; i < e->n_sub_sigs; i++) {
            if (now_ms() >= pass_deadline) break;
            if (!e->sub_sigs[i].subtracted) {
                double fb = extract_baseband(e, e->sub_sigs[i].freq_hz, bb);
                /* run_coarse=true: Pass-1 ft8_lib freq/time are quantized to +-0.25*df_tone & +-30 ms */
                polish_all_tones(e, bb, fb, e->sub_sigs[i].tones, true,
                                 &e->sub_sigs[i].freq_hz, &e->sub_sigs[i].time_sec);
                fit_and_subtract_one(e, &e->sub_sigs[i], u_scratch, u_cap, false);
                st.subtracted++;
            }
        }
        gauss_seidel_refit_clusters(e, u_scratch, u_cap, pass_deadline);
    }

    int max_passes = (e->flags & TD_FLAG_SUBTRACT) ? e->max_passes : 1;
    ftx_candidate_t cands[TD_MAX_CANDS_SEARCH];
    bool residual_dirty = false;

    for (int pass = 1; pass <= max_passes; pass++) {
        if (pass > 1 && now_ms() >= pass_deadline) break;

        /* Layer 0: QRN blanking on current residual */
        if (e->flags & TD_FLAG_QRN_BLANK) {
            uint32_t nb = td_qrn_blank_buffer(e->res_buf, e->clean_buf, e->n_samples, e->block_size);
            if (!qrn_counted) { st.qrn_blanked_samples = nb; qrn_counted = true; }
        } else {
            memcpy(e->clean_buf, e->res_buf, (size_t)e->n_samples * sizeof(float));
        }

        /* 1-shot slot R2C FFT FIRST (calibrates in-band median noise PSD for rebuild_spectrogram!) */
        compute_slot_fft(e);
        rebuild_spectrogram(e);
        residual_dirty = false;

        /* Candidate search: oversized raw heap so strong-signal sub-bin duplicates don't evict weak DX */
        int min_score = (pass == 1) ? 7 : (pass == 2 ? 5 : 4);
        int max_eval  = (pass == 1) ? TD_MAX_CANDS_PASS : (pass == 2 ? 40 : 34);
        if (max_eval > TD_MAX_CANDS_PASS) max_eval = TD_MAX_CANDS_PASS;
        int n_cand = ftx_find_candidates(&e->wf, TD_MAX_CANDS_SEARCH, cands, min_score);
        if (n_cand <= 0) break;

        /* Evaluate strongest candidates first (ftx_find_candidates returns a min-heap ->
         * sort descending by score so deadline budget always covers the best signals first). */
        for (int i = 1; i < n_cand; i++) {
            ftx_candidate_t key = cands[i];
            int j = i - 1;
            while (j >= 0 && cands[j].score < key.score) {
                cands[j + 1] = cands[j];
                j--;
            }
            cands[j + 1] = key;
        }

        int pass_new = 0;
        int sub_start_idx = e->n_sub_sigs;

        /* Track candidate dedup within this pass to avoid re-running baseband on near-duplicates */
        float tried_f[TD_MAX_CANDS_PASS];
        float tried_t[TD_MAX_CANDS_PASS];
        int   n_tried = 0;
        float slot_dur = (float)e->n_samples / (float)e->sample_rate;
        float t_min_ok = -5.0f * e->symbol_period;
        float t_max_ok = slot_dur - (float)(e->n_tones - 6) * e->symbol_period;

        for (int ci = 0; ci < n_cand && n_tried < max_eval; ci++) {
            if (now_ms() >= pass_deadline) break;

            const ftx_candidate_t *c = &cands[ci];
            float f_init = ((float)c->freq_offset + (float)c->freq_sub / (float)e->wf.freq_osr) * e->wf_df;
            float t_init = ((float)c->time_offset + (float)c->time_sub / (float)e->wf.time_osr) * e->symbol_period;

            if (f_init < e->filter_low_hz || f_init > e->filter_high_hz) continue;
            /* Reject wild out-of-slot time offsets where >6 symbols fall outside recorded audio */
            if (t_init < t_min_ok || t_init > t_max_ok) continue;

            /* Skip near-duplicate candidates in the same pass */
            bool dup_cand = false;
            for (int ti = 0; ti < n_tried; ti++) {
                if (fabsf(tried_f[ti] - f_init) < 0.45f * e->df_tone &&
                    fabsf(tried_t[ti] - t_init) < 0.45f * e->symbol_period) {
                    dup_cand = true;
                    break;
                }
            }
            if (dup_cand) continue;
            tried_f[n_tried] = f_init;
            tried_t[n_tried] = t_init;
            n_tried++;
            st.candidates_evaluated++;

            bool decoded = false;
            ftx_message_t msg;
            char txt[FTX_MAX_MESSAGE_LENGTH + 4];
            uint8_t cw[FTX_LDPC_N];
            td_decode_src_t src = TD_SRC_PASS1_STD;
            float f_best = f_init, t_best = t_init;
            int   snr_db = -20;

            if (!(e->flags & TD_FLAG_BASEBAND_COH)) {
                /* Fallback path (ablation mode): plain ft8_lib waterfall decode */
                ftx_decode_status_t ds;
                if (ftx_decode_candidate(&e->wf, c, 35, &msg, &ds)) {
                    ftx_callsign_hash_interface_t *base_hif = hif ? hif : &hash_if;
                    ftx_callsign_hash_interface_t  ro_hif   = {
                        .lookup_hash = base_hif->lookup_hash,
                        .save_hash   = td_noop_save_hash,
                    };
                    if (td_decode_message_text(&msg, &ro_hif, txt)) {
                        uint8_t tones[FT4_NN];
                        if (e->lib_proto == FTX_PROTOCOL_FT8) ft8_encode(msg.payload, tones);
                        else                                  ft4_encode(msg.payload, tones);
                        snr_db = ftx_get_snr(&e->wf, c, tones, (uint8_t)e->n_tones);
                        decoded = true;
                        src = (pass == 1) ? TD_SRC_PASS1_STD : TD_SRC_SUBTRACT;
                    }
                }
            } else {
                /* Layer 1: Brick-wall complex baseband + fine coherent Costas polish */
                double f_base = extract_baseband(e, f_init, bb);
                float sync_ratio = 0.0f;
                refine_costas(e, bb, f_base, f_init, t_init, &f_best, &t_best, &sync_ratio);

                td_cpx_t Z[FT4_NN][8];
                float    inv_s[FT4_NN];
                float    avg_noise_p = 1.0f;
                extract_symbol_matrix(e, bb, f_base, f_best, t_best, Z, inv_s, &avg_noise_p);

                /* Generate complementary LLR modes and run LDPC ladder:
                 * Order: Costas-coherent (highest AWGN gain) -> 2-sym coh -> 1-sym -> 3-sym coh.
                 * Run BP+DampedBP across all modes first (fast), then OSD-2 only on the sharpest mode! */
                float llr_coh[FTX_LDPC_N];
                float llr_2s[FTX_LDPC_N];
                float llr_1s[FTX_LDPC_N];
                float llr_3s[FTX_LDPC_N];

                llr_mode_costas_coh(e, Z, inv_s, llr_coh);
                llr_mode_2sym_coh(e, Z, inv_s, llr_2s);
                llr_mode_1sym(e, Z, inv_s, llr_1s);

                const float *modes[4] = { llr_coh, llr_2s, llr_1s, llr_3s };
                int n_modes = 3;

                /* Phase A: Fast Min-Sum-first BP across Costas-coh, 2-sym coh, 1-sym.
                 * Heavy sum-product + dithered restarts ONLY when Costas sync clearly exceeds noise floor */
                bool heavy = (sync_ratio >= 1.90f);
                for (int m = 0; m < n_modes && !decoded; m++) {
                    if (solve_llr_ladder(e, modes[m], hif, heavy && (m < 2), false, 0.0f, cw, &msg, txt, &src)) {
                        float data_z = 0.0f;
                        eval_decoded_tone_metrics(e, Z, avg_noise_p, t_best, msg.payload, &snr_db, &data_z);
                        if (data_z >= 2.2f) {
                            decoded = true;
                            if (m != 2) st.via_coh_llr++;
                            if (src == TD_SRC_DAMPED_BP) st.via_damped_bp++;
                            else st.via_bp++;
                        }
                    }
                }

                /* Phase B: 3-symbol coherent LLR ONLY on genuine sync candidates */
                if (!decoded && sync_ratio >= 1.75f && now_ms() < pass_deadline) {
                    llr_mode_3sym_coh(e, Z, inv_s, llr_3s);
                    n_modes = 4;
                    if (solve_llr_ladder(e, llr_3s, hif, false, false, 0.0f, cw, &msg, txt, &src)) {
                        float data_z = 0.0f;
                        eval_decoded_tone_metrics(e, Z, avg_noise_p, t_best, msg.payload, &snr_db, &data_z);
                        if (data_z >= 2.2f) {
                            decoded = true;
                            st.via_coh_llr++;
                            if (src == TD_SRC_DAMPED_BP) st.via_damped_bp++;
                            else st.via_bp++;
                        }
                    }
                }

                /* Phase C: Fast Bitpacked OSD-2 rescue (~1.17 ms! Linear CRC-14 XOR + out-of-sample Z_non_MRIP >= 4.2 + data_z >= 4.2) */
                if (!decoded && (e->flags & TD_FLAG_OSD2) && sync_ratio >= 1.45f && now_ms() < pass_deadline) {
                    const float *osd_llrs[2] = { llr_coh, llr_2s };
                    int n_osd = (sync_ratio >= 1.75f) ? 2 : 1;
                    for (int m = 0; m < n_osd && !decoded; m++) {
                        float best_d = 0.0f;
                        if (td_osd2_decode(e, osd_llrs[m], hif, 4.2f, cw, &msg, txt, &best_d)) {
                            float data_z = 0.0f;
                            eval_decoded_tone_metrics(e, Z, avg_noise_p, t_best, msg.payload, &snr_db, &data_z);
                            if (data_z >= 4.2f) {
                                decoded = true;
                                src = TD_SRC_OSD2;
                                st.via_osd2++;
                            }
                        }
                    }
                }

                if (decoded && !is_already_decoded(e, &msg)) {
                    /* Fine all-tone block-coherent polish for ultra-clean subtraction */
                    uint8_t tones[FT4_NN];
                    if (e->lib_proto == FTX_PROTOCOL_FT8) ft8_encode(msg.payload, tones);
                    else                                  ft4_encode(msg.payload, tones);
                    polish_all_tones(e, bb, f_base, tones, false, &f_best, &t_best);
                }
            }

            if (decoded && !is_already_decoded(e, &msg)) {
                /* Now that all verification gates passed, commit real callsigns to the live hash table */
                td_decode_message_text(&msg, hif ? hif : &hash_if, txt);
                record_decoded(e, &msg, f_best, t_best);
                if (pass == 1) st.pass1_decodes++;
                else if (pass == 2) st.pass2_decodes++;
                else st.pass3_decodes++;

                td_decoded_t out;
                memset(&out, 0, sizeof(out));
                out.msg         = msg;
                memcpy(out.text, txt, sizeof(out.text));
                out.freq_hz     = f_best;
                out.time_sec    = t_best;
                out.snr_db      = snr_db;
                out.pass        = pass;
                out.stack_depth = 1;
                out.src         = (pass > 1 && src == TD_SRC_BASEBAND_BP) ? TD_SRC_SUBTRACT : src;

                if (cb) cb(&out, user_data);
                pass_new++;
                new_total++;
            }
        }

        /* Layer 3: Legendre-QSB subtraction of all newly decoded signals */
        if ((e->flags & TD_FLAG_SUBTRACT) && e->n_sub_sigs > sub_start_idx &&
            (pass < max_passes || (e->flags & TD_FLAG_MULTI_SLOT))) {
            for (int i = sub_start_idx; i < e->n_sub_sigs; i++) {
                if (now_ms() >= pass_deadline) break;
                fit_and_subtract_one(e, &e->sub_sigs[i], u_scratch, u_cap, false);
                st.subtracted++;
                residual_dirty = true;
            }

            /* Gauss-Seidel multi-user refinement on overlapping clusters */
            if (residual_dirty) {
                gauss_seidel_refit_clusters(e, u_scratch, u_cap, pass_deadline);
            }
        }

        /* Stop early if Pass 1/2 found nothing new to subtract */
        if (pass_new == 0) break;
    }

    /* Layer 4: Blind passband-wide stacked-waterfall + multi-slot coherent baseband ("Super-FT8").
     * Runs strictly within `deadline` (no unbudgeted overrun); even when budget is tight, caches
     * an already-clean residual (<0.5 ms) so the next slot maintains multi-slot continuity. */
    if (e->flags & TD_FLAG_MULTI_SLOT) {
        if (residual_dirty && now_ms() < deadline) {
            if (e->flags & TD_FLAG_QRN_BLANK) {
                td_qrn_blank_buffer(e->res_buf, e->clean_buf, e->n_samples, e->block_size);
            } else {
                memcpy(e->clean_buf, e->res_buf, (size_t)e->n_samples * sizeof(float));
            }
            compute_slot_fft(e);
            rebuild_spectrogram(e);
            residual_dirty = false;
        }
        if (!residual_dirty) {
            run_multislot_stacking(e, slot_parity, hif, cb, user_data, &st, &new_total, deadline);
        }
    }

    free(u_scratch);
    free(bb);

    st.wall_ms = (float)(now_ms() - t_start);
    if (stats_out) *stats_out = st;
    return new_total;
}
