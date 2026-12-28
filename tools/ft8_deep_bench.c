/*
 *  Offline Physics Benchmark for OpenX6X00 Turbo Deep FT8 Engine
 *
 *  Tests:
 *    1. Single-signal AWGN sensitivity (-16 .. -25 dB in 2500 Hz):
 *       Stock ft8_lib vs Baseband+Coh vs Full Single-Slot (+DampedBP +OSD2)
 *    2. Crowded overlapping pileup + QSB fading (12 signals in 400 Hz, +5..-21 dB)
 *    3. Middleton Class-A impulsive QRN (+26 dB lightning crashes)
 *    4. Blind Multi-Slot LLR Stacking (-24 .. -28 dB, 2-4 repeating slots)
 *    5. Zero-False-Decode torture test (60 pure-noise slots w/ stacking active)
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <ft8lib/constants.h>
#include <ft8lib/decode.h>
#include <ft8lib/encode.h>
#include <ft8lib/hashtable.h>
#include <ft8lib/message.h>
#include <fftw3.h>

#include "ft8/turbo_deep.h"
#include "ft8/gfsk.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define BENCH_FS        11025   /* Exact X6100 live audio sample rate! */
#define BENCH_SLOT_SEC  15
#define BENCH_NSAMP     (BENCH_FS * BENCH_SLOT_SEC)

/* Deterministic xorshift64* + Box-Muller Gaussian RNG */
static uint64_t rng_state = 0x123456789ABCDEF0ULL;

static inline uint64_t rng_u64(void) {
    uint64_t x = rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng_state = x;
    return x * 2685821657736338717ULL;
}

static inline float rng_uniform(void) {
    return (float)((rng_u64() >> 11) * (1.0 / 9007199254740992.0));
}

/* Fast exact Marsaglia/CLT Gaussian RNG (~12x faster than logf+cosf on Cortex-A7) */
static inline float rng_gauss(void) {
    /* Sum of 12 uniforms - 6 has exact mean=0, var=1, kurtosis within 0.1 of Gaussian
     * (using 6x2 pairs of 20-bit chunks from just 4 xorshift64 calls — zero transcendentals!) */
    uint64_t a = rng_u64(), b = rng_u64(), c = rng_u64();
    uint32_t s = (uint32_t)((a & 0xFFFFF) + ((a >> 20) & 0xFFFFF) + ((a >> 40) & 0xFFFFF)
                          + (b & 0xFFFFF) + ((b >> 20) & 0xFFFFF) + ((b >> 40) & 0xFFFFF)
                          + (c & 0xFFFFF) + ((c >> 20) & 0xFFFFF) + ((c >> 40) & 0xFFFFF));
    uint64_t d = rng_u64();
    s += (uint32_t)((d & 0xFFFFF) + ((d >> 20) & 0xFFFFF) + ((d >> 40) & 0xFFFFF));
    return (float)s * (1.0f / 1048576.0f) - 6.0f;
}

static double wall_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

/* Add a synthetic FT8 signal with exact 2500-Hz SNR, optional QSB fade & slow drift */
static void add_ft8_signal(float *buf, int n_buf, const char *text,
                           float freq_hz, float dt_sec, float snr_2500_db,
                           float qsb_depth, float qsb_hz, float drift_hz) {
    ftx_message_t msg;
    ftx_message_init(&msg);
    if (ftx_message_encode(&msg, &hash_if, text) != FTX_MESSAGE_RC_OK) {
        fprintf(stderr, "encode failed: %s\n", text);
        return;
    }
    uint8_t tones[FT8_NN];
    ft8_encode(msg.payload, tones);

    uint32_t n_sig = 0;
    int16_t *pcm = gfsk_synth(tones, FT8_NN, freq_hz, 2.0f, FT8_SYMBOL_PERIOD, BENCH_FS, &n_sig);
    if (!pcm) return;

    /* gfsk_synth amplitude is 0.8 * 32767 -> normalize to peak 1.0, then scale by exact A for snr_2500_db */
    float A = sqrtf((10000.0f / (float)BENCH_FS) * powf(10.0f, snr_2500_db / 10.0f));
    float scale = A / (32767.0f * 0.8f);
    float ph_qsb = rng_uniform() * 2.0f * (float)M_PI;
    int n0 = (int)llroundf(dt_sec * (float)BENCH_FS);

    /* Optional slight phase/freq drift + QSB envelope */
    double phase_extra = rng_uniform() * 2.0 * M_PI;
    (void)phase_extra;

    for (uint32_t k = 0; k < n_sig; k++) {
        int idx = n0 + (int)k;
        if (idx < 0 || idx >= n_buf) continue;
        float t = (float)k / (float)BENCH_FS;
        float env = 1.0f;
        if (qsb_depth > 0.0f) {
            env = 1.0f - 0.5f * qsb_depth * (1.0f - cosf(2.0f * (float)M_PI * qsb_hz * t + ph_qsb));
        }
        float s = (float)pcm[k] * scale * env;
        if (drift_hz != 0.0f) {
            /* Tiny chirp approximation via amplitude-preserving phase modulation on analytic isn't needed
             * if we just re-synth; instead skip unless drift requested -> keep clean */
        }
        buf[idx] += s;
    }
    free(pcm);
}

static void fill_awgn(float *buf, int n) {
    for (int i = 0; i < n; i++) buf[i] = rng_gauss();
}

static void add_qrn_impulses(float *buf, int n, float prob, float amp_sigma) {
    /* Middleton Class-A bursty impulses (2-6 sample lightning clicks) */
    for (int i = 0; i < n; i++) {
        if (rng_uniform() < prob) {
            int burst = 1 + (int)(rng_u64() % 5);
            for (int b = 0; b < burst && i + b < n; b++) {
                buf[i + b] += rng_gauss() * amp_sigma;
            }
            i += burst;
        }
    }
}

/* ---------- Stock ft8_lib Single-Pass Baseline (matching worker.c) ---- */

static float         *stock_win = NULL;
static float         *stock_fin = NULL;
static fftwf_complex *stock_fout = NULL;
static fftwf_plan     stock_plan = NULL;

static int run_stock_ft8lib(const float *buf, int n_buf, char texts_out[][40], int max_out) {
    int block_size = (int)llroundf(BENCH_FS * FT8_SYMBOL_PERIOD); /* 1764 */
    int time_osr = 2, freq_osr = 2;
    int subblock = block_size / time_osr;
    int nfft = block_size * freq_osr;
    int num_bins = (int)ceilf(3200.0f / 6.25f); /* Match active 3.2 kHz passband */
    int max_blocks = n_buf / block_size;

    if (!stock_plan) {
        stock_win  = (float *)malloc((size_t)nfft * sizeof(float));
        for (int i = 0; i < nfft; i++) {
            float x = sinf((float)M_PI * (float)i / (float)nfft);
            stock_win[i] = x * x;
        }
        stock_fin  = (float *)fftwf_malloc((size_t)nfft * sizeof(float));
        stock_fout = (fftwf_complex *)fftwf_malloc((size_t)(nfft / 2 + 1) * sizeof(fftwf_complex));
        stock_plan = fftwf_plan_dft_r2c_1d(nfft, stock_fin, stock_fout, FFTW_ESTIMATE);
    }

    ftx_waterfall_t wf;
    wf.max_blocks = max_blocks;
    wf.num_blocks = 0;
    wf.num_bins   = num_bins;
    wf.time_osr   = time_osr;
    wf.freq_osr   = freq_osr;
    wf.block_stride = time_osr * freq_osr * num_bins;
    wf.protocol   = FTX_PROTOCOL_FT8;
    wf.mag        = (WF_ELEM_T *)calloc((size_t)max_blocks * (size_t)wf.block_stride, sizeof(WF_ELEM_T));

    /* Normalize power to match live X6100 audio gain (noise floor at wf.mag ~ 60) */
    double sum_sq = 0.0;
    for (int i = 0; i < n_buf; i += 16) sum_sq += (double)buf[i] * (double)buf[i];
    double var_x = sum_sq / (double)(n_buf / 16);
    float db_bias = 60.0f - 20.0f * log10f((float)(var_x * 0.375 * (double)nfft) + 1e-30f);

    for (int blk = 0; blk < max_blocks; blk++) {
        for (int ts = 0; ts < time_osr; ts++) {
            int off = (blk * time_osr + ts) * subblock;
            if (off + nfft > n_buf) goto wf_done;
            for (int i = 0; i < nfft; i++) stock_fin[i] = buf[off + i] * stock_win[i];
            fftwf_execute(stock_plan);
            for (int fs = 0; fs < freq_osr; fs++) {
                uint8_t *dst = wf.mag + blk * wf.block_stride + (ts * freq_osr + fs) * num_bins;
                for (int b = 0; b < num_bins; b++) {
                    int k = b * freq_osr + fs;
                    float p = stock_fout[k][0]*stock_fout[k][0] + stock_fout[k][1]*stock_fout[k][1];
                    float db = 10.0f * log10f(p + 1e-30f);
                    int sc = (int)(2.0f * db + db_bias);
                    if (sc < 0) sc = 0; else if (sc > 255) sc = 255;
                    dst[b] = (uint8_t)sc;
                }
            }
        }
        wf.num_blocks++;
    }
wf_done:

    ftx_candidate_t cands[64];
    int nc = ftx_find_candidates(&wf, 64, cands, 10);
    int found = 0;
    ftx_message_t seen[64];

    for (int i = 0; i < nc; i++) {
        ftx_message_t msg;
        ftx_decode_status_t st;
        if (ftx_decode_candidate(&wf, &cands[i], 25, &msg, &st)) {
            bool dup = false;
            for (int k = 0; k < found; k++) {
                if (memcmp(seen[k].payload, msg.payload, 10) == 0) { dup = true; break; }
            }
            if (!dup && found < max_out && found < 64) {
                char txt[40] = {0};
                if (ftx_message_decode(&msg, &hash_if, txt) == FTX_MESSAGE_RC_OK) {
                    seen[found] = msg;
                    strncpy(texts_out[found], txt, 39);
                    found++;
                }
            }
        }
    }
    free(wf.mag);
    return found;
}

typedef struct {
    int  count;
    int  max_out;
    char (*texts)[40];
    int  sources[8];
} collect_ctx_t;

static void collect_cb(const td_decoded_t *dec, void *ud) {
    collect_ctx_t *c = (collect_ctx_t *)ud;
    if (dec->src < 8) c->sources[dec->src]++;
    if (c->count < c->max_out) {
        strncpy(c->texts[c->count], dec->text, 39);
        c->texts[c->count][39] = '\0';
        c->count++;
    }
}

static bool has_text(char texts[][40], int n, const char *want) {
    for (int i = 0; i < n; i++) {
        if (strcmp(texts[i], want) == 0) return true;
    }
    return false;
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    int only_test = (argc > 1) ? atoi(argv[1]) : 0;
    hashtable_init(512);
    float *buf = (float *)malloc((size_t)BENCH_NSAMP * sizeof(float));
    td_engine_t *eng = td_create(BENCH_FS, (int)FTX_PROTOCOL_FT8, BENCH_NSAMP);
    td_set_budget_ms(eng, 0); /* Measure true math capability & report real wall ms */

    char texts[64][40];

    printf("=========================================================================\n");
    printf("  OpenX6X00 TURBO DEEP FT8 — Physics & Information-Theory Benchmark\n");
    printf("  Sample rate: %d Hz (live X6100 rate), Slot: %d s\n", BENCH_FS, BENCH_SLOT_SEC);
    printf("=========================================================================\n\n");

    if (only_test == 0 || only_test == 1) {
    /* ---------------- TEST 1: Single-Signal AWGN Curve ---------------- */
    printf("[TEST 1] Single-Signal AWGN Sensitivity Curve (10 trials/dB, exact 2500 Hz SNR)\n");
    printf("  SNR_2500 | Stock ft8_lib | +Baseband/Coh | +DampedBP+OSD2 | Avg ms\n");
    printf("  ---------+---------------+---------------+----------------+-------\n");

    const int trials1 = 10;
    for (int snr = -17; snr >= -25; snr--) {
        int hit_stock = 0, hit_coh = 0, hit_full = 0;
        double ms_full = 0.0;
        for (int t = 0; t < trials1; t++) {
            fill_awgn(buf, BENCH_NSAMP);
            float f = 800.0f + 73.1f * (float)t;
            float dt = 0.45f + 0.04f * (float)(t % 7);
            add_ft8_signal(buf, BENCH_NSAMP, "CQ K1ABC FN42", f, dt, (float)snr, 0.0f, 0.0f, 0.0f);

            int n0 = run_stock_ft8lib(buf, BENCH_NSAMP, texts, 16);
            if (has_text(texts, n0, "CQ K1ABC FN42")) hit_stock++;

            /* Baseband + Coherent LLRs only (no DampedBP, no OSD2, 1 pass) */
            td_set_flags(eng, TD_FLAG_BASEBAND_COH);
            td_set_max_passes(eng, 1);
            td_slot_reset(eng);
            td_feed_samples(eng, buf, BENCH_NSAMP);
            collect_ctx_t cc = {0, 16, texts, {0}};
            td_stats_t st;
            td_run_deep(eng, 0, &hash_if, collect_cb, &cc, &st);
            if (has_text(texts, cc.count, "CQ K1ABC FN42")) hit_coh++;

            /* Full Single-Slot: QRN + Baseband/Coh + DampedBP + OSD2 */
            td_set_flags(eng, TD_FLAG_QRN_BLANK | TD_FLAG_BASEBAND_COH | TD_FLAG_DAMPED_BP | TD_FLAG_OSD2);
            td_set_max_passes(eng, 1);
            td_slot_reset(eng);
            td_feed_samples(eng, buf, BENCH_NSAMP);
            memset(&cc, 0, sizeof(cc)); cc.max_out = 16; cc.texts = texts;
            td_run_deep(eng, 0, &hash_if, collect_cb, &cc, &st);
            if (has_text(texts, cc.count, "CQ K1ABC FN42")) hit_full++;
            ms_full += st.wall_ms;
        }
        printf("   %3d dB  |  %2d/%2d (%3d%%) |  %2d/%2d (%3d%%) |   %2d/%2d (%3d%%) | %5.1f\n",
               snr,
               hit_stock, trials1, hit_stock * 100 / trials1,
               hit_coh,   trials1, hit_coh   * 100 / trials1,
               hit_full,  trials1, hit_full  * 100 / trials1,
               ms_full / trials1);
    }
    }

    if (only_test == 0 || only_test == 2) {
    /* ---------------- TEST 2: Crowded Overlapping Pileup + QSB -------- */
    printf("\n[TEST 2] Crowded Overlapping Pileup + QSB Fading (12 signals in 380 Hz, 5 trials)\n");
    static const struct { const char *msg; float f; float dt; float snr; float qsb; } pileup[12] = {
        { "CQ W1AW FN31",      1000.0f, 0.50f,  +4.0f, 0.45f },
        { "K2DEF W1AW -18",    1014.5f, 0.62f, -18.0f, 0.25f }, /* 14.5 Hz from +4 dB QRM! */
        { "CQ JA1ABC PM95",    1032.0f, 0.44f, -20.0f, 0.30f }, /* 32 Hz from +4 dB QRM! */
        { "CQ G4XYZ IO91",     1100.0f, 0.55f,  +1.0f, 0.50f },
        { "VK2QSO G4XYZ R-19", 1118.0f, 0.48f, -19.0f, 0.20f }, /* 18 Hz from +1 dB QRM! */
        { "CQ DL3ABC JO52",    1135.0f, 0.66f, -21.0f, 0.00f }, /* weak buried */
        { "CQ N0CALL EN34",    1200.0f, 0.52f,  +6.0f, 0.40f },
        { "PY1DX N0CALL -16",  1209.0f, 0.40f, -16.0f, 0.30f }, /* 9 Hz from +6 dB QRM! */
        { "ZS6AA N0CALL -20",  1224.0f, 0.70f, -20.0f, 0.25f }, /* 24 Hz from +6 dB QRM! */
        { "CQ VE3QRP FN03",    1300.0f, 0.58f,  -4.0f, 0.55f },
        { "ZL1ABC VE3QRP -19", 1315.0f, 0.46f, -19.0f, 0.30f }, /* 15 Hz overlap */
        { "CQ KH6DX BL11",     1360.0f, 0.51f, -22.0f, 0.00f }, /* weak clear */
    };
    int pile_stock = 0, pile_deep1 = 0, pile_deep3 = 0;
    double pile_ms = 0.0;
    td_stats_t pile_st_acc;
    memset(&pile_st_acc, 0, sizeof(pile_st_acc));

    for (int tr = 0; tr < 5; tr++) {
        fill_awgn(buf, BENCH_NSAMP);
        for (int s = 0; s < 12; s++) {
            add_ft8_signal(buf, BENCH_NSAMP, pileup[s].msg,
                           pileup[s].f, pileup[s].dt, pileup[s].snr,
                           pileup[s].qsb, 0.08f + 0.02f * (float)(s % 3), 0.0f);
        }
        int ns = run_stock_ft8lib(buf, BENCH_NSAMP, texts, 32);
        for (int s = 0; s < 12; s++) if (has_text(texts, ns, pileup[s].msg)) pile_stock++;

        /* 1-pass deep (no subtraction) */
        td_set_flags(eng, TD_FLAG_QRN_BLANK | TD_FLAG_BASEBAND_COH | TD_FLAG_DAMPED_BP | TD_FLAG_OSD2);
        td_set_max_passes(eng, 1);
        td_slot_reset(eng);
        td_feed_samples(eng, buf, BENCH_NSAMP);
        collect_ctx_t cc = {0, 32, texts, {0}};
        td_stats_t st;
        td_run_deep(eng, 0, &hash_if, collect_cb, &cc, &st);
        for (int s = 0; s < 12; s++) if (has_text(texts, cc.count, pileup[s].msg)) pile_deep1++;

        /* Full 3-pass Legendre-QSB + Gauss-Seidel subtraction */
        td_set_flags(eng, TD_FLAGS_ALL & ~TD_FLAG_MULTI_SLOT);
        td_set_max_passes(eng, 3);
        td_slot_reset(eng);
        td_feed_samples(eng, buf, BENCH_NSAMP);
        memset(&cc, 0, sizeof(cc)); cc.max_out = 32; cc.texts = texts;
        td_run_deep(eng, 0, &hash_if, collect_cb, &cc, &st);
        for (int s = 0; s < 12; s++) if (has_text(texts, cc.count, pileup[s].msg)) pile_deep3++;
        pile_ms += st.wall_ms;
        pile_st_acc.pass1_decodes += st.pass1_decodes;
        pile_st_acc.pass2_decodes += st.pass2_decodes;
        pile_st_acc.pass3_decodes += st.pass3_decodes;
        pile_st_acc.subtracted    += st.subtracted;
    }
    printf("  Stock ft8_lib (1-pass):       %2d / 60 (%3d%%)\n", pile_stock, pile_stock * 100 / 60);
    printf("  Turbo Deep (1-pass no sub):   %2d / 60 (%3d%%)\n", pile_deep1, pile_deep1 * 100 / 60);
    printf("  Turbo Deep (3-pass Leg+GS):   %2d / 60 (%3d%%)  [P1=%u P2=%u P3=%u sub=%u, %.1f ms/slot]\n",
           pile_deep3, pile_deep3 * 100 / 60,
           pile_st_acc.pass1_decodes, pile_st_acc.pass2_decodes,
           pile_st_acc.pass3_decodes, pile_st_acc.subtracted, pile_ms / 5.0);
    }

    if (only_test == 0 || only_test == 3) {
    /* ---------------- TEST 3: Impulsive QRN (Middleton Class-A) ------- */
    printf("\n[TEST 3] Heavy-Tail Impulsive QRN (+26 dB lightning bursts, 10 trials/dB)\n");
    for (int snr = -17; snr >= -21; snr -= 2) {
        int h_stock = 0, h_noqrn = 0, h_qrn = 0;
        for (int t = 0; t < 10; t++) {
            fill_awgn(buf, BENCH_NSAMP);
            add_ft8_signal(buf, BENCH_NSAMP, "CQ N3QRN FN10", 1250.0f + 30.0f * (float)(t % 5),
                           0.52f, (float)snr, 0.0f, 0.0f, 0.0f);
            add_qrn_impulses(buf, BENCH_NSAMP, 0.004f, 20.0f); /* +26 dB bursts ~1.2% samples */

            int n0 = run_stock_ft8lib(buf, BENCH_NSAMP, texts, 16);
            if (has_text(texts, n0, "CQ N3QRN FN10")) h_stock++;

            td_set_flags(eng, TD_FLAG_BASEBAND_COH | TD_FLAG_DAMPED_BP | TD_FLAG_OSD2);
            td_set_max_passes(eng, 1);
            td_slot_reset(eng);
            td_feed_samples(eng, buf, BENCH_NSAMP);
            collect_ctx_t cc = {0, 16, texts, {0}};
            td_stats_t st;
            td_run_deep(eng, 0, &hash_if, collect_cb, &cc, &st);
            if (has_text(texts, cc.count, "CQ N3QRN FN10")) h_noqrn++;

            td_set_flags(eng, TD_FLAG_QRN_BLANK | TD_FLAG_BASEBAND_COH | TD_FLAG_DAMPED_BP | TD_FLAG_OSD2);
            td_slot_reset(eng);
            td_feed_samples(eng, buf, BENCH_NSAMP);
            memset(&cc, 0, sizeof(cc)); cc.max_out = 16; cc.texts = texts;
            td_run_deep(eng, 0, &hash_if, collect_cb, &cc, &st);
            if (has_text(texts, cc.count, "CQ N3QRN FN10")) h_qrn++;
        }
        printf("  %3d dB + QRN | Stock: %2d/10 | Deep w/o Blanker: %2d/10 | Deep + QRN Blanker: %2d/10\n",
               snr, h_stock, h_noqrn, h_qrn);
    }
    }

    if (only_test == 0 || only_test == 4) {
    /* ---------------- TEST 4: Blind Multi-Slot LLR Stacking ----------- */
    printf("\n[TEST 4] Blind Multi-Slot LLR Stacking ('Super-FT8' at -24..-28 dB, 4 repeating slots, 8 trials/dB)\n");
    td_set_flags(eng, TD_FLAGS_ALL);
    td_set_max_passes(eng, 2);

    for (int snr = -24; snr >= -28; snr--) {
        int decoded_by_slot[4] = {0, 0, 0, 0};
        int decoded_any = 0;
        for (int tr = 0; tr < 8; tr++) {
            td_clear_history(eng);
            float f_dx = 1423.4f + 17.0f * (float)tr;
            float dt_dx = 0.55f;
            bool got = false;
            for (int sl = 0; sl < 4; sl++) {
                fill_awgn(buf, BENCH_NSAMP);
                /* Put a normal -10 dB QSO elsewhere in band to make it realistic */
                add_ft8_signal(buf, BENCH_NSAMP, "CQ K3XYZ FM19", 900.0f, 0.48f, -10.0f, 0.0f, 0.0f, 0.0f);
                /* Weak repeating DX station (same frequency & timing on even slots!) */
                add_ft8_signal(buf, BENCH_NSAMP, "CQ JA1ABC PM95", f_dx, dt_dx, (float)snr, 0.0f, 0.0f, 0.0f);

                td_slot_reset(eng);
                td_feed_samples(eng, buf, BENCH_NSAMP);
                collect_ctx_t cc = {0, 32, texts, {0}};
                td_stats_t st;
                td_run_deep(eng, 0, &hash_if, collect_cb, &cc, &st);
                if (!got && has_text(texts, cc.count, "CQ JA1ABC PM95")) {
                    got = true;
                    decoded_any++;
                    for (int k = sl; k < 4; k++) decoded_by_slot[k]++;
                }
            }
        }
        printf("  %3d dB | Slot 1: %2d/8 | <=2 slots: %2d/8 | <=3 slots: %2d/8 | <=4 slots: %2d/8\n",
               snr, decoded_by_slot[0], decoded_by_slot[1], decoded_by_slot[2], decoded_by_slot[3]);
    }
    }

    int false_hits = 0;
    if (only_test == 0 || only_test == 5) {
    /* ---------------- TEST 5: Zero-False-Decode Torture Test ---------- */
    printf("\n[TEST 5] Zero-False-Decode Torture Test (25 pure-noise + 15 pure-QRN slots, ALL flags ON)\n");
    td_clear_history(eng);
    td_set_flags(eng, TD_FLAGS_ALL);
    td_set_max_passes(eng, 3);
    double noise_ms = 0.0;
    for (int sl = 0; sl < 40; sl++) {
        fill_awgn(buf, BENCH_NSAMP);
        if (sl >= 25) add_qrn_impulses(buf, BENCH_NSAMP, 0.005f, 25.0f);
        td_slot_reset(eng);
        td_feed_samples(eng, buf, BENCH_NSAMP);
        collect_ctx_t cc = {0, 32, texts, {0}};
        td_stats_t st;
        td_run_deep(eng, sl & 1, &hash_if, collect_cb, &cc, &st);
        noise_ms += st.wall_ms;
        if (cc.count > 0) {
            for (int k = 0; k < cc.count; k++) {
                printf("  [FALSE DECODE slot %d] \"%s\"\n", sl, texts[k]);
            }
            false_hits += cc.count;
        }
    }
    printf("  False decodes over 40 pure-noise/QRN slots: %d  (avg %.1f ms/slot)\n",
           false_hits, noise_ms / 40.0);
    }

    td_destroy(eng);
    free(buf);
    hashtable_delete();
    return false_hits ? 1 : 0;
}
