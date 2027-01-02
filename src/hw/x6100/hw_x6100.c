/*
 *  SPDX-License-Identifier: LGPL-2.1-or-later
 *
 *  OpenX6X00 - the X6100 behind hw.h: Aether Radio's control library (the base over its
 *  serial link, the IQ stream, the GPIO pins), the base's register layout and its packet.
 *  What used to be spread through radio.c.
 *
 *  Copyright (c) 2022-2023 Belousov Oleg aka R1CBU (the flow decoding, the init sequence)
 *  Copyright (c) 2026 RF.Guru
 */

#define _GNU_SOURCE
#include "../hw.h"
#include "../../base_guard.h"
#include "test_base.h"

#include <aether_radio/x6100_control/control.h>
#include <aether_radio/x6100_control/low/flow.h>
#include <aether_radio/x6100_control/low/gpio.h>

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/epoll.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>

/* The GUI's enums (radio_types.h) are the library's numbers: handed straight to it below */
#define SAME(a, b) _Static_assert((int)(a) == (int)(b), #a " is not " #b)
SAME(RADIO_VFO_A, X6100_VFO_A);          SAME(RADIO_VFO_B, X6100_VFO_B);
SAME(radio_mode_lsb, x6100_mode_lsb);    SAME(radio_mode_lsb_dig, x6100_mode_lsb_dig);
SAME(radio_mode_usb, x6100_mode_usb);    SAME(radio_mode_usb_dig, x6100_mode_usb_dig);
SAME(radio_mode_cw, x6100_mode_cw);      SAME(radio_mode_cwr, x6100_mode_cwr);
SAME(radio_mode_am, x6100_mode_am);      SAME(radio_mode_nfm, x6100_mode_nfm);
SAME(radio_agc_off, x6100_agc_off);      SAME(radio_agc_slow, x6100_agc_slow);
SAME(radio_agc_fast, x6100_agc_fast);    SAME(radio_agc_auto, x6100_agc_auto);
SAME(radio_att_off, x6100_att_off);      SAME(radio_att_on, x6100_att_on);
SAME(radio_pre_off, x6100_pre_off);      SAME(radio_pre_on, x6100_pre_on);
SAME(radio_key_manual, x6100_key_manual); SAME(radio_key_auto_left, x6100_key_auto_left);
SAME(radio_key_auto_right, x6100_key_auto_right);
SAME(radio_iambic_a, x6100_iambic_a);    SAME(radio_iambic_b, x6100_iambic_b);
SAME(radio_mic_builtin, x6100_mic_builtin); SAME(radio_mic_handle, x6100_mic_handle);
SAME(radio_mic_auto, x6100_mic_auto);
SAME(RADIO_HKEY_SPCH, X6100_HKEY_SPCH);  SAME(RADIO_HKEY_TUNER, X6100_HKEY_TUNER);
SAME(RADIO_HKEY_XFC, X6100_HKEY_XFC);    SAME(RADIO_HKEY_UP, X6100_HKEY_UP);
SAME(RADIO_HKEY_DOWN, X6100_HKEY_DOWN);  SAME(RADIO_HKEY_VM, X6100_HKEY_VM);
SAME(RADIO_HKEY_NW, X6100_HKEY_NW);      SAME(RADIO_HKEY_F1, X6100_HKEY_F1);
SAME(RADIO_HKEY_F2, X6100_HKEY_F2);      SAME(RADIO_HKEY_1, X6100_HKEY_1);
SAME(RADIO_HKEY_2, X6100_HKEY_2);        SAME(RADIO_HKEY_3, X6100_HKEY_3);
SAME(RADIO_HKEY_4, X6100_HKEY_4);        SAME(RADIO_HKEY_5, X6100_HKEY_5);
SAME(RADIO_HKEY_6, X6100_HKEY_6);        SAME(RADIO_HKEY_7, X6100_HKEY_7);
SAME(RADIO_HKEY_8, X6100_HKEY_8);        SAME(RADIO_HKEY_9, X6100_HKEY_9);
SAME(RADIO_HKEY_DOT, X6100_HKEY_DOT);    SAME(RADIO_HKEY_0, X6100_HKEY_0);
SAME(RADIO_HKEY_CE, X6100_HKEY_CE);      SAME(RADIO_HKEY_MODE, X6100_HKEY_MODE);
SAME(RADIO_HKEY_FIL, X6100_HKEY_FIL);    SAME(RADIO_HKEY_GENE, X6100_HKEY_GENE);
SAME(RADIO_HKEY_FINP, X6100_HKEY_FINP);
#undef SAME

/* Bits of x6100_sple_atue_trx that key the radio from the GUI */
#define TX_BITS (x6100_iptt | x6100_modem_trx | x6100_atu_tune | x6100_swrscan_trx | x6100_calibration_trx)

#define SAMPLES     512     /* complex samples in a packet, twice as many in the bf16 format */

typedef enum {
    flow_fp32 = 0,
    flow_bf16,
} flow_fmt_t;

static x6100_flow_t    *pack;
static float _Complex   samples_buf[SAMPLES * 2];
static x6100_base_ver_t base_ver;
static bool             new_base;   /* rev 8 and up: the bf16 stream, the centre frequency in the packet */

/* The test base (test_base.h): its added settings, as last set, under the radio lock */
_Static_assert(TEST_BASE_REG_COMP == x6100_cmplevel_cmpe, "register 25 is the compressor");
_Static_assert(TEST_BASE_REG_CESSB == x6100_cw_peak_cessb, "register 36 is CW peak and CESSB");
_Static_assert(TEST_BASE_REG_TXF == x6100_tx_filter, "register 38 is the TX filter");
static atomic_bool      test_base;  /* set once by hw_start; read by the radio thread too */
static test_base_t      tb;
static atomic_bool      base_tx;    /* the last packet's TX flag: the base transmits, the hand mic's PTT too */

/* ---- The library's writes, watched (base_guard.h) ---------------------------------------- */

#define TRIES       3
#define RETRY_US    2000

static bool (*lib_cmd)(x6100_cmd_enum_t cmd, uint32_t arg);

__attribute__((constructor)) static void find_lib_cmd(void) {
    lib_cmd = (bool (*)(x6100_cmd_enum_t, uint32_t))dlsym(RTLD_NEXT, "x6100_control_cmd");
    if (!lib_cmd) {
        fprintf(stderr, "hw_x6100: x6100_control_cmd not found in the control library\n");
        abort();
    }
}

/* The library's own name: its setters (PTT, modem, tune, frequency...) call it through the PLT,
 * so every write lands here. The library updates its register copy before writing and its
 * setters drop the result: a write that fails is sent again here, and radio.c resends the
 * whole block (the error found by Hany El Imam, base_guard.h) */
bool x6100_control_cmd(x6100_cmd_enum_t cmd, uint32_t arg) {
    uint32_t prev = x6100_control_get(cmd);
    int      fails = 0;
    bool     ok;

    while (!(ok = lib_cmd(cmd, arg)) && ++fails < TRIES) {
        usleep(RETRY_US);
    }
    if (fails) {
        base_guard_write_failed(cmd, ok);
    }
    if (!ok && test_base) {
        test_base_fault(&tb);   /* the base may not have what the GUI thinks: the test base's settings sent again */
    }
    if (cmd == x6100_sple_atue_trx && (prev & TX_BITS) && !(arg & TX_BITS)) {
        base_guard_unkeyed();
    }
    return ok;
}

/* ---- Paced /dev/ttyS1 baseband flow reader -----------------------------------------------
 * Replaces libaether_x6100_control's O_NONBLOCK epoll_wait loop which wakes every ~24 bytes
 * (~4,800 syscalls/s, >12k context switches/s) at 1.152 Mbaud for 4,136-byte packets (~28/s).
 * By pacing reads against the 115.2 B/ms wire rate (sleeping ~7 ms when >512 B remain so the
 * kernel tty ring buffer accumulates ~800-1000 B per read), syscalls drop ~40x with zero added
 * packet latency. Bit-exact magic + CRC-32 + prev_hkey logic from X6100Control. */

#define TURBO_FLOW_BUF_SIZE (sizeof(x6100_flow_t) * 3)
static int      turbo_uart_fd = -1;
static int      turbo_epoll_fd = -1;
static uint8_t *turbo_flow_buf;
static uint8_t *turbo_flow_wr;
static uint32_t turbo_prev_hkey;

static const uint32_t turbo_crctab[256] = {
    0x00000000, 0x04c11db7, 0x09823b6e, 0x0d4326d9, 0x130476dc, 0x17c56b6b, 0x1a864db2, 0x1e475005,
    0x2608edb8, 0x22c9f00f, 0x2f8ad6d6, 0x2b4bcb61, 0x350c9b64, 0x31cd86d3, 0x3c8ea00a, 0x384fbdbd,
    0x4c11db70, 0x48d0c6c7, 0x4593e01e, 0x4152fda9, 0x5f15adac, 0x5bd4b01b, 0x569796c2, 0x52568b75,
    0x6a1936c8, 0x6ed82b7f, 0x639b0da6, 0x675a1011, 0x791d4014, 0x7ddc5da3, 0x709f7b7a, 0x745e66cd,
    0x9823b6e0, 0x9ce2ab57, 0x91a18d8e, 0x95609039, 0x8b27c03c, 0x8fe6dd8b, 0x82a5fb52, 0x8664e6e5,
    0xbe2b5b58, 0xbaea46ef, 0xb7a96036, 0xb3687d81, 0xad2f2d84, 0xa9ee3033, 0xa4ad16ea, 0xa06c0b5d,
    0xd4326d90, 0xd0f37027, 0xddb056fe, 0xd9714b49, 0xc7361b4c, 0xc3f706fb, 0xceb42022, 0xca753d95,
    0xf23a8028, 0xf6fb9d9f, 0xfbb8bb46, 0xff79a6f1, 0xe13ef6f4, 0xe5ffeb43, 0xe8bccd9a, 0xec7dd02d,
    0x34867077, 0x30476dc0, 0x3d044b19, 0x39c556ae, 0x278206ab, 0x23431b1c, 0x2e003dc5, 0x2ac12072,
    0x128e9dcf, 0x164f8078, 0x1b0ca6a1, 0x1fcdbb16, 0x018aeb13, 0x054bf6a4, 0x0808d07d, 0x0cc9cdca,
    0x7897ab07, 0x7c56b6b0, 0x71159069, 0x75d48dde, 0x6b93dddb, 0x6f52c06c, 0x6211e6b5, 0x66d0fb02,
    0x5e9f46bf, 0x5a5e5b08, 0x571d7dd1, 0x53dc6066, 0x4d9b3063, 0x495a2dd4, 0x44190b0d, 0x40d816ba,
    0xaca5c697, 0xa864db20, 0xa527fdf9, 0xa1e6e04e, 0xbfa1b04b, 0xbb60adfc, 0xb6238b25, 0xb2e29692,
    0x8aad2b2f, 0x8e6c3698, 0x832f1041, 0x87ee0df6, 0x99a95df3, 0x9d684044, 0x902b669d, 0x94ea7b2a,
    0xe0b41de7, 0xe4750050, 0xe9362689, 0xedf73b3e, 0xf3b06b3b, 0xf771768c, 0xfa325055, 0xfef34de2,
    0xc6bcf05f, 0xc27dede8, 0xcf3ecb31, 0xcbffd686, 0xd5b88683, 0xd1799b34, 0xdc3abded, 0xd8fba05a,
    0x690ce0ee, 0x6dcdfd59, 0x608edb80, 0x644fc637, 0x7a089632, 0x7ec98b85, 0x738aad5c, 0x774bb0eb,
    0x4f040d56, 0x4bc510e1, 0x46863638, 0x42472b8f, 0x5c007b8a, 0x58c1663d, 0x558240e4, 0x51435d53,
    0x251d3b9e, 0x21dc2629, 0x2c9f00f0, 0x285e1d47, 0x36194d42, 0x32d850f5, 0x3f9b762c, 0x3b5a6b9b,
    0x0315d626, 0x07d4cb91, 0x0a97ed48, 0x0e56f0ff, 0x1011a0fa, 0x14d0bd4d, 0x19939b94, 0x1d528623,
    0xf12f560e, 0xf5ee4bb9, 0xf8ad6d60, 0xfc6c70d7, 0xe22b20d2, 0xe6ea3d65, 0xeba91bbc, 0xef68060b,
    0xd727bbb6, 0xd3e6a601, 0xdea580d8, 0xda649d6f, 0xc423cd6a, 0xc0e2d0dd, 0xcda1f604, 0xc960ebb3,
    0xbd3e8d7e, 0xb9ff90c9, 0xb4bcb610, 0xb07daba7, 0xae3afba2, 0xaafbe615, 0xa7b8c0cc, 0xa379dd7b,
    0x9b3660c6, 0x9ff77d71, 0x92b45ba8, 0x9675461f, 0x8832161a, 0x8cf30bad, 0x81b02d74, 0x857130c3,
    0x5d8a9099, 0x594b8d2e, 0x5408abf7, 0x50c9b640, 0x4e8ee645, 0x4a4ffbf2, 0x470cdd2b, 0x43cdc09c,
    0x7b827d21, 0x7f436096, 0x7200464f, 0x76c15bf8, 0x68860bfd, 0x6c47164a, 0x61043093, 0x65c52d24,
    0x119b4be9, 0x155a565e, 0x18197087, 0x1cd86d30, 0x029f3d35, 0x065e2082, 0x0b1d065b, 0x0fdc1bec,
    0x3793a651, 0x3352bbe6, 0x3e119d3f, 0x3ad08088, 0x2497d08d, 0x2056cd3a, 0x2d15ebe3, 0x29d4f654,
    0xc5a92679, 0xc1683bce, 0xcc2b1d17, 0xc8ea00a0, 0xd6ad50a5, 0xd26c4d12, 0xdf2f6bcb, 0xdbee767c,
    0xe3a1cbc1, 0xe760d676, 0xea23f0af, 0xeee2ed18, 0xf0a5bd1d, 0xf464a0aa, 0xf9278673, 0xfde69bc4,
    0x89b8fd09, 0x8d79e0be, 0x803ac667, 0x84fbdbd0, 0x9abc8bd5, 0x9e7d9662, 0x933eb0bb, 0x97ffad0c,
    0xafb010b1, 0xab710d06, 0xa6322bdf, 0xa2f33668, 0xbcb4666d, 0xb8757bda, 0xb5365d03, 0xb1f740b4,
};

static uint32_t turbo_crc32(const uint32_t *data, size_t nwords) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < nwords; i++) {
        crc ^= data[i];
        crc = turbo_crctab[crc >> 24] ^ (crc << 8);
        crc = turbo_crctab[crc >> 24] ^ (crc << 8);
        crc = turbo_crctab[crc >> 24] ^ (crc << 8);
        crc = turbo_crctab[crc >> 24] ^ (crc << 8);
    }
    return crc;
}

static void turbo_uart_close(void) {
    if (turbo_epoll_fd >= 0) {
        close(turbo_epoll_fd);
        turbo_epoll_fd = -1;
    }
    if (turbo_uart_fd >= 0) {
        close(turbo_uart_fd);
        turbo_uart_fd = -1;
    }
}

static bool turbo_uart_open(void) {
    if (turbo_uart_fd >= 0)
        return true;
    int ufd = open("/dev/ttyS1", O_RDWR | O_NONBLOCK | O_NOCTTY | O_CLOEXEC);
    if (ufd < 0)
        return false;
    struct termios attr;
    if (tcgetattr(ufd, &attr) < 0) {
        close(ufd);
        return false;
    }
    cfsetispeed(&attr, B1152000);
    cfsetospeed(&attr, B1152000);
    cfmakeraw(&attr);
    if (tcsetattr(ufd, TCSANOW, &attr) < 0) {
        close(ufd);
        return false;
    }
    int efd = epoll_create1(EPOLL_CLOEXEC);
    if (efd < 0) {
        close(ufd);
        return false;
    }
    struct epoll_event ev = { .events = EPOLLIN, .data.fd = ufd };
    if (epoll_ctl(efd, EPOLL_CTL_ADD, ufd, &ev) < 0) {
        close(efd);
        close(ufd);
        return false;
    }
    turbo_uart_fd = ufd;
    turbo_epoll_fd = efd;
    return true;
}

static bool turbo_flow_init(void) {
    if (!turbo_uart_open())
        return false;
    if (!turbo_flow_buf)
        turbo_flow_buf = malloc(TURBO_FLOW_BUF_SIZE);
    turbo_flow_wr = turbo_flow_buf;
    return turbo_flow_buf != NULL;
}

static bool turbo_flow_restart(void) {
    turbo_uart_close();
    turbo_flow_wr = turbo_flow_buf;
    usleep(10000);
    return turbo_uart_open();
}

static ssize_t turbo_uart_read_paced(uint8_t *dst, size_t need, int timeout_ms) {
    if (turbo_uart_fd < 0 || need == 0 || timeout_ms <= 0)
        return 0;

    struct timespec start, now;
    clock_gettime(CLOCK_MONOTONIC, &start);
    size_t total = 0;

    while (total < need) {
        ssize_t res = read(turbo_uart_fd, dst + total, need - total);
        if (res > 0) {
            total += (size_t)res;
            if (total >= need)
                break;
        } else if (res < 0 && errno != EAGAIN && errno != EINTR) {
            return -1;
        }

        clock_gettime(CLOCK_MONOTONIC, &now);
        long elapsed_ms = (now.tv_sec - start.tv_sec) * 1000 +
                          (now.tv_nsec - start.tv_nsec) / 1000000;
        int rem_ms = timeout_ms - (int)elapsed_ms;
        if (rem_ms <= 0)
            break;

        size_t rem_bytes = need - total;
        if (total > 0 && rem_bytes >= 256) {
            /* Stream is active at 115.2 B/ms: let ~700-900 B batch in the kernel tty buffer
             * (4 KB ring) instead of waking every 24 B FIFO IRQ. Cap at 7 ms (~806 B). */
            int wait_ms = (int)((rem_bytes - 128) / 120);
            if (wait_ms > 7) wait_ms = 7;
            if (wait_ms > rem_ms) wait_ms = rem_ms;
            if (wait_ms >= 1) {
                struct timespec ts = { 0, (long)wait_ms * 1000000L };
                nanosleep(&ts, NULL);
                continue;
            }
        }

        struct epoll_event ev;
        int n = epoll_wait(turbo_epoll_fd, &ev, 1, rem_ms);
        if (n <= 0)
            break;
    }
    return (ssize_t)total;
}

static bool turbo_flow_check(x6100_flow_t *out) {
    static const uint32_t magic = 0xAA5555AAu;
    const size_t pkt_sz   = sizeof(x6100_flow_t);
    const size_t hkey_off = offsetof(x6100_flow_t, hkey);
    const size_t crc_off  = offsetof(x6100_flow_t, crc);
    const size_t crc_words = pkt_sz / 4 - 1;

    uint8_t *rd = turbo_flow_buf;
    bool ok = false;

    while ((size_t)(turbo_flow_wr - rd) >= pkt_sz) {
        uint8_t *begin = memmem(rd, (size_t)(turbo_flow_wr - rd), &magic, sizeof(magic));
        if (!begin) {
            rd = turbo_flow_wr - sizeof(magic);
            break;
        }
        if ((size_t)(turbo_flow_wr - begin) < pkt_sz) {
            rd = begin;
            break;
        }

        uint32_t hkey, pack_crc;
        memcpy(&hkey, begin + hkey_off, sizeof(hkey));
        memcpy(&pack_crc, begin + crc_off, sizeof(pack_crc));

        /* Copy into aligned output first so CRC reads 32-bit aligned words */
        memcpy(out, begin, pkt_sz);
        uint32_t crc = turbo_crc32((const uint32_t *)out, crc_words);
        if (pack_crc == crc) {
            ok = true;
        } else {
            out->hkey = turbo_prev_hkey;
            crc = turbo_crc32((const uint32_t *)out, crc_words);
            if (pack_crc == crc) {
                ok = true;
            }
        }

        if (!ok) {
            rd = begin + 3;
        } else {
            out->hkey = hkey;
            turbo_prev_hkey = hkey;
            rd = begin + pkt_sz;
            break;
        }
    }

    if (rd > turbo_flow_buf) {
        size_t tail = (size_t)(turbo_flow_wr - rd);
        if (tail > 0)
            memmove(turbo_flow_buf, rd, tail);
        turbo_flow_wr = turbo_flow_buf + tail;
    }
    return ok;
}

static bool turbo_flow_read(x6100_flow_t *out) {
    const size_t pkt_sz = sizeof(x6100_flow_t);
    size_t used = (size_t)(turbo_flow_wr - turbo_flow_buf);

    /* If a full packet is already buffered from an earlier read, consume it with zero syscalls */
    if (used >= pkt_sz && turbo_flow_check(out))
        return true;

    used = (size_t)(turbo_flow_wr - turbo_flow_buf);
    size_t space = TURBO_FLOW_BUF_SIZE - used;
    if (space < pkt_sz) {
        size_t shift = pkt_sz - space;
        memmove(turbo_flow_buf, turbo_flow_buf + shift, used - shift);
        turbo_flow_wr -= shift;
        used -= shift;
    }

    size_t want = (used < pkt_sz) ? (pkt_sz - used) : pkt_sz;
    ssize_t res = turbo_uart_read_paced(turbo_flow_wr, want, 50);
    if (res > 0) {
        turbo_flow_wr += res;
        if ((size_t)(turbo_flow_wr - turbo_flow_buf) >= pkt_sz)
            return turbo_flow_check(out);
    }
    return false;
}

/* ---- Init ----------------------------------------------------------------------------- */

bool hw_init(void) {
    if (!x6100_gpio_init()) {
        return false;
    }
    x6100_gpio_set(x6100_pin_morse_key, 1);     /* Morse key off */
    if (!turbo_flow_init()) {
        return false;
    }
    pack = malloc(sizeof(x6100_flow_t));
    return pack != NULL;
}

/* The base's version text ("V1.1.8 Sep 15 2024,15:22:37"), read by the library's init and turned into its version
 * there, once for the whole run. Read just after the base started, it came without its first three bytes ("1.8 Sep 15
 * ...") and, on a base just written, empty (bench X6100, 15 Nov 2026): no version, so no test base and none of 1.1.9's
 * capabilities. The init again then, its copy of the text emptied first (the library reads it again while its first
 * byte is 0); 5 times at most (about 3 s with radio_init's waits, before its own reset of the base at the 6th), then
 * taken as it is. Each init opens the bus again and leaves the handle before open: 5 at most, once */
bool hw_control_init(void) {
    static int garbled;
    char      *ver;

    if (!x6100_control_init()) {
        return false;
    }
    if (x6100_control_get_base_ver().major == 0 && garbled < 5) {
        ver = x6100_control_get_fw_version_str();
        fprintf(stderr, "base: no version in \"%.40s\": read again\n", ver ? ver : "");
        garbled++;
        if (ver) {
            ver[0] = '\0';
        }
        return false;
    }
    return true;
}

void hw_bb_reset(void) {
    if (test_base) {
        test_base_fault(&tb);   /* its settings again once it is back (hw_resend_all, hw_send_held) */
    }
    x6100_gpio_set(x6100_pin_bb_reset, 1);
    usleep(100000);
    x6100_gpio_set(x6100_pin_bb_reset, 0);
}

static int32_t ver_cmp(x6100_base_ver_t a, x6100_base_ver_t b) {
    int32_t d;
    if ((d = (int32_t)a.major - b.major)) return d;
    if ((d = (int32_t)a.minor - b.minor)) return d;
    if ((d = (int32_t)a.patch - b.patch)) return d;
    return (int32_t)a.rev - b.rev;
}

void hw_start(void) {
    const char *ver = x6100_control_get_fw_version_str();

    base_ver = x6100_control_get_base_ver();
    new_base = base_ver.rev >= 8;
    /* The test base: its whole string, and the library's reading of it as Xiegu's 1.1.9 (no ",rN"). Its settings
     * ready before the flag says so: the radio thread already runs */
    bool is_test = test_base_is(ver, 0x80) && ver_cmp(base_ver, (x6100_base_ver_t){1, 1, 9, 0}) == 0;
    if (is_test) {
        test_base_defaults(&tb);
        fprintf(stderr, "base: %s, a TEST ONLY base not validated on a radio: compressor, CESSB and TX filter only\n", ver);
    }
    atomic_store(&test_base, is_test);
    /* Centre mode by default on the patched bases (the old behaviour) */
    if (ver_cmp(base_ver, (x6100_base_ver_t){1, 1, 9, 0}) >= 0 || new_base) {
        x6100_control_if_shift_set(false);
    }
    if (new_base) {
        x6100_control_bf16_flow_set(true);
    }
}

radio_base_ver_t hw_base_ver(void) {
    x6100_base_ver_t v = x6100_control_get_base_ver();
    return (radio_base_ver_t){v.major, v.minor, v.patch, v.rev};
}

const char *hw_base_ver_str(void) {
    return x6100_control_get_fw_version_str();
}

/* The patched firmware (1.1.9, and every rev 8 board) zooms and shifts the IF itself; the auto
 * notch, the compressor and the codec gain came with rev 3, the band gain and FM emphasis with
 * rev 8, the TX filter with rev 9, CESSB with rev 12. Xiegu's own base from 1.1.9 on sends its TX
 * frames as if unzoomed, and no frequency to say where they are: at zoom 8 the carrier was drawn
 * an eighth of the key tone off the line (cfg/lo_offset.h). Its 1.1.8 keeps them on the oscillator
 * then, as in receive, and the patched bases say in each packet where they are (#191). The same base of
 * Xiegu's needs its LO kept off an FM channel (#734); the patched ones take the receiver's 0 Hz out of
 * their samples themselves, and mute FM at the squelch's level from rev 2 on, which Xiegu's never do (#727) */
uint32_t hw_caps(void) {
    x6100_base_ver_t v    = x6100_control_get_base_ver();
    uint32_t         caps = HW_CAP_TX_IQ_OFFSET | HW_CAP_CW_PEAK;   /* on every base, Xiegu's too */

    if (ver_cmp(v, (x6100_base_ver_t){1, 1, 9, 0}) >= 0 || v.rev >= 8) {
        caps |= HW_CAP_ZOOM | HW_CAP_IF_SHIFT;
    }
    if (ver_cmp(v, (x6100_base_ver_t){1, 1, 9, 0}) >= 0 && v.rev < 8) {
        caps |= HW_CAP_TX_SPECTRUM_ON_DIAL | HW_CAP_FM_ZERO_HZ;
    }
    if (v.rev >= 2) {
        caps |= HW_CAP_FM_SQL;
    }
    if (v.rev >= 3) {
        caps |= HW_CAP_DNF_AUTO | HW_CAP_COMP | HW_CAP_COMP_SHAPE | HW_CAP_CODEC_GAIN | HW_CAP_TX_LEVEL;
    }
    if (v.rev >= 8) {
        caps |= HW_CAP_BAND_GAIN | HW_CAP_FM_EMP;
    }
    if (v.rev >= 9) {
        caps |= HW_CAP_TX_FILTER;
    }
    if (v.rev >= 12) {
        caps |= HW_CAP_CESSB;
    }
    /* The test base: Xiegu's 1.1.9 above, and its added settings only (no calibration, FM emphasis or auto notch) */
    if (test_base) {
        caps |= HW_CAP_COMP | HW_CAP_COMP_SHAPE | HW_CAP_TX_FILTER | HW_CAP_CESSB | HW_CAP_TEST_BASE;
    }
    return caps;
}

/* ---- The test base's settings (test_base.h) ---------------------------------------------- */

static bool tb_write(void *ctx, unsigned reg, uint32_t word) {
    (void)ctx;
    return x6100_control_cmd((x6100_cmd_enum_t)reg, word);
}

static bool transmitting(void) {
    return hw_tx_keyed_by_gui() || atomic_load(&base_tx);
}

/* A change: all of them to the base now, in the test image's order; while transmitting, once receiving
 * (hw_send_held). A write that failed: again from the radio thread, the base left with its processing off */
static void tb_changed(void) {
    test_base_changed(&tb, transmitting(), tb_write, NULL);
}

static bool tb_set_i(hw_param_t p, int32_t v) {
    unsigned u = v < 0 ? 0u : (unsigned)v;

    switch (p) {
        case HW_COMP_ON:        test_base_comp_bypass(&tb, v != 0); break;     /* true: off (radio.c, ratio 1) */
        case HW_COMP_LEVEL:     test_base_comp_level(&tb, u); break;
        case HW_CESSB:          test_base_cessb_on(&tb, v != 0); break;
        case HW_CW_PEAK:        test_base_cw_peak(&tb, v != 0); break;          /* Xiegu's, in register 36 too */
        case HW_CW_PEAK_Q:      test_base_cw_peak_q(&tb, u); break;
        case HW_TX_FILTER_LOW:  test_base_txf_low(&tb, u); break;
        case HW_TX_FILTER_HIGH: test_base_txf_high(&tb, u); break;
        default:                return false;
    }
    tb_changed();
    return true;
}

static bool tb_set_f(hw_param_t p, float v) {
    switch (p) {
        case HW_COMP_THRESHOLD_F:   test_base_comp_threshold(&tb, v); break;
        case HW_COMP_MAKEUP_F:      test_base_comp_makeup(&tb, v); break;
        case HW_CESSB_POWER_UP_F:   test_base_cessb_boost(&tb, v); break;
        default:                    return false;
    }
    tb_changed();
    return true;
}

/* Outside the lock: a hint, hw_send_held looks again under it */
bool hw_settings_held(void) {
    return test_base && test_base_pending(&tb);
}

void hw_send_held(void) {
    if (test_base) {
        test_base_settle(&tb, transmitting(), tb_write, NULL);
    }
}

/* ---- Settings ------------------------------------------------------------------------- */

/* The settings with a register of their own: compared before the write, read back by hw_get_i() */
static int reg_of(hw_param_t p) {
    switch (p) {
        case HW_TX_I_OFFSET:    return x6100_txiofs;
        case HW_TX_Q_OFFSET:    return x6100_txqofs;
        case HW_RIT:            return x6100_rit;
        case HW_XIT:            return x6100_xit;
        case HW_AGC_TIME:       return x6100_agctime;
        case HW_FILTER1_LOW:    return x6100_filter1_low;
        case HW_FILTER1_HIGH:   return x6100_filter1_high;
        case HW_FILTER2_LOW:    return x6100_filter2_low;
        case HW_FILTER2_HIGH:   return x6100_filter2_high;
        case HW_ATU_NETWORK:    return x6100_atu_network;
        default:                return -1;
    }
}

int32_t hw_get_i(hw_param_t p) {
    int reg = reg_of(p);
    return reg < 0 ? 0 : (int32_t)x6100_control_get((x6100_cmd_enum_t)reg);
}

bool hw_set_i(hw_param_t p, int32_t v) {
    int reg = reg_of(p);

    if (test_base && tb_set_i(p, v)) {
        return true;
    }
    if (reg >= 0) {
        if (x6100_control_get((x6100_cmd_enum_t)reg) == (uint32_t)v) {
            return false;
        }
        x6100_control_cmd((x6100_cmd_enum_t)reg, (uint32_t)v);
        return true;
    }
    switch (p) {
        case HW_VFO_CUR:        x6100_control_vfo_set((x6100_vfo_t)v); break;
        case HW_SPLIT:          x6100_control_split_set(v); break;
        case HW_RFG:            x6100_control_rfg_set(v); break;
        case HW_SQL:            x6100_control_sql_set(v); break;
        case HW_RXVOL:          x6100_control_rxvol_set(v); break;
        case HW_ATU_ENABLED:    x6100_control_atu_set(v); break;
        case HW_ATU_TUNE:       x6100_control_atu_tune(v); break;
        case HW_SWRSCAN:        x6100_control_swrscan_set(v); break;
        case HW_PTT:            x6100_control_ptt_set(v); break;
        case HW_MODEM:          x6100_control_modem_set(v); break;
        case HW_RECORD:         x6100_control_record_set(v); break;
        case HW_MIC:            x6100_control_mic_set((x6100_mic_sel_t)v); break;
        case HW_HMIC:           x6100_control_hmic_set(v); break;
        case HW_IMIC:           x6100_control_imic_set(v); break;
        case HW_MONI:           x6100_control_moni_set(v); break;
        case HW_LINE_IN:        x6100_control_linein_set(v); break;
        case HW_LINE_OUT:       x6100_control_lineout_set(v); break;
        case HW_SPMODE:         x6100_control_spmode_set(v); break;
        case HW_CHARGER:        x6100_control_charger_set(v); break;
        case HW_BIAS_DRIVE:     x6100_control_bias_drive_set(v); break;
        case HW_BIAS_FINAL:     x6100_control_bias_final_set(v); break;
        case HW_IF_SHIFT_ON:    x6100_control_if_shift_set(v); break;
        case HW_IF_SHIFT_HZ:    x6100_control_if_shift_freq_set(v); break;
        case HW_FFT_DEC:        x6100_control_fftdec_set(v); break;
        case HW_FM_EMP:         x6100_control_fm_emp(v); break;
        case HW_TX_FILTER_LOW:  x6100_control_tx_filter_low_set(v); break;
        case HW_TX_FILTER_HIGH: x6100_control_tx_filter_high_set(v); break;
        case HW_COMP_ON:        x6100_control_comp_set(v); break;
        case HW_COMP_LEVEL:     x6100_control_comp_level_set((x6100_comp_level_t)v); break;
        case HW_CESSB:          x6100_control_cessb_set(v); break;
        case HW_VOX:            x6100_control_vox_set(v); break;
        case HW_VOX_GAIN:       x6100_control_vox_gain_set(v); break;
        case HW_VOX_AG:         x6100_control_vox_ag_set(v); break;
        case HW_VOX_DELAY:      x6100_control_vox_delay_set(v); break;
        case HW_KEY_TONE:       x6100_control_key_tone_set(v); break;
        case HW_KEY_SPEED:      x6100_control_key_speed_set(v); break;
        case HW_KEY_MODE:       x6100_control_key_mode_set((x6100_key_mode_t)v); break;
        case HW_IAMBIC_MODE:    x6100_control_iambic_mode_set((x6100_iambic_mode_t)v); break;
        case HW_KEY_VOL:        x6100_control_key_vol_set(v); break;
        case HW_KEY_TRAIN:      x6100_control_key_train_set(v); break;
        case HW_QSK_TIME:       x6100_control_qsk_time_set(v); break;
        case HW_CW_PEAK:        x6100_control_cw_peak_set(v); break;
        case HW_CW_PEAK_Q:      x6100_control_cw_peak_q_set(v); break;
        case HW_AGC_HANG:       x6100_control_agc_hang_set(v); break;
        case HW_AGC_KNEE:       x6100_control_agc_knee_set(v); break;
        case HW_AGC_SLOPE:      x6100_control_agc_slope_set(v); break;
        case HW_DNF:            x6100_control_dnf_set(v); break;
        case HW_DNF_CENTER:     x6100_control_dnf_center_set(v); break;
        case HW_DNF_WIDTH:      x6100_control_dnf_width_set(v); break;
        case HW_DNF_AUTO:       x6100_control_dnf_update_set(v); break;
        case HW_NB:             x6100_control_nb_set(v); break;
        case HW_NB_LEVEL:       x6100_control_nb_level_set(v); break;
        case HW_NB_WIDTH:       x6100_control_nb_width_set(v); break;
        case HW_NR:             x6100_control_nr_set(v); break;
        case HW_NR_LEVEL:       x6100_control_nr_level_set(v); break;
        default:
            fprintf(stderr, "hw_x6100: hw_set_i(%d) is not an integer setting\n", p);
            return false;
    }
    return true;
}

bool hw_set_f(hw_param_t p, float v) {
    if (test_base && tb_set_f(p, v)) {
        return true;
    }
    switch (p) {
        case HW_TXPWR_F:            x6100_control_txpwr_set(v); break;
        case HW_ADC_DAC_GAIN_F:     x6100_control_adc_dac_gain_set(v); break;
        case HW_DAC_GAIN_F:         x6100_control_dac_gain_set(v); break;
        case HW_COMP_THRESHOLD_F:   x6100_control_comp_threshold_set(v); break;
        case HW_COMP_MAKEUP_F:      x6100_control_comp_makeup_set(v); break;
        case HW_CESSB_POWER_UP_F:   x6100_control_cessb_power_up_set(v); break;
        case HW_KEY_RATIO_F:        x6100_control_key_ratio_set(v); break;
        default:
            fprintf(stderr, "hw_x6100: hw_set_f(%d) is not a float setting\n", p);
            return false;
    }
    return true;
}

bool hw_vfo_set_freq(radio_vfo_t vfo, int32_t hz) {
    if (x6100_control_get(vfo == RADIO_VFO_A ? x6100_vfoa_freq : x6100_vfob_freq) == (uint32_t)hz) {
        return false;
    }
    x6100_control_vfo_freq_set((x6100_vfo_t)vfo, hz);
    return true;
}

bool hw_vfo_set_mode(radio_vfo_t vfo, radio_mode_t mode) {
    /* No SAM or WFM on this base: AM and NFM */
    if (mode == radio_mode_sam) mode = radio_mode_am;
    if (mode == radio_mode_wfm) mode = radio_mode_nfm;
    if (x6100_control_get(vfo == RADIO_VFO_A ? x6100_vfoa_mode : x6100_vfob_mode) == (uint32_t)mode) {
        return false;
    }
    x6100_control_vfo_mode_set((x6100_vfo_t)vfo, (x6100_mode_t)mode);
    return true;
}

void hw_vfo_set_agc(radio_vfo_t vfo, radio_agc_t agc) {
    x6100_control_vfo_agc_set((x6100_vfo_t)vfo, (x6100_agc_t)agc);
}

void hw_vfo_set_att(radio_vfo_t vfo, bool on) {
    x6100_control_vfo_att_set((x6100_vfo_t)vfo, on ? x6100_att_on : x6100_att_off);
}

void hw_vfo_set_pre(radio_vfo_t vfo, bool on) {
    x6100_control_vfo_pre_set((x6100_vfo_t)vfo, on ? x6100_pre_on : x6100_pre_off);
}

void hw_poweroff(void) {
    x6100_control_poweroff();
}

/* The library reopens the bus and tries once more on its own, and reports nothing but errno */
static bool block_send(void *ctx) {
    (void)ctx;
    errno = 0;
    x6100_control_idle();
    return errno == 0;
}

/* The test base after a failed write, a reset or a gap in its data: the explicit send around the block
 * (test_base_resend). Otherwise, and on every other base, the block as it is */
bool hw_resend_all(void) {
    if (test_base) {
        return test_base_resend(&tb, transmitting(), block_send, tb_write, NULL);
    }
    return block_send(NULL);
}

bool hw_tx_keyed_by_gui(void) {
    return (x6100_control_get(x6100_sple_atue_trx) & TX_BITS) != 0;
}

void hw_pin_set(hw_pin_t pin, bool on) {
    switch (pin) {
        case HW_PIN_WIFI:       x6100_gpio_set(x6100_pin_wifi, on ? 1 : 0); break;
        case HW_PIN_LIGHT:      x6100_gpio_set(x6100_pin_light, on ? 1 : 0); break;
        case HW_PIN_USB_CAT:    x6100_gpio_set(x6100_pin_usb, on ? 1 : 0); break;
        case HW_PIN_MORSE_KEY:  x6100_gpio_set(x6100_pin_morse_key, on ? 0 : 1); break;  /* active low */
        case HW_PIN_BB_RESET:   x6100_gpio_set(x6100_pin_bb_reset, on ? 1 : 0); break;
    }
}

/* ---- The packet stream -------------------------------------------------------------------- */

bool hw_flow_read(hw_pack_t *p) {
    if (!turbo_flow_read(pack)) {
        return false;
    }
    flow_info_t   info = pack->flow_info;
    float _Complex *flow_samples = (float _Complex *)((char *)pack + offsetof(x6100_flow_t, samples));

    p->samples   = flow_samples;
    p->n_samples = SAMPLES;
    p->lo_freq   = 0;
    p->fft_dec   = 0;
    /*
    On patched:
        RX:
            SSB: lo_freq = fg_freq - if_shift + rit
            CW: lo_freq = fg_freq - key_tone - if_shift + rit
            CWR: lo_freq = fg_freq + key_tone - if_shift + rit
            AM: lo_freq = fg_freq - 100 + rit
            FM: lo_freq = fg_freq - 200 + rit
        TX:
            SSB: lo_freq = fg_freq + xit
            CW: lo_freq = fg_freq + xit
        On OEM: lo_freq = 0
    */
    if (new_base) {
        p->lo_freq = info.lo_freq;
        p->fft_dec = 1U << info.fft_dec;
        if (info.flow_fmt == flow_bf16) {
            /* bf16: the high half of each float, twice as many samples */
            uint16_t *in  = (uint16_t *)flow_samples;
            uint32_t *out = (uint32_t *)samples_buf;
            for (size_t i = 0; i < SAMPLES * 2 * 2; i++) {
                out[i] = (uint32_t)in[i] << 16;
            }
            p->samples   = samples_buf;
            p->n_samples = SAMPLES * 2;
        }
    }
    p->tx         = pack->flag.tx;
    atomic_store(&base_tx, pack->flag.tx);
    p->atu_status = pack->flag.atu_status;
    p->charging   = pack->flag.charging;
    p->vext_flag  = pack->flag.vext;
    p->tx_power   = pack->tx_power;
    p->vswr       = pack->vswr;
    p->alc_level  = pack->alc_level >= 100 ? 0 : 100 - pack->alc_level;  /* the X6100's ALC counts down from 10 */
    p->vext       = pack->vext;
    p->vbat       = pack->vbat;
    p->batcap     = pack->batcap;
    p->atu_params = pack->atu_params;
    p->vary_freq  = info.vary_freq;
    p->hkey       = pack->hkey;
    p->psd        = NULL;
    p->n_psd      = 0;
    p->psd_span   = 0;
    p->smeter_dbm = 0;
    p->power_key  = false;
    return true;
}

void hw_flow_restart(void) {
    if (test_base) {
        test_base_fault(&tb);   /* a gap in the data: the base may have started again, without them (outside the lock) */
    }
    turbo_flow_restart();
}
