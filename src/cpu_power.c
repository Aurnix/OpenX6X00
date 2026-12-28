/*
 *  SPDX-License-Identifier: LGPL-2.1-or-later
 *
 *  OpenX6X00 Turbo - Eco-Turbo Automatic Power Manager (cpu_power.h)
 *
 *  Copyright (c) 2026 Joeri Van Dooren ON6URE / Guru-RF
 */

#include "cpu_power.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifndef HOST_BUILD
#include "app_window.h"
#include "cfg/cfg_api.h"
#include "ghostbuster.h"
#include "radio.h"
#include "recorder.h"
#include "screen_rec.h"
#include "theme.h"
#include "util.h"
#include "lvgl/lvgl.h"

#include <pthread.h>
#include <spawn.h>
#include <sys/wait.h>
extern char **environ;
#endif

/* The kernel's cpufreq files. The PC build leaves a PC's own governor alone; the host test gives a folder of its own */
#ifndef CPUFREQ_DIR
#ifdef HOST_BUILD
#define CPUFREQ_DIR NULL
#else
#define CPUFREQ_DIR "/sys/devices/system/cpu/cpufreq"
#endif
#endif

#define ECO_FREQ_KHZ     "648000"
#define TURBO_FREQ_KHZ   "1008000"
#define ECO_IDLE_HOLD_MS 3500u
#define ECO_POLICY_DIR   "/sys/devices/system/cpu/cpufreq/policy0"

static bool read_line(const char *dir, const char *name, char *buf, size_t size) {
    char  path[512];
    FILE *f;

    snprintf(path, sizeof(path), "%s/%s", dir, name);
    if (!(f = fopen(path, "r")))
        return false;
    bool ok = fgets(buf, (int)size, f) != NULL;
    fclose(f);
    if (ok)
        buf[strcspn(buf, "\n")] = 0;
    return ok;
}

/* One write(): the kernel takes or refuses the value there, which stdio's buffer would put off to the close */
static bool write_line(const char *dir, const char *name, const char *text) {
    char path[512];
    int  fd;

    snprintf(path, sizeof(path), "%s/%s", dir, name);
    if ((fd = open(path, O_WRONLY | O_TRUNC)) < 0) {
        fprintf(stderr, "cpu: %s: %s\n", path, strerror(errno));
        return false;
    }
    size_t n  = strlen(text);
    bool   ok = write(fd, text, n) == (ssize_t)n;
    if (!ok)
        fprintf(stderr, "cpu: %s refused %s: %s\n", path, text, strerror(errno));
    close(fd);
    return ok;
}

static bool write_path(const char *path, const char *text) {
    int fd = open(path, O_WRONLY | O_TRUNC);
    if (fd < 0) return false;
    size_t n  = strlen(text);
    bool   ok = write(fd, text, n) == (ssize_t)n;
    close(fd);
    return ok;
}

/* 1: put back to full speed, 0: left as it is, -1: its files could not be read or written. The governor first, at the
 * top at once, then the kernel's own floor back */
static int policy_restore(const char *dir) {
    char gov[64], min[24], floor[24];

    if (!read_line(dir, "scaling_governor", gov, sizeof(gov)) || !read_line(dir, "scaling_min_freq", min, sizeof(min))
        || !read_line(dir, "cpuinfo_min_freq", floor, sizeof(floor))) {
        fprintf(stderr, "cpu: %s: no governor or frequencies\n", dir);
        return -1;
    }
    if (strcmp(gov, CPU_SAVE_GOV) || strtoul(min, NULL, 10) <= strtoul(floor, NULL, 10))
        return 0;
    if (!write_line(dir, "scaling_governor", CPU_FULL_GOV) || !write_line(dir, "scaling_min_freq", floor))
        return -1;
    fprintf(stderr, "cpu: %s, full speed (was %s from %s kHz: v0.3.11's Saves power)\n", CPU_FULL_GOV, gov, min);
    return 1;
}

int cpu_power_restore(const char *cpufreq_dir) {
    DIR           *d;
    struct dirent *e;
    int            found = 0, restored = 0;
    bool           ok = true;

    if (!cpufreq_dir || !(d = opendir(cpufreq_dir)))
        return -1;
    while ((e = readdir(d))) {
        char dir[512];

        if (strncmp(e->d_name, "policy", 6))
            continue;
        snprintf(dir, sizeof(dir), "%s/%s", cpufreq_dir, e->d_name);
        found++;
        int r = policy_restore(dir);
        if (r < 0)
            ok = false;
        else
            restored += r;
    }
    closedir(d);
    return found && ok ? restored : -1;
}

#ifndef HOST_BUILD

static pthread_mutex_t eco_mux = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  eco_cv  = PTHREAD_COND_INITIALIZER;
static bool            eco_started = false;
static bool            eco_stop = false;
static int             eco_want = 0;    /* 0 = TURBO, 1 = ECO */
static int             eco_applied = -1;
static uint64_t        eco_idle_since = 0;
static uint64_t        eco_boost_until = 0;

#ifdef BOARD_X6200
static void run_iw_power_save(bool on) {
    char *const argv[] = {
        (char *)"iw", (char *)"dev", (char *)"wlan0",
        (char *)"set", (char *)"power_save", (char *)(on ? "on" : "off"), NULL
    };
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_addopen(&fa, STDIN_FILENO,  "/dev/null", O_RDWR, 0);
    posix_spawn_file_actions_addopen(&fa, STDOUT_FILENO, "/dev/null", O_RDWR, 0);
    posix_spawn_file_actions_addopen(&fa, STDERR_FILENO, "/dev/null", O_RDWR, 0);
    pid_t pid = 0;
    if (posix_spawn(&pid, "/usr/sbin/iw", &fa, NULL, argv, environ) == 0 && pid > 0) {
        int st = 0;
        (void)waitpid(pid, &st, 0);
    }
    posix_spawn_file_actions_destroy(&fa);
}
#endif

static void apply_hardware_mode(bool eco) {
    if (eco) {
        /* Pin statically at 648 MHz (0.98V tuned / 1.04V stock) under performance governor: zero
         * governor sampling jitter, and keep all 4 cores online in WFI idle (avoids kernel
         * stop_machine RT stalls that can trip PulseAudio's RT watchdog on hotplug transitions). */
        write_line(ECO_POLICY_DIR, "scaling_governor", CPU_FULL_GOV);
        write_line(ECO_POLICY_DIR, "scaling_max_freq", ECO_FREQ_KHZ);
#ifdef BOARD_X6200
        run_iw_power_save(true);
#endif
        fprintf(stderr, "eco_turbo: -> ECO (648 MHz)\n");
    } else {
        write_line(ECO_POLICY_DIR, "scaling_governor", CPU_FULL_GOV);
        write_line(ECO_POLICY_DIR, "scaling_max_freq", TURBO_FREQ_KHZ);
#ifdef BOARD_X6200
        run_iw_power_save(false);
#endif
        fprintf(stderr, "eco_turbo: -> TURBO (1008 MHz)\n");
    }
}

static void *eco_worker(void *arg) {
    (void)arg;
    pthread_mutex_lock(&eco_mux);
    while (!eco_stop) {
        while (!eco_stop && eco_want == eco_applied) {
            pthread_cond_wait(&eco_cv, &eco_mux);
        }
        if (eco_stop) break;
        int target = eco_want;
        pthread_mutex_unlock(&eco_mux);

        apply_hardware_mode(target != 0);

        pthread_mutex_lock(&eco_mux);
        eco_applied = target;
    }
    pthread_mutex_unlock(&eco_mux);
    return NULL;
}

static void eco_request(int target) {
    pthread_mutex_lock(&eco_mux);
    if (eco_want != target) {
        eco_want = target;
        pthread_cond_signal(&eco_cv);
    }
    pthread_mutex_unlock(&eco_mux);
}

static bool needs_turbo_now(uint64_t now_ms) {
    if (!cfg_eco_turbo || !param_i_get(cfg_eco_turbo)) return true;
    if (dialog_is_run()) return true;
    if (cfg_wf_3d && param_i_get(cfg_wf_3d) && !theme_amber) return true;
    if (cfg_waterfall_speed && param_i_get(cfg_waterfall_speed) >= 6) return true;
    if (radio_get_state() != RADIO_RX) return true;
    if (recorder_is_on() || screen_rec_is_on()) return true;
    if (ghostbuster_is_busy()) return true;
    uint64_t until = __atomic_load_n(&eco_boost_until, __ATOMIC_ACQUIRE);
    if (now_ms < until) return true;
    return false;
}

static void eco_eval_cb(lv_timer_t *t) {
    (void)t;
    uint64_t now = get_time();
    if (needs_turbo_now(now)) {
        eco_idle_since = 0;
        eco_request(0);
    } else {
        if (eco_idle_since == 0) eco_idle_since = now;
        if (now - eco_idle_since >= ECO_IDLE_HOLD_MS) {
            eco_request(1);
        }
    }
}

static void on_eco_setting_change(Subject *subj, void *user_data) {
    (void)subj;
    (void)user_data;
    if (!param_i_get(cfg_eco_turbo)) {
        eco_idle_since = 0;
        eco_request(0);
    } else {
        eco_idle_since = get_time();
    }
}

static void cpu_power_shutdown(void) {
    if (!eco_started) return;
    /* Restore full 4-core 1008 MHz cleanly on GUI exit */
    write_line(ECO_POLICY_DIR, "scaling_max_freq", TURBO_FREQ_KHZ);
    write_path("/sys/devices/system/cpu/cpu2/online", "1");
    write_path("/sys/devices/system/cpu/cpu3/online", "1");
#ifdef BOARD_X6200
    run_iw_power_save(false);
#endif
}

void cpu_power_boost(uint32_t hold_ms) {
    if (!eco_started) return;
    uint64_t target = get_time() + hold_ms;
    uint64_t prev   = __atomic_load_n(&eco_boost_until, __ATOMIC_RELAXED);
    if (target > prev) {
        __atomic_store_n(&eco_boost_until, target, __ATOMIC_RELEASE);
    }
    /* Wake worker immediately if currently parked in ECO so input/tuning never waits for timer */
    if (__atomic_load_n(&eco_applied, __ATOMIC_ACQUIRE) != 0) {
        eco_request(0);
    }
}

bool cpu_power_is_eco(void) {
    return __atomic_load_n(&eco_applied, __ATOMIC_ACQUIRE) == 1;
}

uint32_t cpu_power_cur_khz(void) {
    char buf[32];
    if (!read_line(ECO_POLICY_DIR, "scaling_cur_freq", buf, sizeof(buf))) return 0;
    return (uint32_t)strtoul(buf, NULL, 10);
}

int cpu_power_online_cpus(void) {
    int n = 1; /* cpu0 always online */
    char buf[8];
    for (int c = 1; c < 4; c++) {
        char path[64];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d", c);
        if (read_line(path, "online", buf, sizeof(buf)) && buf[0] == '1') n++;
    }
    return n;
}

void cpu_power_status_str(char *buf, size_t size) {
    uint32_t mhz = cpu_power_cur_khz() / 1000u;
    int      nc  = cpu_power_online_cpus();
    int      bat = radio_get_battery();
    bool     en  = cfg_eco_turbo && param_i_get(cfg_eco_turbo);
    const char *st = !en ? "FULL" : (cpu_power_is_eco() ? "ECO" : "TURBO");
    if (bat >= 0) {
        snprintf(buf, size, "Eco-Turbo: %s %u MHz (%dc) Bat %d%%", st, mhz, nc, bat);
    } else {
        snprintf(buf, size, "Eco-Turbo: %s %u MHz (%dc) Ext Pwr", st, mhz, nc);
    }
}

/* Pin key hardware IRQs to match our dedicated thread-to-core topology:
 *   ttyS1 (baseband IQ UART) -> Core 0 (radio_thread)
 *   lcd-controller (60 Hz vblank) -> Core 1 (LVGL/DRM main thread)
 *   musb-hdrc / ehci_hcd (Wi-Fi USB) -> Core 2 (keeps Wi-Fi interrupts off audio/UI) */
static void pin_hardware_irqs(void) {
    FILE *f = fopen("/proc/interrupts", "r");
    if (!f) return;
    char line[256];
    int  pinned = 0;
    while (fgets(line, sizeof(line), f)) {
        char *colon = strchr(line, ':');
        if (!colon) continue;
        *colon = '\0';
        char *endp = NULL;
        long irq = strtol(line, &endp, 10);
        if (irq <= 0 || !endp || *endp != '\0') continue;
        const char *rest = colon + 1;
        const char *mask = NULL;
        if (strstr(rest, "ttyS1")) {
            mask = "1"; /* CPU 0 */
        } else if (strstr(rest, "lcd-controller")) {
            mask = "2"; /* CPU 1 */
        } else if (strstr(rest, "musb-hdrc") || strstr(rest, "ehci_hcd")) {
            mask = "4"; /* CPU 2 */
        }
        if (mask) {
            char path[64];
            snprintf(path, sizeof(path), "/proc/irq/%ld/smp_affinity", irq);
            if (write_path(path, mask)) pinned++;
        }
    }
    fclose(f);
    if (pinned) {
        fprintf(stderr, "eco_turbo: pinned %d hardware IRQs (ttyS1->C0, lcd->C1, usb->C2)\n", pinned);
    }
}

void cpu_power_start(void) {
    cpu_power_restore(CPUFREQ_DIR);
    if (eco_started) return;

    pin_hardware_irqs();

    /* Ensure clean full-power baseline at boot before timer takes over */
    write_line(ECO_POLICY_DIR, "scaling_governor", CPU_FULL_GOV);
    write_line(ECO_POLICY_DIR, "scaling_max_freq", TURBO_FREQ_KHZ);
    write_path("/sys/devices/system/cpu/cpu2/online", "1");
    write_path("/sys/devices/system/cpu/cpu3/online", "1");
    eco_applied = 0;
    eco_want    = 0;
    eco_started = true;
    atexit(cpu_power_shutdown);

    pthread_t th;
    if (pthread_create(&th, NULL, eco_worker, NULL) == 0) {
        pthread_detach(th);
    }
    if (cfg_eco_turbo) {
        subject_subscribe_delayed((Subject *)cfg_eco_turbo, on_eco_setting_change, NULL);
    }
    lv_timer_create(eco_eval_cb, 400, NULL);
    fprintf(stderr, "eco_turbo: manager started (auto=%d)\n",
            cfg_eco_turbo ? (int)param_i_get(cfg_eco_turbo) : 0);
}

#else

void cpu_power_boost(uint32_t hold_ms) { (void)hold_ms; }
bool cpu_power_is_eco(void) { return false; }
uint32_t cpu_power_cur_khz(void) { return 0; }
int cpu_power_online_cpus(void) { return 4; }
void cpu_power_status_str(char *buf, size_t size) {
    snprintf(buf, size, "Eco-Turbo: HOST");
}
void cpu_power_start(void) {
    cpu_power_restore(CPUFREQ_DIR);
}

#endif
