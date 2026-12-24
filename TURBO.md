# OpenX6X00 Turbo — Xiegu X6100 Performance Fork

Performance-engineered fork of [Guru-RF/OpenX6X00](https://github.com/Guru-RF/OpenX6X00) (based on `v0.3.15`) targeting the **Xiegu X6100** (Allwinner R16 / quad ARM Cortex-A7 @ 1.008 GHz, 512 KB shared L2, single-channel 16-bit DDR3, Allwinner DE 1.0 display engine) with **zero feature loss**.

Every optimization was profiled and A/B-verified on live X6100 hardware (`perf stat`, `perf record`, `/proc/stat`, and OpenX6X00's built-in `/mnt/perf` HUD).

---

## Live Hardware Results (Stock `v0.3.15` vs. Turbo `v0.3.15-turbo.1`)

| Metric | Stock `v0.3.15` (15 fps) | Turbo Pass 3 (16 fps) | **Turbo Pass 4 + PGO (31 fps — 2× FPS)** |
|---|---:|---:|---:|
| **Whole-system CPU busy (4 cores)** | ~8.4% (`0.335` CPUs) | ~3.0% (`0.119` CPUs) | **`4.0%` busy (`96.0%` idle at 2× FPS)** |
| **Per-core breakdown (`cpu0/1/2/3`)** | unpinned / migrating | pinned | **`3.7% / 9.5% / 0.3% / 2.4%`** |
| **HUD `draw` time (avg / max)** | `4.5–5.9 / 7–10 ms` | **`0.1–0.2 / 1–2 ms`** | `0.9–1.2 ms` avg @ 31 fps |
| **HUD `loop` max** | `9–12 ms` | **`4–5 ms`** | `9–11 ms` @ 31 fps |
| **Context switches (5 s)** | `20,204` (`12,047 /s`) | **`3,561`** (−82.4%) | `4,664` @ 2× FPS (−77.0%) |
| **Page faults (5 s)** | `2,215` (`1,321 /s`) | `13` (−99.4%) | **`7` (`6.7 /s` — −99.7%)** |
| **Binary size (`x6100_gui`)** | `23.2 MB` (+ `.so`s) | `14.0 MB` | **`13.0 MB`** (static LTO + PGO) |
| **Max Waterfall Speed** | Speed 5 (~28 fps, 30 Hz LVGL cap) | Speed 5 (1:1 baseband) | **Speed 6 (~56–60 fps half-hop + 60 Hz LVGL)** |
| **FT8 / FT4 LDPC Decode** | Single-threaded | Dual-core (Cores 2 & 3) | **Dual-core (Cores 2 & 3) + PGO** |
| **DRM Display Pipeline** | 2-plane 32-bit double-copy | 3-plane DE1.0 HW `SRC_X` pan | **3-plane DE1.0 HW `SRC_X` pan (RGB565)** |

---

## What Changed (Pass by Pass)

### Pass 1 — Syscalls, Cache Locality, NEON & Toolchain (`31e7732`)
- **Paced `/dev/ttyS1` baseband flow reader (`src/hw/x6100/hw_x6100.c`):** Replaced the stock `aether_radio` byte-by-byte / ~24-byte `poll()+read()` loop (~4,800 syscalls/s) with a paced triple-buffered reader (`VMIN`/`VTIME` + bulk drain) that wakes once per 4,136-byte STM32 packet. Cut context switches by **~82%**.
- **Zero-fork Bluetooth status polling (`src/info_bar.c`):** Eliminated the 7-process `popen("sh -c hciconfig/hcitool/pactl...")` pipeline running every 3 seconds forever; replaced with direct `AF_BLUETOOTH` HCI ioctls (`HCIGETDEVINFO` / `HCIGETCONNLIST`), querying PulseAudio only when an ACL device is actually connected (with `popen` kept as fallback). Cut page faults by **99.7%** (`1,321 /s` → `6.7 /s`).
- **RGB565 zero-copy DRM + NEON 16×16 L1-blocked rotation (`lv_drivers/display/drm.c`):** Switched the primary waterfall plane from 32-bit `XRGB8888` to native 16-bit `RGB565` (matching the 16-bit panel and halving DRAM bandwidth), with an L1-cache-blocked 16×16 NEON transpose + packer and on-demand `wf_shadow` reconstruction (zero per-frame shadow copy unless screenshots/web-remote are active).
- **L2-friendly LVGL draw buffers (`src/gui_main.c`):** Replaced the 6.14 MB full-screen double buffer with dual 64-line (`204.8 KB`) aligned strips that stay resident inside the R16's 512 KB shared L2 cache.
- **NEON DSP windowing & power (`src/dsp.cpp`):** Vectorized `Panorama::push()` windowing and magnitude-squared with `vld2q_f32`/`vmulq_f32`/`vmlaq_f32` and 64-byte aligned FFT buffers.
- **LTO + Cortex-A7 tuning + 4-core pinning (`CMakeLists.txt`, `src/radio.c`, `src/gui_main.c`, `src/waterfall_view.c`, `src/info_bar.c`):** Enabled `-O3 -flto=auto` with static `lvgl`/`lv_drivers` for whole-program cross-module inlining, pinning Radio/DSP to Core 0 (`nice -10`), LVGL GUI to Core 1 (`nice -5`), and background workers/decoders/status to Cores 2–3.

### Pass 2 — Native RGB565 Waterfall, Shared FFT & Dual-Core FT8 (`9f405d4`)
- **Native L2-resident `uint16_t` RGB565 2D waterfall ring (`src/waterfall_view.c`, `lv_drivers/display/drm.c`):** Eliminated the 32-bit intermediate waterfall ring and per-frame NEON `XRGB8888 → RGB565` conversion (which was Pass 1's #1 remaining hotspot at 19% CPU).
- **Deduplicated Spectrum/Waterfall FFT + NEON IQ swap (`src/dsp.cpp`):** When spectrum and waterfall share the un-decimated baseband stream, downsampled the 1024-pt waterfall power spectrum directly to 800 spectrum bins instead of running a redundant second 800-pt FFT every packet; vectorized Q/I swap with `vrev64q_f32`.
- **Division-free NEON spectrum fill (`src/spectrum_view.c`):** Replaced per-pixel scalar divisions with reciprocal multiplication and NEON vertical fills.
- **Dual-core FT8 / FT4 LDPC decoding (`src/ft8/worker.c`):** Split candidate LDPC decoding across two worker pthreads pinned to Cores 2 & 3, cutting peak FT8 decode latency roughly in half on busy bands.

### Pass 3 — 3-Plane Allwinner DE 1.0 Hardware `SRC_X` Waterfall Panning (`e1e9241`)
- **True zero-scroll hardware ring panning (`lv_drivers/display/drm.c`, `lv_drivers/display/drm.h`, `src/waterfall_view.c`):** Probed Allwinner DE 1.0's three available DRM planes (`pri=31`, `wf=35`, `ovl=39`) and bound a dedicated `RGB565` waterfall plane (`wf=35`, `zpos=1`) backed by a 2×-wide (`960×800`) mirrored ring buffer, keeping `ovl=39` (`ARGB8888`, `zpos=2`) as DE 1.0's sole alpha layer and `pri=31` (`RGB565`, `zpos=0`) underneath for spectrum/3D fallback:
  ```
  drm: 480x800, connector 49, crtc 47, 3-plane: GUI(ARGB8888) + WF(RGB565 HW-pan) + PRI(RGB565) (pri=31 ovl=39 wf=35)
  drm: wf_plane HW SRC_X panning verified on plane 35 (x=152 w=328)
  ```
  Verified at startup with `DRM_MODE_ATOMIC_TEST_ONLY` (graceful automatic fallback to 2-plane RGB565 if unsupported). Each new 2D waterfall row writes **3.2 KB** (one mirrored column) and pans `SRC_X` in display silicon instead of `memcpy`-ing **524 KB** of unchanged history (**~164× less DRAM traffic**).
- **Division-free Q16.16 fixed-point `row_pixels()` (`src/waterfall_view.c`):** Eliminated two 32-bit runtime divisions per pixel across all 800 columns per row.
- **1:1 baseband packet cadence on Speed 5 (`src/dsp.cpp`):** Lowered Speed 5's frame gate from `33 ms` to `25 ms` so 33–35 ms STM32 packets never get skipped under UART jitter.

### Pass 4 — 60 Hz LVGL, Speed 6 (~56–60 fps Half-Hop) & Live Hardware PGO (`3de8355`)
- **60 Hz LVGL refresh (`lv_conf.h`):** Changed `LV_DISP_DEF_REFR_PERIOD` from `33 ms` (30 Hz cap) to `16 ms` to match the X6100's 60 Hz LCD panel.
- **Waterfall Speed 6 (~56–60 fps half-hop mode) (`src/dsp.cpp`, `src/waterfall_view.c`, `src/cfg/settings_manager.h`, `src/cfg_socket.cpp`, `src/settings_window.cpp`, `webserver/`):** Splits each 512-sample RX baseband packet into two 50%-overlapping 256-sample hops through the 1024-pt FFT and paces output at 1 row per 16 ms vblank on Plane 35. Selectable as `Speed = 6` in `Settings > Display > WATERFALL` and the web configurator.
- **Profile-Guided Optimization (PGO) (`pgo/x6100-pgo.tar.gz`, `src/gui_main.c`, `.github/workflows/build-gui-fast.yml`):** Added a live `SIGUSR2` `__gcov_dump()` hook (`TURBO_PGO_GEN`), captured 456 `.gcda` counter files directly on live X6100 hardware, and compiled the release binary with `-fprofile-use` + `-flto=auto`. PGO alone dropped steady 31 fps system CPU from `6.4%` → **`4.0%`** and shrank the binary to `13.0 MB`.

---

## Fast CI & Safe Hot-Swap Testing

- **Fast GUI CI (`.github/workflows/build-gui-fast.yml`):** Reuses a cached Buildroot SDK to cross-compile `x6100_gui` (with optional `pgo_mode: none|generate|use`) in **~2.5 minutes** instead of a 2-hour full Buildroot build.
- **Safe hot-swap on an existing OpenX6X00 `v0.3.15` SD card (over SSH):**
  ```sh
  # Back up stock once
  cp -a /usr/sbin/x6100_gui /usr/sbin/x6100_gui.stock
  # Install turbo binary atomically and restart GUI
  cp x6100_gui /usr/sbin/x6100_gui.new && chmod +x /usr/sbin/x6100_gui.new
  mv /usr/sbin/x6100_gui.new /usr/sbin/x6100_gui
  kill $(pidof x6100_gui)
  ```
- **Instant rollback:**
  ```sh
  cp -a /usr/sbin/x6100_gui.stock /usr/sbin/x6100_gui && kill $(pidof x6100_gui)
  ```
