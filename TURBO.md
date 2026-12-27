# OpenX6X00 Turbo — Xiegu X6100 Performance Fork

Performance-engineered fork of [Guru-RF/OpenX6X00](https://github.com/Guru-RF/OpenX6X00) (based on `v0.3.15`) targeting the **Xiegu X6100** (Allwinner R16 / quad ARM Cortex-A7 @ 1.008 GHz, 512 KB shared L2, single-channel 16-bit DDR3, Allwinner DE 1.0 display engine) with **zero feature loss**.

Every optimization was profiled and A/B-verified on live X6100 hardware (`perf stat`, `perf record`, `/proc/stat`, and OpenX6X00's built-in `/mnt/perf` HUD).

---

## Live Hardware Results (Stock `v0.3.15` vs. Turbo `v0.3.15-turbo.2`)

| Metric | Stock `v0.3.15` (15 fps) | Turbo Pass 4 + PGO (31 fps) | **Turbo Pass 5 + Vblank PLL (30.09 / 60.19 fps locked)** |
|---|---:|---:|---:|
| **Whole-system CPU busy (4 cores)** | ~8.4% (`0.335` CPUs) | `4.0%` busy (`96.0%` idle) | **`~4–5.6%` busy (`~94–96%` idle)** |
| **Waterfall vblank cadence lock** | unsynced (~28 Hz vs 60 Hz beat) | ~28 / ~56 Hz (2-2-3 judder) | **`300/300 (100.0%)` exact TCON vblank lock (`early=0, late=0`)** |
| **GUI boot (`GUI start → first frame`)** | ~1.5+ s (9× `amixer` forks) | `1.48–1.54 s` | **`1.18 s`** (`base→screen` `0.44–0.47 s → 0.22 s`) |
| **Page faults (5 s steady RX)** | `2,215` (`1,321 /s`) | `7` (`6.7 /s`) | **`0` (`0.0 /s` — −100%!)** |
| **Context switches (5 s)** | `20,204` (`12,047 /s`) | `4,664` @ 2× FPS | **`3,714–3,781` (−81%)** |
| **Binary size (`x6100_gui`)** | `23.2 MB` (+ `.so`s) | `13.0 MB` | **`13.0 MB`** (static LTO + PGO, `VmRSS 26.8 MB`) |
| **Waterfall Speeds (1..6)** | ~5 / 7.5 / 14 / 14 / 28 fps | up to ~56 fps | **Exact `5.02 / 10.03 / 15.05 / 20.06 / 30.09 / 60.19 fps`** |
| **DRM Display Pipeline** | 2-plane 32-bit double-copy | 2D RGB565 HW-pan, 32-bit Spec/3D | **Full native RGB565 (2D HW-pan + Spectrum + 3D + Close-Up)** |
| **FFTW Backend** | `liquid` (`FFTW_ESTIMATE`) | `liquid` (`FFTW_ESTIMATE`) | **Direct `fftw3f` (`FFTW_MEASURE` NEON codelets + `/mnt/fftw_wisdom`)** |
| **FT8 / FT4 LDPC Decode** | Single-threaded | Dual-core (Cores 2 & 3) | **Dual-core (Cores 2 & 3) + PGO** |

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

### Pass 5 — Full Native RGB565 (Spectrum + 3D + Close-Up), NEON dB, FFTW3F Wisdom & Native ALSA (`bbb7217`)
- **Native RGB565 Spectrum (`src/spectrum_view.c`, `src/lcd_panel.c/.h`):** Replaced the 32-bit `strip` buffer with native `uint16_t *strip16`, 5-bit-alpha SWAR `blend_rgb565()`, NEON `vst1q_u16` clear/fills, `lcd_panel_squeeze16()` for Amber Trey CW mode, and direct `drm_wf_present16()` presentation (zero per-frame 32→16 conversion).
- **Native RGB565 3D Waterfall & Close-Up (`src/waterfall_view.c`, `src/closeup_view.c/.h`, `lv_drivers/display/drm.c`):** Converted `d3_draw()` / `d3_trace()` / `d3_background()` / `closeup_paint16()` to render natively into shared `wfp16` + `d3_bg16` (768 KB vs. 1.54 MB) and skip allocating unused 32-bit `wfp` (~2.3 MB RAM saved).
- **4-wide NEON `dsp_pow_to_db_neon4()` + stack `dsp_noise_floor()` (`src/dsp_math.h`, `src/dsp.cpp`):** Vectorized the degree-5 Chebyshev dB polynomial across waterfall (1024 bins), spectrum (800 bins + attack/decay blend), and close-up (256 bins), and eliminated 30–60/s heap allocations in `dsp_noise_floor()`.
- **Direct `fftw3f` + cached `/mnt/fftw_wisdom` (`src/CMakeLists.txt`, `src/dsp.cpp`):** Replaced `liquid-dsp`'s `FFTW_ESTIMATE` wrapper with `fftwf_plan_dft_1d(..., FFTW_MEASURE)` and atomic `/mnt/fftw_wisdom` caching (measured NEON codelets `t2fv_{2,4,8}_neon`, `n1fv_128_neon`).
- **Zero-fork native ALSA mixer setup (`src/audio.c`):** Replaced 9 sequential `system("amixer sset ...")` forks at startup with a single `snd_mixer_open()`/`snd_mixer_close()` pass via `libasound`, cutting warm GUI boot (`GUI start → first frame`) from `1.48–1.54 s` to **`1.18 s`**.
- **Speed 6 Close-Up IQ fix (`src/dsp.cpp`):** Added `iq_off` to `feed()` so half-hop packets stay contiguous in `iq[0..511]` for `closeup->push()`.

### Pass 5b — Hardware Vblank-Locked Fractional-Hop 2D Waterfall PLL (`56b9ad5`, `015f5b6`, `f819d89`)
- **Hardware TCON vblank clock & IRQ wake (`lv_drivers/display/drm.c`, `src/gui_wake.c`, `src/gui_main.c`):** Measured exact panel timing (`27.5 MHz / (542 × 843) = 16,615 µs = 60.187 Hz`), registered `drm_fd` directly in `gui_wake` to wake `gui_loop()` within ~50 µs of hardware page-flip IRQs, and anchored a single monotonic `drm_init_us` vblank epoch so startup never jumps backwards against raw `sun4i-drm` sequence numbers.
- **Fractional-hop sliding-window FFT PLL (`src/dsp.cpp`):** Decouples waterfall row generation from the STM32's ~27.85 pkt/s UART crystal by measuring `iq_rate_ema` and hopping through `windowcf` at exact fractional sample intervals locked to `drm_vblank_period_us()` with a 2-row (~33–66 ms) elastic jitter buffer and zero wasted tail FFTs.
- **Lock-free SPSC vblank-locked 2D consumer (`src/waterfall_view.c`):** Drains 1 row per exact integer vblank divisor (`12 / 6 / 4 / 3 / 2 / 1` → **`5.02 / 10.03 / 15.05 / 20.06 / 30.09 / 60.19 fps`**) right before `drm_commit()`, eliminating 2-2-2-3 pull-down microstutter (`wf_pll: div=2 (30.09 fps) exact=300/300 (100.0%) early=0 late=0 q=2`) while keeping sub-pixel and multi-pixel VFO slides smooth.

### Pass 5c — 60 Hz NEON Digital Phosphor (DPO) Spectrum (`d70ea60`, theme-synced)
- **Intensity-graded persistence spectrum (`src/spectrum_view.c`, `cfg_spectrum_phosphor`):** L2-resident `800 × strip_h` hit-density buffer with 16-px/insn NEON exponential decay (`vqsubq_u8`/`vshrq_n_u8`, ~0.08 ms/frame), VFO-tracking horizontal shift, and a 256-entry RGB565 heat-map LUT that automatically derives from the active theme's `waterfall` palette when a custom theme defines one (keeping `Night` 100% crimson and `NERV` molten magma) or falls back to classic indigo → cyan → gold → white-hot on default themes. Toggleable under `Settings > Display > SPECTRUM > Digital phosphor`. 100% pure CPU + DE 1.0 (zero GPU).

### Pass 6 — Standalone RF Forensics, Autonomous HF Recon, Space-Weather, 3D Globe & Tactical Themes (`35d064b`, `4c8e348`, `b8ae26e`, `80f3912`, `e8378cd`, `21464f4`, `0913a01`, `f235a0bf`, `cb0998f6`, `175b70ce`)
Five standalone apps (`Signal Lab`, `HF Recon`, `RFI Hunter`, `Astro / Iono` across Row 3 + `3D Globe` at Row 4 Col 1 of the APP grid) run with **0% CPU overhead when closed** (single relaxed atomic check in `src/dsp.cpp`) and are verified live on X6100 hardware (merged with upstream **`v0.3.16`** in `f235a0bf`):
- **Signal Lab v3 "Pocket COMINT" (`src/siglab_dsp.c`, `src/siglab_audio.c`, `src/siglab_classify.c`, `src/siglab_cnn.c`, `src/siglab_comint.c`, `src/dialog_siglab.c`, `tools/siglab_bench.c`, `tools/train_siglab_cnn.py` — `35d064b` → `80f3912` → `21464f4` → `0913a01` → `cb0998f6`; full guide & screenshots in [`docs/SIGNAL_LAB.md`](docs/SIGNAL_LAB.md)):** 6-view Hybrid Physics + ML HF COMINT & Signal-Purity Lab (**3.51 ms/frame** Stage-1 Cortex-A7; **14.2 ms** INT8 NEON 2D-STFT CNN; **27.9–32 ms** on-demand 2D FAM SCF; 0.89–1.13 CPUs live active). Combines 100 kHz IQ forensics + **12-emitter Wideband 2D Waterfall Signal Extractor** across ±48 kHz + 11.025 kHz Hilbert analytic forensics + **Valley-Stopped Narrowband Sub-Channelizer (`SubCh: ISOL`)** (stops at `-15 dB` valleys with ≤10.8 Hz bridge to isolate a single 50 Hz FT8 signal inside a crowded 2.7 kHz passband) + narrowband/asymmetric AM vetoes + Core 2/3 background COMINT worker: **5 s Energy-Gated Burst Ring & Hold**, **15-tap Blind CMA Multipath Equalizer** (+14.8 dB gain), **Stage-2 Blind Gardner/Costas/FM Demodulator & Bitstream Autocorrelation $R_b(L)$** (separating `STANAG 4285` 256-sym vs `MIL-110A` 48-sym vs `HFDL` 15/45-sym vs `SITOR-B` 7/14-bit vs `2G-ALE` 24-bit vs `Baudot` 7.5-bit), **44 KB INT8 ARM NEON 7-stage Depthwise-Separable 2D-STFT CNN** (95.14% Watterson HF val, hot-swappable `/mnt/siglab_cnn.bin` + compiled-in fallback), **On-Demand 2D Cyclostationary FAM SCF Thermal Heatmap** (`1–250 Hz` / `0.1–2.5 kHz`), and **5 s IQ + JSON Capture** to `/mnt/siglab_captures/`. Six live views: `RF+CYC`, `Purity`, `I/Q+Mod` (raw/CMA), `Class`, `COMINT`, `Deep SCF` (verified **46/46 (100%)** synthetic @ 18/10 dB, **13/13 (100%)** torture, **5/5 (100%)** COMINT v3 suite, **21/24 (87.5%)** unseen SigIDWiki off-air / 21/21 clean clips, and live on 40m/80m/MW).
- **HF Recon (`src/hfrecon.c`, `src/hfrecon.h`, `src/dialog_hfrecon.c`, `src/dialog_hfrecon.h`, `src/spot_marks.c` — `cb0998f6`):** Autonomous HF band-survey scanner & persistent **Main Waterfall Mod Tag** engine (`APP` → `HF Recon`, Row 3 Col 2). Drives Signal Lab v3's full Physics + INT8 NEON CNN + Stage-2 ACF + 12-emitter extractor across 5 scopes (`±48k`, `Active Band`, `SW Util`, `MW BC`, `Live Watch`) with calibrated birdie skipping, passband-midpoint VFO tuning, FT8 2.4 s slot-gap accumulation, and a **two-stage Wide → Auto-SubCh ISOL dwell** that automatically isolates individual 50 Hz FT8/FT4/MFSK signals inside crowded watering holes. Persists up to 128 discovered tags in RAM so color-coded modulation tags (`FT8`, `FT4`, `MFSK`, `CW 22w`, `RTTY`, `STANAG`, `USB`, `AM`, `OTHR`, `RFI`) stay painted directly on the main waterfall alongside DX cluster spots with **magnetic slow-VFO snap**, supports 1-hold QSY handoff directly into Signal Lab, and exports timestamped JSON + CSV SIGINT census logs to `/mnt/hfrecon/`. Live-verified on 80 m FT8 (`3.573–3.576 MHz`: 4/4 M-FSK/FT8/FT4 tags, zero OFDM/AM/USB false positives, 0.23 CPUs main RX).
- **RFI Hunter (`src/rfihunt_dsp.c`, `src/dialog_rfihunt.c` — `4c8e348`):** Submarine passive-sonar **DEMON** (`0.67 Hz/bin`, `0–250/500 Hz`) + 64-row RGB sonar-phosphor **Lofargram** waterfall, an **MFK-draggable Harmonic Comb Ruler** ($f_0 + k\Delta f$ with 1-click Auto-Comb lock across ±48 kHz), and an **ITU-R SM.1753 Amplitude Probability Distribution (APD)** plotted on a Rayleigh-linearized grid with ITU-R P.372 $V_d$ impulsive ratio, arcing index, and `0–100` Site Quietness Score. Three live views: `DEMON`, `Comb`, `APD`.
- **Astro / Iono (`src/astro_dsp.c`, `src/dialog_astro.c` — `b8ae26e`):** HamSCI-style **Millihertz Ionospheric Dopplergram** (`0.084 Hz/bin`, ±5 mHz parabolic interpolation, apparent F2 vertical velocity $v_z = -c\Delta f/(2f_0)$, Doppler spread, SFD/SID flare detector, one-tap WWV/CHU presets), **Radio JOVE 20.1 MHz** trimmed-mean RFI-rejected continuum radiometer + 100 kHz dynamic spectrogram, and an **offline Jupiter System III CML × Io-Phase Storm Probability Map** with wrap-free +24h trajectory, next Io-A/B/C/D storm countdown, and live Jupiter/Sun Alt/Az from the radio's QTH. Three live views: `Doppler`, `JOVE`, `Ephem`.
- **3D Tactical Globe HUD (`src/globe_engine.c`, `src/globe_engine.h`, `src/dialog_globe.c`, `src/dialog_globe.h` — `175b70ce`):** 100% offline, zero-GPU Cortex-A7 3D orthographic Earth (`28–32 fps`, `R:9.0–9.7 ms`, `0.89 CPUs` / 22% of 4-core). Pre-rasterizes `world_map.h` (97 Natural Earth rings) into a `720×360` land mask once on open, caches a per-zoom sphere normal LUT + 512-entry `asin_lut` (zero `sqrtf()` per pixel) and pre-baked space/Fresnel-rim/starfield backdrop, and shades the sphere interior in 2×2 blocks while keeping coastlines, 30° graticule, Equator, live golden solar terminator, **elevated 3D great-circle skip arcs (Short-Path / Long-Path)**, animated RF packets, QTH F2 pulse halos, and decluttered callsign pins at 1:1 native resolution. Integrates live GPS/QTH, offline 5-band NCDXF/IARU beacon schedule + live S-meter scoring (`beacons_sample()`), strategic HF reference stations (`WWV/WWVH/CHU/RWM/BPM/NMC`), offline SQLite QSO log DXCCs, and cached DX cluster spots with 1-tap `F5 QSY` and 3 shader themes (`CYBER`, `NERV`, `WIRE`; auto-matches `NERV` / `Night` system themes).
- **Custom Tactical Theme Packs (`themes/NERV/`, `themes/Night/`):** Two complete 140-role + custom 9-slice PNG theme packs for `/mnt/themes/` using `ops_room` HUD telemetry (hexagonal `SIGNAL` S-meter, 7-segment `EXTERNAL`/`INTERNAL` umbilical clock + `TO FULL`/`LIMIT` countdown, `rcond` ALL-CAPS chamfered keys) and theme-synced 60 Hz DPO spectrum + waterfall palettes:
  - **`NERV`**: Central Dogma / MAGI obsidian-crimson, AT-Field hex backdrop, corner hazard chevrons, burning amber/crimson chrome, and 10-stop magma-plasma waterfall/spectrum.
  - **`Night`**: Pure dark-adaptation night-vision theme (black + ruby/crimson across every role, PNG, DPO spectrum, and waterfall — zero blue or green glare).
- **Build & Dev Loop (`0be5aa1`, `4d5c2cd`):** Added `export_sdk` option to `build-gui-fast.yml` and `TURBO_LTO` option (default `ON`) to `CMakeLists.txt` for ~1.3 s local incremental dev builds alongside full PGO+LTO releases.

### Dead Paths (Documented Hardware Limits)
- **Mali-400 MP2 (`lima` / Mesa3D GLES2 — DO NOT USE on X6100):** Tested live RAM-only on `gpu-gles2` (`824eb9c`, Mesa 22.3.4). Although `lima 1.1.0` initializes, the X6100 board DTS lacks a `mali-supply` voltage regulator (`lima 1c40000.gpu: _opp_set_regulators: no regulator (mali) found`), pinning Mali-400 at `144 MHz` while sharing the 128 MB CMA pool with `sun4i-drm`. Sustained 60 fps GLES2 rendering caused severe graphics corruption and a full SoC crash. `turbo` stays 100% pure Cortex-A7 NEON + DE 1.0.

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
