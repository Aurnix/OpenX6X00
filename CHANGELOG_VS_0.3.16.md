# OpenX6X00 Turbo — Complete Changelog vs. Upstream `v0.3.16`

**Repository:** [Aurnix/OpenX6X00](https://github.com/Aurnix/OpenX6X00) (branch `turbo`)
**Upstream Base:** [Guru-RF/OpenX6X00](https://github.com/Guru-RF/OpenX6X00) `v0.3.16` (`521017a4`)
**Turbo Release:** `v0.3.16-turbo.2` (`b566dcb0`)
**Target Hardware:** Xiegu X6100 (Allwinner R16 / quad ARM Cortex-A7 @ 1.008 GHz, 512 KB shared L2, single-channel 16-bit DDR3, Allwinner DE 1.0 display engine)
**Ground-Truth Delta (`git diff --shortstat v0.3.16..HEAD`):** **116 files changed** (**67 added**, **49 modified**), **+30,900 insertions / −359 deletions** across **51 Turbo commits** (+1 merge of upstream `v0.3.16`, `f235a0bf`).

---

## Executive Summary & At-a-Glance Comparison

OpenX6X00 Turbo is a ground-up silicon, kernel, DRM, DSP, and SIGINT engineering pass on top of upstream OpenX6X00 `v0.3.16` with **zero feature loss**. Every performance number below was profiled and A/B-verified on live Xiegu X6100 hardware (`perf stat`, `/proc/stat`, `/proc/interrupts`, `/mnt/perf`, `tools/ft8_deep_bench`, and `tools/siglab_bench`).

| Metric | Stock OpenX6X00 `v0.3.16` | **OpenX6X00 Turbo `v0.3.16-turbo.2`** | Delta / Improvement |
|---|---|---|---|
| **Whole-System CPU Busy (4 cores, 2D RX)** | ~8.4% (`0.335` CPUs @ 15 fps) | **`~4.0–5.6%`** (`94–96%` idle @ 30.09 fps, 1008 MHz)<br>**`10.1%`** (`89.9%` idle, `2.25%` sys @ 648 MHz Eco-Turbo UV) | **~2× lower CPU @ 2× FPS** |
| **Waterfall FPS & Vblank Cadence Lock** | Unsynced ~5 / 7.5 / 14 / 14 / 28 fps<br>(2-2-3 pull-down beat judder) | **Hardware TCON vblank-locked PLL:**<br>`5.02 / 10.03 / 15.05 / 20.06 / 30.09 / 60.19 fps` | **`300/300` (100.0%)** / `99.7%` exact lock (`early=0`), +Speed 6 |
| **DRM Display Pipeline** | 2-plane 32-bit `XRGB8888` double-copy<br>(524 KB/row software scroll) | **3-plane Allwinner DE 1.0 native `RGB565`:**<br>Plane 35 HW `SRC_X` ring pan (3.2 KB/row) + native `RGB565` Spectrum, 3D & Close-Up | **~164× less waterfall DRAM traffic**, 0 GPU required |
| **Cold Boot & GUI Startup** | `22.38 s` `rcS` init (`18.12 s` first WF)<br>~1.5+ s GUI start (9× `amixer` forks) | **`12.59 s`** `rcS` init (**`15.51 s`** first WF)<br>**`1.18 s`** warm GUI start (`base→screen` `0.22 s`) | **−9.79 s (−44%) init**, **−0.3 s+ GUI boot** |
| **`ttyS1` Baseband IRQs & IPIs** | `3,355 /s` PIO IRQs, `3,300 /s` `IPI3`<br>(FIFO overruns under load) | **`29 /s` hardware RX DMA IRQs**, **`320 /s` `IPI3`**, **`oe:0`** across 7 MB+ continuous RX | **−99.1% (115×) IRQs**, **−90.3% IPIs** |
| **Page Faults & Context Switches (5 s RX)** | `2,215` page faults (`1,321 /s`), `20,204` csw | **`0` page faults (`0.0 /s`)**, **`3,714–3,781` csw** | **−100% page faults**, **−81% csw** |
| **FT8 / FT4 / FT2 Decoder** | Single-threaded `ft8_lib`<br>(−19.0 dB 50%, 0% @ −20 dB, 0% QRN, 25% pileup) | **[Turbo Deep 6-Layer](docs/TURBO_DEEP_FT8.md)**<br>**−21.5 dB** single-slot / **−27 dB** blind 4-slot Super-FT8, **48%** pileup, **77%** +26 dB QRN, **0/40** false | **+2.5 dB single / +7.5 dB 4-slot**, **+93% pileup**, **0% FPR** |
| **RAM & Binary Footprint** | `23.2 MB` + shared `.so`s, `128 MiB` CMA<br>6.14 MB LVGL buffers, 1.54 MB 32-bit `wfp` | **`15.3 MB` (`14.6 MiB`)** static PGO+LTO ELF<br>`32 MiB` CMA (**+96 MiB** lowmem), 204.8 KB L2 LVGL strips, ~2.3 MB GUI RAM saved | **Self-contained binary**, **+98 MiB usable RAM** |
| **New Standalone RF / SIGINT Apps** | None | **5 apps** (`Signal Lab v3`, `HF Recon`, `RFI Hunter`, `Astro / Iono`, `3D Tactical Globe`) | **0% CPU overhead when closed** |
| **Turbo RX Tools (`(MFK 5:5)`)** | None | **Eco-Turbo**, **1-Tap Ghostbuster** (IMD/birdie), **Diff & Color-by-Modulation** 60 Hz waterfall | Instant 1-tap RF triage & battery savings |
| **Custom Tactical Theme Packs** | Stock themes only | **`NERV`** (Central Dogma) + **`Night`** (pure crimson) + theme-synced 60 Hz DPO spectrum LUT | Full 140-role + 9-slice PNG packs |
| **Git Delta vs. `v0.3.16`** | Baseline (`521017a4`) | **116 files changed** (67 added, 49 modified), **+30,900 / −359 lines**, **51 Turbo commits** | — |

---

## 1. Deep Silicon, Kernel `6.1.82`, DTB & Cold-Boot Engineering (Pass 7b)

Commits: `d78a85d9`, `30b26a7a`, `8d075498`, `92c47a94`

### True `ttyS1` Hardware RX DMA (`linux-6.1.82`)
Fixed three interacting mainline Linux defects that forced the X6100's 1.152 Mbaud STM32 IQ/control UART (`serial@1c28c00` / `/dev/ttyS1`) into PIO byte-interrupt mode (automated in `.github/workflows/build-kernel-fast.yml`):
1. **`drivers/tty/serial/8250/8250_dw.c`:** On Allwinner A33/R16, the DW APB UART's `UCV`/`CPR` registers read `0`, causing `dw8250_setup_port()` to bail out before setting `PORT_16550A`/`fifosize` and before attaching DMA (and default `maxburst = fifosize/4 = 16` was rejected by `sun8i_a23_dma_cfg`, which only permits `{1, 8}`). Added an opt-in DT `fifo-size = <64>` fallback on `serial@1c28c00` setting `PORT_16550A | UPF_FIXED_TYPE`, `UART_CAP_FIFO | UART_CAP_NOTEMT`, and `src_maxburst = dst_maxburst = 1`.
2. **`drivers/dma/sun6i-dma.c`:** `sun6i_dma_issue_pending()` previously deferred physical channel start to a softirq tasklet, allowing level-triggered `UART_IIR_RDI` to immediately re-enter and cancel DMA back to PIO. Patched to allocate a free `pchan` and invoke `sun6i_dma_start_desc()` synchronously.
3. **`drivers/tty/serial/8250/8250_dma.c`:** Added up to a 20 µs `UART_LSR_DR` poll after `dma_async_issue_pending()` so initial FIFO bytes drain below the trigger threshold and clear `UART_IIR_RDI` before returning from hard-IRQ.
- **Module ABI Compatibility:** Preserves exact upstream `vermagic` (`6.1.82 SMP preempt mod_unload ARMv7 p2v8`, `CONFIG_LOCALVERSION=""`, `--disable LOCALVERSION_AUTO`) and includes the Jinglitai `JLT4013A` LCD driver plus both upstream X6100 patches (`9001-usb-musb`, `9002-btusb`) so stock `/lib/modules/6.1.82/extra/8723bu.ko` loads with zero module rebuild.
- **Measured Result:** `ttyS1` IRQs **`3,355/s → 29/s` (−99.1% / 115×)**, cross-core `IPI3` wakeups **`3,300/s → 320/s` (−90.3%)**, and **`oe:0` FIFO overruns** across 7 MB+ continuous RX.

### ARMv7 vDSO & A33 Die Thermal Sensor
- **`CONFIG_VDSO=y`:** Maps `[vdso]` and `[vvar]` into userspace so `clock_gettime()` reads the Cortex-A7 `arch_timer` (`CNTPCT`) directly with zero syscall traps (`arch_timer_read_counter_long` eliminated from `perf`).
- **`CONFIG_SUN4I_GPADC=y` + `CONFIG_SENSORS_IIO_HWMON=y`:** Activates the Allwinner A33 `1c25000.ths` die sensor (`thermal_zone0`) paired with a +30 °C DTB trip-point offset (`105 / 115 / 125 °C` raw) to compensate for zeroed SID nvmem calibration, ensuring `1008 MHz` Turbo never falsely throttles (`cooling_state = 0`).

### Tuned DTB: Eco Undervolt, CMA Shrink & Dead Mali-400 Disable
Shipped in the Turbo Kernel pack (`sun8i-r16-x6100.dtb`):
- **Eco-Turbo CPU OPP Undervolt (AXP223 DCDC3 20 mV steps):** `120–480 MHz @ 0.94 V`, `504–600 MHz @ 0.96 V`, **`648 MHz @ 0.980 V`** (vs. stock `1.040 V` → **−11.2% CPU dynamic power**), while leaving `720–1008 MHz` at stock voltages (`1008 MHz @ 1.20 V`) for full boost stability.
- **CMA Shrink (`cma@4a000000`):** `128 MiB → 32 MiB` (easily covers `sun4i-drm`'s ~8.6 MiB peak), reclaiming **+96 MiB of ARM32 lowmem**.
- **Dead Mali-400 Disable (`gpu@1c40000`):** Sets `status = "disabled"` — stock X6100 hardware lacks a `mali-supply` voltage regulator, leaving `lima` pinned at 144 MHz and crashing the SoC under sustained GLES2 load (documented dead path in `TURBO.md`).

### Cold-Boot Fast-Paths & Dynamic Hardware IRQ Pinning
- **Shell Init Fast-Paths (`rootfs/usr/sbin/x6100-hostname`, `rootfs/etc/init.d/S97tailscale`, `rootfs/etc/init.d/S98winlink`):** Guarded Python 3.11 invocations behind lightweight `grep -q '^enabled=1'` checks when services are disabled (`x6100-hostname` `1.55 s → 0.27 s`, `S97tailscale` `1.94 s → 0.03 s`, `S98winlink` `1.88 s → 0.03 s`). Combined with quiet U-Boot `boot.scr` (`loglevel=4`), backgrounded `S96webserver` `sleep 3`, and offline `S48sntp` skip: total `rcS` init **`22.38 s → 12.59 s` (−44%)**, first waterfall frame **`18.12 s → 15.51 s`**.
- **Hardware IRQ Affinity Pinning (`src/cpu_power.c`):** Pins `ttyS1` → Core 0 (`radio_thread`), `lcd-controller` → Core 1 (`LVGL/DRM`), and `musb-hdrc` / `ehci_hcd` (Wi-Fi USB) → Core 2 at GUI startup.

---

## 2. Display, DRM & Waterfall Engine

Commits: `4e4413ff`, `9f405d4a`, `e1e92416`, `07531438`, `bbb72179`, `56b9ad52`, `015f5b68`, `f819d899`, `d70ea600`, `c6e04619`, `ba9143e6`

- **3-Plane Allwinner DE 1.0 Hardware `SRC_X` Waterfall Panning (`lv_drivers/display/drm.{c,h}`, `src/waterfall_view.c`):**
  - Binds three hardware DRM planes (`pri=31 RGB565 zpos=0`, `wf=35 RGB565 zpos=1`, `ovl=39 ARGB8888 zpos=2` — respecting DE 1.0's single-alpha-plane limit), verified at boot with `DRM_MODE_ATOMIC_TEST_ONLY` and automatic fallback to 2-plane RGB565.
  - Backs Plane 35 with a 2×-wide (`960×800`) mirrored `RGB565` ring buffer (`x=152 w=328`). Each new 2D waterfall row writes **3.2 KB** (one mirrored column) and pans `SRC_X` in display silicon instead of `memcpy`-ing **524 KB** of history (**~164× less DRAM traffic**).
  - Includes an L1-cache-blocked 16×16 NEON transpose + RGB565 packer and on-demand `wf_shadow` reconstruction (zero per-frame shadow copy unless screenshots/web-remote are active).
- **Full Native `RGB565` Pipeline — 2D, Spectrum, 3D Waterfall & Close-Up (`src/waterfall_view.{c,h}`, `src/spectrum_view.c`, `src/closeup_view.{c,h}`, `src/lcd_panel.{c,h}`):**
  - Eliminated every per-frame 32-bit `XRGB8888 → RGB565` conversion across the entire display pipeline (`wfp16`, `d3_bg16`, `strip16`, `closeup_paint16()`, `drm_wf_present16()`, `drm_wf_present_ring16()`).
  - Added 5-bit-alpha SWAR `blend_rgb565()`, NEON `vst1q_u16` clear/fills, division-free Q16.16 fixed-point `row_pixels()`, and `lcd_panel_squeeze16()` for Amber Trey CW mode.
  - Skips allocating the unused 1.54 MB 32-bit `wfp` buffer (**~2.3 MB GUI RAM saved**).
- **Hardware Vblank-Locked Fractional-Hop 2D Waterfall PLL (`lv_drivers/display/drm.c`, `src/gui_wake.{c,h}`, `src/gui_main.c`, `src/dsp.cpp`, `src/waterfall_view.c`):**
  - Measures exact TCON panel timing (`27.5 MHz / (542 × 843) = 16,615 µs = 60.187 Hz`), registers `drm_fd` directly in `gui_wake_set_vblank_fd()` (`WAKE_EVENT`) to wake `gui_loop()` within ~50 µs of hardware page-flip IRQs, and anchors a single monotonic `drm_init_us` vblank epoch (fixing the ~9 s cold-start waterfall stall against raw `sun4i-drm` sequence numbers).
  - Decouples waterfall rows from STM32's ~27.85 pkt/s UART crystal via an `iq_rate_ema` fractional-hop sliding-window FFT with a 2-row elastic jitter buffer (`TARGET_Q = 2`) and a lock-free SPSC `shown_top` consumer (`waterfall_vblank_tick()` batched into `drm_commit()`).
  - Locks Speeds 1..6 to exact integer vblank divisors (`12 / 6 / 4 / 3 / 2 / 1` → **`5.02 / 10.03 / 15.05 / 20.06 / 30.09 / 60.19 fps`**), eliminating 2-2-2-3 pull-down microstutter (`wf_pll: exact=300/300 (100.0%) early=0 late=0`). Fixed sub-pixel VFO scroll-freeze by keying both producer and consumer on whole-pixel `slide_px != 0`.
- **60 Hz LVGL Refresh & Waterfall Speed 6 (`lv_conf.h`, `src/dsp.cpp`, `src/cfg/settings_manager.h`, `src/settings_window.cpp`, `src/cfg_socket.cpp`, `webserver/src/x6100_webserver/views/display.html`):**
  - Lowered `LV_DISP_DEF_REFR_PERIOD` from `33 ms` (30 Hz cap) to **`16 ms` (60 Hz)** to match the panel.
  - Added **Speed 6 (`60.19 fps` half-hop mode)** splitting each 512-sample RX baseband packet into two 50%-overlapping 256-sample hops through the 1024-pt FFT (plus `iq_off` in `feed()` so Close-Up IQ stays contiguous during half-hop), and lowered Speed 5's frame gate from `33 ms → 25 ms` for 1:1 STM32 packet cadence.
- **60 Hz NEON Digital Phosphor (DPO) Spectrum (`src/spectrum_view.c`, `cfg_spectrum_phosphor`, `Settings > Display > SPECTRUM > Digital phosphor`):**
  - L2-resident `800 × strip_h` hit-density buffer with 16-px/insn NEON exponential decay (`vqsubq_u8`/`vshrq_n_u8`, **~0.08 ms/frame**), VFO-tracking horizontal shift, and a 256-entry RGB565 heat-map LUT that automatically syncs to the active theme's `wf_palette` (falling back to classic indigo → cyan → gold → white-hot on default themes).
- **"What Changed?" (Diff) & "Color-by-Modulation" 60 Hz Waterfall (`src/waterfall_view.{c,h}`, `cfg_wf_view`):**
  - Continuous frequency-anchored per-bin baseline + temporal variance/duty tracker (**~25 µs/frame**) runs alongside normal rows so toggling `Normal → Diff → Mod` retroactively repaints the entire visible waterfall history instantaneously with zero warm-up.
  - **Diff Mode:** 2-frame periodogram speckle smoothing (`fast` EMA) + `[-4..+4.5 dB]` obsidian deadband so static noise floors and birdies vanish while new bursts pop cyan → lime → gold → white.
  - **Color-by-Modulation Mode:** L1-resident `6×32` RGB565 LUT (`NOISE` near-black, `CW` cyan, `DIGI` emerald, `SSB` gold, `AM` magenta, `CAR/RFI` red) with an opaque bottom-right legend pill.
- **L2-Resident 64-Line LVGL Draw Strips (`src/gui_main.c`):**
  - Replaced the 6.14 MB full-screen double buffer with dual 64-line (`204.8 KB`) aligned strips that remain resident inside the Allwinner R16's 512 KB shared L2 cache.

---

## 3. DSP, NEON & Baseband/Audio Performance

Commits: `4e4413ff`, `9f405d4a`, `bbb72179`, `d78a85d9`

- **Paced `/dev/ttyS1` Baseband Flow Reader (`src/hw/x6100/hw_x6100.c`):**
  - Replaced stock `aether_radio`'s byte-by-byte / ~24-byte `poll()+read()` loop (~4,800 syscalls/s) with a triple-buffered paced reader (`VMIN`/`VTIME` + bulk drain) waking once per 4,136-byte STM32 packet, plus `O_CLOEXEC` on `/dev/ttyS1` to prevent descriptor leaks across child spawns. Cut context switches by **~82%**.
- **ARM NEON DSP Vectorization (`src/dsp.cpp`, `src/dsp_math.h`):**
  - Vectorized `Panorama::push()` windowing & magnitude-squared (`vld2q_f32`/`vmulq_f32`/`vmlaq_f32`) with 64-byte aligned buffers and Q/I swap (`vrev64q_f32`).
  - Added 4-wide NEON **`dsp_pow_to_db_neon4()`** degree-5 Chebyshev polynomial across waterfall (1024 bins), spectrum (800 bins + attack/decay blend), and close-up (256 bins).
  - Converted `dsp_noise_floor()` to stack allocation, eliminating 30–60 heap allocations/s.
- **Direct `fftw3f` + Cached `/mnt/fftw_wisdom` (`src/CMakeLists.txt`, `src/dsp.cpp`):**
  - Replaced `liquid-dsp`'s `FFTW_ESTIMATE` wrapper with direct `fftwf_plan_dft_1d(..., FFTW_MEASURE)` and atomic `/mnt/fftw_wisdom` caching, engaging hand-tuned NEON codelets (`t2fv_{2,4,8}_neon`, `n1fv_128_neon`).
- **Deduplicated Shared Spectrum / Waterfall FFT (`src/dsp.cpp`):**
  - When spectrum and waterfall share the un-decimated baseband stream, downsamples the 1024-pt waterfall power spectrum directly into 800 spectrum bins instead of computing a redundant second 800-pt FFT every packet.
- **Zero-Fork Bluetooth HCI Ioctl & Native ALSA Mixer (`src/info_bar.c`, `src/audio.{c,h}`):**
  - Replaced the 7-process `popen("sh -c hciconfig/hcitool/pactl...")` pipeline running every 3 seconds with direct `AF_BLUETOOTH` HCI ioctls (`HCIGETDEVINFO`/`HCIGETCONNLIST`) and zero-fork `audio_bt_sink_count()` over the already-open PulseAudio context. Cut steady RX page faults from `1,321 /s` to **`0.0 /s` (−100%)**.
  - Replaced 9 sequential `system("amixer sset ...")` forks at startup with a single `libasound` `snd_mixer_open()`/`snd_mixer_close()` pass (`audio_mixer_setup()`), cutting warm GUI boot (`GUI start → first frame`) from `1.48–1.54 s` to **`1.18 s`** (`base→screen` `0.44–0.47 s → 0.22 s`).
- **Event-Driven PulseAudio Playback (`src/audio.{c,h}`):**
  - Replaced polling waits in `audio_play()` / `audio_play_wait()` with event-driven PulseAudio signaling.
- **4-Core Thread Topology & JS8/FT8 Offload (`src/radio.c`, `src/gui_main.c`, `src/waterfall_view.c`, `src/info_bar.c`, `src/ft8/worker.c`, `src/js8/rx_engine.{hpp,cpp}`):**
  - Pins Radio/DSP to **Core 0** (`nice -10`), LVGL/DRM GUI to **Core 1** (`nice -5`), and decoders / COMINT / status workers to **Cores 2–3**.
  - Added NEON `vld4q_f32` `log10f`-free FT8 spectrogram + persistent Core-3 LDPC helper pthread (`src/ft8/worker.c`).
  - Pinned JS8 RX worker to **Cores 2–3** and eliminated per-frame heap churn via reused `pcm_scratch_` (`src/js8/rx_engine.{hpp,cpp}`).

---

## 4. Turbo Deep FT8 / FT4 / FT2 6-Layer Decoder (Pass 8)

Commits: `5d69c2f7`, `b566dcb0`
Full mathematical walkthrough & reproduction guide: **[`docs/TURBO_DEEP_FT8.md`](docs/TURBO_DEEP_FT8.md)**
Files: `src/ft8/turbo_deep.{c,h}`, `src/ft8/worker.{c,h}`, `src/ft8/audio_worker.c`, `src/ft8/CMakeLists.txt`, `tools/ft8_deep_bench.c`

Runs **100% automatically** whenever FT8, FT4, or FT2 is open (zero configuration). Fast Pass-1 decodes still appear incrementally as transmissions finish; the deep 6-layer engine runs inside the slot's 1.08 s guard tail (FT8 block 87 / `13.92 s`, bounded by a strict monotonic `750 ms` pass budget + `180 ms` multi-slot slice) completing by `~14.85 s` with **zero TX delay**.

### The Six Layers
- **Layer 0 — Middleton Class-A / Cauchy Impulsive QRN Blanker + Per-Symbol Erasure Weighting (`td_qrn_blank_buffer()`):** Subsampled quickselect MAD scale estimator ($\hat{\sigma} = 1.4826 \cdot \text{median}|x|$); samples within $|x| \le 4.2\hat{\sigma}$ pass bit-exact untouched (0.000 dB AWGN distortion), while spikes above $4.2\hat{\sigma}$ are driven toward zero by a redescending Cauchy nonlinearity. Flanking guard bins ($m = -1, M$) normalize each symbol by $1/\hat{\sigma}_k$ so burst-corrupted symbols become soft erasures.
- **Layer 1 — 1-Shot Slot R2C FFT → 4096-pt Brick-Wall Complex Baseband + 4 LLR Modes:** Replaces `ft8_lib`'s 2-symbol Hann 8-bit `wf.mag` with a gain-invariant 1-symbol Tukey-0.1 spectrogram (auto-referenced to `wf.mag = 60`), a single `196,608`-pt `fftw3f` R2C FFT (~35 ms) + `4096`-pt brick-wall baseband IFFT (~80 µs/candidate, >60 dB adjacent-channel rejection), 2-stage coherent Costas $(\Delta f, \Delta t)$ refinement, and **4 LLR extractors**: Costas phase-unwrapped fully coherent, 2-symbol coherent CPM, 3-symbol coherent CPM, and 1-symbol noncoherent.
- **Layer 2 — O(1) Normalized/Damped Min-Sum BP + Bitpacked Linear-CRC-14 OSD-2:** Precomputed Tanner-graph indices (`~1.6 ms` vs `6.4 ms` `ft8_lib` `bp_decode`, outperforming it on noisy codewords) + trapping-set dither restarts + bitpacked GF(2) **Ordered Statistics Decoding (Order 0/1/2)** screening **all $\binom{91}{2} = 4,095$ MRIP flip pairs in ~12 µs** via linear CRC-14 XOR (`1.17 ms` total). Strictly gated by 14-bit CRC, read-only grammar check, out-of-sample non-MRIP parity z-score ($Z_{\text{non-MRIP}} \ge 4.2$), and 58-symbol matched-filter tone correlation ($Z_{\text{data}} \ge 4.2$).
- **Layer 3 — 3-Pass Legendre-QSB ($P_0\dots P_3$) Subtraction + Gauss-Seidel Cluster Refinement:** All-79-tone parabolic polish (<0.01 Hz, <1 ms), exact double-precision continuous-phase GFSK synthesis, 4-mode orthogonal Legendre complex QSB/drift projection with light ridge shrinkage, and Gauss-Seidel add-back/re-fit on overlapping clusters ($|\Delta f| < 65\text{ Hz}$).
- **Layer 4 — Blind Passband-Wide Stacked-Waterfall + Multi-Slot Coherent Baseband ("Super-FT8"):** Caches up to 4 clean post-subtraction residual waterfalls + slot R2C FFTs per parity (~7.7 MB RAM), performs Neyman-Pearson linear-power waterfall stacking across $K \in \{2, 3, 4\}$ same-parity slots (+3.0 / +4.8 / +6.0 dB Costas detection blindly across the full 3.2 kHz passband), and accumulates three pre-max sufficient statistics ($P_{\text{acc}}$, per-slot phase-aligned $R_{\text{acc}}$, and 2-symbol $E_{2,\text{acc}}$) gated by exact $\chi^2(2K)$ $Z_{\text{stack}} \ge 4.8$.

### Reliability & Alignment Fixes
- **Upstream `libft8.so:hashtable_add` Infinite-Loop Guard:** Speculative OSD-2 / LDPC grammar probes pass a read-only `ftx_callsign_hash_interface_t` (`save_hash = no-op`), preventing an infinite linear-probing hang in upstream `libft8.so` when the 256-entry open-addressing callsign hash table fills; real callsigns are committed only after passing all verification gates.
- **Upstream `worker.c` Last-Pass Candidate Fix:** Fixed a bug where freshly discovered `last`-pass candidates (`num_candidates == 0 && last == true`) were counted and dropped without decoding.
- **Auto Time Sync Alignment:** Subtracts `FTX_SYNC_DECODER_LAG * T_sym` (`0.192 s`) when registering Pass-1 decodes for subtraction and restores `+1.2 * T_sym` on deep-decode delivery so `time_sync.c` measures identical `DT`.

### Live X6100 Cortex-A7 Benchmarks (`tools/ft8_deep_bench.c` @ 11,025 Hz)

| Benchmark Suite | Stock `ft8_lib` | **Turbo Deep (`v0.3.16-turbo.2`)** | Gain |
|---|---:|---:|---:|
| **Single-Slot AWGN (50% threshold)** | −19.0 dB (0% @ −20 dB) | **−21.5 dB** (90% @ −20, 80% @ −21, 20% @ −22 dB; ~675 ms/slot) | **+2.5 dB** |
| **Crowded 12-Signal QSB Pileup (380 Hz)** | 15 / 60 (25%) | **29 / 60 (48%)** | **+93% decodes** |
| **+26 dB Lightning QRN (−17/−19/−21 dB)** | 0 / 30 (0%) | **23 / 30 (77%: 100% @ −17, 90% @ −19, 40% @ −21 dB)** | **+77 pts** |
| **Blind 4-Slot Super-FT8 (−24..−27 dB)** | 0% | **88% @ −24, 100% @ −25, 88% @ −26, 25% @ −27 dB** | **+7.5 dB reach** |
| **Zero-False-Decode Torture (40 noise/QRN slots)** | — | **0 false decodes** (all layers + OSD-2 + 4-slot ON) | **0.0% FPR** |

---

## 5. New Standalone RF / SIGINT / Visualization Apps (Pass 6)

Wired into `src/apps_menu.c`, `src/cfg/apps_list.{c,h}`, `src/params/params.h` (`ACTION_APP_SIGLAB = 131` through `ACTION_APP_GLOBE = 135`), `src/button_bar.cpp` (`(APP 1:7)`–`(APP 7:7)`), and `src/screen_main.c`. All five apps sit on APP grid Row 3 (`Signal Lab`, `HF Recon`, `RFI Hunter`, `Astro / Iono`) + Row 4 Col 1 (`3D Globe`) and incur **0% CPU overhead when closed** (single relaxed atomic check in `src/dsp.cpp`).

### 5.1 Signal Lab v3 — *"Pocket COMINT & RF Signal-Purity Lab"*
- **Commits:** `35d064be` → `80f3912a` → `e9235683` → `4398b19e` → `60fe8095` → `d9ca252c` → `e8378cdb` → `21464f42` → `0913a01e` → `12c9e206`
- **Guide & Screenshots:** [`docs/SIGNAL_LAB.md`](docs/SIGNAL_LAB.md), `docs/screenshots/siglab_v3_{comint,scf}.png`
- **Files:** `src/siglab_dsp.{c,h}`, `src/siglab_audio.c`, `src/siglab_classify.c`, `src/siglab_cnn.{c,h}`, `src/siglab_cnn_weights.h`, `src/siglab_comint.{c,h}`, `src/siglab_internal.h`, `src/dialog_siglab.{c,h}`, `tools/siglab_bench.c`, `tools/train_siglab_cnn.py`, `tools/siglab_cnn.bin`, `tools/cnn_golden.txt`
- **Capabilities:**
  - **18-Class Hybrid Physics + ARM NEON INT8 2D-STFT CNN AMC:** Identifies analog, amateur, maritime, utility, radar, and military HF waveforms (`Carrier`, `CW` w/ live WPM, `WWV/CHU`, `AM m+/m-`, `USB/LSB`, `NFM`, `WEFAX`, `RTTY`, `SITOR-B/NAVTEX/DSC`, `HF Packet 300`, `FT8`, `FT4`, `WSPR`, `JS8`, `JT65`, `Olivia/M-FSK`, `2G-ALE`, `BPSK/QPSK`, `STANAG 4285 / MIL-110A / HFDL`, `OFDM/FreeDV/VARA/DRM`, `FMCW/OTHR Radar`, `SMPS/RFI Comb`, `Impulsive/Arcing RFI`). Fuses higher-order cumulants (`|C20|`, `|C40|`, `C42`), symmetric-clock-masked `z¹/z²/z⁴` carrier recovery, and triple cyclic spectra with a **44 KB INT8 ARM NEON 7-stage Depthwise-Separable 2D-STFT CNN** (`14.23 ms`, hot-swappable `/mnt/siglab_cnn.bin` + compiled-in fallback, soft log-odds fusion respecting physics vetoes).
  - **Stage-2 Blind Demodulator & Bitstream ACF $R_b(L)$ (`siglab_comint.c`, Core 2/3 `SCHED_BATCH`):** Gardner timing loop + PSK/FSK slicer + normalized autocorrelation $R_b(L)$ (`L = 4..260`) separating `STANAG 4285` (256-sym) vs. `MIL-STD-188-110A` (48/40-sym) vs. `HFDL` (15/45/210-sym) vs. `2G-ALE` (24-bit) vs. `SITOR-B` (7/14-bit) vs. `Baudot` (7.5-bit).
  - **12-Emitter Wideband Signal Extractor + Valley-Stopped Narrowband Sub-Channelizer (`SubCh: ISOL`):** Tracks up to 12 persistent emissions across ±48 kHz; `SubCh: ISOL` walks outward from the peak stopping at `-15 dB` valleys (≤10.8 Hz bridge) to isolate a single 50 Hz FT8/RTTY station inside a crowded 2.7 kHz passband.
  - **15-Tap Blind CMA Multipath Equalizer (+14.8 dB gain) & 5 s Energy-Gated Burst Ring (`BURST HELD`):** Freezes fleeting ALE/ARQ/HFDL bursts for inspection and overlays equalized constellations on View 2.
  - **On-Demand 2D Cyclostationary FAM SCF Thermal Heatmap (`27.9–32 ms`) & 5 s IQ+JSON Capture:** Low-rate (`1–250 Hz`) and high-rate (`0.1–2.5 kHz`) `64×48` heatmaps + 1-tap save to `/mnt/siglab_captures/*.{cf32,json}`.
  - **RF & TX Purity Metrology:** ITU-R 99% OBW, −6/−26 dB shape factor, L/U ACPR splatter, FSK-guarded Two-Tone IMD3, carrier-mainlobe-excluded sideband symmetry, and `TX MON`.
  - **6 Views (`F1`) & Verified Benchmarks:** `RF+CYC`, `Purity`, `I/Q+Mod`, `Class`, `COMINT`, `Deep SCF` with context-aware dynamic F2/F3 labels. Measured on Cortex-A7: **3.51 ms/frame** Stage-1, **46/46 (100%)** synthetic @ 18/10 dB, **13/13 (100%)** torture suite, **5/5 (100%)** COMINT v3, **95.14%** Watterson HF INT8 validation, **21/24 (87.5%)** unseen SigIDWiki off-air clips (21/21 clean clips), **1.13 CPUs** live (72% idle).

### 5.2 HF Recon — *Autonomous HF Band-Survey & Persistent Waterfall Mod Tags*
- **Commits:** `cb0998f6`, `de7b474d`
- **Files:** `src/hfrecon.{c,h}`, `src/dialog_hfrecon.{c,h}`, `src/spot_marks.c`
- **Capabilities:**
  - Drives Signal Lab v3's full Physics + INT8 CNN + Stage-2 ACF + 12-emitter extractor across **5 survey scopes (`F2`)**: `±48k` (current span), `Active Band` (72 kHz tiling across the active amateur band), `SW Util` (`4.996–14.230 MHz` utility slices), `MW BC` (`540–1700 kHz`), and `Live Watch` patrol loop.
  - Skips calibrated birdies, tunes to passband-midpoint offset (avoiding zero-beat DC-blocker loss), pauses automatically on TX/ATU/manual VFO spin, accumulates across FT8 2.4 s slot gaps, and runs a **two-stage Wide → Auto-SubCh ISOL dwell** (~450 ms settle guard) so crowded watering holes resolve individual FT8/FT4/MFSK emitters cleanly.
  - **Persistent 128-Tag Store & Main Waterfall Mod Tags (`F4`):** Color-coded modulation labels (`FT8`, `FT4`, `MFSK`, `CW 22w`, `RTTY`, `STANAG`, `USB`, `AM`, `OTHR`, `RFI`) with confidence-priority merge survive dialog close and paint directly on the main waterfall via `spot_marks.c` with **magnetic slow-VFO snap**.
  - **1-Hold Signal Lab Handoff (`F3` Hold)** and timestamped **JSON + CSV SIGINT census export** to `/mnt/hfrecon/recon_*.{json,csv}` (fallback `/tmp/hfrecon/`).

### 5.3 RFI Hunter — *Submarine DEMON/Lofargram, Harmonic Comb & ITU-R APD*
- **Commit:** `4c8e3487`
- **Files:** `src/rfihunt_dsp.{c,h}`, `src/dialog_rfihunt.{c,h}`
- **Capabilities (3 Views: `DEMON`, `Comb`, `APD`):**
  - **DEMON & Lofargram:** Passive-sonar Demodulated Envelope Modulation on Noise (`0.67 Hz/bin`, `0–250 / 0–500 Hz`) + 64-row RGB sonar-phosphor Lofargram waterfall exposing AC mains/rectifier/SMPS modulation rates.
  - **Harmonic Comb Ruler:** MFK-draggable $f_0 + k\Delta f$ comb overlay across ±48 kHz with 1-click Auto-Comb lock for pinpointing switching power supplies, solar inverters, and ethernet harmonics.
  - **ITU-R SM.1753 APD:** Amplitude Probability Distribution on a Rayleigh-linearized grid with ITU-R P.372 $V_d$ impulsive ratio, arcing index, and **`0–100` Site Quietness Score**.

### 5.4 Astro / Iono — *Millihertz Ionospheric Dopplergram & Radio JOVE 20.1 MHz*
- **Commit:** `b8ae26e3`
- **Files:** `src/astro_dsp.{c,h}`, `src/dialog_astro.{c,h}`
- **Capabilities (3 Views: `Doppler`, `JOVE`, `Ephem`):**
  - **HamSCI-Style Ionospheric Dopplergram:** `0.084 Hz/bin` carrier tracker with ±5 mHz parabolic interpolation, apparent F2 vertical layer velocity ($v_z = -c\Delta f / (2 f_0)$), Doppler spread, Sudden Frequency Deviation (SFD) / solar flare SID detector, and 1-tap WWV/CHU presets (live on-air verified on WWV 10 MHz: `−0.36 Hz` → `+5.4 m/s` F2, SNR `+44 dB`).
  - **Radio JOVE 20.1 MHz Radiometer:** Trimmed-mean RFI-rejected continuum radiometer + 100 kHz dynamic spectrogram with baseline reset on target change.
  - **Offline Jupiter Ephemeris & Storm Map:** System III Central Meridian Longitude (CML III) × Io-Phase storm probability map with wrap-free +24h trajectory, next Io-A/B/C/D storm window countdown, and live Jupiter/Sun Alt/Az from radio QTH.

### 5.5 3D Tactical Globe HUD
- **Commit:** `175b70ce`
- **Files:** `src/globe_engine.{c,h}`, `src/dialog_globe.{c,h}`
- **Capabilities:**
  - **100% Offline, Pure-C Cortex-A7 3D Orthographic Earth (`28–32 fps`, `R:9.0–9.7 ms`, `0.89 CPUs`):** Pre-rasterizes `world_map.h` (97 Natural Earth rings) into a `720×360` land mask once on open, caches a per-zoom sphere-normal LUT + 512-entry `asin_lut` (zero `sqrtf()` per pixel) and pre-baked Fresnel-rim/starfield backdrop, and shades the interior in 2×2 blocks while keeping coastlines, 30° graticule, Equator, live golden solar terminator (`sun_subsolar()`) + grayline band, **elevated 3D great-circle skip arcs with true limb occlusion** (Short-Path / Long-Path toggle), animated RF packets, QTH F2 pulse halos, and decluttered callsign pins at 1:1 native resolution.
  - **Offline-First Live Layers:** GPS/QTH, 5-band NCDXF/IARU beacon schedule + live S-meter scoring (`beacons_sample()`), strategic HF reference stations (`WWV/WWVH/CHU/RWM/BPM/NMC`), offline SQLite QSO log DXCCs, and cached DX cluster spots.
  - **Controls & Shaders:** VFO spin with inertia, MFK target cycle, `F1` camera, `F2` layers, `F3` shader (`CYBER`, `NERV`, `WIRE` — auto-matches active `NERV`/`Night` system theme), `F4` zoom (hold = LP/SP), `F5` 1-tap QSY to target.

---

## 6. Turbo RX Tools on `(MFK 5:5)` & Control Socket API (Pass 7)

Commits: `ba9143e6`, `d78a85d9`
Files: `src/button_bar.cpp`, `src/cpu_power.{c,h}`, `src/ghostbuster.{c,h}`, `src/radio.{c,h}`, `src/waterfall_view.{c,h}`, `src/spot_marks.c`, `src/cfg_socket.cpp`, `src/cfg/cfg_api.{cpp,h}`, `src/cfg/settings_manager.h`

Added a dedicated 5th MFK page **`(MFK 5:5)`** for instant RF triage and power management:

| Button | Short Press | Long Press | Backing Implementation |
|---|---|---|---|
| **F2 · `WF View`** | Cycles `Normal → Diff → Mod` (instant retroactive history repaint) | Resets Diff baseline | `cfg_wf_view`, `src/waterfall_view.{c,h}` |
| **F3 · `Ghost Check`** | **1-Tap Ghostbuster:** ~300 ms hardware ATT probe classifying up to 16 peaks across ±48 kHz as `REAL`, `IMD2`, `IMD3`, `BIRDIE`, or `BIRDIE*` | Clears Ghostbuster waterfall tags | `src/ghostbuster.{c,h}`, `radio_set_att_temp()` in `src/radio.{c,h}`, top-priority tags + magnetic snap in `src/spot_marks.c` |
| **F4 · `Eco: Auto/Full`** | Toggles **Eco-Turbo** (`Auto` 648 MHz idle vs. `Full` 1008 MHz) | Displays live status (`ECO`/`TURBO`/`FULL`, MHz, cores, battery/ext pwr) | `src/cpu_power.{c,h}` |
| **F5 · `WF Base Reset`** | Resets Diff baseline & clears Ghostbuster tags | — | `waterfall_baseline_reset()` + `ghostbuster_clear()` |

- **Eco-Turbo Power Manager Details (`src/cpu_power.c`):** Pins `scaling_max_freq = 648000` (`648 MHz @ 0.980 V` tuned DTB / `1.04 V` stock) under the `performance` governor (zero governor sampling jitter) while keeping all 4 cores online in WFI idle (preventing kernel `stop_machine` RT stalls that trip PulseAudio's RT watchdog). X6100 skips the `iw dev wlan0 set power_save` spawn (`#ifdef BOARD_X6200` only, since `8723bu.ko` compiles power-saving out). Boosts to `1008 MHz` immediately on a background worker thread whenever any dialog/app opens, 3D waterfall or Speed 6 is active, TX/ATU/SWR runs, recorder/screen-rec/Ghostbuster is active, or any knob/key input arrives (`cpu_power_boost()`, 3.5 s idle cooldown), cleanly restoring full speed on exit.
- **Ghostbuster Details (`src/ghostbuster.c`, `src/radio.c`):** Uses direct `radio_set_att_temp()` (bypasses SQLite writes and S-meter compensation, auto-restores on completion, TX, retune, or timeout), self-calibrates effective ATT depth from the span, and paints color-coded top-priority tags (`REAL` green ~1× drop, `IMD2` orange ~2×, `IMD3` magenta ~3×, `BIRDIE`/`BIRDIE*` red ~0×) with anti-collision and magnetic slow-VFO snap.
- **JSON Control Socket (`/tmp/x6100_cfg.sock`, `src/cfg_socket.cpp`):** Added `disp_set` keys `wf_view`, `eco_turbo`, `spectrum_phosphor`, and `wf_speed` (`1..6`), plus direct RPC commands `ghost_check`, `ghost_clear`, `ghost_status`, `wf_base_reset`, and `eco_status`.

---

## 7. Tactical Theme Packs & Visuals

Commits: `563ac7d7`, `c6e04619`
Files: `themes/NERV/{theme.json,*.png}` (11 files), `themes/Night/{theme.json,*.png}` (11 files), `src/spectrum_view.c`, `src/dialog_globe.c`

- **`themes/NERV/` (Central Dogma / MAGI):** Full 140-token `theme.json` + 10 custom 9-slice PNGs (`background`, `strip`, `bar`, `panel`, `btn`, `btn_active`, `btn_off`, `btn_page`, `mark`, `mark_active`), leveraging `ops_room` HUD telemetry (hexagonal `SIGNAL` S-meter, 7-segment `EXTERNAL`/`INTERNAL` umbilical clock + `TO FULL`/`LIMIT` countdown, `rcond` ALL-CAPS chamfered keys), AT-Field hex backdrop, corner hazard chevrons, amber/crimson chrome, and a 10-stop magma-plasma waterfall/DPO palette. Auto-selects the `NERV` shader inside 3D Globe.
- **`themes/Night/` (Dark-Adaptation Night Vision):** Full 140-token `theme.json` + 10 custom 9-slice PNGs in pure obsidian + ruby/crimson across every label tier, band-plan bar, 9-slice surface, waterfall stop, and DPO spectrum — **zero blue or green glare** anywhere on screen. Also auto-selects the `NERV` 3D Globe shader.
- **Theme-Synced 60 Hz DPO Spectrum LUT (`src/spectrum_view.c`):** `phosphor_lut_sync()` derives its 256-entry RGB565 heat-map LUT directly from the active theme's `wf_palette` whenever `theme_shape.waterfall_n > 0` (blending panel background into palette over low hit counts and keying on both `bg` and palette signature so hot-swapping themes updates immediately).

---

## 8. Build System, PGO+LTO, CI & Tooling

Commits: `c451f47a`, `76fce734`, `31e77326`, `07531438`, `cdbae1da`, `3de8355f`, `e0eb4246`, `cc7d6993`, `19ab04c1`, `0be5aa13`, `4d5c2cd2`, `37cd6ffc`, `d78a85d9`, `30b26a7a`, `8d075498`

- **Compiler, LTO & Static Linking (`CMakeLists.txt`, `src/CMakeLists.txt`, `src/ft8/CMakeLists.txt`):**
  - Enabled `-O3 -mcpu=cortex-a7 -mtune=cortex-a7 -mfpu=neon-vfpv4 -mfloat-abi=hard -fno-math-errno -fno-trapping-math -fno-semantic-interposition`.
  - Added `option(TURBO_LTO ... ON)` with `-flto=auto -ffat-lto-objects` + `gcc-ar` / `gcc-ranlib` for static LTO archives (`TURBO_LTO=OFF` enables ~1.3 s incremental local dev builds).
  - Forced `BUILD_SHARED_LIBS OFF` for internal subprojects (`lvgl`, `lv_drivers`, etc.) enabling cross-TU LTO inlining across GUI ↔ LVGL ↔ DRM and producing a self-contained `/usr/sbin/x6100_gui` binary for atomic SSH hot-swaps.
  - Wired `pkg_check_modules(fftw3f ...)` (`HAVE_FFTW3F=1`) and `HAVE_TURBO_DEEP_FT8=1`.
- **Live Hardware Profile-Guided Optimization (`pgo/x6100-pgo.tar.gz`, `src/gui_main.c`):**
  - Added a `SIGUSR2` `__gcov_dump()` flush hook (`TURBO_PGO_GEN`) to capture live counters per workload without exiting.
  - Shipped **472 live `.gcda` profile files** captured on X6100 hardware (`37cd6ffc`) covering `v0.3.16`, 2D Speed 5 (`Normal`/`Diff`/`Mod` + Ghostbuster), Speed 6 + DPO spectrum, 3D + Close-Up, and all 5 Turbo standalone apps.
- **Fast CI Workflows:**
  - **`.github/workflows/build-gui-fast.yml`:** Cross-compiles `x6100_gui` in **~2.5 minutes** from the cached Buildroot SDK with `pgo_mode: none|generate|use`, `extra_cmake_args`, symbol dump (`x6100_gui.sym`), and `export_sdk` (for local NAS/workstation cross-build setups).
  - **`.github/workflows/build-kernel-fast.yml`:** Builds the patched Linux `6.1.82` Turbo `zImage` in **~6 minutes** from upstream `cdn.kernel.org` + pinned `AetherX6100Buildroot` patches and JLT4013A panel driver.
  - **`.github/workflows/main.yml`:** X6100-only default matrix on `turbo`, uploads standalone `x6100_gui` artifact, and builds/caches the relocatable Buildroot SDK (`build_sdk` toggle).
- **Bundle & Verification Tooling:**
  - **`tools/update/mkbundle.py`:** Filters out `.a` static archives stripped by Buildroot so update bundles package cleanly under `BUILD_SHARED_LIBS OFF`.
  - **`tools/ft8_deep_bench.c`:** Reproducible 5-suite Cortex-A7 FT8/FT4/FT2 physics & 40-slot zero-false-decode benchmark.
  - **`tools/siglab_bench.c`:** 46-case synthetic + 13-case torture + 5-case COMINT v3 Cortex-A7 regression suite.
  - **`tools/train_siglab_cnn.py`, `tools/siglab_cnn.bin`, `tools/cnn_golden.txt`:** PyTorch CUDA Watterson HF dataset generator, INT8 QAT trainer, `SLC3` v1 exporter, and PyTorch↔NEON parity vectors (`2.38e-6` max error).

---

## 9. Complete File Inventory & Chronological Pass-by-Pass Commit History

### Diff Summary (`v0.3.16..HEAD`)
- **Total files changed:** `116` (`67` added, `49` modified)
- **Line delta:** `+30,900` insertions, `−359` deletions
- **Commits:** `51` non-merge Turbo commits + `1` merge of upstream `v0.3.16` (`f235a0bf`)

### Added Files (67)

| Subsystem | Files |
|---|---|
| **CI & Build / PGO** | `.github/workflows/build-gui-fast.yml`, `.github/workflows/build-kernel-fast.yml`, `pgo/x6100-pgo.tar.gz` |
| **Documentation** | `TURBO.md`, `docs/SIGNAL_LAB.md`, `docs/TURBO_DEEP_FT8.md`, `docs/screenshots/siglab_v3_comint.png`, `docs/screenshots/siglab_v3_scf.png` |
| **Turbo Deep FT8** | `src/ft8/turbo_deep.c`, `src/ft8/turbo_deep.h`, `tools/ft8_deep_bench.c` |
| **Signal Lab v3** | `src/siglab_dsp.c`, `src/siglab_dsp.h`, `src/siglab_audio.c`, `src/siglab_classify.c`, `src/siglab_cnn.c`, `src/siglab_cnn.h`, `src/siglab_cnn_weights.h`, `src/siglab_comint.c`, `src/siglab_comint.h`, `src/siglab_internal.h`, `src/dialog_siglab.c`, `src/dialog_siglab.h`, `tools/siglab_bench.c`, `tools/train_siglab_cnn.py`, `tools/siglab_cnn.bin`, `tools/cnn_golden.txt` |
| **HF Recon** | `src/hfrecon.c`, `src/hfrecon.h`, `src/dialog_hfrecon.c`, `src/dialog_hfrecon.h` |
| **RFI Hunter** | `src/rfihunt_dsp.c`, `src/rfihunt_dsp.h`, `src/dialog_rfihunt.c`, `src/dialog_rfihunt.h` |
| **Astro / Iono** | `src/astro_dsp.c`, `src/astro_dsp.h`, `src/dialog_astro.c`, `src/dialog_astro.h` |
| **3D Tactical Globe** | `src/globe_engine.c`, `src/globe_engine.h`, `src/dialog_globe.c`, `src/dialog_globe.h` |
| **Ghostbuster** | `src/ghostbuster.c`, `src/ghostbuster.h` |
| **Tactical Theme Packs** | `themes/NERV/{theme.json,background.png,bar.png,btn.png,btn_active.png,btn_off.png,btn_page.png,mark.png,mark_active.png,panel.png,strip.png}` (11 files)<br>`themes/Night/{theme.json,background.png,bar.png,btn.png,btn_active.png,btn_off.png,btn_page.png,mark.png,mark_active.png,panel.png,strip.png}` (11 files) |

### Modified Files (49)

| Subsystem | Files |
|---|---|
| **Build, CI & Packaging** | `.github/workflows/main.yml`, `CMakeLists.txt`, `src/CMakeLists.txt`, `src/ft8/CMakeLists.txt`, `tools/update/mkbundle.py`, `lv_conf.h` |
| **Cold-Boot Init** | `rootfs/etc/init.d/S97tailscale`, `rootfs/etc/init.d/S98winlink`, `rootfs/usr/sbin/x6100-hostname` |
| **DRM, Display & Waterfall** | `lv_drivers/display/drm.c`, `lv_drivers/display/drm.h`, `src/waterfall_view.c`, `src/waterfall_view.h`, `src/spectrum_view.c`, `src/closeup_view.c`, `src/closeup_view.h`, `src/lcd_panel.c`, `src/lcd_panel.h`, `src/spot_marks.c`, `src/gui_main.c`, `src/gui_wake.c`, `src/gui_wake.h` |
| **DSP, Audio, Baseband & Power** | `src/dsp.cpp`, `src/dsp_math.h`, `src/hw/x6100/hw_x6100.c`, `src/audio.c`, `src/audio.h`, `src/info_bar.c`, `src/radio.c`, `src/radio.h`, `src/cpu_power.c`, `src/cpu_power.h` |
| **FT8 & JS8 Decoders** | `src/ft8/audio_worker.c`, `src/ft8/worker.c`, `src/ft8/worker.h`, `src/js8/rx_engine.cpp`, `src/js8/rx_engine.hpp` |
| **UI, Settings, Socket & Web** | `src/apps_menu.c`, `src/button_bar.cpp`, `src/screen_main.c`, `src/settings_window.cpp`, `src/cfg/apps_list.c`, `src/cfg/apps_list.h`, `src/cfg/cfg_api.cpp`, `src/cfg/cfg_api.h`, `src/cfg/settings_manager.h`, `src/cfg_socket.cpp`, `src/params/params.h`, `webserver/src/x6100_webserver/views/display.html` |

### Chronological Pass-by-Pass Commit List (`v0.3.16..HEAD`)

- **CI Foundation**
  - `c451f47a` — `ci: X6100-only default, standalone GUI artifact, and cached Buildroot SDK for fast builds`
  - `76fce734` — `ci: fix x6100-only matrix (no job-level matrix ref)`
- **Pass 1 — Syscalls, Cache Locality, NEON & Toolchain**
  - `4e4413ff` — `perf(pass1): paced ttyS1 flow, zero-fork HCI poll, RGB565 zero-copy DRM, L2 draw strips, NEON DSP, LTO + 4-core pinning`
  - `31e77326` — `build: use gcc-ar/gcc-ranlib + -ffat-lto-objects for static LTO archives`
- **Pass 2 — Native RGB565 Waterfall, Shared FFT & Dual-Core FT8**
  - `9f405d4a` — `perf(pass2): native RGB565 L2 waterfall ring, dedup spectrum FFT + NEON IQ swap, division-free NEON spectrum, dual-core FT8 LDPC`
- **Pass 3 — 3-Plane DE 1.0 Hardware `SRC_X` Waterfall Panning**
  - `e1e92416` — `perf(pass3): 3-plane DRM hardware SRC_X ring panning (3.2KB/row vs 448KB), division-free Q16.16 row_pixels, 1:1 packet rate on speed 5`
- **Pass 4 — 60 Hz LVGL, Speed 6 & Live Hardware PGO**
  - `07531438` — `perf(pass4): 60 Hz LVGL, Speed 6 (~56-60 fps half-hop 1-row/vblank waterfall), PGO SIGUSR2 capture + CI pipeline`
  - `cdbae1da` — `perf(pgo): add live X6100 hardware PGO profile (456 .gcda files)`
  - `3de8355f` — `ci(pgo): allow -Wno-coverage-mismatch for TURBO_PGO_GEN SIGUSR2 hook in gui_main.c`
  - `e0eb4246` — `docs: add TURBO.md engineering write-up; fix mkbundle.py skipping Buildroot-stripped static .a archives`
- **Pass 5 / 5b / 5c — Full Native RGB565, FFTW3F Wisdom, Native ALSA, Vblank PLL & 60 Hz DPO Spectrum**
  - `bbb72179` — `perf(pass5): native RGB565 spectrum/3D, NEON dsp_pow_to_db, fftw_wisdom, stack noise floor, native ALSA mixer, fix Speed 6 closeup IQ`
  - `56b9ad52` — `perf(vblank-pll): hardware vblank-locked fractional-hop 2D waterfall pacer (eliminates 2-2-3 judder) + fractional SRC_X probe`
  - `015f5b68` — `fix(vblank-pll): check whole-pixel slide_px != 0 instead of sub-pixel wfp_center != wf_center_freq so VFO tuning never stalls waterfall`
  - `f819d899` — `fix(vblank-pll): keep vblank_seq monotonic across first DRM flip IRQ (eliminates ~9s cold-start waterfall freeze)`
  - `b6b2efe2` — `docs(turbo): document Pass 5 (native RGB565 spectrum/3D, NEON dB, FFTW3F wisdom, native ALSA) & Pass 5b (vblank-locked PLL)`
  - `cc7d6993` — `perf(pgo): refresh live X6100 PGO profile (456 .gcda across Pass 5 RGB565 spectrum/3D + vblank PLL Speed 5/6)`
  - `d70ea600` — `feat(spectrum): 60 Hz NEON Digital Phosphor (DPO) intensity-graded persistence spectrum`
  - `924cd262` — `docs(turbo): document Pass 5c DPO spectrum and mark Mali-400 (lima) as dead path due to missing voltage regulator`
  - `19ab04c1` — `ci(fast-build): add export_sdk option to export cached Buildroot SDK bundle`
  - `0be5aa13` — `ci(fast-build): stage SDK export into runner.temp with compression-level 0`
  - `4d5c2cd2` — `build(cmake): add TURBO_LTO option (default ON) for fast local dev rebuilds`
- **Pass 6 — Standalone RF / SIGINT / Visualization Apps, Upstream `v0.3.16` Merge & Tactical Themes**
  - `35d064be` — `feat(siglab): Blind Modulation Fingerprinter & Signal-Purity Lab (RF+Cyclic+Purity+I/Q)`
  - `4c8e3487` — `feat(rfihunt): RFI Hunter - Submarine DEMON/Lofargram + Harmonic Comb + ITU-R APD`
  - `b8ae26e3` — `feat(astro): Astro / Iono - Millihertz Ionospheric Dopplergram & Radio JOVE 20.1 MHz`
  - `c2297c3f` — `docs(turbo): document Pass 6 standalone RF/science apps (Signal Lab, RFI Hunter, Astro/Iono)`
  - `80f3912a` — `Signal Lab v2: 18-class evidence-scored AMC engine, cumulants/z2/z4, dual cyclic, Class view & bench`
  - `e9235683` — `polish(siglab): thread-safe resets, passband noise floor, cursor-aware comb, AM/FM RF fallback, UI/QSY polish & torture bench`
  - `4398b19e` — `fix(siglab): prevent MW 10kHz broadcast raster & AM sidebands from false-triggering RFI comb; fix AM carrier symmetry & high-SNR ROI`
  - `60fe8095` — `tune(siglab): real SigIDWiki off-the-air calibration (CHU 1Hz, Kontayner OTHR, FreeDV OFDM, FT8/JT65/FT4)`
  - `d9ca252c` — `feat(siglab): WEFAX 2Hz |df/dt| scan-line comb & local-baseline 1200/1800/2400Hz serial-PSK probes (20/24 SigIDWiki)`
  - `e8378cdb` — `fix(siglab): veto super-Gaussian c42 > +0.6 on Serial PSK (120Hz arcing 10th harmonic)`
  - `a32c7809` — `docs(turbo): update Signal Lab v2 benchmarks & SigIDWiki real-air calibration results`
  - `21464f42` — `polish(siglab): pass #3 — symmetric baud-clock masking, quickselect -26% CPU, sideband ROI, CW/CWR QSY & 46/46 bench`
  - `8ea463be` — `docs(turbo): update Signal Lab v2 Pass #3 benchmarks (3.39 ms/frame, 46/46, 13/13, 21/24 SigIDWiki)`
  - `0913a01e` — `feat(siglab): Signal Lab v3 Pocket COMINT — 6 views, 2D-STFT INT8 NEON CNN, Stage-2 ACF, Blind CMA, 2D FAM SCF & Signal Extractor`
  - `b530fcc8` — `docs(turbo): document Signal Lab v3 Pocket COMINT architecture & live Cortex-A7 benchmarks`
  - `12c9e206` — `docs(siglab): add Signal Lab v3 Pocket COMINT guide & live X6100 screenshots`
  - `f235a0bf` — `Merge upstream v0.3.16 into turbo`
  - `cb0998f6` — `feat(hfrecon): Autonomous HF Recon band-survey, live waterfall mod tags & valley-stopped FT8 sub-channelizer`
  - `de7b474d` — `docs(turbo): document HF Recon, waterfall mod tags & FT8 sub-channelizer`
  - `175b70ce` — `feat(globe): 3D Tactical Globe HUD with live grayline, beacons, skip arcs & 3 shaders`
  - `563ac7d7` — `feat(theme): add NERV Central Dogma theme pack & auto-match 3D Globe shader`
  - `c6e04619` — `feat(theme): add Night crimson night-vision theme, theme-synced DPO spectrum & docs`
- **Pass 7 — Eco-Turbo, 1-Tap Ghostbuster, Diff/Mod Waterfall & 472-`.gcda` PGO (`v0.3.16-turbo.1`)**
  - `ba9143e6` — `feat(turbo): Eco-Turbo power manager, 1-tap Ghostbuster IMD/birdie verifier & Diff/Color-by-Mod waterfall`
  - `37cd6ffc` — `chore(pgo): recapture 472 .gcda files on live X6100 covering v0.3.16, Turbo apps, Diff/Mod WF & Ghostbuster`
  - `f794c214` — `docs(turbo): document Pass 7 (Eco-Turbo, Ghostbuster, Diff/Mod WF, 472-gcda PGO & v0.3.16-turbo.1)`
- **Pass 7b — Deep Silicon, Kernel `6.1.82` DMA/vDSO/Thermal, Undervolt & Cold-Boot**
  - `d78a85d9` — `perf(hw): event-driven PA playback, NEON FT8 spec, IRQ pinning, boot fast-paths & Turbo kernel CI`
  - `30b26a7a` — `ci(kernel): trigger build-kernel-fast on workflow path push`
  - `8d075498` — `fix(kernel): synchronous sun6i-dma start & RX FIFO drain wait for ttyS1 DMA`
  - `92c47a94` — `docs(turbo): document Pass 7b hardware/kernel DMA, vDSO, undervolt & boot wins`
- **Pass 8 — Turbo Deep FT8 / FT4 / FT2 6-Layer Decoder (`v0.3.16-turbo.2`)**
  - `5d69c2f7` — `feat(ft8): Turbo Deep FT8/FT4/FT2 — QRN blanker, coherent baseband, OSD-2, Legendre-QSB subtraction & 4-slot Super-FT8`
  - `b566dcb0` — `docs(ft8): add Turbo Deep FT8/FT4/FT2 architecture, math deep-dive & live Cortex-A7 benchmarks`
