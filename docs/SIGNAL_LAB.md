# Signal Lab v3 — *Pocket COMINT & RF Signal-Purity Lab*

**Two-stage blind modulation classification, bitstream framing forensics, blind multipath equalization, 2D cyclostationary analysis, and RF signal-purity metrology — running 100% standalone inside the Xiegu X6100 (`Allwinner R16` quad Cortex-A7 @ 1.008 GHz).**

No laptop, no cloud, no external SDR dongle. Signal Lab v3 runs with **0% CPU overhead when closed** and uses **28% of the 4-core SoC (72% idle)** while actively running all six views alongside the 30 fps hardware-vblank-locked waterfall.

---

## Live Radio Captures (`7.074 MHz USB-D`)

| View 4 — COMINT (Stage-2 ACF + 12-Emitter Extractor + Hybrid CNN) | View 5 — Deep SCF (Live 32 ms 2D FAM Heatmap + 5 s IQ Save) |
|---|---|
| ![Signal Lab v3 View 4 COMINT](screenshots/siglab_v3_comint.png) | ![Signal Lab v3 View 5 Deep SCF](screenshots/siglab_v3_scf.png) |

---

## Capabilities Overview

### 1. 18-Class Hybrid Physics + ARM NEON INT8 Deep-Learning AMC
Identifies analog, amateur, maritime, utility, radar, and military HF waveforms blind:
- **Analog & Utility:** `Unmod Carrier / Beacon`, `CW Morse (live WPM)`, `WWV / CHU Time Signal`, `AM (m+/m-)`, `USB / LSB Voice`, `NFM Voice`, `WEFAX (120 LPM)`
- **Digital & Military HF:** `RTTY 45.45/50`, `SITOR-B / NAVTEX / DSC`, `HF Packet 300 Bd`, `FT8`, `FT4`, `WSPR`, `JS8`, `JT65`, `Olivia / M-FSK`, `2G-ALE (8-FSK 125 Bd)`, `BPSK31/63/125`, `QPSK31/63`, `STANAG 4285 / MIL-STD-188-110A / HFDL`, `OFDM / FreeDV / VARA / DRM`
- **Radar & Interference:** `FMCW / OTHR Radar (e.g. 29B6 Kontayner)`, `SMPS / RFI Harmonic Comb`, `Impulsive / Arcing RFI`

Fuses physical higher-order cumulants (`|C20|`, `|C40|`, `C42`), symmetric-clock-masked `z¹/z²/z⁴` carrier recovery, and triple cyclostationary spectra with a **44 KB INT8 ARM NEON 7-stage Depthwise-Separable 2D-STFT CNN** (`14.2 ms` on Cortex-A7; gated to `rfobw <= 3.6 kHz` so hybrid fusion boosts narrow/medium modes without distorting wideband AM/NFM).

### 2. Stage-2 Blind Demodulation & Bitstream Autocorrelation $R_b(L)$
Runs on a dedicated low-priority Core 2/3 `SCHED_BATCH` worker pthread (`src/siglab_comint.c`):
- Locks a blind Gardner timing-error loop + differential-phase (PSK) or full-rate instantaneous-frequency (FSK) symbol slicer onto the active burst buffer.
- Computes normalized bitstream autocorrelation $R_b(L)$ across lags `L = 4..260` to separate waveforms that share identical baud rates and bandwidths:
  - **2400 Bd:** `STANAG 4285 (256-sym frame)` vs. `MIL-STD-188-110A (48/40-sym mini-probe)`
  - **1800 Bd:** `HFDL (15/45/210-sym probe)`
  - **125 Bd:** `2G-ALE (24-bit Golay)`
  - **100 Bd:** `SITOR-B / NAVTEX (7/14-bit FEC)`
  - **45.45 / 50 Bd:** `RTTY Baudot (7.5-bit)`
  - **Unknown repeating frames:** `Frame L=<lag> (r=<corr>)`

### 3. 12-Emitter Wideband Signal Extractor + Narrowband Sub-Channelizer
- Tracks up to **12 persistent emissions across ±48 kHz** (offset, bandwidth, SNR, burst count, quick RF tag) with live green/orange brackets on View 0 and a live table on View 4.
- **`SubCh: ISOL`** locks the continuous Hilbert NCO and sharp Butterworth LPF tightly (`±260 Hz`) onto the strongest local peak inside a crowded 2.8 kHz passband (e.g., carving a single FT8 or RTTY station out of a packed band without touching the VFO).

### 4. 15-Tap Blind CMA Multipath Equalizer & 5 s Energy-Gated Burst Hold
- Runs a 2-pass 15-tap complex Constant-Modulus Algorithm equalizer on Core 2/3 (+14.8 dB measured gain on 2-path HF multipath), toggleable directly onto the View 2 constellation (`CMA EQ`).
- Buffers 5 seconds of continuous complex analytic baseband in a lock-free 65,536-sample SPSC ring with an energy burst gate; automatically freezes completed bursts (`BURST HELD`) so fleeting ALE/ARQ/HFDL transmissions remain inspectable.

### 5. On-Demand 2D Cyclostationary SCF (`FAM`) Heatmap & 1-Tap IQ Capture
- Computes a true 2D Spectral Correlation Function $|S_x^\alpha(f)|$ thermal heatmap (`64 × 48` `f × α`) in **~28–32 ms** on Core 2/3 in two cyclic bands: **Low-Rate (`1–250 Hz`)** and **High-Rate (`0.1–2.5 kHz`)**.
- **Save IQ 5s** writes the latest 5 seconds of complex baseband (`11.025 kHz` interleaved float32 `.cf32`) alongside a full telemetry `.json` sidecar to `/mnt/siglab_captures/`.

### 6. RF & TX Signal-Purity Metrology
- Real-time **ITU-R 99% OBW**, **−6 / −26 dB bandwidth & shape factor**, **Lower / Upper ACPR splatter**, **FSK-guarded Two-Tone IMD3**, **AM `m+` / `m-` modulation depth**, **carrier-anchored sideband symmetry**, and live **TX MON** monitoring.

---

## Six Views & Front-Panel Controls

Open from **`APP` → `Signal Lab`** (Row 3, Col 1). Exit with **`GEN`**.

| View (`F1` cycles) | Display Contents | `F2` (Short / Long) | `F3` (Short / Long) |
|---|---|---|---|
| **0 · `RF+CYC`** | ±48 kHz RF spectrum + peak-hold + Signal Extractor brackets + comb ticks; Dual `0.34 Hz/bin` Env & `\|df/dt\|` Cyclic FFT | `Snap Peak` / Toggle `SubCh` | `QSY Cursor` / Toggle `CMA` |
| **1 · `Purity`** | `2.69 Hz/bin` Passband FFT + IMD3 markers; Sideband Symmetry gauge + OBW / Shape Factor bar | `Snap Peak` / Toggle `SubCh` | `QSY Cursor` / Toggle `CMA` |
| **2 · `I/Q+Mod`** | Baseband Constellation (Raw cyan or **CMA EQ** gold + EVM %) + Inst-Freq & Envelope traces | `Snap Peak` / Toggle `SubCh` | `QSY Cursor` / Toggle `CMA` |
| **3 · `Class`** | Top-4 fused probability bars + 64-bin Inst-Freq PDF + Cumulant / `z²/z⁴` / OFDM CP / CNN Forensics | `Snap Peak` / Toggle `SubCh` | `QSY Cursor` / Toggle `CMA` |
| **4 · `COMINT`** | Stage-2 Bitstream ACF $R_b(L)$ plot + 12-Emitter Extractor table + Hybrid Physics/CNN/CMA/Burst/SubCh card | **`SubCh: Wide / ISOL`** | **`CMA EQ: Raw / ON`** |
| **5 · `Deep SCF`** | 2D Cyclostationary FAM Thermal Heatmap (`f × α`) with peak crosshair + Burst/Capture bar | **Low-Rate Scan (`1–250 Hz`)** / **High-Rate Scan (`0.1–2.5 kHz`)** | **`Save IQ 5s`** (`.cf32` + `.json`) |

- **`F4 (ROI)`:** Cycles `Auto` / `1k` / `3k` / `6k` / `12k` / `24k`
- **`F5 (Hold)`:** Short press freezes (`HOLD`, 0% redraw); long press clears RF peak-hold
- **`MFK` knob:** Moves the RF analysis cursor (`±100 Hz` in `1k` ROI, `±250 Hz` otherwise); pressing MFK snaps to the next peak
- **Main VFO knob:** Tunes the radio live; `QSY Cursor` lands the snapped peak at the active passband center in `LSB/USB/DIG/CW/CW-R` (zero-beat in `AM/FM`)

---

## Retraining & Hot-Swapping the 2D-STFT CNN

The compiled-in weights live in `src/siglab_cnn_weights.h` (`44,184` bytes, `SLC3` v1 format). At runtime, Signal Lab checks **`/mnt/siglab_cnn.bin`** first — so you can retrain and hot-swap a custom model onto the SD card without recompiling `x6100_gui`:

```bash
# Train 7-stage Depthwise-Separable 2D-STFT CNN with Watterson HF multipath + INT8 QAT
python tools/train_siglab_cnn.py

# Hot-swap weights onto the X6100 (no recompile needed!)
scp tools/siglab_cnn.bin root@<radio-ip>:/mnt/siglab_cnn.bin
```

Captured off-air clips from View 5 (`F3: Save IQ 5s`) land in `/mnt/siglab_captures/siglab_YYYYMMDD_HHMMSS_<freq>kHz.{cf32,json}` and use the exact `11.025 kHz` complex baseband format expected by `siglab_cnn_build_stft()`.

---

## Verified Hardware & Accuracy Benchmarks

Measured natively on **X6100 Cortex-A7 silicon** (`tools/siglab_bench`) and on **24 unseen real off-the-air SigIDWiki HF recordings**:

| Benchmark | Result |
|---|---|
| **Stage-1 Real-Time DSP (`siglab_bench`)** | **3.51 ms/frame** (9.7% of 36 ms budget; 0% when closed) |
| **INT8 ARM NEON 2D-STFT CNN (`64×64` STFT + Infer)** | **14.23 ms** (44 KB weights, L2-resident, `2.38e-6` PyTorch↔NEON parity) |
| **On-Demand 2D FAM SCF Deep Scan** | **27.9 ms** bench / **32 ms** live on-air |
| **Whole-Radio Live Load (6-view COMINT + 30 fps WF)** | **1.13 CPUs** (28% of 4-core SoC, **72% idle**) |
| **Synthetic 23×2 Confusion Matrix (18 & 10 dB SNR)** | **46/46 (100.0%)** |
| **Real-World Filter / QRM / Raster Torture Suite** | **13/13 (100.0%)** |
| **Pocket COMINT v3 Suite (CNN, STANAG/MIL-110A, CMA, Burst, 2D SCF)** | **5/5 (100.0%)** |
| **Watterson HF Multipath / QSB CNN Validation (6,300 tiles)** | **95.14% INT8** (0.0% quantization drop; 91.4% @ −5..+5 dB) |
| **Unseen SigIDWiki Off-The-Air HF Corpus (24 clips)** | **21/24 (87.5%)** *(21/21 clean clips; 3 recording artifacts)* |

---

## Source Layout

| File | Role |
|---|---|
| `src/siglab_dsp.h` / `src/siglab_dsp.c` | 100 kHz IQ & RF spectrum purity, 12-emitter Wideband Signal Extractor, report bridge |
| `src/siglab_audio.c` | Continuous 11.025 kHz Hilbert analytic engine, triple cyclic FFTs, `z¹/z²/z⁴`, `SubCh: ISOL` |
| `src/siglab_classify.c` | 18-class evidence-scored AMC, hybrid CNN fusion, Stage-2 protocol refinement |
| `src/siglab_comint.h` / `src/siglab_comint.c` | Core 2/3 worker: 5 s Burst Ring, 15-tap Blind CMA, Stage-2 Gardner/ACF, 2D FAM SCF, IQ saver |
| `src/siglab_cnn.h` / `src/siglab_cnn.c` | Pure-C + ARM NEON INT8 2D-STFT CNN inference & `64×64` dual-scale STFT builder |
| `src/siglab_cnn_weights.h` / `tools/siglab_cnn.bin` | Compiled-in & hot-swappable 44 KB INT8 weights (`SLC3` v1) |
| `src/dialog_siglab.c` | 6-view LVGL 800×480 UI & context-aware F1–F5 soft-keys |
| `tools/siglab_bench.c` | Offline/on-radio 46-case synthetic + 13-case torture + 5-case COMINT v3 benchmark |
| `tools/train_siglab_cnn.py` | PyTorch CUDA Watterson HF dataset generator, INT8 QAT trainer & `SLC3` exporter |
