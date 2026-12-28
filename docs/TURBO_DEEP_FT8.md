# Turbo Deep FT8 / FT4 / FT2 — Six-Layer Weak-Signal & Pileup Decoder

**Six-layer information-theoretic FT8/FT4/FT2 receiver running 100% automatically inside the Xiegu X6100 (`Allwinner R16` quad Cortex-A7 @ 1.008 GHz) — pushing unmodified FT8 down to −27 dB (approaching WSPR sensitivity) with zero false decodes and zero TX delay.**

> **Zero configuration required:** Turbo Deep runs automatically whenever the FT8, FT4, or FT2 app is open. Fast Pass-1 decodes appear incrementally as transmissions end, and the deep multi-pass + multi-slot engine runs automatically inside the slot's 1.08 s guard tail (`13.92 s → 14.85 s` on FT8) before the next slot begins.

---

## Live X6100 Hardware Benchmark Results (`tools/ft8_deep_bench.c` @ 11,025 Hz)

All measurements were executed **natively on the Xiegu X6100 Cortex-A7 @ 1.008 GHz** at the live radio audio rate (`11,025 Hz`) using exact WSJT-X 2500 Hz noise-bandwidth SNR calibration ($A = \sigma\sqrt{(10000/F_s)\cdot 10^{\text{SNR}/10}}$).

### 1. Single-Slot AWGN Sensitivity Curve (10 trials/dB, ~675 ms/slot single-core)

| SNR (2500 Hz BW) | Stock `ft8_lib` | +Baseband / Coherent LLRs | **+Damped-BP + Linear-CRC OSD-2** |
|---:|---:|---:|---:|
| −17 dB | 9/10 (90%) | 10/10 (100%) | **10/10 (100%)** |
| −18 dB | 9/10 (90%) | 10/10 (100%) | **10/10 (100%)** |
| −19 dB | 5/10 (50%) | 10/10 (100%) | **10/10 (100%)** |
| −20 dB | **0/10 (0%)** | 8/10 (80%) | **9/10 (90%)** |
| −21 dB | **0/10 (0%)** | 6/10 (60%) | **8/10 (80%)** |
| −22 dB | **0/10 (0%)** | 1/10 (10%) | **2/10 (20%)** |

- **Single-slot 50% threshold:** **−19.0 dB → −21.5 dB (+2.5 dB)** over stock `ft8_lib`.

### 2. Crowded Overlapping Pileup + HF QSB Fading
*12 signals packed into a 380 Hz window (+6 dB down to −22 dB, colliding pairs 9–24 Hz apart, 20–55% slow QSB fading, 5 trials = 60 total signals):*

| Decoder | Decodes | Rate | Gain |
|---|---:|---:|---:|
| Stock `ft8_lib` (1-pass) | 15 / 60 | 25% | baseline |
| Turbo Deep (1-pass, no subtraction) | 15 / 60 | 25% | +0% |
| **Turbo Deep (3-pass Legendre-QSB + Gauss-Seidel)** | **29 / 60** | **48%** | **+93% more decodes** |

### 3. Heavy-Tail Impulsive QRN (Middleton Class-A +26 dB Lightning Bursts)
*Realistic summer 40m/80m static crashes (+26 dB bursty impulses, ~1.2% sample duty cycle, 10 trials/dB):*

| SNR + QRN | Stock `ft8_lib` | Deep w/o Blanker | **Deep + Cauchy QRN Blanker** |
|---:|---:|---:|---:|
| −17 dB + QRN | 0 / 10 (0%) | 0 / 10 (0%) | **10 / 10 (100%)** |
| −19 dB + QRN | 0 / 10 (0%) | 0 / 10 (0%) | **9 / 10 (90%)** |
| −21 dB + QRN | 0 / 10 (0%) | 0 / 10 (0%) | **4 / 10 (40%)** |
| **Total** | **0 / 30 (0%)** | **0 / 30 (0%)** | **23 / 30 (77%)** |

### 4. Blind Passband-Wide Multi-Slot Stacking ("Super-FT8", −24 to −27 dB)
*Repeating weak DX station (`CQ JA1ABC PM95`) buried in full 3.2 kHz passband alongside stronger band traffic — zero manual frequency lock, 8 trials/dB:*

| Single-Slot SNR | Slot 1 | ≤ 2 Slots (+3.0 dB) | ≤ 3 Slots (+4.8 dB) | **≤ 4 Slots (+6.0 dB)** |
|---:|---:|---:|---:|---:|
| −24 dB | 0/8 | 3/8 (38%) | 7/8 (88%) | **7/8 (88%)** |
| −25 dB | 0/8 | 1/8 (13%) | 7/8 (88%) | **8/8 (100%)** |
| −26 dB | 0/8 | 0/8 (0%) | 2/8 (25%) | **7/8 (88%)** |
| −27 dB | 0/8 | 0/8 (0%) | 0/8 (0%) | **2/8 (25%)** |

- **Total reach below stock `ft8_lib`'s −19.0 dB floor: +7.5 dB** — decoding unmodified FT8 down to −27 dB blindly across the whole passband.

### 5. Zero-False-Decode Torture Test
- **40 consecutive pure-noise slots** (25 Gaussian AWGN + 15 +28 dB impulsive QRN) with **every layer + OSD-2 + 4-slot Super-FT8 stacking active**: **`0` false decodes**.

---

## Architecture & Pipeline

```
Live 11.025 kHz RX Audio (15 s FT8 / 7.5 s FT4 / 3.75 s FT2)
   │
   ├──► Fast Incremental Pass 1 (ft8_lib + NEON wf + Core-3 LDPC) ──► Instant UI decodes
   │         └─► registers decoded (msg, f, t - 1.2*T_sym) ────────────────────┐
   │                                                                           ▼
   └──► Raw float32 slot buffer (~656 KB) ──────────────────────────► Turbo Deep Engine
             │                                                       (triggered at t=13.92s)
             ▼
     ┌─────────────────────────────────────────────────────────────────────────┐
     │ PASS LOOP (Passes 1 → 2 → 3, bounded by 750 ms monotonic budget)        │
     │                                                                         │
     │  [Layer 0] Middleton Class-A Cauchy Blanker (4.2*MAD) -> clean_buf      │
     │      │                                                                  │
     │  [Layer 1] 1-Symbol Tukey-0.1 Spectrogram (passband-trimmed, auto-ref)  │
     │      │     + 1-Shot Slot R2C FFT (196,608-pt, ~35 ms)                   │
     │      ▼                                                                  │
     │  For each Costas candidate (sorted by score):                           │
     │      ├─► 4096-pt Brick-Wall Complex Baseband IFFT (~80 µs)              │
     │      ├─► 2-Stage Coherent Costas (df, dt) Polish (Costas windows only)  │
     │      ├─► Unwindowed Rectangular Matched Filter Z[79][8] + Guard Bins    │
     │      ├─► Per-Symbol Noise-Variance Erasure Weighting (1 / sigma_k)      │
     │      ├─► 4 LLR Modes: Costas-Coherent | 2-Sym Coh | 1-Sym | 3-Sym Coh   │
     │      ▼                                                                  │
     │  [Layer 2] LDPC + Coding-Theory Ladder                                  │
     │      ├─► O(1) Normalized/Damped Min-Sum BP (25 iter, ~1.2 ms)           │
     │      ├─► Sum-Product tanh BP + Dithered Trapping-Set Restarts           │
     │      └─► Bitpacked GF(2) OSD-0/1/2 (Linear CRC-14 XOR, ~1.17 ms)        │
     │            └─► Gate: CRC-14 + RO Grammar + Z_non_MRIP >= 4.2 + Z_data   │
     │      │                                                                  │
     │  [Layer 3] Legendre-QSB (P0..P3) Subtraction + Gauss-Seidel Refit       │
     │      └─► All-79-tone parabolic polish -> synth GFSK -> subtract res_buf │
     └─────────────────────────────────────────────────────────────────────────┘
             │
             ▼ (clean post-subtraction residual wf.mag + slot R2C FFT cached in ring[parity][4])
     ┌─────────────────────────────────────────────────────────────────────────┐
     │ [Layer 4] Blind Passband-Wide Stacked-Waterfall + Coherent Super-FT8    │
     │   ├─► Neyman-Pearson Linear-Power Waterfall Stack (256-entry LUT, K=2..4│
     │   ├─► Joint K-Slot Costas Refinement on Cached Slot FFTs                │
     │   ├─► Pre-Max Sufficient Stats: P_acc[k][m], R_acc[k][m], E2_acc[p][64] │
     │   └─► Min-Sum BP + OSD-2 gated by exact Chi^2(2K) Z_stack >= 4.8        │
     └─────────────────────────────────────────────────────────────────────────┘
             │
             ▼
     Dedup + commit real callsigns to hashtable + deliver (+1.2*T_sym lag alignment)
```

---

## Deep Dive: How Each Mathematical Layer Works

### Layer 0 — Heavy-Tail QRN Whitening & Per-Symbol Erasure Weighting
Conventional FT8 decoders assume Gaussian ($\ell_2$) noise. On real HF bands (especially 40m/80m in summer), lightning crashes and switching power supplies produce **heavy-tailed Middleton Class-A / $\alpha$-stable noise**: a single 5 ms `+30 dB` spike injects wideband energy across all bins of an FFT symbol and corrupts the bit LLR scale for the entire 174-bit codeword.

`td_qrn_blank_buffer()` (also exported as a standalone reusable helper for JS8, JTTY, Olivia, and PSK) handles this in two stages:
1. **Time-domain redescending Cauchy blanker:** Per symbol block, estimates the robust noise scale $\hat{\sigma} = 1.4826 \cdot \text{median}(|x|)$ via subsampled quickselect. Samples within $|x| \le 4.2\hat{\sigma}$ pass **100% bit-exact untouched** ($P(|x| > 4.2\sigma) = 2.7 \times 10^{-5}$ in Gaussian noise → **0.000 dB AWGN distortion**). Samples exceeding $T = 4.2\hat{\sigma}$ are attenuated by the redescending Cauchy weight:
   $$y = \frac{x}{1 + \left(\frac{|x| - T}{\hat{\sigma}}\right)^2}$$
   Unlike a hard clipper (which leaves $+4.2\sigma$ of wideband noise energy in place), a redescending blanker drives massive `+30 dB` lightning spikes straight toward zero — the locally optimum nonlinearity for impulsive channels.
2. **Frequency-domain per-symbol soft erasure:** For every symbol $k$, `extract_symbol_matrix()` measures two flanking off-signal guard bins ($m = -1$ and $m = M$) alongside the $M$ signal tones, computes the robust median off-tone noise power $\hat{\sigma}_k^2$, and weights symbol $k$'s matched-filter outputs by $1/\hat{\sigma}_k$. Any symbol still blasted by a wide burst automatically becomes a soft erasure (LLR $\to 0$) rather than injecting high-confidence bit errors into LDPC.

---

### Layer 1 — Brick-Wall Complex Baseband & 4-Mode Coherent GFSK LLRs
Stock `ft8_lib` builds a 2-symbol-wide Hann-windowed spectrogram (`2 * block_size` samples = 0.32 s) quantized to 8-bit `uint8_t` (0.5 dB steps). That costs ~1.4 dB in windowing/ISI loss, ~0.5 dB in quantization noise, and throws carrier phase completely away.

Turbo Deep fixes all three:
1. **Gain-invariant 1-symbol Tukey-0.1 spectrogram:** For candidate discovery (`rebuild_spectrogram`), each 1-symbol slice (`block_size`) is gently tapered (Tukey $\alpha = 0.12$, 99.6% matched-filter efficiency), zero-padded to $2 \times \text{block\_size}$ for `freq_osr = 2`, trimmed strictly to `[filter_low_hz, filter_high_hz]`, and auto-referenced from the slot RMS so the noise floor always lands at `wf.mag = 60` (immune to any AGC/input gain from $10^{-6}$ to $10^{+6}$).
2. **1-shot slot R2C FFT → 4096-pt brick-wall baseband downsample:** Once per pass, `compute_slot_fft()` computes a single `196,608`-pt ($3 \cdot 2^{16}$) `fftw3f` R2C FFT (~35 ms on Cortex-A7). Extracting any candidate's alias-free complex baseband (`fs_bb = 229.69 Hz` at 11,025 Hz, ~5× oversampled) takes only copying the `[-2.5 Δf .. +(M+1.5) Δf]` spectral slice with a 1-tone cosine taper (crushing strong adjacent stations >60 dB!) and running a single `4096`-pt power-of-2 IFFT (**~80 µs/candidate**).
3. **Zero-phase-slip GFSK continuous-phase geometry:** Because FT8 and FT4 both have modulation index $h = \Delta f \cdot T_{\text{sym}} = 1.0$, centering the baseband at tone 0 ($f_0$) causes every tone $m \in \{0\dots M-1\}$ to advance phase by $2\pi m \Delta f T_{\text{sym}} = 2\pi m \equiv 0 \pmod{2\pi}$ per symbol. Thus the exact rectangular matched-filter outputs $Z[k][m]$ share a **single continuous carrier phase across all 79 (or 105) symbols**!
4. **Four complementary LLR extractors** computed from the exact same `Z[k][m]` matrix:
   - **Costas Phase-Unwrapped Fully Coherent (`llr_mode_costas_coh`):** Estimates the complex channel phasor $\hat{h}_g$ at each of the 3 (FT8) or 4 (FT4) Costas blocks, unwraps phase across blocks (tracking residual $\delta f$ and slow Doppler drift), slerps phase across the data symbols, and projects $\text{Re}(Z[k][m] \cdot \hat{h}(k)^*) / \hat{\sigma}_k$. Recovers **~2.5 dB** over noncoherent 1-symbol demodulation on AWGN/slow-fading paths.
   - **2-Symbol Coherent CPM (`llr_mode_2sym_coh`):** Evaluates $|Z[k_0][t_0] + Z[k_1][t_1]|^2$ over all $M^2 = 64$ adjacent tone pairs (`sqrtf` hoisted outside the inner loop to just the 6 max values). Resilient to moderate HF Doppler spread where full-slot phase coherence breaks down.
   - **3-Symbol Coherent CPM (`llr_mode_3sym_coh`):** Same coherent block metric over $M^3 = 512$ tone triples on genuine sync near-misses.
   - **1-Symbol Noncoherent (`llr_mode_1sym`):** Fallback for severe polar/NVIS flutter (>3 Hz Doppler spread).

---

### Layer 2 — O(1) Damped Min-Sum BP & Linear-CRC-14 Bitpacked OSD-2
FT8 uses a short $(174, 91)$ LDPC code (`91` info+CRC bits, `83` parity checks). Under standard sum-product BP (`ft8_lib`'s `bp_decode`), weak signals stall on short oscillating **trapping sets**, and calling `tanhf`/`atanhf` 80,000 times per decode takes ~6.4 ms on Cortex-A7.

1. **O(1)-indexed Normalized/Damped Min-Sum BP (`td_damped_minsum_bp`):** Precomputes the bipartite Tanner-graph edge indices (`nm_to_j[83][7]`, `mn_to_k[174][3]`) once at init and updates check/variable nodes with pure float min/max + damping (`alpha = 0.76`, `damp = 0.35`). On live ARM hardware this runs **4× faster (~1.6 ms vs 6.4 ms)** and actually **beats `bp_decode` slightly** on noisy codewords. For genuine sync near-misses, the ladder also tries exact sum-product BP + deeper damped min-sum + deterministic low-reliability dither restarts to shake oscillating trapping sets.
2. **Bitpacked GF(2) Ordered Statistics Decoding — Order 2 (`td_osd2_decode`):**
   - Sorts all 174 bits by descending reliability $|\text{LLR}[i]|$, permutes the $91 \times 174$ systematic generator matrix `G_sys[91][3]` (bitpacked in three `uint64_t`s per row!), and runs GF(2) Gauss-Jordan elimination to obtain the **91 Most Reliable Independent Positions (MRIP)** in systematic form $[I_{91} \mid P_{91 \times 83}]$ (~40 µs on Cortex-A7).
   - **The Linear-CRC-14 Screening Trick (~1,000× faster Order-2 search):** FT8's 14-bit CRC (`0x2757`, init 0, final XOR 0) is **linear over GF(2)**: $\text{CRC}(a \oplus b) = \text{CRC}(a) \oplus \text{CRC}(b)$. By precomputing the 14-bit CRC residual `row_crc[r]` for each of the 91 rows of $M$ once, testing whether *any* Order-2 flip pair $(i, j)$ satisfies the 14-bit CRC reduces to a **single 16-bit XOR**:
     ```c
     if ((crc0 ^ row_crc[i]) == row_crc[j]) { /* only 1 in 16,384 hits reaches unpack! */ }
     ```
     That lets Turbo Deep search **all $\binom{91}{2} = 4,095$ Order-2 pairs across every single MRIP bit in ~12 microseconds** (total OSD-2 runtime including elimination: **1.17 ms** on Cortex-A7 — 5.5× faster than a single `bp_decode` call, while boosting decoding at `sig = 1.2` from **50% → 78%**!).
3. **Why In-Sample LLR Checks Fail on OSD-2 — and the Out-of-Sample $Z_{\text{non-MRIP}}$ Gate:**
   - Testing 4,187 codewords against a 14-bit CRC ($2^{-14}$) produces a random CRC collision on ~22% of pure-noise candidates!
   - Crucially, measuring LLR agreement over all 174 bits is **in-sample**: OSD-2 forces 89 of the 91 *highest-$|\text{LLR}|$* bits to agree with the noise signs, so even pure white noise yields a full-codeword agreement score of `+6` to `+8`!
   - **Exact solution:** `td_osd2_decode` computes LLR agreement **exclusively on the 83 unfitted non-MRIP parity positions `perm[91..173]`**:
     $$Z_{\text{non-MRIP}} = \frac{\sum_{j=91}^{173} \text{LLR}_{\text{perm}}[j]\,(2c_j - 1)}{\sqrt{\sum_{j=91}^{173} \text{LLR}_{\text{perm}}[j]^2}} \sim \mathcal{N}(0, 1) \text{ under } H_0$$
   - Requiring **all four independent gates** simultaneously — 14-bit CRC ($6.1 \times 10^{-5}$), read-only FT8 grammar validity (~5%), out-of-sample $Z_{\text{non-MRIP}} \ge 4.2$ ($1.3 \times 10^{-5}$), and in-bounds 58-symbol matched-filter tone correlation $Z_{\text{data}} \ge 4.2$ ($1.3 \times 10^{-5}$) — drives joint false-decode probability below $10^{-11}$ (**0 false decodes across 40 torture slots**).

---

### Layer 3 — Legendre-QSB Subtraction & Gauss-Seidel Multi-User Refinement
Before subtracting each decoded signal from `res_buf`:
1. **All-79-tone parabolic $(\Delta f, \Delta t)$ polish (`polish_all_tones`):** Now that all 79 (or 105) tones are known — not just the 21 Costas symbols — a 3-point parabolic fit locks `freq_hz` to **< 0.01 Hz** and `time_sec` to **< 1 ms**.
2. **4-Mode Orthogonal Legendre-QSB Complex Envelope Fit (`fit_and_subtract_one`):** Synthesizes the exact continuous-phase unit complex GFSK waveform $u(t) = e^{j\phi(t)}$ with double-precision phase accumulation, then projects the real residual audio onto four orthogonal Legendre polynomials $P_0(\tau)\dots P_3(\tau)$ over $\tau \in [-1, 1]$:
   $$c_m = \lambda_m \cdot \frac{2(2m + 1)}{N_{\text{sig}}} \sum_{n} r[n]\, P_m(\tau_n)\, u^*[n], \qquad m \in \{0, 1, 2, 3\}$$
   Because $P_0\dots P_3$ are mutually orthogonal, no matrix inversion is needed; light ridge shrinkage ($\lambda = \{1.0, 0.96, 0.88, 0.80\}$) prevents overfitting on weak signals while tracking QSB amplitude fades, ionospheric phase wander, and slow TX frequency drift cleanly across 12.64 s.
3. **Gauss-Seidel Multi-User Cluster Refinement:** Whenever two decoded signals sit within `65 Hz` (overlapping GFSK sidelobes or colliding tones), Turbo Deep runs a Gauss-Seidel add-back / re-project / re-subtract sweep so each station's envelope is re-estimated *after* its interfering neighbor has been removed. Up to 3 passes peel buried weak DX straight out from underneath +6 dB pileups.

---

### Layer 4 — Blind Passband-Wide Stacked-Waterfall + Multi-Slot Coherent Baseband ("Super-FT8")
Weak DX calling `CQ` or resending `R-19`/`RR73` transmits the **identical 79-symbol codeword** across consecutive same-parity slots ($t, t+30\text{s}, t+60\text{s}, t+90\text{s}$). At −26 to −28 dB, two barriers normally block decoding: (1) a single slot's Costas peak is below candidate-search threshold, and (2) single-slot `max`-log bit LLRs suffer severe nonlinear thresholding loss.

Turbo Deep overcomes both **blind across the entire 3.2 kHz passband** (`run_multislot_stacking`):
1. **Clean Post-Subtraction Residual Caching (~7.7 MB RAM):** After Pass 3 finishes subtracting all strong/medium single-slot stations, the residual `wf.mag` (~180 KB) and `slot_fft_out` (~786 KB) are cached into a 4-slot rolling ring per parity (`ring[2][4]`). Normal band traffic is already gone, leaving only sub-noise persistent DX.
2. **Neyman-Pearson Linear-Power Waterfall Stacking:** Converts `wf.mag` back to linear power via a 256-entry LUT, sums across $K \in \{2, 3, 4\}$ consecutive same-parity slots, and rescales dB contrast by $\sqrt{K}$ so noise variance stays constant while persistent Costas peaks grow by **+3.0 / +4.8 / +6.0 dB**. A −26 dB signal invisible in any single slot lights up like a −20 dB peak.
3. **Joint $K$-Slot Costas Polish + Pre-Max Sufficient Statistics:** Extracts the complex baseband at the stacked peak from all $K$ cached slot FFTs (`~80 µs` each!), jointly refines $(\Delta f, \Delta t)$ across all $K$ slots, and accumulates **three sufficient statistics *before* taking any nonlinear bit `max`**:
   - $P_{\text{acc}}[k][m] = \sum_{s=0}^{K-1} |Z_s[k][m]|^2 / \hat{\sigma}_{s,k}^2$ (noncoherent energy sum)
   - $R_{\text{acc}}[k][m] = \sum_{s=0}^{K-1} \text{Re}(Z_s[k][m]\,\hat{h}_s(k)^*) / \hat{\sigma}_{s,k}$ (per-slot Costas phase-aligned coherent sum — each slot locks its own random carrier phase independently, then adds linearly in amplitude!)
   - $E_{2,\text{acc}}[p][t_0, t_1] = \sum_{s=0}^{K-1} |Z_s[k_0][t_0] + Z_s[k_1][t_1]|^2 / \hat{\sigma}_{s}^2$ (2-symbol coherent pair energy sum)
4. **Exact $\chi^2(2K)$ Verification Gate:** Every stacked decode is verified against `P_acc` using the exact $K$-slot noise variance $\sigma_{\text{stack}}^2 = \mu_{\text{off}}^2 / K$ ($Z_{\text{stack}} \ge 4.8$ for OSD-2, $\ge 3.6$ for BP) + CRC-14 + out-of-sample $Z_{\text{non-MRIP}} \ge 4.35$.

---

## Notable Engineering & Reliability Fixes
- **Upstream `libft8.so:hashtable_add` Infinite-Loop Guard:** While torture-testing OSD-2, `dladdr()` caught an infinite linear-probing loop inside upstream `libft8.so:hashtable_add` whenever the 256-entry open-addressing callsign hash table reaches 100% occupancy. Speculative OSD-2 / LDPC grammar probes now pass a read-only `ftx_callsign_hash_interface_t` (`save_hash = no-op`); real callsigns are committed to the live hash table **only after** a message passes all verification gates.
- **Guard-Tail Scheduling & Auto Time Sync Alignment (`src/ft8/worker.c`):**
  - FT8 transmissions finish by ~`13.6 s` inside a 15.0 s slot. Triggering Turbo Deep once at **block 87 (`13.92 s`)** with a `750 ms` pass budget + `180 ms` multi-slot slice lets all deep passes complete by `~14.85 s` — **150 ms before TX keys at `t = 0.0 s`**.
  - Pass-1 decodes registered via `td_register_existing()` subtract `FTX_SYNC_DECODER_LAG * symbol_period` (`1.2 * 0.16 = 0.192 s`) so subtraction aligns with the exact waveform start; Turbo Deep decodes add `+1.2 * symbol_period` back on delivery so `time_sync.c` measures identical `DT = 0.00 s`.
  - Fixed an upstream `worker.c` bug where freshly discovered `last`-pass candidates (`num_candidates == 0 && last == true`) were counted and dropped without decoding.

---

## Reproducing the Benchmark

```bash
# Cross-compile for X6100 ARM Cortex-A7 NEON (using Buildroot SDK)
arm-buildroot-linux-gnueabihf-gcc -O3 -mcpu=cortex-a7 -mfpu=neon-vfpv4 -mfloat-abi=hard \
    -Isrc -Isrc/ft8 tools/ft8_deep_bench.c src/ft8/turbo_deep.c src/ft8/gfsk.c \
    -lft8 -lfftw3f -lm -o ft8_deep_bench

# Run all 5 tests (or pass 1..5 to run an individual suite) on the radio:
./ft8_deep_bench 1   # Single-slot AWGN curve (-17..-25 dB)
./ft8_deep_bench 2   # 12-signal crowded QSB pileup (3-pass Legendre + Gauss-Seidel)
./ft8_deep_bench 3   # +26 dB Middleton Class-A impulsive QRN
./ft8_deep_bench 4   # Blind 4-slot Super-FT8 stacking (-24..-28 dB)
./ft8_deep_bench 5   # 40-slot pure-noise + pure-QRN zero-false-decode test
```

## Source Map
- `src/ft8/turbo_deep.h` / `src/ft8/turbo_deep.c` — Self-contained, LVGL-free 6-layer Turbo Deep engine (FT8, FT4, FT2) + reusable `td_qrn_blank_buffer()`
- `src/ft8/worker.h` / `src/ft8/worker.c` — Guard-tail trigger, Pass-1 dedup/registration, lag alignment, `HAVE_TURBO_DEEP_FT8` guard
- `src/ft8/audio_worker.c` — Passband filter bounds & slot parity forwarding
- `tools/ft8_deep_bench.c` — Reproducible 5-suite physics & zero-false-decode benchmark
