#!/usr/bin/env python3
"""
Train, INT8-QAT fine-tune, export, and verify the OpenX6X00 Turbo SigLab v3
7-stage Depthwise-Separable 2D-STFT CNN (exact bit-for-bit match to src/siglab_cnn.h).

Outputs:
  - OpenX6X00/tools/siglab_cnn.bin         (44,184-byte little-endian INT8/FP32 weight blob)
  - OpenX6X00/src/siglab_cnn_weights.h     (compiled-in C header fallback)
  - OpenX6X00/tools/cnn_golden.txt         (deterministic 64x64 uint8 tile + exact INT8 logits)

Usage:
  .venv-ml/Scripts/python.exe OpenX6X00/tools/train_siglab_cnn.py
"""
from __future__ import annotations

import argparse
import hashlib
import math
import os
import struct
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==============================================================================
# Spec constants (MUST match OpenX6X00/src/siglab_cnn.h & siglab_dsp.h)
# ==============================================================================
FS = 11025.0
NFFT = 512
HOP = 448
STFT_T = 64
STFT_F = 64
N_SAMPLES = (STFT_T - 1) * HOP + NFFT  # 28736 = 2.606 s @ 11025 Hz

MAGIC = 0x534C4333  # "SLC3"
VERSION = 1
NUM_CLASSES = 18
FLAGS = 0

SCALE_IN = 1.0 / 128.0
SCALE_ACT = 6.0 / 127.0  # ReLU6 -> int8 [0..127], zp = 0

CLASS_NAMES = [
    "NOISE",       # 0
    "CARRIER",     # 1
    "CW",          # 2
    "TIME",        # 3  (WWV/CHU)
    "AM",          # 4
    "USB",         # 5
    "LSB",         # 6
    "NFM",         # 7
    "FSK2",        # 8  (RTTY/SITOR/Packet)
    "WEFAX",       # 9
    "MFSK",        # 10 (FT8/FT4/WSPR/JS8/JT65/Olivia/2G-ALE)
    "BPSK",        # 11
    "QPSK",        # 12
    "SERIAL_PSK",  # 13 (STANAG/MIL-110A/HFDL)
    "OFDM",        # 14 (FreeDV/VARA-OFDM)
    "FMCW",        # 15 (OTHR)
    "RFI_COMB",    # 16
    "RFI_IMP",     # 17
]

# Ground-truth labels from sigidwiki_samples/siglab_real_eval.c (STRICTLY HELD-OUT EVAL ONLY)
SIGIDWIKI_CASES = [
    ("CW",        2),
    ("CHU",       3),
    ("RTTY",      8),
    ("SITOR-B",   8),
    ("PACKET",    8),
    ("WEFAX",     9),
    ("FT8",       10),
    ("FT4",       10),
    ("WSPR",      10),
    ("JS8",       10),
    ("JT65",      10),
    ("2G-ALE",    10),
    ("Olivia",    10),
    ("PSK",       11),
    ("BPSK",      11),
    ("QPSK",      12),
    ("STANAG",    13),
    ("MIL-110",   13),
    ("HFDL",      13),
    ("VARA-HF",   14),
    ("FreeDV",    14),
    ("SSB",       5),
    ("Kontayner", 15),
    ("AM",        4),
]

# Block spec: (in_c, out_c, stride, has_res)
BLOCK_SPEC = [
    (16, 32, 2, False),  # B1 -> 16x16x32
    (32, 32, 1, True),   # B2 -> 16x16x32 (residual)
    (32, 64, 2, False),  # B3 -> 8x8x64
    (64, 64, 1, True),   # B4 -> 8x8x64 (residual)
    (64, 96, 2, False),  # B5 -> 4x4x96
    (96, 128, 1, False), # B6 -> 4x4x128
]

# Precomputed Hann window matching 0.5*(1 - cos(2*pi*n/511))
HANN_512 = (0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(NFFT, dtype=np.float64) / 511.0))).astype(np.float32)

# Precomputed 63-tap Kaiser (beta=6.0) antisymmetric Hilbert FIR matching siglab_audio.c
def _make_hilbert_63() -> np.ndarray:
    taps = 63
    half = taps // 2
    i0b = float(np.i0(6.0))
    hc = np.zeros(taps, dtype=np.float32)
    for i in range(taps):
        k = i - half
        if k & 1:
            u = (2.0 * i) / (taps - 1) - 1.0
            w = float(np.i0(6.0 * math.sqrt(max(0.0, 1.0 - u * u)))) / i0b
            hc[i] = w * (2.0 / (math.pi * k))
    return hc

HILB_63 = _make_hilbert_63()

# ==============================================================================
# Exact 64x64 dual-scale log-STFT (NumPy reference & GPU batch)
# ==============================================================================
def build_stft_tile_np(z: np.ndarray) -> np.ndarray:
    """Exact spec-matching 64x64 uint8 tile from complex baseband @ 11025 Hz."""
    z = np.asarray(z, dtype=np.complex64)
    if len(z) < N_SAMPLES:
        buf = np.zeros(N_SAMPLES, dtype=np.complex64)
        buf[N_SAMPLES - len(z):] = z
    else:
        buf = z[:N_SAMPLES]
    # Build (64, 512) strided frame matrix
    idx = (np.arange(STFT_T)[:, None] * HOP) + np.arange(NFFT)[None, :]
    frames = buf[idx] * HANN_512[None, :]
    spec = np.fft.fft(frames, n=NFFT, axis=1)
    spec = np.fft.fftshift(spec, axes=1)
    mag2 = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)

    out = np.empty((STFT_T, STFT_F), dtype=np.float32)
    # f=0..15: max over [176+4*f .. 179+4*f]
    out[:, 0:16] = mag2[:, 176:240].reshape(STFT_T, 16, 4).max(axis=2)
    # f=16..47: native bins [240 .. 271]
    out[:, 16:48] = mag2[:, 240:272]
    # f=48..63: max over [272+4*(f-48) .. 275+4*(f-48)]
    out[:, 48:64] = mag2[:, 272:336].reshape(STFT_T, 16, 4).max(axis=2)

    db = 10.0 * np.log10(out + 1e-12)
    p_lo = float(np.percentile(db, 20.0))
    p995 = float(np.percentile(db, 99.5))
    p_hi = min(p_lo + 60.0, max(p_lo + 24.0, p995))
    u8 = np.rint(np.clip((db - p_lo) / (p_hi - p_lo) * 255.0, 0.0, 255.0)).astype(np.uint8)
    return u8


def build_stft_batch_torch(z: torch.Tensor, hann: torch.Tensor) -> torch.Tensor:
    """Exact spec-matching batched 64x64 uint8 STFT on GPU. z: [B, 28736] complex64."""
    B = z.shape[0]
    # unfold -> [B, 64, 512]
    frames = z.unfold(dimension=1, size=NFFT, step=HOP) * hann.view(1, 1, NFFT)
    spec = torch.fft.fft(frames, n=NFFT, dim=-1)
    spec = torch.fft.fftshift(spec, dim=-1)
    mag2 = spec.real * spec.real + spec.imag * spec.imag

    lo = mag2[:, :, 176:240].reshape(B, STFT_T, 16, 4).amax(dim=-1)
    mid = mag2[:, :, 240:272]
    hi = mag2[:, :, 272:336].reshape(B, STFT_T, 16, 4).amax(dim=-1)
    tile = torch.cat([lo, mid, hi], dim=-1)  # [B, 64, 64]

    db = 10.0 * torch.log10(tile + 1e-12)
    flat = db.reshape(B, -1)
    p_lo = torch.quantile(flat, 0.20, dim=1).view(B, 1, 1)
    p995 = torch.quantile(flat, 0.995, dim=1).view(B, 1, 1)
    p_hi = torch.minimum(p_lo + 60.0, torch.maximum(p_lo + 24.0, p995))
    u8 = torch.round(torch.clamp((db - p_lo) / (p_hi - p_lo) * 255.0, 0.0, 255.0)).to(torch.uint8)
    return u8


# ==============================================================================
# Pulse shaping / DSP helpers for waveform synthesis
# ==============================================================================
def _rrc_taps(sps: float, alpha: float, span: int = 8) -> np.ndarray:
    """Root-raised-cosine FIR taps."""
    n = int(round(span * sps))
    if n % 2 == 0:
        n += 1
    t = (np.arange(n, dtype=np.float64) - (n - 1) / 2.0) / sps
    h = np.zeros(n, dtype=np.float64)
    for i, ti in enumerate(t):
        if abs(ti) < 1e-9:
            h[i] = 1.0 - alpha + 4.0 * alpha / math.pi
        elif alpha > 0 and abs(abs(ti) - 1.0 / (4.0 * alpha)) < 1e-7:
            h[i] = (alpha / math.sqrt(2.0)) * (
                (1.0 + 2.0 / math.pi) * math.sin(math.pi / (4.0 * alpha))
                + (1.0 - 2.0 / math.pi) * math.cos(math.pi / (4.0 * alpha))
            )
        else:
            num = math.sin(math.pi * ti * (1.0 - alpha)) + 4.0 * alpha * ti * math.cos(math.pi * ti * (1.0 + alpha))
            den = math.pi * ti * (1.0 - (4.0 * alpha * ti) ** 2)
            h[i] = num / den
    h /= np.sqrt(np.sum(h * h) + 1e-18)
    return h.astype(np.float32)


def _gauss_taps(sps: float, bt: float = 1.0, span: int = 4) -> np.ndarray:
    n = max(3, int(round(span * sps)))
    if n % 2 == 0:
        n += 1
    t = (np.arange(n, dtype=np.float64) - (n - 1) / 2.0) / sps
    sigma = math.sqrt(math.log(2.0) / 2.0) / (math.pi * bt)
    h = np.exp(-(t * t) / (2.0 * sigma * sigma))
    h /= np.sum(h) + 1e-18
    return h.astype(np.float32)


def _butter_lpf(z: np.ndarray, fc: float, order: int = 2) -> np.ndarray:
    fc = float(np.clip(fc, 80.0, FS * 0.45))
    sos = butter(order, fc / (0.5 * FS), btype="low", output="sos")
    return (sosfilt(sos, z.real) + 1j * sosfilt(sos, z.imag)).astype(np.complex64)


def _butter_bpf_real(x: np.ndarray, f_lo: float, f_hi: float, order: int = 3) -> np.ndarray:
    f_lo = float(np.clip(f_lo, 50.0, FS * 0.40))
    f_hi = float(np.clip(f_hi, f_lo + 100.0, FS * 0.46))
    sos = butter(order, [f_lo / (0.5 * FS), f_hi / (0.5 * FS)], btype="band", output="sos")
    return sosfilt(sos, x).astype(np.float32)


def _phase_mod(inst_freq_hz: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    ph0 = rng.uniform(0.0, 2.0 * np.pi)
    ph = ph0 + (2.0 * np.pi / FS) * np.cumsum(inst_freq_hz, dtype=np.float64)
    return np.exp(1j * ph).astype(np.complex64)


def _synth_voice_positive(n: int, rng: np.random.Generator, allow_music: bool = False) -> np.ndarray:
    """
    Synthesize realistic band-limited human speech (positive-frequency analytic signal).
    Includes male/female F0 contours, moving vowel formants (F1/F2/F3), unvoiced fricative
    bursts, and syllabic/word pauses. Optionally emits harmonic music-like passages for AM.
    """
    t = np.arange(n, dtype=np.float64) / FS
    if allow_music and rng.random() < 0.30:
        # Harmonic chord/music-like positive analytic spectrum
        f_root = rng.uniform(110.0, 330.0)
        ratios = rng.choice([1.0, 1.25, 1.5, 2.0], size=rng.integers(2, 5), replace=False)
        sig = np.zeros(n, dtype=np.complex64)
        for r in ratios:
            f0 = f_root * r
            vib = rng.uniform(0.0, 4.0) * np.sin(2.0 * np.pi * rng.uniform(3.5, 6.0) * t + rng.uniform(0, 6.28))
            f_int = f0 * t + vib / (2.0 * np.pi * 4.5)
            max_h = min(14, int(2800.0 / f0))
            for h in range(1, max_h + 1):
                amp = (1.0 / (h ** rng.uniform(0.8, 1.5))) * rng.uniform(0.4, 1.2)
                sig += (amp * np.exp(1j * (2.0 * np.pi * h * f_int + rng.uniform(0, 6.28)))).astype(np.complex64)
        env = 0.65 + 0.35 * np.sin(2.0 * np.pi * rng.uniform(1.0, 3.5) * t + rng.uniform(0, 6.28))
        return (sig * env.astype(np.float32))

    # Speech parameters: male (65%) or female (35%)
    is_female = rng.random() < 0.35
    f0_base = rng.uniform(165.0, 260.0) if is_female else rng.uniform(85.0, 155.0)
    f0_mod_a = rng.uniform(10.0, 35.0)
    f0_mod_f = rng.uniform(0.6, 2.8)
    f0_ph = rng.uniform(0, 2.0 * np.pi)
    f0_drift = rng.uniform(-15.0, 15.0) * (t / (n / FS))
    f0_t = np.clip(f0_base + f0_drift + f0_mod_a * np.sin(2.0 * np.pi * f0_mod_f * t + f0_ph), 70.0, 310.0)
    f0_int = np.cumsum(f0_t) / FS + rng.uniform(0, 1.0)

    # Moving vowel formants (piecewise smooth interpolation between random vowel targets)
    n_knots = int(rng.integers(5, 11))
    kt = np.linspace(0.0, t[-1], n_knots)
    f1 = np.interp(t, kt, rng.uniform(280.0, 820.0, n_knots) * (1.12 if is_female else 1.0))
    f2 = np.interp(t, kt, rng.uniform(900.0, 2400.0, n_knots) * (1.12 if is_female else 1.0))
    f3 = np.interp(t, kt, rng.uniform(2200.0, 3100.0, n_knots))
    bw1 = rng.uniform(90.0, 160.0)
    bw2 = rng.uniform(140.0, 260.0)
    bw3 = rng.uniform(200.0, 350.0)
    g2_scale = rng.uniform(0.35, 0.85)
    g3_scale = rng.uniform(0.15, 0.45)
    tilt = rng.uniform(0.25, 0.65)

    # Build voiced harmonic stack (sum of positive-frequency complex exponentials)
    voiced = np.zeros(n, dtype=np.complex64)
    h_max = min(28, int(3100.0 / f0_base) + 2)
    h_phases = rng.uniform(0.0, 2.0 * np.pi, h_max + 1)
    for h in range(2, h_max + 1):
        fh = h * f0_t
        mask = (fh >= 220.0) & (fh <= 3150.0)
        if not np.any(mask):
            continue
        g = (
            1.0 / (1.0 + ((fh - f1) / bw1) ** 2)
            + g2_scale / (1.0 + ((fh - f2) / bw2) ** 2)
            + g3_scale / (1.0 + ((fh - f3) / bw3) ** 2)
        )
        g *= (h ** (-tilt))
        voiced += (g * np.exp(1j * (2.0 * np.pi * h * f0_int + h_phases[h]))).astype(np.complex64)

    # Syllabic & phrase envelope with random voiced/unvoiced segments and pauses
    n_syl = int(rng.integers(5, 16))
    syl_env = np.zeros(n, dtype=np.float32)
    fric_env = np.zeros(n, dtype=np.float32)
    seg_len = max(1, n // n_syl)
    for s in range(n_syl):
        i0 = s * seg_len
        i1 = n if s == n_syl - 1 else min(n, i0 + int(seg_len * rng.uniform(0.55, 1.05)))
        if i1 <= i0 + 8:
            continue
        r = rng.random()
        win = np.hanning(i1 - i0).astype(np.float32) ** rng.uniform(0.4, 1.1)
        if r < 0.16:
            # Pause / gap
            continue
        elif r < 0.34:
            # Unvoiced fricative / sibilant burst + short voiced tail
            fric_env[i0:i1] += win * rng.uniform(0.25, 0.70)
            mid = (i0 + i1) // 2
            if i1 - mid > 8:
                syl_env[mid:i1] += np.hanning(i1 - mid).astype(np.float32) * rng.uniform(0.3, 0.8)
        else:
            syl_env[i0:i1] += win * rng.uniform(0.45, 1.0)

    # High-freq unvoiced fricative noise (strictly positive-freq analytic via Hilbert!)
    raw_n = rng.standard_normal(n).astype(np.float32)
    fric_r = _butter_bpf_real(raw_n, rng.uniform(1300.0, 2000.0), rng.uniform(2500.0, 3150.0), order=3)
    fric_a = _hilbert_analytic(fric_r)

    sig = voiced * syl_env + fric_a * fric_env * 0.85

    # Realistic SSB audio bandpass filter [f_lo .. f_hi]
    f_lo = rng.uniform(180.0, 400.0)
    f_hi = rng.uniform(2400.0, 3050.0)
    sos = butter(3, [f_lo / (0.5 * FS), f_hi / (0.5 * FS)], btype="band", output="sos")
    # Apply to real part then analytic (Wait: keep complex analytic positive-freq cleanly!)
    sr = sosfilt(sos, sig.real)
    si = sosfilt(sos, sig.imag)
    return (sr + 1j * si).astype(np.complex64)


def _hilbert_analytic(x: np.ndarray) -> np.ndarray:
    """Fast FFT-based exact analytic signal (positive frequencies only)."""
    n = len(x)
    X = np.fft.fft(x.astype(np.float32))
    h = np.zeros(n, dtype=np.float32)
    if n % 2 == 0:
        h[0] = h[n // 2] = 1.0
        h[1:n // 2] = 2.0
    else:
        h[0] = 1.0
        h[1:(n + 1) // 2] = 2.0
    return np.fft.ifft(X * h).astype(np.complex64)


def _center_by_energy(z: np.ndarray) -> np.ndarray:
    """Center a positive-frequency voice/signal spectrum around its power centroid."""
    p = np.abs(np.fft.fft(z)) ** 2
    freqs = np.fft.fftfreq(len(z), d=1.0 / FS)
    mask = (freqs >= 80.0) & (freqs <= 3400.0)
    tot = float(np.sum(p[mask]))
    if tot < 1e-12:
        return z
    fc = float(np.sum(freqs[mask] * p[mask]) / tot)
    t = np.arange(len(z), dtype=np.float64) / FS
    return (z * np.exp(-1j * 2.0 * np.pi * fc * t)).astype(np.complex64)


def _normalize_rms(z: np.ndarray, active_only: bool = True) -> np.ndarray:
    p = z.real * z.real + z.imag * z.imag
    if active_only:
        thr = float(np.max(p)) * 0.01
        act = p[p > thr]
        rms = math.sqrt(float(np.mean(act))) if len(act) > 32 else math.sqrt(float(np.mean(p)))
    else:
        rms = math.sqrt(float(np.mean(p)))
    if rms < 1e-9:
        return z
    return (z / rms).astype(np.complex64)


# ==============================================================================
# Per-class clean complex baseband generators (before Watterson/CFO/QRM/AWGN)
# Returns (z[N_SAMPLES], target_cfo_range_hz, snr_range_db, allow_burst_gate, est_bw_hz)
# ==============================================================================
def synth_clean_signal(cls_id: int, rng: np.random.Generator):
    n = N_SAMPLES
    t = np.arange(n, dtype=np.float64) / FS

    if cls_id == 0:  # NOISE
        mode = rng.random()
        if mode < 0.70:
            # Flat complex AWGN (gets shaped once by _apply_rx_audio_shaping matching real radio!)
            z = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64) * 0.707
        else:
            # Mildly colored / drifting HF atmospheric band noise
            z = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64) * 0.707
            z = _butter_lpf(z, rng.uniform(500.0, 2600.0), order=2)
            env = 0.78 + 0.22 * np.sin(2.0 * np.pi * rng.uniform(0.2, 1.8) * t + rng.uniform(0, 6.28))
            z *= env.astype(np.float32)
        return _normalize_rms(z, False), 0.0, (99.0, 99.0), False, 2500.0

    elif cls_id == 1:  # CARRIER
        drift = rng.uniform(0.0, 5.0) * np.sin(2.0 * np.pi * rng.uniform(0.15, 1.2) * t + rng.uniform(0, 6.28))
        drift += rng.uniform(-3.0, 3.0) * (t / (n / FS))
        z = _phase_mod(drift, rng)
        if rng.random() < 0.25:
            # Subtle 50/60/120 Hz mains hum sidebands
            fhum = float(rng.choice([50.0, 60.0, 100.0, 120.0]))
            ahum = rng.uniform(0.015, 0.06)
            z = z * (1.0 + ahum * np.cos(2.0 * np.pi * fhum * t + rng.uniform(0, 6.28))).astype(np.float32)
        return _normalize_rms(z, False), 350.0, (-4.0, 28.0), False, 80.0

    elif cls_id == 2:  # CW (Morse)
        wpm = rng.uniform(8.0, 42.0)
        dit_s = 1.2 / wpm
        farnsworth = rng.uniform(1.0, 1.8) if rng.random() < 0.25 else 1.0
        env = np.zeros(n, dtype=np.float32)
        cur = rng.uniform(0.0, dit_s * 3.0)
        while cur < (n / FS):
            el_type = rng.random()
            if el_type < 0.55:
                dur = dit_s * rng.uniform(0.88, 1.12)
            else:
                dur = 3.0 * dit_s * rng.uniform(0.88, 1.12)
            i0 = int(cur * FS)
            i1 = min(n, int((cur + dur) * FS))
            if i1 > i0:
                env[i0:i1] = 1.0
            gap_r = rng.random()
            if gap_r < 0.55:
                gap = dit_s * rng.uniform(0.85, 1.15)
            elif gap_r < 0.85:
                gap = 3.0 * dit_s * farnsworth * rng.uniform(0.85, 1.15)
            else:
                gap = 7.0 * dit_s * farnsworth * rng.uniform(0.85, 1.20)
            cur += dur + gap
        # Ensure at least one Morse mark element
        if np.sum(env) < 200:
            env[n // 4:n // 4 + int(0.1 * FS)] = 1.0
        # Raised-cosine key shaping (3..10 ms)
        rise = max(8, int(rng.uniform(0.003, 0.010) * FS))
        kern = np.hanning(2 * rise + 1).astype(np.float32)
        kern /= np.sum(kern)
        env = np.convolve(env, kern, mode="same")
        chirp = rng.uniform(-3.0, 3.0) * (t / (n / FS))
        z = env * _phase_mod(chirp, rng)
        return _normalize_rms(z, True), 300.0, (-3.0, 28.0), False, 150.0

    elif cls_id == 3:  # TIME (WWV/WWVH/CHU)
        variant = rng.random()
        t0 = rng.uniform(0.0, 1.0)
        frac = (t + t0) % 1.0
        if variant < 0.45:
            # WWV/WWVH: strong carrier + 5ms 1000/1200 Hz ticks every 1.0s + optional 440/500/600 Hz tone
            f_tick = float(rng.choice([1000.0, 1200.0]))
            tick_dur = rng.uniform(0.005, 0.018)
            tick = ((frac < tick_dur) * rng.uniform(0.65, 1.25)).astype(np.float32)
            # Sometimes omit one tick (29s/59s)
            if rng.random() < 0.15:
                omit_sec = int(rng.integers(0, 3))
                tick[((t + t0).astype(int)) == omit_sec] = 0.0
            mod = tick * np.cos(2.0 * np.pi * f_tick * t)
            if rng.random() < 0.45:
                f_tone = float(rng.choice([440.0, 500.0, 600.0]))
                mod = mod + rng.uniform(0.20, 0.55) * np.cos(2.0 * np.pi * f_tone * t)
            if rng.random() < 0.25:
                # 100 Hz BCD subcarrier
                mod = mod + rng.uniform(0.05, 0.15) * np.cos(2.0 * np.pi * 100.0 * t)
            if rng.random() < 0.5:
                # Symmetric DSB AM around carrier
                z = (1.0 + mod).astype(np.complex64)
            else:
                # Single-sideband USB demod of WWV (carrier + positive-freq tick)
                z = (1.0 + 0.5 * tick * np.exp(1j * 2.0 * np.pi * f_tick * t)).astype(np.complex64)
                if rng.random() < 0.4:
                    f_tone = float(rng.choice([500.0, 600.0]))
                    z += (rng.uniform(0.15, 0.35) * np.exp(1j * 2.0 * np.pi * f_tone * t)).astype(np.complex64)
        else:
            # CHU: carrier + 300 ms (or 500 ms top-of-min) 1000 Hz ticks every 1.0 s + optional Bell 103 FSK burst
            tick_dur = rng.uniform(0.25, 0.34)
            if rng.random() < 0.15:
                tick_dur = 0.50
            tick = ((frac < tick_dur) * rng.uniform(0.65, 1.35)).astype(np.float32)
            # Smooth edges slightly
            kern = np.hanning(33).astype(np.float32)
            kern /= np.sum(kern)
            tick = np.convolve(tick, kern, mode="same")
            if rng.random() < 0.65:
                # USB-AM CHU centered between carrier and +1000 Hz tick or on carrier
                shift_f = rng.uniform(-350.0, 50.0)
                c_amp = rng.uniform(0.7, 1.4)
                z = c_amp * np.exp(1j * 2.0 * np.pi * shift_f * t) + tick * np.exp(1j * 2.0 * np.pi * (shift_f + 1000.0) * t)
                if rng.random() < 0.25:
                    # Bell 103 FSK data burst (2025/2225 Hz @ 300 Bd) during seconds 31-39
                    sps = FS / 300.0
                    nb = int(n / sps) + 2
                    bits = rng.integers(0, 2, nb)
                    f_fsk = np.repeat(np.where(bits > 0, 2225.0, 2025.0), int(math.ceil(sps)))[:n]
                    burst_m = (frac > 0.33) & (frac < 0.90)
                    z += (0.55 * burst_m * _phase_mod(shift_f + f_fsk, rng)).astype(np.complex64)
            else:
                # DSB AM CHU
                mod = tick * np.cos(2.0 * np.pi * 1000.0 * t)
                z = (1.0 + mod).astype(np.complex64)
        return _normalize_rms(z.astype(np.complex64), False), 220.0, (-1.0, 28.0), False, 2400.0

    elif cls_id == 4:  # AM (DSB broadcast / shortwave voice+music)
        m_idx = rng.uniform(0.28, 0.95)
        aud = _synth_voice_positive(n, rng, allow_music=True).real
        aud = aud / (float(np.max(np.abs(aud))) + 1e-6)
        # Optional carrier-to-sideband scaling (also simulates gentle selective fading)
        c_level = rng.uniform(0.75, 1.35)
        z = (c_level + m_idx * aud).astype(np.complex64)
        # Occasionally USB-shifted DSB (slight asymmetry if clipped by RX filter)
        if rng.random() < 0.25:
            z = _butter_lpf(z, rng.uniform(1600.0, 3200.0), order=3)
        return _normalize_rms(z, False), 280.0, (-1.0, 28.0), False, 3000.0

    elif cls_id == 5:  # USB voice
        z = _synth_voice_positive(n, rng, allow_music=False)
        z = _center_by_energy(z)
        # Asymmetric centroid offset per spec (positive bias, still keeps strong CFO overlap)
        bias = rng.uniform(35.0, 140.0)
        z = (z * np.exp(1j * 2.0 * np.pi * bias * t)).astype(np.complex64)
        return _normalize_rms(z, True), 160.0, (0.0, 28.0), False, 2600.0

    elif cls_id == 6:  # LSB voice (exact spectral mirror of USB)
        z = _synth_voice_positive(n, rng, allow_music=False)
        z = _center_by_energy(z)
        bias = rng.uniform(35.0, 140.0)
        z = (z * np.exp(1j * 2.0 * np.pi * bias * t)).astype(np.complex64)
        z = np.conj(z).astype(np.complex64)  # Invert spectrum -> negative bias + mirrored formants
        return _normalize_rms(z, True), 160.0, (0.0, 28.0), False, 2600.0

    elif cls_id == 7:  # NFM voice / tones
        if rng.random() < 0.78:
            mod = _synth_voice_positive(n, rng, allow_music=False).real
        else:
            # Multi-tone voice-like FM test/alert
            f1 = rng.uniform(300.0, 800.0)
            f2 = rng.uniform(900.0, 1800.0)
            f3 = rng.uniform(1900.0, 2700.0)
            mod = 0.55 * np.sin(2*np.pi*f1*t) + 0.35 * np.cos(2*np.pi*f2*t) + 0.25 * np.sin(2*np.pi*f3*t)
            mod *= (0.4 + 0.6 * (np.sin(2*np.pi*rng.uniform(1.5, 4.5)*t) > -0.3))
        mod = mod / (float(np.std(mod)) + 1e-6)
        dev_hz = rng.uniform(1000.0, 3800.0)
        # Optional CTCSS sub-audible tone
        if rng.random() < 0.45:
            f_pl = float(rng.choice([67.0, 88.5, 100.0, 123.0, 146.2, 162.2, 203.5]))
            mod = mod + rng.uniform(0.08, 0.20) * np.sin(2.0 * np.pi * f_pl * t)
        inst_f = np.clip(mod * dev_hz * 0.55, -dev_hz * 1.4, dev_hz * 1.4)
        z = _phase_mod(inst_f, rng)
        return _normalize_rms(z, False), 250.0, (-1.0, 28.0), False, 3600.0

    elif cls_id == 8:  # FSK2 (RTTY / SITOR-B / Packet 300 & 1200)
        p = rng.random()
        if p < 0.42:
            # RTTY
            baud = float(rng.choice([45.45, 45.45, 50.0, 75.0]))
            shift = float(rng.choice([170.0, 170.0, 170.0, 200.0, 425.0, 450.0, 850.0]))
        elif p < 0.68:
            # SITOR-B / NAVTEX
            baud = 100.0
            shift = float(rng.choice([170.0, 170.0, 200.0, 300.0]))
        elif p < 0.88:
            # Packet 300 Bd
            baud = 300.0
            shift = float(rng.choice([200.0, 200.0, 250.0]))
        else:
            # Packet 1200 Bd (Bell 202 AFSK)
            baud = 1200.0
            shift = 1000.0
        sps = FS / baud
        n_sym = int(math.ceil(n / sps)) + 4
        if rng.random() < 0.15:
            # Idle diddles / reversals
            bits = np.tile([1, 0, 1, 1, 0, 0, 1, 0], n_sym // 8 + 2)[:n_sym]
        elif rng.random() < 0.35:
            # Async start-stop 5-bit Baudot (1 start '0', 5 data, 1.5/2 stop '1')
            bits_list = []
            while len(bits_list) < n_sym + 8:
                if rng.random() < 0.12:
                    bits_list.extend([1] * 8)  # brief mark-hold idle
                else:
                    bits_list.append(0)
                    bits_list.extend(rng.integers(0, 2, 5).tolist())
                    bits_list.extend([1, 1])
            bits = np.array(bits_list[:n_sym], dtype=np.int64)
        else:
            bits = rng.integers(0, 2, n_sym)
            if rng.random() < 0.25:
                bits = (rng.random(n_sym) < rng.uniform(0.55, 0.78)).astype(np.int64)
        idx = np.minimum((np.arange(n) / sps).astype(np.int64), n_sym - 1)
        freq = np.where(bits[idx] == 1, 0.5 * shift, -0.5 * shift).astype(np.float32)
        if rng.random() < 0.6:
            # Smooth GFSK / filtered FSK transition
            gt = _gauss_taps(max(2.0, sps), bt=rng.uniform(0.5, 1.5), span=3)
            freq = np.convolve(freq, gt, mode="same")
        z = _phase_mod(freq, rng)
        return _normalize_rms(z, False), 260.0, (-2.0, 28.0), True, shift + 2.0 * baud

    elif cls_id == 9:  # WEFAX (120 LPM = 2 Hz typical; 800 Hz shift -400..+400)
        lpm = float(rng.choice([120.0, 120.0, 120.0, 120.0, 60.0, 90.0, 240.0]))
        line_hz = lpm / 60.0
        shift = float(rng.choice([800.0, 800.0, 800.0, 600.0, 850.0]))
        polarity = 1.0 if rng.random() < 0.8 else -1.0
        t0 = rng.uniform(0.0, 1.0 / line_hz)
        lfrac = ((t + t0) * line_hz) % 1.0
        mode = rng.random()
        if mode < 0.65:
            # Standard weather chart: 80-95% white + periodic sync stripe + crisp black ink contours
            val = np.ones(n, dtype=np.float32)
            # Sync pulse (5% of line period)
            val[lfrac < rng.uniform(0.04, 0.08)] = -1.0
            # Sparse black ink strokes repeating loosely across lines
            n_strokes = int(rng.integers(3, 12))
            for _ in range(n_strokes):
                c0 = rng.uniform(0.08, 0.96)
                w0 = rng.uniform(0.004, 0.035)
                slope = rng.uniform(-0.08, 0.08)
                pos = (c0 + slope * ((t + t0) * line_hz)) % 1.0
                val[np.abs(lfrac - pos) < w0] = rng.uniform(-1.0, -0.3)
            # Random fine text/stipple pixels
            rate_px = rng.uniform(30.0, 140.0)
            px_n = int(n * rate_px / FS) + 2
            px = (rng.random(px_n) < rng.uniform(0.05, 0.22)).astype(np.float32)
            px_idx = np.minimum((np.arange(n) * rate_px / FS).astype(np.int64), px_n - 1)
            val = np.where((px[px_idx] > 0.5) & (lfrac > 0.08), -1.0, val)
        elif mode < 0.88:
            # Satellite IR / cloud grayscale image
            line_idx = np.floor((t + t0) * line_hz)
            val = (
                0.5 * np.sin(2.0 * np.pi * rng.uniform(1.0, 4.0) * lfrac + 0.35 * line_idx)
                + 0.4 * np.cos(2.0 * np.pi * rng.uniform(5.0, 15.0) * lfrac + rng.uniform(0, 6.28))
            ).astype(np.float32)
            val = np.clip(val, -1.0, 1.0)
            val[lfrac < 0.05] = -1.0
            val[(lfrac >= 0.05) & (lfrac < 0.08)] = 1.0
        else:
            # WEFAX start/stop phasing tones (300 Hz or 450 Hz square modulation)
            f_ph = float(rng.choice([300.0, 450.0]))
            val = np.sign(np.sin(2.0 * np.pi * f_ph * t)).astype(np.float32)
        freq = (0.5 * shift * polarity * val).astype(np.float32)
        freq = np.convolve(freq, np.hanning(7).astype(np.float32) / 3.0, mode="same")
        # Real receivers (centroid-tracking downconv) lock near the dominant white track on white-heavy maps!
        if rng.random() < 0.65:
            freq = freq - float(np.mean(freq))
        z = _phase_mod(freq, rng)
        return _normalize_rms(z, False), 180.0, (-1.0, 28.0), False, shift + 400.0

    elif cls_id == 10:  # MFSK (FT8/FT4/WSPR/JS8/JT65/Olivia/2G-ALE/MFSK16)
        sub = rng.random()
        if sub < 0.22:
            # FT8: 8-FSK, 6.25 Bd, 6.25 Hz spacing (plus optional crowded neighbor FT8!)
            m_ary, baud, df = 8, 6.25, 6.25
            n_extra = int(rng.integers(0, 3)) if rng.random() < 0.55 else 0
        elif sub < 0.34:
            # FT4: 4-FSK, 20.833 Bd, 20.833 Hz spacing
            m_ary, baud, df = 4, 20.8333, 20.8333
            n_extra = int(rng.integers(0, 2)) if rng.random() < 0.4 else 0
        elif sub < 0.44:
            # WSPR: 4-FSK, 1.4648 Bd, 1.4648 Hz spacing
            m_ary, baud, df = 4, 1.4648, 1.4648
            n_extra = int(rng.integers(0, 2)) if rng.random() < 0.3 else 0
        elif sub < 0.56:
            # JS8: 8-FSK, 3.125/6.25/10.0/15.625 Bd
            m_ary = 8
            baud = float(rng.choice([3.125, 6.25, 6.25, 10.0, 15.625]))
            df = baud
            n_extra = 0
        elif sub < 0.67:
            # JT65: 65-FSK, 2.6917 Bd, 2.6917 Hz spacing (sync tone + 64 data tones)
            m_ary, baud, df = 65, 2.6917, 2.6917
            n_extra = 0
        elif sub < 0.82:
            # Olivia / Contestia: 4/8/16/32-FSK, 125..1000 Hz BW
            m_ary = int(rng.choice([4, 8, 16, 32]))
            bw = float(rng.choice([125.0, 250.0, 500.0, 1000.0]))
            df = bw / m_ary
            baud = df * float(rng.choice([1.0, 2.0]))
            n_extra = 0
        elif sub < 0.94:
            # 2G-ALE: 8-FSK, 125 Bd, 250 Hz spacing
            m_ary, baud, df = 8, 125.0, 250.0
            n_extra = 0
        else:
            # MFSK16 / DominoEX
            m_ary = int(rng.choice([16, 18]))
            baud = float(rng.choice([15.625, 31.25]))
            df = baud * float(rng.choice([1.0, 2.0]))
            n_extra = 0

        def _make_mfsk(M, bd, spacing):
            sps = FS / bd
            n_sym = int(math.ceil(n / sps)) + 3
            tones = rng.integers(0, M, n_sym)
            if M == 65:
                # JT65 sync tone 0 roughly every 2nd symbol
                tones[::2] = 0
            elif M == 8 and abs(bd - 6.25) < 0.1:
                # FT8 Costas sync pattern [3,1,4,0,6,5,2]
                costas = np.array([3, 1, 4, 0, 6, 5, 2])
                if n_sym >= 7:
                    tones[:7] = costas
            idx = np.minimum((np.arange(n) / sps).astype(np.int64), n_sym - 1)
            f = (tones[idx].astype(np.float32) - 0.5 * (M - 1)) * spacing
            if sps >= 8:
                gt = _gauss_taps(min(sps, 256.0), bt=rng.uniform(0.8, 2.0), span=2)
                f = np.convolve(f, gt, mode="same")
            return _phase_mod(f, rng)

        z = _make_mfsk(m_ary, baud, df)
        # Crowded FT8/FT4/WSPR sub-band neighbors in outer bins
        for _ in range(n_extra):
            off = rng.choice([-1.0, 1.0]) * rng.uniform(220.0, 1550.0)
            amp = rng.uniform(0.20, 0.85)
            z += (amp * _make_mfsk(m_ary, baud, df) * np.exp(1j * 2.0 * np.pi * off * t)).astype(np.complex64)
        bw_est = max(80.0, m_ary * df)
        return _normalize_rms(z, False), 240.0, (-3.0, 28.0), True, bw_est

    elif cls_id == 11:  # BPSK (PSK31/63/125/250)
        baud = float(rng.choice([31.25, 31.25, 31.25, 62.5, 62.5, 125.0, 250.0]))
        sps = FS / baud
        n_sym = int(math.ceil(n / sps)) + 6
        if rng.random() < 0.18:
            # PSK idle preamble (alternating reversals -> twin-rail ±baud/2 lines!)
            syms = np.tile([1.0, -1.0], n_sym // 2 + 2)[:n_sym].astype(np.float32)
        else:
            # Varicode-like runs (longer '1' streaks between phase-flip '0's!)
            if rng.random() < 0.50:
                bits = (rng.random(n_sym) < rng.uniform(0.32, 0.52)).astype(np.int64)
                syms = np.cumprod(np.where(bits > 0, -1.0, 1.0)).astype(np.float32)
            else:
                syms = np.where(rng.integers(0, 2, n_sym) > 0, 1.0, -1.0).astype(np.float32)
        if rng.random() < 0.65:
            # Exact cosine-shaped PSK31 transition (characteristic deep null pinches)
            u = np.arange(n, dtype=np.float64) / sps
            k = np.minimum(u.astype(np.int64), n_sym - 2)
            frac = u - np.floor(u)
            s0 = syms[k]
            s1 = syms[k + 1]
            env = np.where(s0 == s1, s0, s0 * np.cos(np.pi * frac)).astype(np.float32)
            z = (env + 0j).astype(np.complex64)
        else:
            # RRC shaped BPSK
            up = np.zeros(n_sym * int(round(sps)), dtype=np.float32)
            step = int(round(sps))
            up[::step] = syms
            h = _rrc_taps(sps, alpha=rng.uniform(0.25, 0.6), span=6)
            z = np.convolve(up, h, mode="same")[:n].astype(np.complex64)
        # Optional neighbor PSK31 station in outer bins
        if rng.random() < 0.30:
            off = rng.choice([-1.0, 1.0]) * rng.uniform(350.0, 1450.0)
            b2 = float(rng.choice([31.25, 62.5]))
            sps2 = FS / b2
            ns2 = int(math.ceil(n / sps2)) + 4
            sy2 = np.where(rng.integers(0, 2, ns2) > 0, 1.0, -1.0).astype(np.float32)
            u2 = np.arange(n, dtype=np.float64) / sps2
            k2 = np.minimum(u2.astype(np.int64), ns2 - 2)
            f2 = u2 - np.floor(u2)
            e2 = np.where(sy2[k2] == sy2[k2 + 1], sy2[k2], sy2[k2] * np.cos(np.pi * f2)).astype(np.float32)
            z += (rng.uniform(0.2, 0.65) * e2 * np.exp(1j * 2.0 * np.pi * off * t)).astype(np.complex64)
        return _normalize_rms(z, False), 240.0, (-2.0, 28.0), True, baud * 1.8

    elif cls_id == 12:  # QPSK (QPSK31/63/125/250/500)
        baud = float(rng.choice([31.25, 62.5, 62.5, 125.0, 125.0, 250.0, 500.0]))
        sps = FS / baud
        step = max(2, int(round(sps)))
        n_sym = int(math.ceil(n / step)) + 10
        if rng.random() < 0.45:
            # pi/4-DQPSK
            dph = np.pi * 0.25 + (np.pi * 0.5) * rng.integers(0, 4, n_sym)
            ph = np.cumsum(dph)
            syms = np.exp(1j * ph).astype(np.complex64)
        else:
            si = rng.integers(0, 2, n_sym) * 2 - 1
            sq = rng.integers(0, 2, n_sym) * 2 - 1
            syms = ((si + 1j * sq) * 0.7071).astype(np.complex64)
        if rng.random() < 0.55:
            # RRC shaped QPSK
            up = np.zeros(n_sym * step, dtype=np.complex64)
            up[::step] = syms
            h = _rrc_taps(float(step), alpha=rng.uniform(0.25, 0.55), span=6)
            zr = np.convolve(up.real, h, mode="same")
            zi = np.convolve(up.imag, h, mode="same")
            z = (zr + 1j * zi)[:n].astype(np.complex64)
        else:
            # Raised-cosine interpolated QPSK
            u = np.arange(n, dtype=np.float64) / step
            k = np.minimum(u.astype(np.int64), n_sym - 2)
            w = (0.5 - 0.5 * np.cos(np.pi * (u - np.floor(u)))).astype(np.float32)
            z = (syms[k] * (1.0 - w) + syms[k + 1] * w).astype(np.complex64)
        return _normalize_rms(z, False), 240.0, (-2.0, 28.0), True, baud * 1.6

    elif cls_id == 13:  # SERIAL_PSK (STANAG 4285 / MIL-110A / HFDL)
        proto = rng.random()
        if proto < 0.40:
            # STANAG 4285: 2400 Bd, 8-PSK/QPSK/BPSK, 80-sym sync + 32 data / 16 probe frames
            baud = 2400.0
            m_ary = int(rng.choice([8, 8, 4]))
            frame_len, probe_len = 256, 80
        elif proto < 0.75:
            # MIL-STD-188-110A: 2400 Bd, 8-PSK, 32 data + 16 probe (48-sym cadence = 20 ms)
            baud = 2400.0
            m_ary = 8
            frame_len, probe_len = 48, 16
        else:
            # HFDL: 1800 Bd, BPSK/QPSK/8-PSK, 30 data + 15 probe (25 ms cadence)
            baud = 1800.0
            m_ary = int(rng.choice([2, 4, 8]))
            frame_len, probe_len = 45, 15
        sps = FS / baud
        n_sym = int(math.ceil(n / sps)) + 16
        phases = (2.0 * np.pi / m_ary) * rng.integers(0, m_ary, n_sym)
        # Insert deterministic repeating probe sequences (characteristic faint periodic stripes!)
        probe_ph = (2.0 * np.pi / m_ary) * rng.integers(0, m_ary, probe_len)
        for p0 in range(0, n_sym - probe_len, frame_len):
            phases[p0:p0 + probe_len] = probe_ph
        syms = np.exp(1j * phases).astype(np.complex64)
        # Upsample precisely using fractional polyphase / interp then RRC filter at 11025 Hz
        t_sym = np.arange(n_sym, dtype=np.float64) / baud
        # Direct impulse train via nearest sample + exact RRC
        up = np.zeros(n + 256, dtype=np.complex64)
        pos = np.rint(t_sym * FS).astype(np.int64)
        valid = pos < len(up)
        np.add.at(up.real, pos[valid], syms.real[valid])
        np.add.at(up.imag, pos[valid], syms.imag[valid])
        h = _rrc_taps(sps, alpha=rng.uniform(0.22, 0.38), span=8)
        zr = np.convolve(up.real, h, mode="same")[:n]
        zi = np.convolve(up.imag, h, mode="same")[:n]
        z = (zr + 1j * zi).astype(np.complex64)
        return _normalize_rms(z, False), 220.0, (-2.0, 28.0), True, baud * 1.25

    elif cls_id == 14:  # OFDM (FreeDV / VARA-HF / ARDOP)
        sub = rng.random()
        if sub < 0.45:
            # VARA-HF OFDM: 500 or 2300 Hz BW, 16..52 subcarriers, Tu=16..32 ms
            bw = float(rng.choice([500.0, 2300.0, 2300.0, 2300.0]))
            tu_ms = rng.uniform(16.0, 32.0)
            nc = int(max(8, round(bw * (tu_ms * 1e-3))))
            nc = min(nc, 64)
        elif sub < 0.80:
            # FreeDV 1600 / 700D / 2020: 14..32 carriers, 50..75 Hz spacing
            df = float(rng.choice([50.0, 62.5, 75.0]))
            tu_ms = 1000.0 / df
            nc = int(rng.choice([14, 17, 20, 29, 32]))
        else:
            # Generic HF OFDM (32..48 carriers)
            tu_ms = rng.uniform(14.0, 28.0)
            nc = int(rng.choice([24, 32, 40, 48]))
        cp_frac = rng.uniform(0.15, 0.30)
        n_tu = max(32, int(round(tu_ms * 1e-3 * FS)))
        n_cp = max(4, int(round(n_tu * cp_frac)))
        n_sym_s = n_tu + n_cp
        n_ofdm = int(math.ceil(n / n_sym_s)) + 2
        mod_ord = int(rng.choice([2, 4, 4, 16]))
        # Build symbol-by-symbol via vectorized IFFT
        bins = np.zeros((n_ofdm, n_tu), dtype=np.complex64)
        # Centered subcarrier indices
        k_idx = (np.arange(nc) - nc // 2) % n_tu
        if mod_ord == 2:
            vals = (rng.integers(0, 2, (n_ofdm, nc)) * 2 - 1).astype(np.complex64)
        elif mod_ord == 4:
            vr = rng.integers(0, 2, (n_ofdm, nc)) * 2 - 1
            vi = rng.integers(0, 2, (n_ofdm, nc)) * 2 - 1
            vals = ((vr + 1j * vi) * 0.7071).astype(np.complex64)
        else:
            lut = np.array([-3.0, -1.0, 1.0, 3.0], dtype=np.float32) / math.sqrt(10.0)
            vr = lut[rng.integers(0, 4, (n_ofdm, nc))]
            vi = lut[rng.integers(0, 4, (n_ofdm, nc))]
            vals = (vr + 1j * vi).astype(np.complex64)
        # Occasional constant pilot carriers (common in FreeDV/VARA!)
        if rng.random() < 0.6:
            p_step = max(3, nc // int(rng.integers(2, 6)))
            vals[:, ::p_step] = 1.25 + 0j
        bins[:, k_idx] = vals
        syms_tu = np.fft.ifft(bins, n=n_tu, axis=1).astype(np.complex64)
        syms_full = np.concatenate([syms_tu[:, -n_cp:], syms_tu], axis=1)
        z = syms_full.reshape(-1)[:n]
        bw_est = nc * (FS / n_tu)
        return _normalize_rms(z, False), 220.0, (-2.0, 28.0), True, bw_est

    elif cls_id == 15:  # FMCW (OTHR linear chirp + coherent pulsed Kontayner-class)
        if rng.random() < 0.72:
            # Linear FMCW sawtooth / triangle chirp
            prf = float(rng.uniform(4.0, 85.0))
            bw = float(rng.uniform(2200.0, 14000.0))
            direction = 1.0 if rng.random() < 0.75 else -1.0
            t0 = rng.uniform(0.0, 1.0 / prf)
            lt = (t + t0) % (1.0 / prf)
            if rng.random() < 0.25:
                # Triangular up-down chirp
                half = 0.5 / prf
                u = np.where(lt < half, lt / half, 2.0 - lt / half)
                f = (u - 0.5) * bw
            else:
                f = direction * ((lt * prf) - 0.5) * bw
            z = _phase_mod(f, rng)
            if rng.random() < 0.35:
                # Gated sweep (e.g., 50..85% duty)
                duty = rng.uniform(0.50, 0.85)
                z *= (lt * prf < duty).astype(np.float32)
            bw_est = min(bw, 3400.0)
        else:
            # Coherent pulsed OTHR (Kontayner / FMOP): rock-steady PRF 10..80 Hz, wide pulses
            prf = float(rng.choice([25.0, 30.0, 35.0, 40.0, 50.0, 62.5, 80.0]) * rng.uniform(0.95, 1.05))
            duty = rng.uniform(0.08, 0.38)
            t0 = rng.uniform(0.0, 1.0 / prf)
            lt = ((t + t0) * prf) % 1.0
            env = (lt < duty).astype(np.float32)
            # Inside pulse: fast wideband linear chirp or Barker-like phase code
            if rng.random() < 0.65:
                bw = rng.uniform(2500.0, 9000.0)
                f = ((lt / max(duty, 1e-3)) - 0.5) * bw
                carrier = _phase_mod(f, rng)
            else:
                bw = 3400.0
                barker = np.array([1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1], dtype=np.float32)
                code_i = np.minimum((lt / max(duty, 1e-3) * len(barker)).astype(np.int64), len(barker) - 1)
                carrier = barker[code_i].astype(np.complex64)
            z = env * carrier
            bw_est = 3400.0
        # Boost wide chirps slightly for in-tile ±1.72 kHz SNR parity
        z = _normalize_rms(z, True)
        if bw > 3500.0:
            z = z * math.sqrt(min(bw / 3400.0, 4.0))
        return z.astype(np.complex64), 200.0, (0.0, 28.0), False, bw_est

    elif cls_id == 16:  # RFI_COMB (SMPS harmonic comb)
        spacing = float(rng.choice([60.0, 100.0, 120.0, 150.0, 180.0, 200.0, 240.0, 300.0, 360.0, 400.0, 500.0, 600.0, 750.0, 1000.0]))
        if rng.random() < 0.25:
            spacing *= rng.uniform(0.92, 1.08)
        n_teeth = int(rng.integers(3, 14))
        base = -0.5 * (n_teeth - 1) * spacing + rng.uniform(-0.4 * spacing, 0.4 * spacing)
        drift_amp = rng.uniform(0.0, 6.0)
        drift_f = rng.uniform(0.2, 2.5)
        drift_ph = rng.uniform(0, 6.28)
        drift_int = (drift_amp / (2.0 * np.pi * drift_f)) * (-np.cos(2.0 * np.pi * drift_f * t + drift_ph))
        z = np.zeros(n, dtype=np.complex64)
        for k in range(n_teeth):
            fk = base + k * spacing
            if abs(fk) > 1900.0:
                continue
            amp = rng.uniform(0.45, 1.2) * (1.0 - 0.35 * abs(fk) / 2000.0)
            # Slight mains AM sidebands on teeth occasionally
            ph = 2.0 * np.pi * (fk * t + drift_int) + rng.uniform(0, 6.28)
            z += (amp * np.exp(1j * ph)).astype(np.complex64)
        if np.max(np.abs(z)) < 1e-6:
            z = np.exp(1j * 2.0 * np.pi * 200.0 * t).astype(np.complex64)
        return _normalize_rms(z, False), 180.0, (0.0, 28.0), False, 3000.0

    else:  # cls_id == 17: RFI_IMP (impulsive arcing / electric fence / ignition)
        mode = rng.random()
        z = np.zeros(n, dtype=np.complex64)
        if mode < 0.55:
            # Power-line 100/120 Hz or 50/60 Hz arcing bursts
            rep = float(rng.choice([50.0, 60.0, 100.0, 120.0, 120.0]))
            t0 = rng.uniform(0.0, 1.0 / rep)
            n_pulses = int(n / FS * rep) + 2
            for p in range(n_pulses):
                tc = t0 + p / rep + rng.uniform(-0.0012, 0.0012)
                i0 = int(tc * FS)
                if 0 <= i0 < n:
                    plen = int(rng.integers(3, 45))
                    i1 = min(n, i0 + plen)
                    burst = (rng.standard_normal(i1 - i0) + 1j * rng.standard_normal(i1 - i0)).astype(np.complex64)
                    decay = np.exp(-np.arange(i1 - i0, dtype=np.float32) / max(2.0, plen * 0.4))
                    z[i0:i1] += burst * decay * rng.uniform(3.0, 12.0)
        elif mode < 0.85:
            # Sparse random spark / ignition / electric fence pops (1..25 Hz)
            rate = rng.uniform(1.0, 25.0)
            n_p = max(2, int(rng.poisson(rate * (n / FS))))
            locs = rng.integers(0, n - 8, size=n_p)
            for i0 in locs:
                plen = int(rng.integers(2, 65))
                i1 = min(n, i0 + plen)
                burst = (rng.standard_normal(i1 - i0) + 1j * rng.standard_normal(i1 - i0)).astype(np.complex64)
                decay = np.exp(-np.arange(i1 - i0, dtype=np.float32) / max(1.5, plen * 0.35))
                z[i0:i1] += burst * decay * rng.uniform(4.0, 18.0)
        else:
            # Heavy repetitive corona / brush-motor arcing bursts (correlated clusters, not i.i.d. noise!)
            rep = float(rng.uniform(18.0, 140.0))
            t0 = rng.uniform(0.0, 1.0 / rep)
            n_p = int(n / FS * rep) + 2
            for p in range(n_p):
                tc = t0 + p / rep + rng.uniform(-0.0025, 0.0025)
                i0 = int(tc * FS)
                if 0 <= i0 < n:
                    plen = int(rng.integers(6, 55))
                    i1 = min(n, i0 + plen)
                    burst = (rng.standard_normal(i1 - i0) + 1j * rng.standard_normal(i1 - i0)).astype(np.complex64)
                    z[i0:i1] += burst * rng.uniform(4.0, 14.0)
        # Ensure strong spikes exist
        if float(np.max(np.abs(z))) < 1e-4:
            z[n // 2:n // 2 + 12] = 10.0 + 0j
        return _normalize_rms(z, False), 0.0, (4.0, 28.0), False, 3400.0


# ==============================================================================
# Watterson HF multipath + QSB + CFO + QRM + QRN + AWGN impairment pipeline
# ==============================================================================
def _make_rayleigh_fader(n: int, fd_hz: float, rng: np.random.Generator) -> np.ndarray:
    """Low-pass filtered complex Gaussian fading process at Doppler spread fd_hz (0.2..3 Hz)."""
    # Generate at low decimated rate (100 Hz) and linearly interpolate -> blazing fast!
    fs_l = 100.0
    m = max(16, int(math.ceil(n / FS * fs_l)) + 16)
    g = (rng.standard_normal(m) + 1j * rng.standard_normal(m)).astype(np.complex64)
    fc = float(np.clip(fd_hz, 0.15, 4.0))
    sos = butter(2, fc / (0.5 * fs_l), btype="low", output="sos")
    fr = sosfilt(sos, g.real)
    fi = sosfilt(sos, g.imag)
    f = (fr + 1j * fi)
    # Skip filter transient by using tail? Better reflect/normalize steady RMS
    std = math.sqrt(float(np.mean(f.real * f.real + f.imag * f.imag)) + 1e-12)
    f = f / std
    # Drop first 8 samples if possible
    tl = np.linspace(0.0, 1.0, len(f))
    ts = np.linspace(0.0, 1.0, n)
    out = np.interp(ts, tl, f.real) + 1j * np.interp(ts, tl, f.imag)
    return out.astype(np.complex64)


def _apply_rx_audio_shaping(z: np.ndarray, est_bw: float, rng: np.random.Generator, t: np.ndarray) -> np.ndarray:
    """
    Mirror siglab_audio.c receiver shaping applied to (signal + noise) TOGETHER:
      1) Transceiver audio bandpass filter [f_lo..f_hi] around a random audio centroid fc_rx
         (creates the real asymmetric outer-stopband skirt seen on X6100!).
      2) 2nd-order Butterworth g_bb_lpf at clamp(0.65 * obw_eff, 140, 1800) Hz.
    """
    # Optional transceiver audio BPF (applied in passband coordinates around random fc_rx)
    if rng.random() < 0.55:
        f_lo = rng.uniform(80.0, 320.0)
        f_hi = rng.uniform(2500.0, 3300.0)
        fc_rx = rng.uniform(max(f_lo + 250.0, 350.0), min(f_hi - 350.0, 2400.0))
        up = z * np.exp(1j * 2.0 * np.pi * fc_rx * t)
        # Filter analytic passband (real filter preserves complex analytic spectrum cleanly)
        sos = butter(3, [f_lo / (0.5 * FS), f_hi / (0.5 * FS)], btype="band", output="sos")
        up = (sosfilt(sos, up.real) + 1j * sosfilt(sos, up.imag)).astype(np.complex64)
        z = (up * np.exp(-1j * 2.0 * np.pi * fc_rx * t)).astype(np.complex64)
    # siglab_audio.c g_bb_lpf: 2nd-order Butterworth LPF at 0.65 * obw_eff (noise/QRM can widen obw!)
    if rng.random() < 0.85:
        obw_eff = max(est_bw, 160.0) * rng.uniform(0.85, 2.2)
        if est_bw < 350.0 and rng.random() < 0.45:
            # Narrow signals often have noise-widened obw estimates (~600..1500 Hz)
            obw_eff = rng.uniform(450.0, 1600.0)
        fc_lpf = float(np.clip(0.65 * obw_eff, 140.0, 1800.0))
        z = _butter_lpf(z, fc_lpf, order=2)
    return z


def generate_impaired_waveform(cls_id: int, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """Generate one complete impaired 28736-sample complex baseband waveform + its nominal SNR (dB)."""
    n = N_SAMPLES
    t = np.arange(n, dtype=np.float64) / FS

    z, cfo_max, (snr_lo, snr_hi), allow_burst, est_bw = synth_clean_signal(cls_id, rng)

    # Random carrier phase
    z = z * np.exp(1j * rng.uniform(0.0, 2.0 * np.pi))

    # Optional burst ON/OFF gating (20..100% duty)
    if allow_burst and rng.random() < 0.45:
        duty = rng.uniform(0.25, 0.90)
        on_len = int(duty * n)
        i0 = int(rng.integers(0, max(1, n - on_len)))
        mask = np.zeros(n, dtype=np.float32)
        mask[i0:i0 + on_len] = 1.0
        rk = max(4, int(0.004 * FS))
        kern = np.hanning(2 * rk + 1).astype(np.float32)
        kern /= np.sum(kern)
        mask = np.convolve(mask, kern, mode="same")
        z = z * mask

    # Watterson HF channel (skip on pure NOISE & RFI_IMP)
    if cls_id not in (0, 17):
        ch_r = rng.random()
        if ch_r < 0.50:
            fd = rng.uniform(0.2, 3.0)
            tau_s = int(rng.uniform(0.2, 3.5) * 1e-3 * FS)
            g1 = _make_rayleigh_fader(n, fd, rng)
            g2 = _make_rayleigh_fader(n, fd, rng)
            z_del = np.zeros(n, dtype=np.complex64)
            if tau_s < n:
                z_del[tau_s:] = z[:n - tau_s]
            a2 = rng.uniform(0.35, 1.0)
            z = (g1 * z + a2 * g2 * z_del) / math.sqrt(1.0 + a2 * a2)
        elif ch_r < 0.80:
            fd = rng.uniform(0.2, 3.0)
            g1 = _make_rayleigh_fader(n, fd, rng)
            z = g1 * z

    # Random CFO
    if cfo_max > 0.0:
        cfo = rng.uniform(-cfo_max, cfo_max)
        z = (z * np.exp(1j * 2.0 * np.pi * cfo * t)).astype(np.complex64)

    # Re-normalize signal RMS after channel fading (for FMCW keep in-band boost!)
    if cls_id != 0 and cls_id != 15:
        z = _normalize_rms(z, active_only=True)

    # Add AWGN noise BEFORE receiver BPF + g_bb_lpf (exact physical order!)
    if cls_id != 0:
        snr_db = float(rng.uniform(snr_lo, snr_hi))
        noise_std = 10.0 ** (-snr_db / 20.0)
        awgn = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64) * (0.7071 * noise_std)
        z = z + awgn
    else:
        snr_db = 0.0
        noise_std = 1.0

    # Adjacent QRM interfering tone(s)
    if cls_id not in (0, 1, 16) and rng.random() < 0.30:
        n_qrm = int(rng.integers(1, 3))
        for _ in range(n_qrm):
            side = -1.0 if rng.random() < 0.5 else 1.0
            f_qrm = side * rng.uniform(550.0, 1650.0)
            amp_qrm = 10.0 ** (-rng.uniform(7.0, 22.0) / 20.0)
            z += (amp_qrm * np.exp(1j * (2.0 * np.pi * f_qrm * t + rng.uniform(0, 6.28)))).astype(np.complex64)

    # Mild atmospheric QRN static spikes (weak enough not to masquerade as RFI_IMP)
    if cls_id != 17 and rng.random() < 0.25:
        n_sp = int(rng.integers(1, 4))
        for _ in range(n_sp):
            i0 = int(rng.integers(0, n - 12))
            plen = int(rng.integers(2, 10))
            amp_sp = max(noise_std * rng.uniform(2.0, 4.5), rng.uniform(0.05, 0.22))
            sp = (rng.standard_normal(plen) + 1j * rng.standard_normal(plen)).astype(np.complex64) * amp_sp
            z[i0:i0 + plen] += sp

    # Also compute mild global LPF only on ~75% of NOISE (no double filtering dome!)
    if rng.random() < 0.78:
        eff_bw = rng.uniform(350.0, 2800.0) if cls_id == 0 else est_bw
        z = _apply_rx_audio_shaping(z, eff_bw, rng, t)

    # Random overall amplitude scaling
    gain = 10.0 ** rng.uniform(-1.5, 0.0)
    return (z * gain).astype(np.complex64), snr_db


def _gen_chunk_worker(chunk: list[tuple[int, int]]):
    waves = np.empty((len(chunk), N_SAMPLES), dtype=np.complex64)
    lbls = np.empty(len(chunk), dtype=np.int64)
    snrs = np.empty(len(chunk), dtype=np.float32)
    for i, (c, s) in enumerate(chunk):
        w, snr = generate_impaired_waveform(c, np.random.default_rng(s))
        waves[i] = w
        lbls[i] = c
        snrs[i] = snr
    return waves, lbls, snrs


def generate_dataset(per_class: int, seed: int, device: torch.device, workers: int = 8, desc: str = ""):
    """Generate (tiles[N, 64, 64] uint8, labels[N] int64, snrs[N] float32) via ProcessPool + GPU STFT."""
    total = per_class * NUM_CLASSES
    tiles = np.empty((total, STFT_T, STFT_F), dtype=np.uint8)
    labels = np.empty(total, dtype=np.int64)
    snrs = np.empty(total, dtype=np.float32)
    hann_t = torch.from_numpy(HANN_512).to(device)

    t0 = time.time()
    rng_master = np.random.default_rng(seed)
    all_specs = []
    for c in range(NUM_CLASSES):
        seeds = rng_master.integers(0, 2**63 - 1, size=per_class)
        for s in seeds:
            all_specs.append((c, int(s)))

    chunk_sz = 64
    chunks = [all_specs[i0:i0 + chunk_sz] for i0 in range(0, total, chunk_sz)]
    pos = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for waves, lbls, snr_c in ex.map(_gen_chunk_worker, chunks):
            m = len(lbls)
            with torch.no_grad():
                w_t = torch.from_numpy(waves).to(device)
                u8 = build_stft_batch_torch(w_t, hann_t).cpu().numpy()
            tiles[pos:pos + m] = u8
            labels[pos:pos + m] = lbls
            snrs[pos:pos + m] = snr_c
            pos += m
            if (pos % 4096 < chunk_sz) or pos == total:
                elapsed = time.time() - t0
                rate = pos / max(elapsed, 1e-3)
                print(f"  [{desc}] {pos:5d}/{total} tiles ({elapsed:5.1f}s, {rate:6.0f} tiles/s)", flush=True)
    return tiles, labels, snrs


# ==============================================================================
# Exact 7-stage Depthwise-Separable Conv2D Model (FP32+BN and QAT-INT8)
# ==============================================================================
class _FakeQuantSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale, qmin: int, qmax: int):
        q = torch.clamp(torch.round(x / scale), qmin, qmax)
        return q * scale

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None, None, None


def fake_quant_relu6(x: torch.Tensor) -> torch.Tensor:
    y = torch.clamp(x, 0.0, 6.0)
    return _FakeQuantSTE.apply(y, SCALE_ACT, 0, 127)


def fake_quant_weight_per_oc(w: torch.Tensor) -> torch.Tensor:
    # w shape: [out_c, ...]
    flat_max = w.detach().abs().reshape(w.shape[0], -1).amax(dim=1).clamp(min=1e-12)
    s = (flat_max / 127.0).view(-1, *([1] * (w.ndim - 1)))
    return _FakeQuantSTE.apply(w, s, -127, 127)


class DSBlockFP32(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int, has_res: bool):
        super().__init__()
        self.has_res = has_res
        self.dw = nn.Conv2d(in_c, in_c, kernel_size=3, stride=stride, padding=1, groups=in_c, bias=False)
        self.dw_bn = nn.BatchNorm2d(in_c)
        self.pw = nn.Conv2d(in_c, out_c, kernel_size=1, stride=1, padding=0, bias=False)
        self.pw_bn = nn.BatchNorm2d(out_c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu6(self.dw_bn(self.dw(x)))
        y = self.pw_bn(self.pw(y))
        if self.has_res:
            y = y + x
        return F.relu6(y)


class SigLabCNNFP32(nn.Module):
    def __init__(self, dropout: float = 0.15):
        super().__init__()
        self.stem = nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(16)
        self.blocks = nn.ModuleList([DSBlockFP32(ic, oc, st, res) for (ic, oc, st, res) in BLOCK_SPEC])
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(128, NUM_CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu6(self.stem_bn(self.stem(x)))
        for blk in self.blocks:
            y = blk(y)
        y = y.mean(dim=(2, 3))
        y = self.drop(y)
        return self.fc(y)


def _fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    """Fold BatchNorm2d strictly into a biased Conv2d (eval mode)."""
    folded = nn.Conv2d(
        conv.in_channels,
        conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        groups=conv.groups,
        bias=True,
    )
    with torch.no_grad():
        gamma = bn.weight
        beta = bn.bias
        mean = bn.running_mean
        var = bn.running_var
        scale = gamma / torch.sqrt(var + bn.eps)
        w = conv.weight * scale.view(-1, 1, 1, 1)
        b = beta - mean * scale
        folded.weight.copy_(w)
        folded.bias.copy_(b)
    return folded


class DSBlockQAT(nn.Module):
    def __init__(self, dw: nn.Conv2d, pw: nn.Conv2d, has_res: bool):
        super().__init__()
        self.has_res = has_res
        self.dw = dw
        self.pw = pw

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dw_w = fake_quant_weight_per_oc(self.dw.weight)
        y = F.conv2d(x, dw_w, self.dw.bias, self.dw.stride, self.dw.padding, groups=self.dw.groups)
        y = fake_quant_relu6(y)
        pw_w = fake_quant_weight_per_oc(self.pw.weight)
        y = F.conv2d(y, pw_w, self.pw.bias, self.pw.stride, self.pw.padding)
        if self.has_res:
            y = y + x
        return fake_quant_relu6(y)


class SigLabCNNQAT(nn.Module):
    def __init__(self, fp32_model: SigLabCNNFP32, dropout: float = 0.05):
        super().__init__()
        fp32_model.eval()
        self.stem = _fold_conv_bn(fp32_model.stem, fp32_model.stem_bn)
        self.blocks = nn.ModuleList([
            DSBlockQAT(_fold_conv_bn(b.dw, b.dw_bn), _fold_conv_bn(b.pw, b.pw_bn), b.has_res)
            for b in fp32_model.blocks
        ])
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(128, NUM_CLASSES)
        with torch.no_grad():
            self.fc.weight.copy_(fp32_model.fc.weight)
            self.fc.bias.copy_(fp32_model.fc.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sw = fake_quant_weight_per_oc(self.stem.weight)
        y = F.conv2d(x, sw, self.stem.bias, self.stem.stride, self.stem.padding)
        y = fake_quant_relu6(y)
        for blk in self.blocks:
            y = blk(y)
        y = y.mean(dim=(2, 3))
        y = self.drop(y)
        return self.fc(y)


# ==============================================================================
# Exact binary blob serialization + pure-INT8 integer-accumulator verifier
# ==============================================================================
def _quant_conv_oc(w_t: torch.Tensor):
    w = w_t.detach().cpu().numpy().astype(np.float32)
    max_abs = np.max(np.abs(w.reshape(w.shape[0], -1)), axis=1)
    s = np.maximum(max_abs, 1e-12) / 127.0
    s = s.astype(np.float32)
    view_shape = (w.shape[0],) + (1,) * (w.ndim - 1)
    q = np.clip(np.rint(w / s.reshape(view_shape)), -127, 127).astype(np.int8)
    return q, s


def export_blob_bytes(qat_model: SigLabCNNQAT) -> bytes:
    """Serialize QAT model into exact siglab_cnn.h little-endian binary format."""
    parts = [struct.pack("<IIII", MAGIC, VERSION, NUM_CLASSES, FLAGS)]

    # Stem: int8 w[16, 3, 3, 1], float s[16], float b[16]
    sw_q, sw_s = _quant_conv_oc(qat_model.stem.weight)  # [16, 1, 3, 3]
    sw_q_nhwc = np.ascontiguousarray(np.transpose(sw_q, (0, 2, 3, 1)))  # [16, 3, 3, 1]
    sb = qat_model.stem.bias.detach().cpu().numpy().astype("<f4")
    parts.extend([sw_q_nhwc.tobytes(), sw_s.astype("<f4").tobytes(), sb.tobytes()])

    # B1..B6 sequentially
    for blk in qat_model.blocks:
        dw_q, dw_s = _quant_conv_oc(blk.dw.weight)  # [c, 1, 3, 3]
        dw_q_c = np.ascontiguousarray(dw_q[:, 0, :, :])  # [c, 3, 3]
        dw_b = blk.dw.bias.detach().cpu().numpy().astype("<f4")
        parts.extend([dw_q_c.tobytes(), dw_s.astype("<f4").tobytes(), dw_b.tobytes()])

        pw_q, pw_s = _quant_conv_oc(blk.pw.weight)  # [oc, ic, 1, 1]
        pw_q_c = np.ascontiguousarray(pw_q[:, :, 0, 0])  # [oc, ic]
        pw_b = blk.pw.bias.detach().cpu().numpy().astype("<f4")
        parts.extend([pw_q_c.tobytes(), pw_s.astype("<f4").tobytes(), pw_b.tobytes()])

    # Head: float fc_w[18, 128], float fc_b[18]
    fc_w = np.ascontiguousarray(qat_model.fc.weight.detach().cpu().numpy().astype("<f4"))
    fc_b = np.ascontiguousarray(qat_model.fc.bias.detach().cpu().numpy().astype("<f4"))
    parts.extend([fc_w.tobytes(), fc_b.tobytes()])

    blob = b"".join(parts)
    assert len(blob) == 44184, f"Unexpected blob size: {len(blob)} != 44184"
    return blob


def parse_blob(blob: bytes) -> dict:
    """Parse siglab_cnn.bin back into raw typed arrays (verifies exact alignment & layout)."""
    off = 0
    magic, ver, nc, flags = struct.unpack_from("<IIII", blob, off)
    off += 16
    assert (magic, ver, nc, flags) == (MAGIC, VERSION, NUM_CLASSES, FLAGS), "Header mismatch!"

    def take_i8(shape):
        nonlocal off
        cnt = int(np.prod(shape))
        arr = np.frombuffer(blob, dtype=np.int8, count=cnt, offset=off).reshape(shape).copy()
        off += cnt
        return arr

    def take_f32(shape):
        nonlocal off
        assert off % 4 == 0, f"Unaligned float offset {off}!"
        cnt = int(np.prod(shape))
        arr = np.frombuffer(blob, dtype="<f4", count=cnt, offset=off).reshape(shape).copy()
        off += cnt * 4
        return arr

    d = {
        "stem": (take_i8((16, 3, 3, 1)), take_f32((16,)), take_f32((16,))),
        "blocks": [],
    }
    for ic, oc, st, res in BLOCK_SPEC:
        dw = (take_i8((ic, 3, 3)), take_f32((ic,)), take_f32((ic,)))
        pw = (take_i8((oc, ic)), take_f32((oc,)), take_f32((oc,)))
        d["blocks"].append((ic, oc, st, res, dw, pw))
    d["fc"] = (take_f32((NUM_CLASSES, 128)), take_f32((NUM_CLASSES,)))
    assert off == len(blob), f"Trailing bytes: {off} != {len(blob)}"
    return d


def _requant_relu6_int8(y: np.ndarray) -> np.ndarray:
    y = np.clip(y, np.float32(0.0), np.float32(6.0))
    return np.clip(np.rint(y / np.float32(SCALE_ACT)), 0, 127).astype(np.int8)


def infer_int8_blob_single(parsed: dict, tile_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact standalone integer-accumulator INT8 forward pass (mirrors C/NEON siglab_cnn.c).
    Uses int32 dot products, float32 dequant + bias (+ residual before ReLU6), int8 [0..127] requant.
    """
    assert tile_u8.shape == (64, 64) and tile_u8.dtype == np.uint8
    # q_in: [H, W, C] = [64, 64, 1], int8(int(u8) - 128)
    x_q = (tile_u8.astype(np.int16) - 128).astype(np.int8)[:, :, None]

    # Stem: Conv3x3 s=2 p=1, ic=1, oc=16
    sw, ss, sb = parsed["stem"]
    h_in, w_in, _ = x_q.shape
    pad = np.pad(x_q, ((1, 1), (1, 1), (0, 0)), mode="constant", constant_values=0)
    h_out, w_out = 32, 32
    y = np.zeros((h_out, w_out, 16), dtype=np.float32)
    for oy in range(h_out):
        iy = oy * 2
        for ox in range(w_out):
            ix = ox * 2
            patch = pad[iy:iy + 3, ix:ix + 3, 0].astype(np.int32)  # [3, 3]
            acc = np.sum(patch[None, :, :] * sw[:, :, :, 0].astype(np.int32), axis=(1, 2))
            y[oy, ox, :] = acc.astype(np.float32) * (np.float32(SCALE_IN) * ss) + sb
    cur = _requant_relu6_int8(y)

    # B1..B6
    for ic, oc, st, res, (dw_w, dw_s, dw_b), (pw_w, pw_s, pw_b) in parsed["blocks"]:
        hi, wi, _ = cur.shape
        ho, wo = hi // st, wi // st
        pad = np.pad(cur, ((1, 1), (1, 1), (0, 0)), mode="constant", constant_values=0)
        dw_out = np.zeros((ho, wo, ic), dtype=np.float32)
        dw_w32 = dw_w.astype(np.int32)
        for oy in range(ho):
            iy = oy * st
            for ox in range(wo):
                ix = ox * st
                patch = pad[iy:iy + 3, ix:ix + 3, :].astype(np.int32)  # [3, 3, ic]
                acc = np.sum(np.transpose(patch, (2, 0, 1)) * dw_w32, axis=(1, 2))
                dw_out[oy, ox, :] = acc.astype(np.float32) * (np.float32(SCALE_ACT) * dw_s) + dw_b
        mid = _requant_relu6_int8(dw_out)

        # PW 1x1: mid [ho, wo, ic] @ pw_w.T [ic, oc]
        acc_pw = mid.astype(np.int32).reshape(-1, ic) @ pw_w.astype(np.int32).T
        pw_out = acc_pw.astype(np.float32) * (np.float32(SCALE_ACT) * pw_s[None, :]) + pw_b[None, :]
        pw_out = pw_out.reshape(ho, wo, oc)
        if res:
            pw_out = pw_out + cur.astype(np.float32) * np.float32(SCALE_ACT)
        cur = _requant_relu6_int8(pw_out)

    # Head: GAP 4x4 -> Linear FP32
    gap = np.mean(cur.astype(np.float32) * np.float32(SCALE_ACT), axis=(0, 1))
    fc_w, fc_b = parsed["fc"]
    logits = (fc_w @ gap + fc_b).astype(np.float32)
    z = logits - np.max(logits)
    ex = np.exp(z)
    probs = (ex / np.sum(ex)).astype(np.float32)
    return probs, logits


def eval_int8_blob_torch(parsed: dict, tiles_u8: np.ndarray, device: torch.device, batch_size: int = 256) -> np.ndarray:
    """Exact bit-equivalent batched INT8 forward pass on GPU using parsed .bin weights."""
    def _conv_i32_scaled(x_q: torch.Tensor, w_q: torch.Tensor, s_in: float, s_w: torch.Tensor, b: torch.Tensor,
                         stride: int = 1, padding: int = 0, groups: int = 1) -> torch.Tensor:
        # Exact int32 products <= 128*127*3*3*96 < 1.4e7 << 2^24 float32 exact integer range!
        # Wait: for PW (ic=96), max abs sum = 127*127*96 = 1,548,288 < 2^24 (16,777,216), so FP32 holds int32 sums EXACTLY!
        acc = F.conv2d(x_q, w_q, None, stride=stride, padding=padding, groups=groups)
        return acc * (s_in * s_w.view(1, -1, 1, 1)) + b.view(1, -1, 1, 1)

    sw_np, ss_np, sb_np = parsed["stem"]
    sw = torch.from_numpy(np.transpose(sw_np, (0, 3, 1, 2)).astype(np.float32)).to(device)
    ss = torch.from_numpy(ss_np).to(device)
    sb = torch.from_numpy(sb_np).to(device)

    blks = []
    for ic, oc, st, res, (dww, dws, dwb), (pww, pws, pwb) in parsed["blocks"]:
        blks.append((
            ic, oc, st, res,
            torch.from_numpy(dww[:, None, :, :].astype(np.float32)).to(device),
            torch.from_numpy(dws).to(device),
            torch.from_numpy(dwb).to(device),
            torch.from_numpy(pww[:, :, None, None].astype(np.float32)).to(device),
            torch.from_numpy(pws).to(device),
            torch.from_numpy(pwb).to(device),
        ))
    fcw_np, fcb_np = parsed["fc"]
    fcw = torch.from_numpy(fcw_np).to(device)
    fcb = torch.from_numpy(fcb_np).to(device)

    N = len(tiles_u8)
    out_logits = np.empty((N, NUM_CLASSES), dtype=np.float32)
    with torch.no_grad():
        for i0 in range(0, N, batch_size):
            i1 = min(N, i0 + batch_size)
            xq = torch.from_numpy((tiles_u8[i0:i1].astype(np.float32) - 128.0)[:, None, :, :]).to(device)
            y = _conv_i32_scaled(xq, sw, SCALE_IN, ss, sb, stride=2, padding=1)
            cur = torch.clamp(torch.round(torch.clamp(y, 0.0, 6.0) / SCALE_ACT), 0.0, 127.0)
            for ic, oc, st, res, dww, dws, dwb, pww, pws, pwb in blks:
                y = _conv_i32_scaled(cur, dww, SCALE_ACT, dws, dwb, stride=st, padding=1, groups=ic)
                mid = torch.clamp(torch.round(torch.clamp(y, 0.0, 6.0) / SCALE_ACT), 0.0, 127.0)
                y = _conv_i32_scaled(mid, pww, SCALE_ACT, pws, pwb, stride=1, padding=0)
                if res:
                    y = y + cur * SCALE_ACT
                cur = torch.clamp(torch.round(torch.clamp(y, 0.0, 6.0) / SCALE_ACT), 0.0, 127.0)
            gap = (cur * SCALE_ACT).mean(dim=(2, 3))
            logits = F.linear(gap, fcw, fcb)
            out_logits[i0:i1] = logits.cpu().numpy()
    return out_logits


def write_weights_header(blob: bytes, path: Path) -> None:
    sha = hashlib.sha256(blob).hexdigest()
    lines = [
        "/* Auto-generated by OpenX6X00/tools/train_siglab_cnn.py - DO NOT EDIT BY HAND. */",
        f"/* Size: {len(blob)} bytes | SHA256: {sha} */",
        "#pragma once",
        "",
        "#include <stdint.h>",
        "",
        f"static const uint32_t SIGLAB_CNN_WEIGHTS_LEN = {len(blob)}u;",
        f"static const uint8_t __attribute__((aligned(16))) SIGLAB_CNN_WEIGHTS_BLOB[{len(blob)}] = {{",
    ]
    for i in range(0, len(blob), 16):
        chunk = ", ".join(f"0x{b:02X}" for b in blob[i:i + 16])
        lines.append(f"    {chunk},")
    lines.append("};")
    lines.append("")
    path.write_text("\n".join(lines), encoding="ascii")


def write_golden_vector(blob: bytes, parsed: dict, path: Path) -> float:
    """Create deterministic synthetic 64x64 uint8 test tile and record exact INT8 logits."""
    rng = np.random.default_rng(20261226)
    z, _ = generate_impaired_waveform(8, rng)  # FSK2 RTTY/SITOR/Packet realistic tile
    tile = build_stft_tile_np(z)
    probs, logits = infer_int8_blob_single(parsed, tile)
    sha = hashlib.sha256(blob).hexdigest()
    top = int(np.argmax(logits))

    # Cross-check GPU batched evaluator against strict int32 NumPy reference
    gpu_logits = eval_int8_blob_torch(parsed, tile[None, :, :], torch.device("cuda" if torch.cuda.is_available() else "cpu"))[0]
    max_diff = float(np.max(np.abs(logits - gpu_logits)))

    lines = [
        "# OpenX6X00 Turbo SigLab v3 INT8 CNN Golden Verification Vector",
        f"# blob_file: siglab_cnn.bin ({len(blob)} bytes)",
        f"# blob_sha256: {sha}",
        f"# sample_source: synthetic_fsk2_seed_20261226",
        f"# top_class: {top} ({CLASS_NAMES[top]})",
        f"# top_prob: {probs[top]:.8f}",
        f"# max_abs_diff_int32_vs_gpu_ref: {max_diff:.2e}",
        "",
        "TILE_U8_64X64_HEX:",
    ]
    for r in range(STFT_T):
        lines.append(" ".join(f"{v:02x}" for v in tile[r]))
    lines.append("")
    lines.append("LOGITS_18:")
    for c in range(NUM_CLASSES):
        lines.append(f"{c:2d} {CLASS_NAMES[c]:10s} {logits[c]:+.8f} {probs[c]:.8f}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="ascii")
    return max_diff


# ==============================================================================
# Tile augmentations (physics-preserving light SpecAugment + contrast + shift)
# ==============================================================================
def augment_batch_torch(x_u8: torch.Tensor) -> torch.Tensor:
    """x_u8: [B, 1, 64, 64] float in [0..255]. Returns normalized (u8-128)/128 tensor."""
    B = x_u8.shape[0]
    x = x_u8
    # Mild circular time shift (keeps periodicities intact; applied to 70% of batch)
    if torch.rand(1).item() < 0.70:
        shift = int(torch.randint(-8, 9, (1,)).item())
        if shift != 0:
            x = torch.roll(x, shifts=shift, dims=2)
    # Per-sample brightness & contrast jitter (simulates floor/percentile drift)
    if torch.rand(1).item() < 0.75:
        gain = torch.empty((B, 1, 1, 1), device=x.device).uniform_(0.90, 1.10)
        bias = torch.empty((B, 1, 1, 1), device=x.device).uniform_(-10.0, 10.0)
        x = x * gain + bias
    # Additive mild tile noise
    if torch.rand(1).item() < 0.65:
        x = x + torch.randn_like(x) * torch.empty((B, 1, 1, 1), device=x.device).uniform_(0.0, 5.0)
    # Light SpecAugment (1-2 time frames masked, 1-2 outer/random freq bins masked)
    if torch.rand(1).item() < 0.35:
        t0 = int(torch.randint(0, STFT_T - 2, (1,)).item())
        tw = int(torch.randint(1, 3, (1,)).item())
        mask = (torch.rand((B, 1, 1, 1), device=x.device) < 0.35)
        x_m = x.clone()
        x_m[:, :, t0:t0 + tw, :] = 10.0
        x = torch.where(mask, x_m, x)
    if torch.rand(1).item() < 0.25:
        f0 = int(torch.randint(0, STFT_F - 2, (1,)).item())
        mask = (torch.rand((B, 1, 1, 1), device=x.device) < 0.30)
        x_m = x.clone()
        x_m[:, :, :, f0:f0 + 1] = 10.0
        x = torch.where(mask, x_m, x)
    x = torch.clamp(torch.round(x), 0.0, 255.0)
    return (x - 128.0) * SCALE_IN


# ==============================================================================
# Zero-shot SigIDWiki evaluation (STRICTLY HELD OUT, NEVER TRAINED ON)
# Matches siglab_audio.c 63-tap Hilbert + centroid downconv + Butterworth LPF
# ==============================================================================
def eval_sigidwiki(parsed: dict, sample_dir: Path, device: torch.device):
    if not sample_dir.exists():
        print(f"\nSigIDWiki dir missing: {sample_dir}")
        return
    print("\n================ ZERO-SHOT HELD-OUT SIGIDWIKI REAL OFF-AIR EVAL ================")
    print(f"{'Sample':10s} | {'Expect':10s} | {'Pred (multi)':10s} | Conf | OK? | {'Top-2':16s} | {'Top-3':16s} | fc_hz | n_win")
    print("-" * 110)

    passed = 0
    top3_hit = 0
    total = 0

    for name, expect in SIGIDWIKI_CASES:
        fpath = sample_dir / f"{name}.f32"
        if not fpath.exists():
            print(f"{name:10s} | MISSING")
            continue
        aud = np.fromfile(fpath, dtype="<f4")
        # 63-tap antisymmetric Kaiser Hilbert (matching siglab_audio.c!)
        im = np.convolve(aud, HILB_63, mode="same")
        analytic = (aud + 1j * im).astype(np.complex64)

        # Estimate centroid & OBW99 inside [120..3200 Hz] (matching siglab_audio.c!)
        win_n = min(len(aud), 4096)
        # Skip initial silence if needed
        e_max = float(np.max(np.abs(aud))) + 1e-12
        psd_acc = np.zeros(4096, dtype=np.float64)
        cnt = 0
        for s0 in range(0, max(1, len(aud) - 4096 + 1), 2048):
            seg = aud[s0:s0 + 4096]
            if len(seg) < 4096:
                continue
            if float(np.std(seg)) < 0.01 * e_max:
                continue
            X = np.fft.rfft(seg * np.hanning(4096))
            psd_acc[:len(X)] += (X.real * X.real + X.imag * X.imag)
            cnt += 1
        if cnt == 0:
            X = np.fft.rfft(aud[:win_n] * np.hanning(win_n), n=4096)
            psd_acc[:len(X)] = X.real * X.real + X.imag * X.imag
            cnt = 1
        psd = psd_acc[:2049] / cnt
        bin_hz = FS / 4096.0
        nb0, nb1 = int(120.0 / bin_hz), int(3200.0 / bin_hz)
        band = psd[nb0:nb1 + 1]
        noise_lin = float(np.percentile(band, 18.0))
        ex = np.maximum(band - noise_lin * 5.0, 0.0)
        tot_ex = float(np.sum(ex))
        freqs_b = np.arange(nb0, nb1 + 1) * bin_hz
        if tot_ex > 1e-15:
            fc = float(np.clip(np.sum(ex * freqs_b) / tot_ex, 250.0, 2800.0))
            csum = np.cumsum(ex)
            ol = int(np.searchsorted(csum, 0.005 * tot_ex))
            oh = int(np.searchsorted(csum, 0.995 * tot_ex))
            obw = max(160.0, float(oh - ol + 1) * bin_hz)
        else:
            fc = float(np.clip((nb0 + int(np.argmax(band))) * bin_hz, 250.0, 2800.0))
            obw = 2400.0

        t = np.arange(len(analytic), dtype=np.float64) / FS
        bb = (analytic * np.exp(-1j * 2.0 * np.pi * fc * t)).astype(np.complex64)
        lpf_hz = float(np.clip(0.65 * obw, 140.0, 1800.0))
        bb = _butter_lpf(bb, lpf_hz, order=2)

        # Slide 28736-sample windows (hop 11025 = 1.0 s)
        tiles = []
        if len(bb) <= N_SAMPLES:
            tiles.append(build_stft_tile_np(bb))
        else:
            for s0 in range(0, len(bb) - N_SAMPLES + 1, 11025):
                seg = bb[s0:s0 + N_SAMPLES]
                if float(np.std(seg)) < 0.02 * float(np.std(bb)):
                    continue
                tiles.append(build_stft_tile_np(seg))
            if not tiles:
                tiles.append(build_stft_tile_np(bb[:N_SAMPLES]))

        tiles_arr = np.stack(tiles, axis=0)
        logits = eval_int8_blob_torch(parsed, tiles_arr, device)
        z = logits - logits.max(axis=1, keepdims=True)
        ex_p = np.exp(z)
        probs = (ex_p / ex_p.sum(axis=1, keepdims=True)).mean(axis=0)
        order = np.argsort(-probs)
        pred = int(order[0])
        ok = (pred == expect)
        if ok:
            passed += 1
        if expect in order[:3]:
            top3_hit += 1
        total += 1
        t2 = f"{CLASS_NAMES[order[1]]} ({probs[order[1]]*100:.0f}%)"
        t3 = f"{CLASS_NAMES[order[2]]} ({probs[order[2]]*100:.0f}%)"
        print(f"{name:10s} | {CLASS_NAMES[expect]:10s} | {CLASS_NAMES[pred]:10s} | {probs[pred]*100:3.0f}% | {'OK ' if ok else 'MIS'} | {t2:16s} | {t3:16s} | {fc:5.0f} | {len(tiles):2d}")

    print("-" * 110)
    print(f"REAL SIGIDWIKI ZERO-SHOT: Top-1 = {passed}/{total} ({100.0*passed/max(total,1):.1f}%) | Top-3 = {top3_hit}/{total} ({100.0*top3_hit/max(total,1):.1f}%)")


# ==============================================================================
# Training loop
# ==============================================================================
def eval_model_fp(model: nn.Module, x_val: torch.Tensor, y_val: torch.Tensor, batch_size: int = 256) -> tuple[float, np.ndarray]:
    model.eval()
    preds = np.empty(len(y_val), dtype=np.int64)
    with torch.no_grad():
        for i0 in range(0, len(y_val), batch_size):
            i1 = min(len(y_val), i0 + batch_size)
            bx = (x_val[i0:i1].float() - 128.0) * SCALE_IN
            out = model(bx)
            preds[i0:i1] = out.argmax(dim=1).cpu().numpy()
    acc = float(np.mean(preds == y_val.cpu().numpy()))
    return acc, preds


def print_per_class_report(y_true: np.ndarray, y_pred: np.ndarray, title: str):
    print(f"\n--- {title} (Overall: {100.0*np.mean(y_true==y_pred):.2f}%) ---")
    for c in range(NUM_CLASSES):
        m = (y_true == c)
        acc = 100.0 * np.mean(y_pred[m] == c)
        # Top confusion
        wrong = y_pred[m & (y_pred != c)]
        conf_str = ""
        if len(wrong) > 0:
            vals, cnts = np.unique(wrong, return_counts=True)
            k = int(np.argmax(cnts))
            conf_str = f"  top_miss={CLASS_NAMES[vals[k]]}({cnts[k]})"
        print(f"  {c:2d} {CLASS_NAMES[c]:10s}: {acc:6.2f}% ({int(np.sum(y_pred[m]==c)):3d}/{int(np.sum(m)):3d}){conf_str}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-per-class", type=int, default=2000)
    ap.add_argument("--val-per-class", type=int, default=250)
    ap.add_argument("--fp32-epochs", type=int, default=60)
    ap.add_argument("--qat-epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]  # OpenX6X00/
    out_bin = repo_root / "tools" / "siglab_cnn.bin"
    out_hdr = repo_root / "src" / "siglab_cnn_weights.h"
    out_golden = repo_root / "tools" / "cnn_golden.txt"
    sigid_dir = Path("C:/Users/Arzos/AppData/Local/hermes/cache/scratch/sigidwiki_samples")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    assert torch.cuda.is_available(), "CUDA GPU required!"
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    print(f"Device: {torch.cuda.get_device_name(0)} (cap {torch.cuda.get_device_capability(0)}) | torch {torch.__version__}")

    # 1. Generate synthetic Watterson HF train & val datasets
    print(f"\n[1/5] Generating Watterson HF datasets ({args.train_per_class}/cls train, {args.val_per_class}/cls val)...")
    train_tiles, train_labels, _ = generate_dataset(args.train_per_class, args.seed, device, workers=args.workers, desc="train")
    val_tiles, val_labels, val_snrs = generate_dataset(args.val_per_class, args.seed + 10000, device, workers=args.workers, desc="val  ")

    # Keep datasets directly in VRAM (150 MB out of 11 GB!) for blazing-fast epochs
    x_tr = torch.from_numpy(train_tiles).unsqueeze(1).to(device)  # uint8 [N, 1, 64, 64]
    y_tr = torch.from_numpy(train_labels).to(device)
    x_va = torch.from_numpy(val_tiles).unsqueeze(1).to(device)
    y_va = torch.from_numpy(val_labels).to(device)
    N_tr = len(y_tr)

    # 2. Stage 1: FP32 + BatchNorm training
    print(f"\n[2/5] Training FP32+BN SigLabCNN for {args.fp32_epochs} epochs...")
    model = SigLabCNNFP32(dropout=0.15).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  FP32 model params (incl. BN): {n_params:,}")
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.fp32_epochs, eta_min=2e-4)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_fp32_acc = 0.0
    best_fp32_state = None
    t_s1 = time.time()
    for ep in range(1, args.fp32_epochs + 1):
        model.train()
        perm = torch.randperm(N_tr, device=device)
        loss_sum = 0.0
        steps = 0
        for i0 in range(0, N_tr, args.batch_size):
            idx = perm[i0:i0 + args.batch_size]
            bx = augment_batch_torch(x_tr[idx].float())
            by = y_tr[idx]
            opt.zero_grad(set_to_none=True)
            out = model(bx)
            loss = crit(out, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            loss_sum += float(loss.item())
            steps += 1
        sched.step()
        if ep % 5 == 0 or ep == 1 or ep >= args.fp32_epochs - 4:
            val_acc, _ = eval_model_fp(model, x_va, y_va)
            if val_acc > best_fp32_acc:
                best_fp32_acc = val_acc
                best_fp32_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"  FP32 ep {ep:2d}/{args.fp32_epochs} | loss={loss_sum/steps:.4f} | val_acc={100*val_acc:6.2f}% | best={100*best_fp32_acc:6.2f}% | lr={sched.get_last_lr()[0]:.5f} | {time.time()-t_s1:.1f}s", flush=True)

    model.load_state_dict(best_fp32_state)
    fp32_acc, fp32_preds = eval_model_fp(model, x_va, y_va)
    print(f"  Best FP32 val_acc: {100*fp32_acc:.2f}%")

    # 3. Stage 2: Fold BN -> Exact INT8 QAT fine-tuning
    print(f"\n[3/5] Folding BatchNorm & running exact INT8 QAT for {args.qat_epochs} epochs...")
    qat = SigLabCNNQAT(model, dropout=0.05).to(device)
    init_qat_acc, _ = eval_model_fp(qat, x_va, y_va)
    init_blob = export_blob_bytes(qat)
    init_int8_logits = eval_int8_blob_torch(parse_blob(init_blob), val_tiles, device)
    init_int8_acc = float(np.mean(init_int8_logits.argmax(axis=1) == val_labels))
    print(f"  Post-BN-fold initial: QAT_fq={100*init_qat_acc:.2f}% | exact_INT8={100*init_int8_acc:.2f}%")

    opt_q = torch.optim.AdamW(qat.parameters(), lr=3e-4, weight_decay=1e-4)
    sched_q = torch.optim.lr_scheduler.CosineAnnealingLR(opt_q, T_max=args.qat_epochs, eta_min=1e-5)
    crit_q = nn.CrossEntropyLoss(label_smoothing=0.03)

    best_int8_acc = init_int8_acc
    best_blob = init_blob
    t_s2 = time.time()
    for ep in range(1, args.qat_epochs + 1):
        qat.train()
        perm = torch.randperm(N_tr, device=device)
        loss_sum = 0.0
        steps = 0
        for i0 in range(0, N_tr, args.batch_size):
            idx = perm[i0:i0 + args.batch_size]
            bx = augment_batch_torch(x_tr[idx].float())
            by = y_tr[idx]
            opt_q.zero_grad(set_to_none=True)
            out = qat(bx)
            loss = crit_q(out, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(qat.parameters(), 1.0)
            opt_q.step()
            loss_sum += float(loss.item())
            steps += 1
        sched_q.step()
        blob_ep = export_blob_bytes(qat)
        int8_logits = eval_int8_blob_torch(parse_blob(blob_ep), val_tiles, device)
        int8_acc = float(np.mean(int8_logits.argmax(axis=1) == val_labels))
        if int8_acc > best_int8_acc:
            best_int8_acc = int8_acc
            best_blob = blob_ep
        print(f"  QAT  ep {ep:2d}/{args.qat_epochs} | loss={loss_sum/steps:.4f} | exact_INT8={100*int8_acc:6.2f}% | best={100*best_int8_acc:6.2f}% | lr={sched_q.get_last_lr()[0]:.6f} | {time.time()-t_s2:.1f}s", flush=True)

    # 4. Write binary blob, C header, and golden verification vector
    print(f"\n[4/5] Exporting artifacts...")
    out_bin.write_bytes(best_blob)
    write_weights_header(best_blob, out_hdr)
    parsed = parse_blob(best_blob)
    max_diff = write_golden_vector(best_blob, parsed, out_golden)
    sha = hashlib.sha256(best_blob).hexdigest()
    print(f"  Wrote {out_bin} ({len(best_blob)} bytes, SHA256={sha[:16]}...)")
    print(f"  Wrote {out_hdr}")
    print(f"  Wrote {out_golden} (strict int32 vs GPU ref max |dlogit| = {max_diff:.2e})")

    # 5. Final evaluation from reloaded .bin file
    print(f"\n[5/5] Verifying reloaded {out_bin.name}...")
    reloaded = parse_blob(out_bin.read_bytes())
    final_logits = eval_int8_blob_torch(reloaded, val_tiles, device)
    final_preds = final_logits.argmax(axis=1)
    print(f"  FP32 val: {100*fp32_acc:.2f}% | Exact INT8 (.bin) val: {100*np.mean(final_preds==val_labels):.2f}% | Drop: {100*(fp32_acc - np.mean(final_preds==val_labels)):+.2f}%")
    # SNR breakdown on non-NOISE classes
    non_n = (val_labels != 0)
    for lo, hi in [(-5.0, 5.0), (5.0, 15.0), (15.0, 30.0)]:
        m = non_n & (val_snrs >= lo) & (val_snrs < hi)
        if np.any(m):
            print(f"    SNR [{lo:+4.0f}, {hi:+4.0f}) dB: {100*np.mean(final_preds[m]==val_labels[m]):6.2f}% ({int(np.sum(final_preds[m]==val_labels[m]))}/{int(np.sum(m))})")
    print_per_class_report(val_labels, final_preds, "Synthetic Watterson Val (Exact INT8 from .bin)")

    eval_sigidwiki(reloaded, sigid_dir, device)


if __name__ == "__main__":
    main()
