"""Parakeet-Ultra-inspired real-world acoustic & speaker-playback augmentations.

Pure NumPy/FFT (fast ~1-2 ms/clip, zero extra deps) simulating:
- Speed perturbation (0.92x - 1.08x)
- Room reverberation (synthetic exponentially decaying RIR, RT60 0.10-0.45s)
- Speaker / microphone bandpass EQ & spectral tilt (laptop/phone speakers, far-field mics)
- Realistic colored ambient noise (pink/brown/white room hum + non-stationary bursts, SNR 12-35 dB)
- Dynamic volume & soft-clipping jitter (-10 dB to +6 dB)
"""

from __future__ import annotations

import math
import random
import numpy as np


def _speed_perturb(wav: np.ndarray, speed: float, max_len: int = 28 * 16000) -> np.ndarray:
    n = len(wav)
    new_n = int(round(n / speed))
    if new_n < 1600 or new_n > max_len:
        return wav
    x_old = np.linspace(0.0, 1.0, n, dtype=np.float32)
    x_new = np.linspace(0.0, 1.0, new_n, dtype=np.float32)
    return np.interp(x_new, x_old, wav).astype(np.float32)


def _apply_room_reverb(wav: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Convolve with a lightweight synthetic Room Impulse Response (direct + early + diffuse tail)."""
    rt60 = float(rng.uniform(0.10, 0.45))
    rir_len = int(sr * min(0.32, rt60))
    if rir_len < 64:
        return wav
    t = np.arange(rir_len, dtype=np.float32) / float(sr)
    decay = np.exp(-6.907755 * t / max(0.05, rt60)).astype(np.float32)
    tail = rng.standard_normal(rir_len).astype(np.float32) * decay
    # Mild low-pass smoothing on reverb tail (rooms absorb highs faster)
    tail = np.convolve(tail, np.array([0.25, 0.5, 0.25], dtype=np.float32), mode="same")
    tail_norm = float(np.sqrt(np.sum(tail * tail) + 1e-12))
    wet = float(rng.uniform(0.15, 0.45))
    rir = tail * (wet / tail_norm)
    rir[0] += 1.0
    # Add 2-4 early reflections (5ms - 35ms)
    for _ in range(int(rng.integers(2, 5))):
        d = int(rng.uniform(0.005, 0.035) * sr)
        if d < rir_len:
            rir[d] += float(rng.uniform(-0.35, 0.35))

    n_fft = 1 << (len(wav) + rir_len - 1).bit_length()
    out = np.fft.irfft(np.fft.rfft(wav, n=n_fft) * np.fft.rfft(rir, n=n_fft), n=n_fft)[: len(wav)]
    # Normalize RMS back to original to avoid huge gain swings
    rms_in = float(np.sqrt(np.mean(wav * wav) + 1e-10))
    rms_out = float(np.sqrt(np.mean(out * out) + 1e-10))
    return (out * (rms_in / rms_out)).astype(np.float32)


def _apply_speaker_eq(wav: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Simulate laptop/phone speakers or far-field mics via smooth FFT bandpass + tilt."""
    n = len(wav)
    n_fft = 1 << (n - 1).bit_length()
    spec = np.fft.rfft(wav, n=n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr).astype(np.float32)

    # Smooth high-pass (cuts bass below 100-450 Hz like small speakers)
    hp = float(rng.uniform(100.0, 450.0))
    hp_resp = 1.0 / np.sqrt(1.0 + (hp / np.maximum(freqs, 1.0)) ** 4)
    # Smooth low-pass (cuts highs above 3200-6800 Hz like mics/speakers)
    lp = float(rng.uniform(3200.0, 6800.0))
    lp_resp = 1.0 / np.sqrt(1.0 + (freqs / lp) ** 4)
    # Gentle spectral tilt (+/- 3 dB across log-freq)
    tilt_db = float(rng.uniform(-3.0, 3.0))
    norm_f = np.log2(np.maximum(freqs, 100.0) / 1000.0)
    tilt = 10.0 ** (tilt_db * np.clip(norm_f, -2.5, 2.5) / 40.0)

    resp = (hp_resp * lp_resp * tilt).astype(np.float32)
    out = np.fft.irfft(spec * resp, n=n_fft)[:n]
    rms_in = float(np.sqrt(np.mean(wav * wav) + 1e-10))
    rms_out = float(np.sqrt(np.mean(out * out) + 1e-10))
    return (out * (rms_in / rms_out)).astype(np.float32)


def _colored_noise(n: int, color: str, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n).astype(np.float32)
    if color == "white":
        return white
    n_fft = 1 << (n - 1).bit_length()
    spec = np.fft.rfft(white, n=n_fft)
    freqs = np.fft.rfftfreq(n_fft)
    freqs[0] = 1.0
    if color == "pink":
        spec = spec / np.sqrt(freqs)
    else:  # brown / room rumble
        spec = spec / np.maximum(freqs, 1e-3)
    noise = np.fft.irfft(spec, n=n_fft)[:n].astype(np.float32)
    return noise


def _apply_ambient_noise(wav: np.ndarray, rng: np.random.Generator, snr_range: tuple[float, float] = (12.0, 34.0)) -> np.ndarray:
    n = len(wav)
    color = ("pink", "brown", "white")[int(rng.integers(0, 3))]
    noise = _colored_noise(n, color, rng)
    # 30% chance of non-stationary modulation (mimics distant TV/chatter/clicks)
    if rng.random() < 0.30:
        env_len = max(4, n // 4000)
        env = np.interp(
            np.linspace(0.0, 1.0, n, dtype=np.float32),
            np.linspace(0.0, 1.0, env_len, dtype=np.float32),
            rng.uniform(0.2, 1.8, size=env_len).astype(np.float32),
        )
        noise = noise * env
    rms_sig = float(np.sqrt(np.mean(wav * wav) + 1e-10))
    rms_noi = float(np.sqrt(np.mean(noise * noise) + 1e-10))
    snr_db = float(rng.uniform(snr_range[0], snr_range[1]))
    scale = (rms_sig / rms_noi) / (10.0 ** (snr_db / 20.0))
    return (wav + noise * scale).astype(np.float32)


def augment_waveform(
    wav: np.ndarray,
    sr: int = 16000,
    mode: str = "basic",
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply waveform augmentation.

    Modes:
    - 'basic': mild gain + white noise (v2/v3 style)
    - 'parakeet': full speaker-playback / room-reverb / EQ / colored noise / speed perturbation
    - 'speaker_eval': deterministic realistic speaker-to-mic degradation for robustness benchmarking
    """
    if rng is None:
        rng = np.random.default_rng()

    if mode == "basic":
        if rng.random() < 0.5:
            wav = wav * float(10.0 ** (rng.uniform(-4.0, 4.0) / 20.0))
        if rng.random() < 0.35:
            rms = float(np.sqrt(np.mean(wav * wav) + 1e-10))
            snr_db = float(rng.uniform(25.0, 45.0))
            wav = wav + rng.standard_normal(len(wav)).astype(np.float32) * (rms / (10.0 ** (snr_db / 20.0)))
        return np.clip(wav, -1.0, 1.0).astype(np.float32)

    if mode == "speaker_eval":
        # Always simulate laptop speaker -> room reverb -> mic + pink room noise (~18 dB SNR)
        out = _apply_speaker_eq(wav, sr, rng)
        out = _apply_room_reverb(out, sr, rng)
        out = _apply_ambient_noise(out, rng, snr_range=(16.0, 22.0))
        out = out * float(10.0 ** (rng.uniform(-6.0, -1.0) / 20.0))
        return np.clip(out, -1.0, 1.0).astype(np.float32)

    # 'parakeet' (25% clean) vs 'parakeet_cool' (50% clean, cooldown sharpening)
    clean_prob = 0.50 if mode == "parakeet_cool" else 0.25
    if rng.random() < clean_prob:
        if rng.random() < 0.4:
            wav = wav * float(10.0 ** (rng.uniform(-3.0, 3.0) / 20.0))
        return np.clip(wav, -1.0, 1.0).astype(np.float32)

    out = wav
    # 1. Speed perturbation (35%)
    if rng.random() < 0.35:
        out = _speed_perturb(out, float(rng.uniform(0.92, 1.08)))
    # 2. Speaker/mic bandpass EQ (40%)
    if rng.random() < 0.40:
        out = _apply_speaker_eq(out, sr, rng)
    # 3. Room reverb (35%)
    if rng.random() < 0.35:
        out = _apply_room_reverb(out, sr, rng)
    # 4. Colored ambient noise (50%)
    if rng.random() < 0.50:
        out = _apply_ambient_noise(out, rng, snr_range=(12.0, 34.0))
    # 5. Dynamic volume + gentle soft-clipping (55%)
    if rng.random() < 0.55:
        gain = float(10.0 ** (rng.uniform(-10.0, 5.0) / 20.0))
        out = out * gain
        if float(np.max(np.abs(out))) > 0.98:
            out = np.tanh(out).astype(np.float32)
    return np.clip(out, -1.0, 1.0).astype(np.float32)
