# runtime/noise_floor.py
from __future__ import annotations
import os, random
import numpy as np
import pandas as pd
import soundfile as sf
import librosa

def _load_slice(path, start_s, end_s, sr):
    with sf.SoundFile(path, "r") as f:
        f.seek(int(start_s * f.samplerate))
        n = max(1, int((end_s - start_s) * f.samplerate))
        y = f.read(n, dtype="float32", always_2d=False)
    if y.ndim > 1: y = y.mean(axis=1).astype(np.float32)
    m = float(np.max(np.abs(y)) + 1e-9)
    return (y / m).astype(np.float32)

def granular_texture(df: pd.DataFrame, sr: int, dur_s: float, grains=2000, grain_ms=35, density=14) -> np.ndarray:
    """Purely sample-derived airy bed: many tiny grains from random FEED segments."""
    out = np.zeros(int(sr*dur_s), dtype=np.float32)
    g = max(8, int(grain_ms * sr / 1000))
    w = np.hanning(g).astype(np.float32)
    for _ in range(int(grains)):
        row = df.sample(1).iloc[0]
        y = _load_slice(row["file"], row["start_s"], row["end_s"], sr)
        if len(y) < g: continue
        i = random.randint(0, max(0, len(y) - g))
        grain = y[i:i+g] * w
        t = random.randint(0, max(0, len(out)-g-1))
        out[t:t+g] += grain
    # normalize softly
    m = float(np.percentile(np.abs(out), 99) + 1e-9)
    return (out / m * 0.2).astype(np.float32)  # keep it gentle

def spectral_shaped_texture(df: pd.DataFrame, sr: int, dur_s: float, n_fft=1024, hop=256) -> np.ndarray:
    """Derive an average spectrum from a random FEED slice, impose random phase."""
    row = df.sample(1).iloc[0]
    y = _load_slice(row["file"], row["start_s"], row["end_s"], sr)
    if len(y) < sr//2:
        y = np.pad(y, (0, sr//2 - len(y)))
    # take a few frames of magnitude spectrum
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop)) + 1e-9
    mag = np.median(S, axis=1)  # average spectral envelope
    # build random-phase noise with that magnitude
    T = int(np.ceil(dur_s * sr / hop))
    Z = np.zeros((len(mag), T), dtype=np.complex64)
    for t in range(T):
        phase = np.exp(1j * 2*np.pi * np.random.rand(len(mag))).astype(np.complex64)
        Z[:, t] = mag.astype(np.float32) * phase
    y_tex = librosa.istft(Z, hop_length=hop, length=int(sr*dur_s)).astype(np.float32)
    # gentle normalize
    m = float(np.percentile(np.abs(y_tex), 99) + 1e-9)
    return (y_tex / m * 0.15).astype(np.float32)

def blend(base: np.ndarray, pad: np.ndarray, level_db: float = -30.0) -> np.ndarray:
    g = float(10.0 ** (level_db / 20.0))
    n = min(len(base), len(pad))
    out = base.copy()
    out[:n] += g * pad[:n]
    return out.astype(np.float32)