# runtime/transforms.py
from __future__ import annotations
import numpy as np
import random
import soundfile as sf
import librosa

# Phase-vocoder time-stretch
def time_stretch(y, rate):
    return stretch(y, rate)

def stretch(y, rate):
    if abs(rate - 1.0) < 1e-6: return y.astype(np.float32, copy=False)
    try:
        import pyrubberband as prb
        return prb.time_stretch(y.astype(np.float32, copy=False), 44100, float(rate))
    except Exception:
        import librosa
        return librosa.effects.time_stretch(y.astype(np.float32, copy=False), rate=float(rate)).astype(np.float32)

def pitch(y, sr, semitones):
    if abs(float(semitones)) < 1e-6: return y.astype(np.float32, copy=False)
    try:
        import pyrubberband as prb
        return prb.pitch_shift(y.astype(np.float32, copy=False), sr, float(semitones))
    except Exception:
        import librosa
        return librosa.effects.pitch_shift(y.astype(np.float32, copy=False), sr=sr, n_steps=float(semitones)).astype(np.float32)

# Simple granular synthesis (cloud)
def granular(y: np.ndarray, sr: int, grain_ms: int = 80, density: int = 8, dur_s: float | None = None) -> np.ndarray:
    """Granular cloud from source y."""
    if dur_s is None:
        dur_s = len(y) / sr
    g = max(16, int(grain_ms * sr / 1000))
    hop = max(1, int(sr / max(1, density)))
    out = np.zeros(int(dur_s * sr), dtype=np.float32)
    if len(y) < g:
        return out
    w = np.hanning(g).astype(np.float32)
    y = y.astype(np.float32, copy=False)
    for t in range(0, len(out) - g, hop):
        i = random.randint(0, max(0, len(y) - g))
        out[t:t+g] += y[i:i+g] * w
    m = float(np.max(np.abs(out)) + 1e-9)
    return (out / m).astype(np.float32)

# Simple additive “modal drone”
def modal_drone(sr: int, f0: float, dur_s: float, harms=(1,2,3,5), amp: float = 0.2) -> np.ndarray:
    t = np.linspace(0, dur_s, int(sr * dur_s), endpoint=False, dtype=np.float32)
    y = np.zeros_like(t, dtype=np.float32)
    for h in harms:
        a = amp / max(1.0, float(h))
        y += a * np.sin(2 * np.pi * (h * f0) * t + 2 * np.pi * random.random()).astype(np.float32)
    m = float(np.max(np.abs(y)) + 1e-9)
    return (y / m).astype(np.float32)

# Convolution reverb (time-domain; fine for short IRs)
def convolve(y: np.ndarray, ir_path: str, wet: float = 0.2) -> np.ndarray:
    try:
        ir, sr_ir = sf.read(ir_path, always_2d=False)
    except Exception:
        return y.astype(np.float32, copy=False)
    if ir.ndim > 1:
        ir = ir.mean(axis=1)
    ir = ir.astype(np.float32, copy=False)
    y = y.astype(np.float32, copy=False)
    z = np.convolve(y, ir, mode="full")[:len(y)].astype(np.float32, copy=False)
    m = float(np.max(np.abs(z)) + 1e-9)
    z = z / m
    return ((1.0 - float(wet)) * y + float(wet) * z).astype(np.float32, copy=False)
