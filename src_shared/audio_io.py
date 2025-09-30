import os, hashlib
import numpy as np
import soundfile as sf
import librosa

def sha256_of_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1<<20), b""):
            h.update(chunk)
    return h.hexdigest()

def read_mono(path: str, sr: int):
    y, sr_out = librosa.load(path, sr=sr, mono=True)
    return y.astype(np.float32), sr_out

def write_wav(path: str, y: np.ndarray, sr: int):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sf.write(path, y, sr)

def simple_lufsish(y: np.ndarray, target_lufs: float = -14.0) -> np.ndarray:
    # crude loudness normalize: scale RMS to target; clamp gain a bit
    rms = np.sqrt(np.mean(y**2) + 1e-12)
    target_rms = 10 ** (target_lufs / 20.0) * 0.5
    g = np.clip(target_rms / max(rms, 1e-6), 0.1, 8.0)
    z = y * g
    peak = np.max(np.abs(z)) + 1e-9
    if peak > 1.0:
        z = z / peak
    return z.astype(np.float32)