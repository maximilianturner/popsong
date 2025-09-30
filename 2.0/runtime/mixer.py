from __future__ import annotations
import numpy as np

def mix_to_len(bed: np.ndarray, events: list, sr: int) -> np.ndarray:
    y = bed.copy()
    for off, s in events:
        end = min(len(y), off + len(s))
        if end <= off: continue
        n = end - off
        y[off:end] += s[:n]
    return limiter(y, thresh=0.98)

def limiter(y: np.ndarray, thresh: float = 0.98, lookahead_ms: int = 5, sr: int = 44100) -> np.ndarray:
    n = max(1, int(lookahead_ms * sr / 1000))
    if n >= len(y): n = len(y)-1
    # simple soft clipper + lookahead peak
    env = np.maximum.accumulate(np.abs(y))
    env = np.maximum(env, 1e-6)
    g = np.minimum(1.0, thresh / env)
    return (y * g).astype(np.float32)
