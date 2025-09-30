from __future__ import annotations
import numpy as np
import openl3

def sliding_openl3(y: np.ndarray, sr: int, hop_s: float = 0.10,
                   content_type: str="music", embedding_size: int=512) -> tuple[np.ndarray, float]:
    """
    Returns (E, hop_s): E shape (T, D). Uses openl3 framing internally.
    """
    emb, ts = openl3.get_audio_embedding(y, sr, content_type=content_type, embedding_size=embedding_size)
    # openl3 returns variable-rate frames; we’ll downsample to ~hop_s using stride
    # but typically openl3 already ≈ 0.1s hop; to be safe, just return emb
    E = emb.astype(np.float32)
    return E, (ts[1]-ts[0]) if len(ts) > 1 else hop_s