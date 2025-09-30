from __future__ import annotations
import os, yaml, numpy as np, pandas as pd, soundfile as sf, faiss
from dataclasses import dataclass
from typing import List, Tuple
_rng = np.random.default_rng()

def _env_fade(y: np.ndarray, sr: int, ms: int = 8) -> np.ndarray:
    n = max(1, int(ms*sr/1000))
    w = np.linspace(0,1,n, dtype=np.float32)
    y = y.copy()
    y[:n] *= w
    y[-n:] *= w[::-1]
    return y

@dataclass
class PercConfig:
    hits_per_tile: Tuple[int,int]
    gain: float  # linear
    win_ms: int

class MicroIndex:
    def __init__(self, base_dir: str):
        pq = os.path.join(base_dir, "micro.parquet")
        ann= os.path.join(base_dir, "ann", "emb_micro.index")
        self.df = pd.read_parquet(pq)
        self.index = faiss.read_index(ann)
        self.X = np.stack(self.df["emb"].apply(lambda x: np.asarray(x, dtype=np.float32)).values)
        faiss.normalize_L2(self.X)

    def sample(self, k: int = 1):
        idx = _rng.integers(0, len(self.df), size=k)
        return self.df.iloc[idx]

def load_config(conf_path: str) -> PercConfig:
    conf = yaml.safe_load(open(conf_path))
    p = conf.get("perc", {})
    lo, hi = p.get("hits_per_tile", [6, 12])
    gain_db = float(p.get("gain_db", -6.0))
    win_ms = int(p.get("micro_win_ms", 160))
    return PercConfig((int(lo), int(hi)), 10.0**(gain_db/20.0), win_ms)

def render_events(index_dir: str, conf_path: str, sr: int, tile_len_s: float) -> List[Tuple[int, np.ndarray]]:
    cfg = load_config(conf_path)
    mi = MicroIndex(os.path.join(index_dir, ""))  # ensure trailing slash ok
    n_hits = int(_rng.integers(cfg.hits_per_tile[0], cfg.hits_per_tile[1]+1))
    events = []
    for _ in range(n_hits):
        row = mi.sample(1).iloc[0]
        # load micro slice
        y, sr0 = sf.read(row["file"], always_2d=False)
        if y.ndim>1: y = y.mean(axis=1)
        i = max(0, int((row["t"] - cfg.win_ms/2000.0) * sr0))
        j = i + int(cfg.win_ms * sr0 / 1000)
        s = y[i:j]
        if sr0 != sr:
            import librosa
            s = librosa.resample(s.astype(np.float32), orig_sr=sr0, target_sr=sr)
        s = _env_fade(s.astype(np.float32), sr)
        s *= cfg.gain
        # schedule at a random time within tile (avoid first ~100ms)
        offset = int(_rng.uniform(0.1, max(0.1, tile_len_s-0.05)) * sr)
        events.append((offset, s))
    # sort by time for saner mixing
    events.sort(key=lambda x: x[0])
    return events