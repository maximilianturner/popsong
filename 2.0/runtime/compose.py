from __future__ import annotations
import os, json, numpy as np, pandas as pd, soundfile as sf, faiss
from src_shared.audio_io import read_mono
from runtime.objectives import timbre_likelihood, novelty_vs_recent

def _load_slice(path, start_s, end_s, sr):
    with sf.SoundFile(path, "r") as f:
        f.seek(int(start_s * f.samplerate))
        n = max(1, int((end_s - start_s) * f.samplerate))
        y = f.read(n, dtype="float32", always_2d=False)
    if y.ndim > 1: y = y.mean(axis=1).astype("float32")
    # light normalize to avoid pops
    peak = np.max(np.abs(y)) + 1e-6
    return (y / peak).astype("float32")

def _crossfade(a, b, sr, fade_s=0.12):
    if a.size == 0: return b
    n = max(1, int(fade_s * sr))
    n = min(n, len(a), len(b))
    wa = np.linspace(1, 0, n, dtype=np.float32)
    wb = np.linspace(0, 1, n, dtype=np.float32)
    return np.concatenate([a[:-n], a[-n:]*wa + b[:n]*wb, b[n:]], dtype=np.float32)

class FeedIndex:
    def __init__(self, index_dir):
        self.df = pd.read_parquet(os.path.join(index_dir, "segments.parquet"))
        self.X = np.stack(self.df["emb"].apply(lambda x: np.array(x, dtype=np.float32)).values)
        faiss.normalize_L2(self.X)
        self.index = faiss.read_index(os.path.join(index_dir, "ann", "emb.index"))
    def nearest_df(self, q, k=24):
        q = q.astype(np.float32, copy=False)
        q = q / (np.linalg.norm(q)+1e-9)
        D, I = self.index.search(q.reshape(1,-1), k)
        I = I[0]
        return self.df.iloc[I].copy()
    
def _resolve_audio_path(stored_path: str, conf_all: dict) -> str:
    """Resolve a stored file path against current feed.norm_dir with graceful fallbacks."""
    p = stored_path or ""
    # 0) if it already exists, use it
    if os.path.exists(p):
        return p

    # 1) get current feed.norm_dir from YAML (default to ./data/feed_norm)
    feed_norm_dir = os.path.abspath((conf_all.get("feed") or {}).get("norm_dir", "./data/feed_norm"))

    # 2) strip common old prefixes like './data/feed_norm/' etc.
    prefixes = ["./", "data/feed_norm/", "/data/feed_norm/", "feed_norm/"]
    p2 = p
    for pref in prefixes:
        if p2.startswith(pref):
            p2 = p2[len(pref):]
            break

    # 3) try joining with current feed_norm_dir
    cand = os.path.join(feed_norm_dir, p2)
    if os.path.exists(cand):
        return cand

    # 4) last fallback: basename lookup inside feed_norm_dir
    bn = os.path.basename(p2)
    for root, _, files in os.walk(feed_norm_dir):
        if bn in files:
            return os.path.join(root, bn)

    # give back the candidate (will let upstream raise a clear error)
    return cand

import yaml
def _load_yaml(path: str):
    if yaml is None or not os.path.exists(path): return {}
    try:
        return yaml.safe_load(open(path)) or {}
    except Exception:
        return {}

def render_tile(index_dir, artifacts_dir, sr, target_len_s=16.0):
    conf_all = _load_yaml(os.path.join("conf", "runtime.yaml"))

    # load index and seed timbre model
    fi = FeedIndex(index_dir)
    import pickle
    timbre = pickle.load(open(os.path.join(artifacts_dir, "timbre_kde.pkl"), "rb"))
    PCA = timbre["pca"]

    # start from a random seed vector on the “pop timbre strip”
    # sample z ~ KDE → approximate by picking a random existing frame in PCA space:
    # (for simplicity here, pick a random segment embedding and use that as q)
    rng = np.random.default_rng()
    q = fi.X[rng.integers(0, len(fi.X))]

    # rolling composition
    y_out = np.zeros(0, dtype=np.float32)
    recent_emb = []

    while len(y_out) < int(target_len_s * sr):
        cand = fi.nearest_df(q, k=24).sample(n=1, random_state=rng.integers(0, 1<<31)).iloc[0]
        src_path = _resolve_audio_path(str(cand["file"]), conf_all)
        seg = _load_slice(src_path, float(cand["start_s"]), float(cand["end_s"]), sr)
        y_out = _crossfade(y_out, seg, sr, fade_s=0.12)

        emb = np.array(cand["emb"], dtype=np.float32)
        fam = timbre_likelihood(emb, timbre)
        nov = novelty_vs_recent(emb, recent_emb, k=32)
        # simple steering: move q slightly toward emb if fam high; add noise if not
        step = 0.5 if fam > -6.0 else 0.1
        q = (1-step)*q + step*(emb / (np.linalg.norm(emb)+1e-9))
        q = q / (np.linalg.norm(q)+1e-9)

        recent_emb.append(emb / (np.linalg.norm(emb)+1e-9))
        if len(recent_emb) > 64: recent_emb.pop(0)

    return y_out