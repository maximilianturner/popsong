# bootstrap/ssm_sections.py

import numpy as np
from scipy.signal import gaussian, convolve

def _novelty_cutpoints(E: np.ndarray, k: int = 8):
    """
    E: (T, D) frame embeddings
    returns sorted frame indices of top novelty peaks (<= k)
    """
    T = int(E.shape[0])
    if T <= 2:
        # nothing to cut; return empty
        return np.array([], dtype=int)

    # cosine SSM
    X = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    S = np.clip(X @ X.T, -1.0, 1.0)

    # checkerboard kernel novelty (simple 1D diff fallback)
    try:
        # 2D novelty (optional, but nicer)
        w = 16  # half-width
        g = gaussian(2*w+1, std=w/2)
        k1d = (np.outer(g, g) * np.block([[np.ones((w, w)), -np.ones((w, w+1))],
                                          [-np.ones((w+1, w)), np.ones((w+1, w+1))]])[:2*w+1,:2*w+1])
        nov = np.maximum(0.0, convolve(S.diagonal(0), g/g.sum(), mode='same'))
    except Exception:
        # fallback: local change in average similarity
        m = S.mean(axis=1)
        nov = np.abs(np.diff(m, prepend=m[0]))

    # smooth & normalize
    nov = nov - nov.min()
    if nov.max() > 0:
        nov = nov / nov.max()

    # number of cuts we can actually take
    # max unique positions is T-1 (can’t cut at first/last frame)
    Kmax = max(0, min(int(k), T - 2))
    if Kmax == 0:
        return np.array([], dtype=int)

    # exclude endpoints from selection
    nov_inner = nov[1:-1]
    if nov_inner.size == 0:
        return np.array([], dtype=int)

    # pick top-Kmax indices in nov_inner
    if nov_inner.size <= Kmax:
        top_idx = np.argsort(-nov_inner)  # all of them, sorted desc
    else:
        # argpartition guard: kth must be < size
        kth = Kmax - 1
        part = np.argpartition(-nov_inner, kth)[:Kmax]
        top_idx = part[np.argsort(-nov_inner[part])]

    # shift by 1 to map back to original frame indices
    cut_idx = (top_idx + 1).astype(int)
    # ensure strictly increasing order
    cut_idx = np.sort(cut_idx)
    return cut_idx

# bootstrap/ssm_sections.py (only the run() and helper below need to be updated)

import numpy as np
import pandas as pd

def _times_for_group(g: pd.DataFrame, hop_s: float) -> np.ndarray:
    """
    Return an array of times (seconds) aligned with the rows of g.
    Tries common column names; falls back to uniform grid with hop_s.
    """
    for col in ["t", "time", "sec", "timestamp", "ts"]:
        if col in g.columns:
            return g[col].to_numpy(dtype=float)
    # sometimes frames stage stores per-frame start times as 'start_s'
    if "start_s" in g.columns:
        return g["start_s"].to_numpy(dtype=float)
    # last resort: uniform grid from 0 with hop_s
    return np.arange(len(g), dtype=float) * float(hop_s)

def run(conf_path: str):
    import yaml, os

    conf = yaml.safe_load(open(conf_path))

    frames_pq = conf["seed"]["frames_parquet"]
    out_pq    = conf["seed"]["sections_parquet"]
    K         = int(conf.get("sections", {}).get("max_cuts_per_track", 8))
    hop_s     = float(conf.get("seed", {}).get("frame_hop_s", 0.1))  # fallback if no time column

    df = pd.read_parquet(frames_pq)  # expects at least: file, emb
    if "emb" not in df.columns or "file" not in df.columns:
        raise RuntimeError(f"{frames_pq} must have columns 'file' and 'emb'")

    out_rows = []
    for file, g in df.groupby("file", sort=False):
        # Ensure row order reflects time order
        g = g.reset_index(drop=True)

        # Stack embeddings
        E = np.stack(g["emb"].apply(lambda x: np.asarray(x, dtype=np.float32)).values, axis=0)
        cuts = _novelty_cutpoints(E, k=K)

        # Resolve per-frame times robustly
        times = _times_for_group(g, hop_s=hop_s)
        # Guard: times length must match
        if times.shape[0] != len(g):
            # truncate/pad to match
            n = min(times.shape[0], len(g))
            times = times[:n]
            g = g.iloc[:n]
            cuts = cuts[cuts < n]

        for c in cuts:
            out_rows.append({"file": file, "frame_idx": int(c), "t": float(times[c])})

    pd.DataFrame(out_rows).to_parquet(out_pq, index=False)
    print(f"[SEED] sections → {out_pq} ({len(out_rows)} cutpoints)")
