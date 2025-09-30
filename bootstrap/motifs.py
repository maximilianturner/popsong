# bootstrap/motifs.py
from __future__ import annotations
import os, warnings
import numpy as np
import pandas as pd

def _safe_array(x) -> np.ndarray:
    """
    Convert frame embedding to a 1-D float32 array.
    Handles Python scalars or weird objects gracefully.
    """
    if isinstance(x, np.ndarray):
        return x.astype(np.float32, copy=False)
    if isinstance(x, (list, tuple)):
        return np.asarray(x, dtype=np.float32)
    # If it's a scalar, wrap it
    return np.asarray([float(x)], dtype=np.float32)

def _series_from_embeddings(E: np.ndarray) -> np.ndarray:
    """
    Reduce (T,D) embeddings to 1-D signal (L2 norm) for motif discovery.
    """
    if E.ndim == 1:  # already 1-D
        s = E
    else:
        s = np.linalg.norm(E, axis=1)
    s = np.asarray(s, dtype=np.float64)
    s = (s - s.mean()) / (s.std() + 1e-12)
    return s

def _motifs_1d(s: np.ndarray, m: int, k: int = 5):
    import stumpy
    s = np.asarray(s, dtype=np.float64)
    if s.size < m + 2:
        return []

    mp = stumpy.stump(s, m)
    profile = mp[:, 0]                     # nearest-neighbor distances

    motif_sets = stumpy.motifs(
        s, profile,
        max_matches=2,
        max_motifs=k,
        max_distance=np.inf
    )

    out = []
    for ms in motif_sets:
        idxs = np.atleast_1d(ms).astype(int).tolist()

        # generate every unique pair inside the motif set
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                i, j = idxs[a], idxs[b]

                # profile[i] or profile[j] can still be arrays if i/j are slices.
                # collapse to scalar with .min()
                di = np.min(np.atleast_1d(profile[i]))
                dj = np.min(np.atleast_1d(profile[j]))
                d  = float((di + dj) / 2.0)

                out.append((int(np.min(np.atleast_1d(i))),
                            int(np.min(np.atleast_1d(j))),
                            d))
    return out

def run(conf_path: str):
    import yaml
    conf = yaml.safe_load(open(conf_path))

    frames_pq   = conf["seed"]["frames_parquet"]
    out_pq      = conf["seed"].get("motifs_parquet", "../artifacts/seed/motifs.parquet")
    frame_hop_s = float(conf["seed"].get("frame_hop_s", 0.1))
    window_s    = float(conf.get("motifs", {}).get("window_s", 2.0))
    topk        = int(conf.get("motifs", {}).get("topk", 5))

    os.makedirs(os.path.dirname(out_pq), exist_ok=True)

    df = pd.read_parquet(frames_pq)
    if "file" not in df.columns or "emb" not in df.columns:
        raise RuntimeError("frames.parquet must have columns 'file' and 'emb'")

    # Ensure we have a time column
    if "t" not in df.columns:
        df["t"] = df.groupby("file").cumcount().astype(float) * frame_hop_s

    # Create source_id if absent
    if "source_id" not in df.columns:
        df["source_id"] = pd.factorize(df["file"], sort=True)[0].astype(np.int32)

    # Convert embeddings safely
    df["emb_np"] = df["emb"].apply(_safe_array)

    rows = []
    for file, g in df.groupby("file", sort=False):
        g = g.sort_values("t").reset_index(drop=True)
        sid = int(g["source_id"].iloc[0])

        # Stack into (T,D) array
        E = np.stack([_safe_array(e) for e in g["emb_np"].values], axis=0)
        s = _series_from_embeddings(E)

        hop = np.median(np.diff(g["t"])) if len(g) > 1 else frame_hop_s
        hop = float(hop if hop > 1e-6 else frame_hop_s)
        m   = max(8, int(round(window_s / hop)))

        for i, j, d in _motifs_1d(s, m, topk):
            rows.append({
                "file": file,
                "source_id": sid,
                "i_frame": i,
                "j_frame": j,
                "i_time": float(g.loc[min(i, len(g)-1), "t"]),
                "j_time": float(g.loc[min(j, len(g)-1), "t"]),
                "window_frames": m,
                "dist": d,
            })

    pd.DataFrame(rows).to_parquet(out_pq, index=False)
    print(f"[SEED] motifs → {out_pq} ({len(rows)} pairs)")