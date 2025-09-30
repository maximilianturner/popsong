# bootstrap/train_form.py
from __future__ import annotations
import os, pickle
import numpy as np
import pandas as pd

def _ensure_dir(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)

def _to_numpy_emb(x):
    return np.asarray(x, dtype=np.float32)

def _build_intervals_from_cuts(cuts: np.ndarray, n_frames: int):
    """
    Given 1D sorted cut indices IN FRAME SPACE (0..n_frames-1),
    produce half-open intervals [start, end) covering the whole track.
    """
    cuts = np.asarray(sorted(set(int(c) for c in cuts if 0 <= int(c) < n_frames)), dtype=int)
    # Boundaries (exclude 0 and n_frames to avoid empty zero-lengths)
    bounds = [0] + cuts.tolist() + [n_frames]
    intervals = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a >= 1:
            intervals.append((int(a), int(b)))
    return intervals

def _times_to_frames(times: np.ndarray, hop_s: float, n_frames: int):
    """
    Map per-row times to nearest frame indices; clamp to valid range.
    """
    idx = np.round(times / float(hop_s)).astype(int)
    return np.clip(idx, 0, max(0, n_frames - 1))

def run(conf_path: str):
    import yaml
    from sklearn.cluster import KMeans

    conf = yaml.safe_load(open(conf_path))

    # --- Inputs / outputs from YAML ---
    frames_pq   = conf["seed"]["frames_parquet"]          # frame-level embeddings parquet
    sections_pq = conf["seed"]["sections_parquet"]        # cutpoints OR intervals parquet
    out_sections_parquet = conf.get("form", {}).get("out_sections_parquet", "../artifacts/seed/form_sections.parquet")

    artifacts_dir = conf.get("artifacts", {}).get("dir", "../artifacts/seed")
    os.makedirs(artifacts_dir, exist_ok=True)
    out_model_pkl = os.path.join(artifacts_dir, "form_manifold.pkl")

    K = int(conf.get("form", {}).get("n_section_clusters", 12))
    frame_hop_s = float(conf.get("seed", {}).get("frame_hop_s", 0.1))  # fallback

    # --- Load frames ---
    fdf = pd.read_parquet(frames_pq)  # expects: file, emb (list[float]); optionally t/time/...
    if "file" not in fdf.columns or "emb" not in fdf.columns:
        raise RuntimeError(f"{frames_pq} must contain columns 'file' and 'emb'.")

    # Pre-extract numpy embeddings per row for speed
    fdf = fdf.copy()
    fdf["emb_np"] = fdf["emb"].apply(_to_numpy_emb)

    # Build a per-file index → list of embeddings
    per_file = {}
    for file, g in fdf.groupby("file", sort=False):
        g = g.reset_index(drop=True)
        E = np.stack(g["emb_np"].values, axis=0)  # (T, D)
        # Prefer an explicit time column if present
        time_col = None
        for c in ("t", "time", "sec", "timestamp", "ts", "start_s"):
            if c in g.columns:
                time_col = c; break
        times = g[time_col].to_numpy(dtype=float) if time_col else np.arange(len(g), dtype=float)*frame_hop_s
        per_file[file] = {"E": E, "times": times}

    # --- Load sections (could be intervals or cutpoints) ---
    sdf = pd.read_parquet(sections_pq)

    # Schema detection:
    have_intervals = ("start_frame" in sdf.columns and "end_frame" in sdf.columns)
    have_cut_frames = ("frame_idx" in sdf.columns)
    have_cut_times  = ("t" in sdf.columns or "time" in sdf.columns or "sec" in sdf.columns)

    rows = []
    for file in per_file.keys():
        T = per_file[file]["E"].shape[0]
        # filter sections rows for this file (some schemas may not include 'file' — treat as global)
        if "file" in sdf.columns:
            g = sdf[sdf["file"] == file].copy()
        else:
            g = sdf.copy()

        intervals = []

        if have_intervals:
            # Use provided intervals
            gi = g[["start_frame","end_frame"]].dropna().astype(int)
            for a, b in gi.itertuples(index=False):
                a = max(0, int(a)); b = min(T, int(b))
                if b > a:
                    intervals.append((a, b))

        elif have_cut_frames:
            cuts = g["frame_idx"].dropna().to_numpy(dtype=int)
            intervals = _build_intervals_from_cuts(cuts, n_frames=T)

        elif have_cut_times:
            # map times to frames
            tcol = "t" if "t" in g.columns else ("time" if "time" in g.columns else "sec")
            cuts_t = g[tcol].dropna().to_numpy(dtype=float)
            cuts_f = _times_to_frames(cuts_t, frame_hop_s, T)
            intervals = _build_intervals_from_cuts(cuts_f, n_frames=T)

        else:
            # No usable schema; treat whole file as one interval
            intervals = [(0, T)]

        if not intervals:
            intervals = [(0, T)]

        # compute section embeddings (mean over frames in [a,b))
        E = per_file[file]["E"]
        for a, b in intervals:
            segE = E[a:b]
            if segE.shape[0] == 0:
                continue
            mu = segE.mean(axis=0).astype(np.float32)
            rows.append({"file": file, "start_frame": int(a), "end_frame": int(b), "emb": mu})

    if not rows:
        raise RuntimeError("No sections to train on — check sections parquet schema and frames parquet.")

    secdf = pd.DataFrame(rows)
    _ensure_dir(out_sections_parquet)
    secdf.to_parquet(out_sections_parquet, index=False)
    print(f"[SEED] form sections → {out_sections_parquet} ({len(secdf)} sections)")

    # --- Cluster section embeddings ---
    X = np.stack(secdf["emb"].apply(_to_numpy_emb).values, axis=0).astype(np.float32)
    # Normalize before clustering
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)

    kmeans = KMeans(n_clusters=min(K, max(1, Xn.shape[0]//2)), n_init=10, random_state=42)
    labels = kmeans.fit_predict(Xn)

    model = {
        "type": "kmeans_sections",
        "k": int(kmeans.n_clusters),
        "centroids": kmeans.cluster_centers_.astype(np.float32),
        "labels": labels.astype(np.int32),
        "dim": int(Xn.shape[1]),
        "meta": {
            "frames_parquet": frames_pq,
            "sections_parquet": sections_pq,
            "built_sections_parquet": out_sections_parquet,
            "frame_hop_s": frame_hop_s,
        },
    }

    with open(out_model_pkl, "wb") as f:
        pickle.dump(model, f)
    print(f"[SEED] form model → {out_model_pkl} (k={model['k']})")