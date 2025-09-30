from __future__ import annotations
import os, yaml, json, numpy as np, pandas as pd, faiss

def _as_f32_matrix(col):
    mats = []
    D = None
    for x in col:
        if x is None: continue
        a = np.asarray(x, dtype=np.float32)
        if a.ndim != 1: continue
        if D is None: D = a.shape[0]
        if a.shape[0] != D: continue
        mats.append(a)
    if not mats: return np.zeros((0,0), dtype=np.float32)
    X = np.stack(mats, axis=0).astype(np.float32, copy=False)
    return np.ascontiguousarray(X)

def run(conf_path: str):
    conf = yaml.safe_load(open(conf_path))
    feed_index_dir = conf["feed"]["index_dir"]
    os.makedirs(os.path.join(feed_index_dir, "ann"), exist_ok=True)

    pq = os.path.join(feed_index_dir, "segments.parquet")
    if not os.path.exists(pq): raise FileNotFoundError(pq)
    df = pd.read_parquet(pq)
    X = _as_f32_matrix(df["emb"])
    if X.ndim != 2 or X.shape[0]==0: raise ValueError("no embeddings")

    faiss.normalize_L2(X)
    d = X.shape[1]
    index = faiss.IndexHNSWFlat(d, 32)
    index.hnsw.efConstruction = 200
    index.add(X)
    faiss.write_index(index, os.path.join(feed_index_dir, "ann", "emb.index"))
    print(f"[index] built HNSW over {X.shape[0]} vecs (d={d})")