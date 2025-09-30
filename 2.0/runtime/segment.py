from __future__ import annotations
import os, yaml, json
import numpy as np, pandas as pd
from glob import glob
from tqdm import tqdm
from src_shared.audio_io import read_mono, sha256_of_file
from src_shared.embed import sliding_openl3
from src_shared.events import event_curve, low_change_minima

OUT_PQ = "./index/feed/segments.parquet"

def _safe_append(df_new: pd.DataFrame, out_path: str):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        df_old = pd.read_parquet(out_path)
        df = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df = df_new
    df.to_parquet(out_path, index=False)

def run(conf_path: str):
    conf = yaml.safe_load(open(conf_path))
    norm_dir = conf["feed"]["norm_dir"]
    sr       = conf["feed"]["sr"]
    hop_s    = float(conf["embeddings"]["hop_s"])

    rows = []
    files = sorted(glob(os.path.join(norm_dir, "*.wav")))
    for path in tqdm(files, desc="[segment]"):
        y, _ = read_mono(path, sr)
        if y.size < sr * 1.0:  # skip sub-1s
            continue

        # frame embeddings (grid-free)
        E, actual_hop = sliding_openl3(y, sr, hop_s=hop_s)
        C = event_curve(E)
        minima = low_change_minima(C, order=6)  # candidate splice points (frame idx)

        # propose coarse targets ~ every 8–16s; snap to nearest minima
        dur_s_target = 12.0
        t_total = E.shape[0] * actual_hop
        t = 0.0
        sid = sha256_of_file(path)

        while t + 3.0 < t_total:
            target_end = t + dur_s_target
            f_target = int(target_end / actual_hop)
            # find nearest minimum within ±0.4s
            win = int(0.4 / actual_hop)
            candidates = minima[(minima >= f_target - win) & (minima < f_target + win)]
            f_end = int(candidates[0]) if candidates.size else min(int(f_target), E.shape[0]-1)
            f_start = int(t / actual_hop)
            start_s = f_start * actual_hop
            end_s   = f_end   * actual_hop
            if end_s - start_s >= 4.0:  # keep reasonable length
                emb_mean = E[f_start:f_end].mean(axis=0).astype("float32").tolist()
                rows.append({
                    "file": path,
                    "source_id": sid,
                    "start_s": float(start_s),
                    "end_s": float(end_s),
                    "duration_s": float(end_s - start_s),
                    "emb": emb_mean,
                })
            t = end_s

    if rows:
        df_new = pd.DataFrame(rows)
        _safe_append(df_new, OUT_PQ)
        meta = {"sr": sr, "hop_s": hop_s, "segments": len(df_new)}
        json.dump(meta, open("./index/feed/segments_meta.json","w"))
        print(f"[segment] appended {len(df_new)} rows → {OUT_PQ}")
    else:
        print("[segment] nothing to write")