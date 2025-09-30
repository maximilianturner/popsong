# runtime/micro_index.py
from __future__ import annotations
import os, io, json, yaml, contextlib, warnings
from glob import glob
from typing import Tuple

import numpy as np
import pandas as pd
import soundfile as sf
import librosa
import faiss

# ------------------------------------------------------------
# OpenL3 model (loaded once, reused)
# ------------------------------------------------------------
_MODEL = None

def _load_openl3_model():
    """Load OpenL3 audio embedding model once (quietly)."""
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    import openl3, os
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    try:
        # Newer API
        from openl3.models import load_audio_embedding_model
        _MODEL = load_audio_embedding_model(
            input_repr="mel256", content_type="music", embedding_size=512
        )
    except Exception:
        # Older API fallback
        _MODEL = openl3.models.load_audio_embedding_model(
            input_repr="mel256", content_type="music", embedding_size=512
        )
    return _MODEL

def _embed_full(y: np.ndarray, sr: int) -> Tuple[np.ndarray, np.ndarray]:
    """Compute OpenL3 embeddings for a full file, return (E, ts)."""
    import openl3
    model = _load_openl3_model()
    with warnings.catch_warnings():
        # Some openl3 versions don't expose OpenL3Warning; handle generically.
        W = getattr(openl3, "OpenL3Warning", Warning)
        warnings.filterwarnings("ignore", category=W)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            E, ts = openl3.get_audio_embedding(
                y.astype(np.float32, copy=False),
                sr,
                content_type="music",
                embedding_size=512,
                model=model,
                hop_size=0.1,
                center=True,
                verbose=False,
            )
    return np.asarray(E, np.float32), np.asarray(ts, np.float32)

# ------------------------------------------------------------
# Event detection (onsets → flux → grid)
# ------------------------------------------------------------
def _onsets_hpss(y: np.ndarray, sr: int):
    """HPSS + onset strength with backtracking. Returns (times, strengths)."""
    try:
        S = librosa.stft(y, n_fft=2048, hop_length=512)
        H, P = librosa.decompose.hpss(np.abs(S))
        y_perc = librosa.istft(P * np.exp(1j*np.angle(S)), hop_length=512)
    except Exception:
        y_perc = y
    oenv = librosa.onset.onset_strength(y=y_perc, sr=sr, hop_length=512,
                                        center=True, aggregate=np.median)
    on_frames = librosa.onset.onset_detect(onset_envelope=oenv, sr=sr,
                                           hop_length=512, units="frames",
                                           backtrack=True, delta=0.0,
                                           pre_max=3, post_max=3,
                                           pre_avg=3, post_avg=3, wait=0)
    times = librosa.frames_to_time(on_frames, sr=sr, hop_length=512)
    strengths = oenv[np.clip(on_frames, 0, len(oenv)-1)] if len(on_frames) else np.array([], dtype=np.float32)
    return np.asarray(times, np.float32), np.asarray(strengths, np.float32)

def _onsets_flux(y: np.ndarray, sr: int):
    """Spectral flux peaks (fallback). Returns (times, strengths)."""
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=256))**2
    mel = librosa.feature.melspectrogram(S=S, sr=sr, n_mels=64)
    flux = np.maximum(0.0, np.diff(mel, axis=1)).sum(axis=0)
    if flux.size == 0:
        return np.array([], np.float32), np.array([], np.float32)
    flux = flux / (flux.max() + 1e-9)
    peaks = librosa.util.peak_pick(flux, pre_max=3, post_max=3,
                                   pre_avg=3, post_avg=3,
                                   delta=0.25, wait=0)
    t = librosa.frames_to_time(peaks, sr=sr, hop_length=256)
    s = flux[np.clip(peaks, 0, flux.size-1)] if len(peaks) else np.array([], dtype=np.float32)
    return np.asarray(t, np.float32), np.asarray(s, np.float32)

def _uniform_grid(y_len: int, sr: int, step_s: float = 0.5):
    if y_len < sr * 0.25:
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)
    n = max(1, int(y_len / sr / step_s))
    t = (np.arange(n) * step_s).astype(np.float32)
    s = np.ones_like(t, dtype=np.float32) * 0.5
    return t, s

# ------------------------------------------------------------
# Post-selection: spacing + cap (optionally by strength)
# ------------------------------------------------------------
def _min_space(times: np.ndarray, strengths: np.ndarray, min_ms: int = 120):
    """Keep events separated by at least min_ms; prefer stronger ones locally."""
    if times.size == 0:
        return times, strengths
    order = np.argsort(times)
    t = times[order]; st = strengths[order] if strengths.size == times.size else np.ones_like(t)
    kept_t, kept_s = [], []
    last_t = -1e9
    for ti, si in zip(t, st):
        if (ti - last_t) * 1000.0 >= min_ms:
            kept_t.append(float(ti)); kept_s.append(float(si)); last_t = ti
        else:
            # If too close, keep the stronger one
            if si > kept_s[-1]:
                kept_t[-1] = float(ti)
                kept_s[-1] = float(si)
                last_t = ti
    return np.asarray(kept_t, np.float32), np.asarray(kept_s, np.float32)

def _cap_events(times: np.ndarray, strengths: np.ndarray, K: int = 400):
    if times.size <= K:
        return times, strengths
    if strengths.size == times.size:
        idx = np.argsort(strengths)[-K:]  # strongest K
        idx.sort()
        return times[idx], strengths[idx]
    # fallback: uniform subsample
    idx = np.linspace(0, times.size-1, K).astype(int)
    return times[idx], strengths[idx] if strengths.size == times.size else strengths

# ------------------------------------------------------------
# Build micro index
# ------------------------------------------------------------
def _resolve_paths(conf: dict):
    feed_index_dir = os.path.abspath(conf["feed"]["index_dir"])
    micro_dir = conf.get("micro_index_dir")
    if micro_dir:
        micro_dir = os.path.abspath(micro_dir)
    else:
        # default alongside feed index: ../feed_micro
        micro_dir = os.path.abspath(os.path.join(feed_index_dir, "..", "feed_micro"))
    out_pq    = os.path.join(micro_dir, "micro.parquet")
    out_meta  = os.path.join(micro_dir, "micro_meta.json")
    out_faiss = os.path.join(micro_dir, "ann", "emb_micro.index")
    return micro_dir, out_pq, out_meta, out_faiss

def build(conf_path: str):
    conf = yaml.safe_load(open(conf_path))
    norm_dir = os.path.abspath(conf["feed"]["norm_dir"])
    sr       = int(conf["feed"]["sr"])
    win_ms   = int(conf.get("perc", {}).get("micro_win_ms", 160))
    min_space_ms = int(conf.get("perc", {}).get("min_spacing_ms", 120))
    max_hits = int(conf.get("perc", {}).get("max_hits_per_file", 400))

    micro_dir, OUT_PQ, OUT_META, OUT_FAISS = _resolve_paths(conf)

    files = sorted(glob(os.path.join(norm_dir, "*.wav")))
    rows = []
    total_hits = 0

    for path in files:
        try:
            base = os.path.basename(path)
            print(f"[micro] loading {base}")
            y, sr0 = sf.read(path, always_2d=False)
            if y.ndim > 1:
                y = y.mean(axis=1)
            if sr0 != sr:
                y = librosa.resample(y.astype(np.float32), orig_sr=sr0, target_sr=sr)

            print(f"[micro] embed {base} ...", flush=True)
            E, ts = _embed_full(y, sr)
            print(f"[micro] embed done: {E.shape[0]} frames", flush=True)
            if E.size == 0:
                print(f"[micro] skip {base}: no embeddings")
                continue

            # detections
            t, s = _onsets_hpss(y, sr)
            if t.size == 0:
                t, s = _onsets_flux(y, sr)
            if t.size == 0:
                t, s = _uniform_grid(len(y), sr, step_s=0.5)

            # spacing + cap
            t, s = _min_space(t, s, min_ms=min_space_ms)
            t, s = _cap_events(t, s, K=max_hits)

            # map to nearest embedding frame
            if t.size == 0:
                print(f"[micro] {base}: 0 hits")
                continue
            idx = np.argmin(np.abs(ts[None, :] - t[:, None]), axis=1)
            for ti, ii in zip(t, idx):
                emb = E[ii].astype(np.float32).tolist()
                rows.append({"file": path, "t": float(ti), "win_ms": win_ms, "emb": emb})

            total_hits += t.size
            print(f"[micro] {base}: {t.size} hits")

        except Exception as e:
            print(f"[micro] skip {path}: {e}")

    os.makedirs(os.path.dirname(OUT_PQ), exist_ok=True)
    os.makedirs(os.path.dirname(OUT_FAISS), exist_ok=True)

    if not rows:
        # Write empty artifacts so the runtime doesn't crash, but warn.
        pd.DataFrame(columns=["file","t","win_ms","emb"]).to_parquet(OUT_PQ, index=False)
        json.dump({"sr": sr, "count": 0, "win_ms": win_ms}, open(OUT_META, "w"))
        print("[micro] WARNING: no events found. Add percussive/edgier material to feed_norm/.")
        return

    df = pd.DataFrame(rows)
    df.to_parquet(OUT_PQ, index=False)
    json.dump({"sr": sr, "count": int(len(df)), "win_ms": win_ms}, open(OUT_META, "w"))
    print(f"[micro] wrote {len(df)} events → {OUT_PQ}")

    # FAISS
    X = np.stack(df["emb"].apply(lambda x: np.asarray(x, dtype=np.float32)).values)
    faiss.normalize_L2(X)
    index = faiss.IndexHNSWFlat(X.shape[1], 32)
    index.hnsw.efConstruction = 200
    index.add(X)
    faiss.write_index(index, OUT_FAISS)
    print(f"[micro] built micro index over {X.shape[0]} hits → {OUT_FAISS}")