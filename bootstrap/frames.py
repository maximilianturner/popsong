# bootstrap/frames.py
from __future__ import annotations
import os, io, glob, time, warnings, json
from typing import List, Tuple

import numpy as np
import pandas as pd
import soundfile as sf

# Optional YAML (we'll error if missing)
import yaml

# -------------------------- OpenL3 model cache ------------------------------
_MODEL = None
_MODEL_CFG = None

def _load_openl3_model(input_repr: str, content_type: str, embedding_size: int):
    """
    Load and cache an OpenL3 audio model with the given parameters.
    """
    global _MODEL, _MODEL_CFG
    import openl3
    cfg = (input_repr, content_type, embedding_size)
    if _MODEL is not None and _MODEL_CFG == cfg:
        return _MODEL

    # Newer API (openl3>=0.4) has load_audio_embedding_model; fall back if needed
    try:
        from openl3.models import load_audio_embedding_model
        _MODEL = load_audio_embedding_model(
            input_repr=input_repr,
            content_type=content_type,
            embedding_size=embedding_size,
        )
    except Exception:
        _MODEL = openl3.models.load_audio_embedding_model(
            input_repr=input_repr,
            content_type=content_type,
            embedding_size=embedding_size,
        )
    _MODEL_CFG = cfg
    return _MODEL

def _embed_full(y: np.ndarray, sr: int, hop_s: float,
                input_repr: str, content_type: str, embedding_size: int
                ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute OpenL3 embeddings over the entire waveform.
    Returns (E, ts): E shape (T, D) float32, ts shape (T,) float32 in seconds.
    """
    import openl3
    model = _load_openl3_model(input_repr, content_type, embedding_size)

    with warnings.catch_warnings():
        # Some openl3 versions expose OpenL3Warning; suppress generically if not
        W = getattr(openl3, "OpenL3Warning", Warning)
        warnings.filterwarnings("ignore", category=W)
        # Silence verbose TF/keras prints to keep logs clean
        import contextlib, sys
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            E, ts = openl3.get_audio_embedding(
                y.astype(np.float32, copy=False),
                sr,
                model=model,
                input_repr=input_repr,
                content_type=content_type,
                embedding_size=embedding_size,
                hop_size=float(hop_s),
                center=True,
                verbose=False,
            )
    if not isinstance(E, np.ndarray):
        E = np.asarray(E)
    if not isinstance(ts, np.ndarray):
        ts = np.asarray(ts)
    return E.astype(np.float32, copy=False), ts.astype(np.float32, copy=False)

# ------------------------------ I/O helpers --------------------------------
def _read_mono_resample(path: str, target_sr: int) -> Tuple[np.ndarray, int]:
    """
    Read audio with soundfile; mix to mono; resample if needed with librosa.
    """
    y, sr = sf.read(path, always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = y.astype(np.float32, copy=False)
    if sr != target_sr:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr).astype(np.float32, copy=False)
        sr = target_sr
    # guard against complete silence or NaNs
    if not np.isfinite(y).any():
        y = np.zeros(int(1.0 * sr), dtype=np.float32)
    # normalize softly
    peak = float(np.max(np.abs(y)) + 1e-9)
    y = (y / peak).astype(np.float32, copy=False)
    return y, sr

def _truncate_or_window_fast(y: np.ndarray, sr: int, max_seconds: float) -> np.ndarray:
    """
    Fast mode: limit to first max_seconds. Keeps schema (same embedding dim).
    """
    if max_seconds is None or max_seconds <= 0:
        return y
    n = int(max_seconds * sr)
    if len(y) <= n:
        return y
    return y[:n].copy()

# ------------------------------- MAIN --------------------------------------
def run(conf_path: str):
    """
    Frames stage:
      - Walk seed_norm WAVs
      - Compute OpenL3 embeddings (default hop 0.1s, mel256, size 512, content_type=music)
      - Write Parquet with columns: file (str), t (float), emb (list[float32])
    Fast mode (conf.frames.fast=true) speeds up by:
      - Using larger hop (default 0.30s)
      - Limiting per-file duration (default 45s)
      - Optionally limiting max files (default None -> can be set)
      - Lower resample SR (default 22050)
    All of these are configurable; when fast=false, behavior matches previous defaults.
    """
    conf = yaml.safe_load(open(conf_path))

    seed_norm = conf["seed"]["norm_dir"]
    out_parquet = conf["seed"]["frames_parquet"]
    os.makedirs(os.path.dirname(out_parquet), exist_ok=True)

    # Defaults (match prior behavior)
    frames_cfg = conf.get("frames", {}) or {}
    fast_mode          = bool(frames_cfg.get("fast", False))
    input_repr         = str(frames_cfg.get("input_repr", "mel256"))
    content_type       = str(frames_cfg.get("content_type", "music"))
    embedding_size     = int(frames_cfg.get("embedding_size", 512))
    hop_s_default      = float(frames_cfg.get("hop_s", 0.1))
    sr_default         = int(frames_cfg.get("sr", 48000))

    # Fast overrides (ONLY used when fast=True)
    fast_hop_s         = float(frames_cfg.get("fast_hop_s", 0.30))
    fast_max_seconds   = float(frames_cfg.get("fast_max_seconds_per_file", 30.0))
    fast_max_files     = frames_cfg.get("fast_max_files", None)
    fast_max_files     = int(fast_max_files) if fast_max_files not in (None, "", "None") else None
    fast_sr            = int(frames_cfg.get("fast_sr", 22050))

    hop_s = hop_s_default
    target_sr = sr_default

    if fast_mode:
        hop_s = fast_hop_s
        target_sr = fast_sr

    print(f"[SEED] frames: fast={fast_mode} hop_s={hop_s} sr={target_sr} "
          f"repr={input_repr} size={embedding_size} content={content_type}")
    if fast_mode:
        print(f"[SEED] frames(fast): max_seconds_per_file={fast_max_seconds} "
              f"max_files={fast_max_files}")

    # Gather files
    wavs = sorted(glob.glob(os.path.join(seed_norm, "**", "*.wav"), recursive=True))
    if fast_mode and fast_max_files is not None:
        wavs = wavs[:fast_max_files]

    rows: List[dict] = []
    t0_global = time.time()
    n_files = len(wavs)

    for i, path in enumerate(wavs, 1):
        t0 = time.time()
        try:
            y, sr = _read_mono_resample(path, target_sr=target_sr)
            if fast_mode and fast_max_seconds > 0:
                y = _truncate_or_window_fast(y, sr, max_seconds=fast_max_seconds)

            # OpenL3 embeddings
            E, ts = _embed_full(
                y, sr, hop_s=hop_s,
                input_repr=input_repr,
                content_type=content_type,
                embedding_size=embedding_size
            )

            # Assemble rows
            if E.shape[0] == 0:
                print(f"[SEED] frames: skip (no frames) {path}")
            else:
                # convert each row to dict to avoid pyarrow object conversion issues
                for t_sec, e in zip(ts.tolist(), E):
                    rows.append({
                        "file": path,
                        "t": float(t_sec),
                        "emb": e.astype(np.float32).tolist()
                    })

            dt = time.time() - t0
            print(f"[SEED] frames: {i}/{n_files} {os.path.basename(path)} "
                  f"→ {E.shape[0]} frames in {dt:.2f}s")

        except Exception as e:
            print(f"[SEED] frames: ERROR {path}: {e}")

    # Write parquet
    if not rows:
        print("[SEED] frames: WARNING no embeddings generated; writing empty parquet")
        pd.DataFrame(columns=["file","t","emb"]).to_parquet(out_parquet, index=False)
        return

    df = pd.DataFrame(rows)
    # Ensure deterministic sort (by file then t)
    df.sort_values(by=["file", "t"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    df.to_parquet(out_parquet, index=False)
    print(f"[SEED] frames: wrote {len(df)} rows → {out_parquet} "
          f"in {time.time() - t0_global:.2f}s")

    # Optional small manifest next to parquet (handy for debugging)
    try:
        meta = {
            "fast": fast_mode,
            "hop_s": hop_s,
            "sr": target_sr,
            "input_repr": input_repr,
            "content_type": content_type,
            "embedding_size": embedding_size,
            "files": n_files,
            "rows": int(len(df)),
            "generated_at": time.time(),
        }
        with open(os.path.splitext(out_parquet)[0] + ".json", "w") as f:
            json.dump(meta, f, indent=2)
    except Exception:
        pass