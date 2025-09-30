# runtime/compose.py
from __future__ import annotations
import os, json, random
import numpy as np
import pandas as pd
import soundfile as sf
import faiss
from runtime.attractors import Navigator
from runtime.noise_floor import granular_texture, spectral_shaped_texture

_NAV = None  # global navigator

# optional YAML config
try:
    import yaml
except ImportError:
    yaml = None

# =============================== Optional external modules ===================
# Tonality: prefer runtime/tonality.TonicModel, else provide a fallback.
try:
    from runtime.tonality import TonicModel as _ExternalTonicModel
    HAVE_EXTERNAL_TONIC = True
except Exception:
    HAVE_EXTERNAL_TONIC = False
    import librosa
    class _ExternalTonicModel:
        def __init__(self, decay: float = 0.985):
            self.mu = None
            self.decay = float(decay)
        def pcp(self, y, sr):
            S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512)) + 1e-9
            chroma = librosa.feature.chroma_stft(S=S, sr=sr)
            v = chroma.mean(axis=1)
            v = v / (v.sum() + 1e-9)
            return v.astype(np.float32)
        def update(self, v):
            if self.mu is None: self.mu = v
            else: self.mu = self.decay * self.mu + (1.0 - self.decay) * v
        def best_shift(self, v):
            if self.mu is None: return 0
            corr = [np.roll(v, k) @ self.mu for k in range(12)]
            k = int(np.argmax(corr))
            return k if k <= 6 else k - 12

# Transforms: prefer runtime/transforms.*, else internal fallbacks.
try:
    from runtime import transforms as X
    HAVE_EXTERNAL_X = True
except Exception:
    HAVE_EXTERNAL_X = False
    import librosa
    def _stretch(y, rate):
        try:
            return librosa.effects.time_stretch(y.astype(np.float32, copy=False), rate=float(rate))
        except Exception:
            return y.astype(np.float32, copy=False)
    def _pitch(y, sr, semitones):
        try:
            return librosa.effects.pitch_shift(y.astype(np.float32, copy=False), sr=int(sr), n_steps=float(semitones))
        except Exception:
            return y.astype(np.float32, copy=False)
    def _granular(y, sr, grain_ms=80, density=8, dur_s=None):
        if dur_s is None: dur_s = len(y)/sr
        g = max(16, int(grain_ms*sr/1000))
        hop = max(1, int(sr/max(1,density)))
        out = np.zeros(int(dur_s*sr), dtype=np.float32)
        if len(y) < g: return out
        w = np.hanning(g).astype(np.float32)
        y = y.astype(np.float32, copy=False)
        for t in range(0, len(out)-g, hop):
            i = random.randint(0, max(0, len(y)-g))
            out[t:t+g] += y[i:i+g] * w
        m = float(np.max(np.abs(out)) + 1e-9)
        return (out/m).astype(np.float32)
    def _modal_drone(sr, f0, dur_s, harms=(1,2,3,5), amp=0.2):
        t = np.linspace(0, dur_s, int(sr*dur_s), endpoint=False, dtype=np.float32)
        y = np.zeros_like(t, dtype=np.float32)
        for h in harms:
            y += (amp/max(1.0,float(h))) * np.sin(2*np.pi*(h*f0)*t + 2*np.pi*random.random()).astype(np.float32)
        m = float(np.max(np.abs(y))+1e-9)
        return (y/m).astype(np.float32)
    def _convolve(y, ir_path, wet=0.2):
        try:
            ir, _ = sf.read(ir_path, always_2d=False)
        except Exception:
            return y.astype(np.float32, copy=False)
        if ir.ndim > 1: ir = ir.mean(axis=1)
        ir = ir.astype(np.float32, copy=False)
        y = y.astype(np.float32, copy=False)
        z = np.convolve(y, ir, mode="full")[:len(y)].astype(np.float32, copy=False)
        m = float(np.max(np.abs(z))+1e-9)
        z = z/m
        return ((1.0 - float(wet)) * y + float(wet) * z).astype(np.float32, copy=False)

if HAVE_EXTERNAL_X:
    _stretch      = X.stretch
    _pitch        = X.pitch
    _granular     = X.granular
    _modal_drone  = X.modal_drone
    _convolve     = X.convolve

# =============================== Config defaults =============================
_AMBIENT_DEFAULT = {
    "stretch_range": [0.95, 1.10],
    "pitch_semitones": [-3, 3],
    "granular_prob": 0.25,
    "grain_ms": 80,
    "grain_density": 8,
    "drone_enable": True,
    "drone_every_n_tiles": 2,
    "drone_harmonics": [1,2,3,5],
    "drone_db": -18,
    "conv_ir_dir": "./data/irs",
    "conv_wet": 0.20,
    "wet_mix": 0.35,
    # Part (2): scene system & long-arc bias knobs (can be overridden in YAML)
    "scene_change_every": 16,         # tiles between scene re-pick
    "log_tile": True,                 # per-tile one-line log
}

# scene presets live under conf["scenes"] and merge over ambient at runtime

_LONG_ARC_DEFAULT = {
    "enable": True,
    "target_key": "C",    # name or pitch class int (0=C ... 11=B)
    "mode": "major",      # "major" or "minor"
    "alpha": 0.01,        # blend per tile toward home template
}

# key name to pitch-class
_PC = {n:i for i,n in enumerate(["C","C#","D","D#","E","F","F#","G","G#","A","A#","B"])}

# Krumhansl-Kessler templates
_KK_MAJOR = np.array([6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88], dtype=np.float32)
_KK_MINOR = np.array([6.33,2.68,3.52,5.38,2.60,3.53,2.54,4.75,3.98,2.69,3.34,3.17], dtype=np.float32)
_KK_MAJOR /= _KK_MAJOR.sum()
_KK_MINOR /= _KK_MINOR.sum()

def _home_profile(key: int, mode: str) -> np.ndarray:
    base = _KK_MAJOR if (mode or "major").lower().startswith("maj") else _KK_MINOR
    return np.roll(base, int(key))  # rotate so 0=C aligns with chosen key

# =============================== Utilities ===================================
def _load_yaml(path: str):
    if yaml is None or not os.path.exists(path): return {}
    try:
        return yaml.safe_load(open(path)) or {}
    except Exception:
        return {}

def _load_ambient_and_scenes(conf_all: dict):
    amb = dict(_AMBIENT_DEFAULT)
    amb.update(conf_all.get("ambient", {}) or {})
    scenes = conf_all.get("scenes", {}) or {}
    long_arc = dict(_LONG_ARC_DEFAULT)
    long_arc.update((conf_all.get("ambient_long_arc", {}) or {}))
    return amb, scenes, long_arc

def _merge_scene(ambient: dict, scenes: dict, scene_name: str) -> dict:
    out = dict(ambient)
    if scene_name in scenes:
        for k, v in (scenes[scene_name] or {}).items():
            out[k] = v
    return out

def _db_to_lin(db): return float(10.0 ** (db / 20.0))

def _load_slice(path, start_s, end_s, sr):
    with sf.SoundFile(path, "r") as f:
        f.seek(int(start_s * f.samplerate))
        n = max(1, int((end_s - start_s) * f.samplerate))
        y = f.read(n, dtype="float32", always_2d=False)
    if y.ndim > 1: y = y.mean(axis=1).astype(np.float32)
    m = float(np.max(np.abs(y)) + 1e-9)
    return (y / m).astype(np.float32)

def _crossfade(a, b, sr, fade_s=0.12):
    if a.size == 0: return b
    n = max(1, int(fade_s * sr))
    n = min(n, len(a), len(b))
    wa = np.linspace(1, 0, n, dtype=np.float32)
    wb = np.linspace(0, 1, n, dtype=np.float32)
    return np.concatenate([a[:-n], a[-n:]*wa + b[:n]*wb, b[n:]], dtype=np.float32)

# =============================== Feed index ==================================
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
        return self.df.iloc[I[0]].copy()

# =============================== Global state =================================
_TONIC = _ExternalTonicModel(decay=0.987)
_rng = np.random.default_rng()

# =============================== Renderer =====================================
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


def render_tile(index_dir, artifacts_dir, sr, target_len_s=16.0):
    """
    Ambient renderer with:
      - scene presets merged over ambient params every N tiles (slow evolution)
      - long-arc home-key bias that gently pulls tonality over time
    """
    # Tile counter & scene memory
    tile_idx = getattr(render_tile, "_tile_idx", 0)
    conf_all = _load_yaml(os.path.join("conf", "runtime.yaml"))
    ambient, scenes, long_arc = _load_ambient_and_scenes(conf_all)

    # Pick / update scene every N tiles
    scene_name = getattr(render_tile, "_scene", None)
    change_every = int(ambient.get("scene_change_every", 16))
    if scene_name is None or (change_every > 0 and tile_idx % change_every == 0):
        scene_choices = list(scenes.keys()) or ["__default__"]
        scene_name = _rng.choice(scene_choices)
        render_tile._scene = scene_name
    # Merge scene into current ambient params
    amb = _merge_scene(ambient, scenes, scene_name) if scene_name in scenes else dict(ambient)

    # Unpack (with defaults)
    stretch_lo, stretch_hi = amb.get("stretch_range", [0.95, 1.10])
    pitch_lo, pitch_hi     = amb.get("pitch_semitones", [-3, 3])
    gran_prob              = float(amb.get("granular_prob", 0.25))
    grain_ms               = int(amb.get("grain_ms", 80))
    grain_density          = int(amb.get("grain_density", 8))
    drone_enable           = bool(amb.get("drone_enable", True))
    drone_every_n          = int(amb.get("drone_every_n_tiles", 2))
    drone_harms            = tuple(int(h) for h in amb.get("drone_harmonics", [1,2,3,5]))
    drone_gain             = _db_to_lin(float(amb.get("drone_db", -18)))
    conv_ir_dir            = amb.get("conv_ir_dir", "")
    conv_wet               = float(amb.get("conv_wet", 0.20))
    wet_mix                = float(amb.get("wet_mix", 0.35))
    log_tile               = bool(amb.get("log_tile", True))

    # Prepare FEED index and query seed
    fi = FeedIndex(index_dir)
    q = fi.X[_rng.integers(0, len(fi.X))]

    global _NAV
    if _NAV is None:
        _NAV = Navigator(
            save_path=os.path.join("data", "attractors.json"),
            n_attractors=int(conf_all.get("attractors", {}).get("count", 8)),
            alpha=float(conf_all.get("attractors", {}).get("alpha", 0.06)),
            cooldown_tiles=int(conf_all.get("attractors", {}).get("cooldown_tiles", 24)),
            repel=float(conf_all.get("attractors", {}).get("repel", 0.15)),
        )
        # initialize from FEED embeddings (L2 normalized already)
        _NAV.init_from_embeddings(fi.X, _rng)

    # steer q a little toward the current attractor
    q, nav_idx = _NAV.steer(q, _rng)

    # Choose an IR if available
    ir_path = None
    if conv_ir_dir and os.path.isdir(conv_ir_dir):
        irs = [os.path.join(conv_ir_dir, p) for p in os.listdir(conv_ir_dir)
               if p.lower().endswith((".wav",".aif",".aiff",".flac"))]
        if irs: ir_path = random.choice(irs)

    # -------- Long-arc home-key bias (gentle tonic gravitation) ---------------
    if bool(long_arc.get("enable", True)):
        key_raw = long_arc.get("target_key", "C")
        key_pc  = int(key_raw) if isinstance(key_raw, int) else _PC.get(str(key_raw).upper(), 0)
        mode    = str(long_arc.get("mode", "major")).lower()
        alpha   = float(long_arc.get("alpha", 0.01))
        home    = _home_profile(key_pc, mode)  # (12,)
        # Nudge the tonic memory toward home key profile (small alpha each tile)
        if getattr(_TONIC, "mu", None) is None:
            _TONIC.mu = home.copy()
        else:
            _TONIC.mu = (1.0 - alpha) * _TONIC.mu + alpha * home
            _TONIC.mu = (_TONIC.mu / (np.sum(_TONIC.mu) + 1e-9)).astype(np.float32)

    # -------------------------- Assemble tile ---------------------------------
    y_out = np.zeros(0, dtype=np.float32)
    tile_samples = int(target_len_s * sr)

    while len(y_out) < tile_samples:
        cand = fi.nearest_df(q, k=24).sample(
            n=1, random_state=_rng.integers(0, 1<<31)
        ).iloc[0]
        src_path = _resolve_audio_path(str(cand["file"]), conf_all)
        seg = _load_slice(src_path, float(cand["start_s"]), float(cand["end_s"]), sr)

        # Tonic/voicing steering
        v = _TONIC.pcp(seg, sr)
        _TONIC.update(v)
        shift = int(np.clip(_TONIC.best_shift(v), pitch_lo, pitch_hi))

        # Transforms
        rate = float(_rng.uniform(stretch_lo, stretch_hi))
        seg_t = _pitch(seg, sr, shift) if shift != 0 else seg
        if abs(rate - 1.0) > 1e-6:
            seg_t = _stretch(seg_t, rate)
        seg_t = seg_t.astype(np.float32)

        # Optional granular replacement
        gran_applied = False
        if _rng.random() < gran_prob:
            dur_s = max(0.5, min(6.0, len(seg_t)/sr))
            seg_g = _granular(seg_t, sr, grain_ms=grain_ms, density=grain_density, dur_s=dur_s)
            seg_t = (1.0 - wet_mix) * seg_t[:len(seg_g)] + wet_mix * seg_g
            gran_applied = True

        # Optional convolution reverb
        if ir_path is not None and conv_wet > 0.0:
            seg_t = _convolve(seg_t, ir_path, wet=conv_wet).astype(np.float32)

        # Crossfade assembly
        y_out = _crossfade(y_out, seg_t, sr, fade_s=0.15)

        # Drift query vector
        emb = np.array(cand["emb"], dtype=np.float32)
        emb = emb / (np.linalg.norm(emb)+1e-9)
        q = (0.9)*q + 0.1*emb
        q = q / (np.linalg.norm(q)+1e-9)

    # --- Noise-floor texture (derived from FEED) ---
    nf_conf = (conf_all.get("noise_floor") or {})
    nf_enable = bool(nf_conf.get("enable", True))
    if nf_enable:
        mode = str(nf_conf.get("mode", "granular"))
        level_db = float(nf_conf.get("level_db", -30.0))
        dur_s = len(y_out)/sr
        # build a small df proxy (we already have fi.df)
        df = fi.df.sample(n=min(len(fi.df), 512), random_state=_rng.integers(0, 1<<31))  # subsample for speed
        if mode == "spectral":
            pad = spectral_shaped_texture(df, sr, dur_s)
        else:
            grains = int(nf_conf.get("grains", 2000))
            grain_ms = int(nf_conf.get("grain_ms", 35))
            density = int(nf_conf.get("density", 14))
            pad = granular_texture(df, sr, dur_s, grains=grains, grain_ms=grain_ms, density=density)
        y_out = y_out[:len(pad)] + float(10**(level_db/20.0)) * pad[:len(y_out)]

    # Optional modal drone every N tiles
    if drone_enable and (tile_idx % max(1,drone_every_n) == 0):
        try:
            import librosa
            mid = y_out[len(y_out)//4: len(y_out)//2]
            f0 = float(np.nanmedian(librosa.yin(mid, fmin=40, fmax=400, sr=sr)))
            if not np.isfinite(f0): raise ValueError
        except Exception:
            f0 = 110.0 if _rng.random() < 0.5 else 55.0
        drone = _modal_drone(sr, f0, len(y_out)/sr, harms=drone_harms, amp=0.25)
        y_out = y_out + drone_gain * drone[:len(y_out)].astype(np.float32)

    # Light normalization
    m = float(np.max(np.abs(y_out)) + 1e-9)
    if m > 1.0:
        y_out = (y_out / m).astype(np.float32)

    # Per-tile log (to stdout, optional file in /data)
    if log_tile:
        try:
            logline = {
                "tile": int(tile_idx),
                "scene": str(scene_name),
                "shift": int(shift),
                "rate": float(rate),
                "gran": bool(gran_applied),
                "ir": os.path.basename(ir_path) if ir_path else "-",
            }
            print(f"[ambient] {json.dumps(logline, separators=(',',':'))}")
        except Exception:
            pass

    # Persist tile counter
    render_tile._tile_idx = tile_idx + 1

    return y_out