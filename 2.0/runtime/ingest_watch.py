from __future__ import annotations
import os, time, yaml
from glob import glob
from tqdm import tqdm
from src_shared.audio_io import read_mono, write_wav, simple_lufsish

AUDIO_EXT = (".wav",".mp3",".m4a",".flac",".aif",".aiff")

def _norm_one(src, dst_wav, sr):
    y, _ = read_mono(src, sr)
    y = simple_lufsish(y, -14.0)
    write_wav(dst_wav, y, sr)

def run(conf_path: str):
    conf = yaml.safe_load(open(conf_path))
    raw_dir  = conf["feed"]["raw_dir"]
    norm_dir = conf["feed"]["norm_dir"]
    sr       = conf["feed"]["sr"]
    os.makedirs(norm_dir, exist_ok=True)

    print(f"[ingest] watching {raw_dir} → {norm_dir}")
    # simple polling loop; Ctrl+C to stop
    seen = set()
    while True:
        files = [p for p in glob(os.path.join(raw_dir, "*")) if p.lower().endswith(AUDIO_EXT)]
        new_files = [p for p in files if p not in seen]
        if new_files:
            for p in tqdm(new_files, desc="[ingest] normalize"):
                base = os.path.splitext(os.path.basename(p))[0] + ".wav"
                dst = os.path.join(norm_dir, base)
                try:
                    _norm_one(p, dst, sr)
                    seen.add(p)
                except Exception as e:
                    print(f"[ingest] failed {p}: {e}")
        time.sleep(2)