import os, yaml
from tqdm import tqdm
from src_shared.audio_io import read_mono, write_wav, simple_lufsish

def run(conf_path: str):
    conf = yaml.safe_load(open(conf_path))
    raw = conf["seed"]["raw_dir"]
    norm = conf["seed"]["norm_dir"]
    sr = conf["seed"]["sr"]

    os.makedirs(norm, exist_ok=True)
    files = [f for f in os.listdir(raw)
             if f.lower().endswith((".wav",".mp3",".m4a",".flac",".aif",".aiff"))]

    for f in tqdm(files, desc="[SEED] normalize"):
        src = os.path.join(raw, f)
        y, _ = read_mono(src, sr)
        y = simple_lufsish(y, -14)
        dst = os.path.join(norm, os.path.splitext(f)[0] + ".wav")
        write_wav(dst, y, sr)
