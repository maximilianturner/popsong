from __future__ import annotations
import os, yaml, time, queue, threading, subprocess, numpy as np
from dotenv import load_dotenv
from runtime.compose import render_tile

def _to_pcm_bytes(y: np.ndarray) -> bytes:
    y = np.clip(y, -1, 1)
    return (y * 32767.0).astype("<i2").tobytes()

def run(conf_path: str):
    conf = yaml.safe_load(open(conf_path))
    hls_dir = conf["hls"]["dir"]; os.makedirs(hls_dir, exist_ok=True)
    sr = conf["feed"]["sr"]
    index_dir = conf["feed"]["index_dir"]
    artifacts_dir = os.environ.get("ARTIFACTS", "artifacts/seed")
    seg_s = conf["hls"].get("segment_s", 4)
    list_sz = conf["hls"].get("list_size", 12)

    cmd = [
        "ffmpeg","-hide_banner","-loglevel","warning","-y",
        # Pace stdin at real-time:
        "-re",
        # For raw PCM, derive timestamps from sample count, not wallclock:
        "-fflags","+genpts",
        # STDIN: 16-bit PCM mono @ sr
        "-f","s16le","-ar",str(sr),"-ac","1","-i","-",
        # Force strictly monotonic audio PTS from sample index:
        "-af", f"asetpts=N/{sr}/TB,aresample=async=1:first_pts=0",
        # Encode + HLS live
        "-c:a","aac","-b:a","160k","-profile:a","aac_low",
        "-f","hls",
        "-hls_time",str(seg_s),
        "-hls_list_size",str(list_sz),
        "-hls_flags","delete_segments+append_list+omit_endlist+independent_segments",
        os.path.join(hls_dir,"stream.m3u8"),
    ]

    buf = queue.Queue(maxsize=8)
    stop = threading.Event()

    def producer():
        while not stop.is_set():
            try:
                y = render_tile(index_dir, artifacts_dir, sr, target_len_s=14.0)
                buf.put(_to_pcm_bytes(y))
            except Exception as e:
                print(f"[stream] producer error: {e}")
                time.sleep(0.5)

    th = threading.Thread(target=producer, daemon=True); th.start()

    # wait for a couple tiles before starting ffmpeg
    warm = []
    while len(warm) < 2:
        warm.append(buf.get())

    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, bufsize=0)
    try:
        for b in warm:
            p.stdin.write(b); p.stdin.flush()
        while True:
            try:
                b = buf.get(timeout=1.0)
                p.stdin.write(b); p.stdin.flush()
            except queue.Empty:
                # tiny gap-filler
                p.stdin.write(_to_pcm_bytes(np.zeros(int(sr*1.5), dtype=np.float32))); p.stdin.flush()
    finally:
        stop.set()
        if p.stdin: p.stdin.close()
        p.wait()