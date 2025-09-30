from __future__ import annotations
import os, numpy as np
from runtime.agents.pad import render_pad
from runtime.agents.perc import render_events
from runtime.mixer import mix_to_len

def render_mix_tile(index_dir: str, artifacts_dir: str, sr: int, conf_path: str):
    bed, dur_s = render_pad(index_dir, artifacts_dir, sr, conf_path)
    events = render_events(index_dir, conf_path, sr, tile_len_s=dur_s)
    y = mix_to_len(bed, events, sr)
    return y