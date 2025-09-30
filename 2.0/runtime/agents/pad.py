from __future__ import annotations
import yaml
from runtime.compose import render_tile  # reuse your ambient renderer

def render_pad(index_dir: str, artifacts_dir: str, sr: int, conf_path: str) -> tuple:
    conf = yaml.safe_load(open(conf_path))
    dur = float(conf.get("pad", {}).get("target_tile_s", 16.0))
    y = render_tile(index_dir, artifacts_dir, sr, target_len_s=dur)
    return y, dur
