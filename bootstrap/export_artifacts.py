import os, shutil, json, yaml, pickle
from datetime import datetime

def run(conf_path: str, version: str="v001", out_dir: str="artifacts/seed"):
    os.makedirs(out_dir, exist_ok=True)
    for fname in ["form_manifold.pkl", "timbre_kde.pkl", "frames_meta.json"]:
        src = f"./artifacts/seed/{fname}"
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(out_dir, fname))
    config = {
        "version": version,
        "exported_at": datetime.utcnow().isoformat()+"Z",
        "source_index": "./artifacts/seed/",
    }
    json.dump(config, open(os.path.join(out_dir, "config.json"), "w"), indent=2)
    print(f"[bootstrap] exported artifacts to {out_dir}")