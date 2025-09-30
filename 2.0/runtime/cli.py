import argparse
from importlib import import_module

STAGES = {
    "ingest-watch": "runtime.ingest_watch",
    "segment":      "runtime.segment",
    "build-index":  "runtime.build_index",
    "stream":       "runtime.stream_hls",       # 1.1 / 1.2 ambient
    "chamber":      "runtime.stream_chamber",   # 2.0 chamber
}

def main():
    p = argparse.ArgumentParser("runtime")
    p.add_argument("stage", choices=STAGES.keys())
    p.add_argument("--conf", required=True)
    args = p.parse_args()
    mod = import_module(STAGES[args.stage])
    mod.run(args.conf)

if __name__ == "__main__":
    main()
