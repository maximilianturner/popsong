import argparse
from importlib import import_module

STAGES = {
    "ingest-watch": "runtime.ingest_watch",
    "build-index":  "runtime.build_index",
    "segment":      "runtime.segment",
    "stream":       "runtime.stream_hls",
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
