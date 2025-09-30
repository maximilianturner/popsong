# bootstrap/cli.py
import argparse, sys
from importlib import import_module

STAGES = {
    "normalize":    "bootstrap.normalize",
    "frames":       "bootstrap.frames",
    "sections":     "bootstrap.ssm_sections",
    "motifs":       "bootstrap.motifs",
    "train-form":   "bootstrap.train_form",
    "train-timbre": "bootstrap.train_timbre",
    "export":       "bootstrap.export_artifacts",
}

def main():
    p = argparse.ArgumentParser("bootstrap (SEED_CORPUS)")
    p.add_argument("stage", choices=STAGES.keys())
    p.add_argument("--conf", required=True, help="Path to conf/bootstrap.yaml")
    # optional passthrough args for specific stages (safe to ignore elsewhere)
    p.add_argument("--version", default="v001")
    p.add_argument("--out", default="artifacts/seed")
    args = p.parse_args()

    mod = import_module(STAGES[args.stage])
    # Most modules expose run(conf_path); export also takes version/out
    if args.stage == "export":
        mod.run(args.__dict__["conf"], version=args.version, out_dir=args.out)
    else:
        mod.run(args.__dict__["conf"])

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"[bootstrap] error: {e}", file=sys.stderr)
        raise
