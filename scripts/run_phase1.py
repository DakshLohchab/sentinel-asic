"""Launch from any directory with Python 3.11."""
import argparse
import logging
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from sentinel.config import settings
from sentinel.experiment import setup


def main() -> None:
    parser = argparse.ArgumentParser(description="SENTINEL Phase 1 floating-point experiments")
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--until", choices=["train", "evaluate", "report"], default="report")
    parser.add_argument("--plots-only", action="store_true", help="Use existing model and recorded metrics")
    args = parser.parse_args()
    cfg = settings(args.mode, args.config)
    out = Path("results/smoke" if args.mode == "smoke" else "results")
    for name in ["metrics", "logs", "figures"]:
        (out / name).mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(out/"logs/run.log")])
    if args.plots_only:
        import json
        from sentinel.learn import Model
        cfg = json.loads((out/"metrics/config.json").read_text())
        key = json.loads((out/"metrics/training.json").read_text())["key"]
        model = Model.load(Path("models")/cfg["mode"]/key/"model.npz")
    else:
        bundle = setup(cfg, out)
        model = bundle[2]
        if args.until == "train":
            return
        from sentinel.experiment import evaluate
        evaluate(cfg, out, *bundle)
    if args.until == "report":
        from sentinel.figures import render
        from sentinel.summary import summarize_results
        render(cfg, out, model)
        summarize_results(out, cfg)


if __name__ == "__main__":
    main()
