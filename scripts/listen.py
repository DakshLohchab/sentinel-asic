"""Stream a WAV into one policy. A checkpoint and tuned policies are sufficient."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sentinel.engine import Policy, simulate, wav_frames
from sentinel.learn import Model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("wav", type=Path)
    parser.add_argument("--name", default="D_BALANCED")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    base = ROOT / ("results/smoke" if args.smoke else "results") / "metrics"
    cfg = json.loads((base / "config.json").read_text())
    key = json.loads((base / "training.json").read_text())["key"]
    model = Model.load(ROOT/"models"/cfg["mode"]/key/"model.npz")
    params = json.loads((base/"tuned.json").read_text())["policies"]
    if args.name not in params:
        parser.error(f"Unknown architecture, choose from {list(params)}")
    outputs, state = simulate(wav_frames(args.wav, cfg), cfg, model,
                              {args.name:Policy(**params[args.name])})
    result = outputs[args.name]
    print(json.dumps(dict(wake_seconds=[s/cfg["audio"]["rate"] for s in result["wakes"]],
                          suppressed=result["suppressed"], work=result["work"],
                          wall_seconds=state["runtime"]), indent=2))


if __name__ == "__main__":
    main()
