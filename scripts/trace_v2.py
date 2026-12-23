"""Locate recorded negative wakes in deterministic scenes. No model or decoder."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sentinel.p11.bench import corpus
from sentinel.p12.scenes import scenes
from sentinel.download import digest


def context(folder):
    confirmed = json.loads((folder / "confirmed.json").read_text())
    state = json.loads((folder / "run.json").read_text())
    assert confirmed["lock"] == digest(folder / "lock.json")
    with TemporaryDirectory() as tmp:
        test = corpus(Path(tmp))["test"]
        assert digest(Path(tmp) / "partitions.json") == state["config"]["splits"]
    out = {}
    for profile in state["config"]["profiles"]:
        trial = confirmed["continuous"][profile]
        times = trial["events"]
        blocks = np.histogram(times, bins=np.arange(11) * 57600000)[0]
        sampled = np.random.default_rng(7319).choice(blocks, size=(10000, 10)).mean(1)
        row = dict(
            hourly=blocks.tolist(),
            hour_resample95=np.quantile(sampled, [0.025, 0.975]).tolist(),
            contexts=[],
        )
        if times:
            eligible = []
            for _, _, words, _ in scenes(
                test, "test", profile, round(trial["exposure_h"] * 60)
            ):
                eligible.extend(words)
            assert len(eligible) == trial["placements"]
            for t in times:
                row["contexts"].append(
                    dict(
                        t=t,
                        visible=[
                            w
                            for w in eligible
                            if w["onset"] < t and w["end"] > t - 16384
                        ],
                    )
                )
        out[profile] = row
    return out


if __name__ == "__main__":
    print(json.dumps(context(Path(sys.argv[1])), indent=2, allow_nan=False))
