"""Primary PTQ sensitivity at the FP cutoff and with calibration-only retuning."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sentinel.download import digest
from sentinel.p11.bench import corpus
from sentinel.p12.network import CNN, Front, Round, simulate
from sentinel.p12.fit import Draw
from sentinel.p12.experiment import observe, sweep, summarize


@torch.inference_mode()
def calibrate(folder):
    lock = json.loads((folder / "lock.json").read_text())
    cfg = lock["settings"]
    assert lock["seed"] == 7319
    for name, sha in lock["sha256"].items():
        assert digest(folder / name) == sha
    fp = json.loads((folder / "choice.json").read_text())["policy"]
    with TemporaryDirectory() as tmp:
        parts = corpus(Path(tmp))
        assert digest(Path(tmp) / "partitions.json") == cfg["splits"]
    net, front = CNN().eval(), Front()
    saved = torch.load(folder / "model.pt", weights_only=True)
    net.load_state_dict(saved["net"])
    front.load_state_dict(saved["front"])
    x = front(Draw(parts["train"], 7319).batch(parts["train"], 100)[0])[:, None]
    q, weights = simulate(net, x)
    dev = json.loads((folder / "dev.json").read_text())
    assert weights == dev["weight_scales"]
    layers = [m for m in q.modules() if isinstance(m, Round)]
    assert all(
        abs(m.limit / 127 - ref["scale"]) < 1e-6
        for m, ref in zip(layers, dev["activation_stats"], strict=True)
    )
    trials = {}
    for name, v in observe(parts["cal"], "cal", cfg, front, q, 60 * cfg["hours"]):
        trials[name] = v
        print(name, len(v["scores"]), file=sys.stderr, flush=True)
    best, curve = sweep(trials, cfg, "cal")
    return dict(
        role="cal",
        lock=digest(folder / "lock.json"),
        policy=fp,
        shared=summarize(trials, fp),
        best=best,
        retuned=summarize(trials, best["policy"]),
        curve=curve,
        saturation=[[m.clipped, m.total] for m in layers],
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(calibrate(Path(sys.argv[1])), allow_nan=False))
