"""Secondary checks on training and development data only, after model selection."""

from collections import defaultdict
from pathlib import Path
import json
import sys
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sentinel.download import digest
from sentinel.p11.bench import bounds, corpus
from sentinel.p12.experiment import observe, summarize
from sentinel.p12.fit import Draw
from sentinel.p12.network import CNN, Front, simulate
from sentinel.p12.profile import parity
from sentinel.p12.stream import score


def stats(values):
    a = np.asarray(values)
    return dict(
        n=len(a),
        positive=int((a >= 0).sum()),
        p50_p95_max=np.percentile(a, [50, 95, 100]).tolist(),
    )


def clips(data, front, net):
    """Score one view per file, then vary the endpoint on GO with no background."""
    rows = defaultdict(list)
    for group in data.words:
        for i in range(0, len(group), 64):
            paths = group[i : i + 64]
            waves = [data.read(path, 16000) for path in paths]
            aligned = np.pad(np.stack(waves), ((0, 0), (0, 384)))
            values = score(net(front(torch.from_numpy(aligned))[:, None])).tolist()
            for path, z in zip(paths, values):
                rows[path.split("/")[0]].append(z)
            if group is data.words[0]:
                for delta in [-4096, 0, 128, 2048, 4096]:
                    x = np.zeros_like(aligned)
                    for j, w in enumerate(waves):
                        stop = bounds(w)[1] + delta
                        a, b = max(0, stop - 16384), min(stop, len(w))
                        if b > a:
                            x[j, 16384 - stop + a : 16384 - stop + b] = w[a:b]
                    rows[f"go_end_{delta}"].extend(
                        score(net(front(torch.from_numpy(x))[:, None])).tolist()
                    )
    return {k: stats(v) for k, v in sorted(rows.items())}


@torch.inference_mode()
def run(folder):
    state = json.loads((folder / "run.json").read_text())
    cfg = state["config"]
    model = torch.load(folder / "model.pt", weights_only=True, map_location="cpu")
    if model["key"] != state["key"] or state["source"] == "synthetic only":
        raise ValueError("incompatible model")
    dev = json.loads((folder / "dev.json").read_text())
    net = CNN().eval()
    front = Front()
    net.load_state_dict(model["net"])
    front.load_state_dict(model["front"])
    with tempfile.TemporaryDirectory() as tmp:
        parts = corpus(Path(tmp))
        if digest(Path(tmp) / "partitions.json") != cfg["splits"]:
            raise ValueError("split mismatch")
    data = parts["dev"]
    x = front(Draw(parts["train"], cfg["seeds"][0]).batch(parts["train"], 100)[0])[
        :, None
    ]
    q, _ = simulate(net, x)
    rolling = front(
        torch.from_numpy(
            np.concatenate([data.read(p, 16000) for p in data.words[0][:4]])
        )
    )[None, None]
    checks = {}
    base = net.sequence(x)
    for name, m in [("fp", net), ("folded", net.folded()), ("fake", q)]:
        checks[name] = dict(
            parity={kind: parity(m, rolling, kind) for kind in ["valid", "selective"]},
            max_layer_delta=[
                (a - b).abs().max().item() for a, b in zip(base, m.sequence(x))
            ],
            max_score_delta=(score(net(x)) - score(m(x))).abs().max().item(),
        )
    result = dict(
        key=state["key"],
        model_sha256=digest(folder / "model.pt"),
        epoch=model["epoch"],
        policy=dev["policy"],
        aligned=clips(data, front, net),
        checks=checks,
        gates={},
    )
    for gate in (cfg["gate"], [48, 16]):
        trial = observe(data, "dev", cfg, front, net, 4, dev["policy"], gate)
        result["gates"][str(gate)] = {
            k: summarize({k: v}, dev["policy"], True)[k] for k, v in trial
        }
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(run(Path(sys.argv[1])), allow_nan=False))
