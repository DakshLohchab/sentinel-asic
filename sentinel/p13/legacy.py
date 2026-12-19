"""Legacy GO regression on previously viewed 1.2 sources only, no retuning."""

import json
import torch
from sentinel.p11.bench import Benchmark, match as legacy_match
from sentinel.p12.audit import ROOT
from .data import OUT, WORK, corpus, BASE, save, VOCAB
from .model import load
from .evaluate import scores
from .score import decode


def regression():
    torch.set_num_threads(1)
    test = corpus(WORK)["test"]
    f = json.loads((ROOT / "m5/frozen.json").read_text())["config"]
    result = {}
    # Immutable development choices must exist before scoring any legacy speech.
    for name in ["reference", "corrected"]:
        policy = json.loads((OUT / (name + "_go") / "choice.json").read_text())[
            "policy"
        ]
        net, front = load(name)
        result[name] = {}
        for c in [*f["snrs"], "negative"]:
            stream = Benchmark(test, f, "test", str(c))
            z = scores(stream, net, front, VOCAB.index("go"))
            d = decode(z, policy)
            hits, extras = legacy_match(stream.targets, d.wakes, f["matching"])
            result[name][str(c)] = dict(
                hits=len(hits),
                total=len(stream.targets),
                extras=len(extras),
                hours=stream.samples / 57600000,
                wakes=d.wakes,
            )
            print(name, c, len(hits), len(extras), flush=True)
    save(OUT / "legacy.json", result)
