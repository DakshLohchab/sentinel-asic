"""Frozen Phase 1.2 comparator on new stimuli and standalone precision screens."""

import torch
import numpy as np
import json
from sentinel.p12.network import CNN, Front
from sentinel.p12.experiment import continuous
from .data import corpus, WORK, OUT, BASE, CFG, scene, save
from .draw import Sampler
from .precision import build
from .score import sweep
from .evaluate import summary, compact


def evaluate(quantized=False):
    torch.set_num_threads(1)
    parts = corpus(WORK)
    state = torch.load(BASE / "model.pt", weights_only=True)
    net = CNN().eval()
    net.load_state_dict(state["net"])
    front = Front()
    front.load_state_dict(state["front"])
    arms = {"fp32": (net, front)}
    if quantized:
        draw = Sampler(parts["train"], 7319)
        train = [front(draw.batch(parts["train"], 64)[0])[:, None] for _ in range(12)]
        arms = {"folded": (net.folded(), front)}
        for label, hi in [("ptq128", 127), ("ptq256", 255), ("qat256", 255)]:
            model, quant = build(net, train, hi)
            if label == "qat256":
                model.load_state_dict(
                    torch.load(OUT / "control_qat.pt", weights_only=True)["net"]
                )

            class FrontEnd:
                hop = 256

                def __init__(self, quant):
                    self.quant = quant

                def __call__(self, x):
                    return self.quant(front(x))

            arms[label] = (model.eval(), FrontEnd(quant))
    policy = json.loads((BASE / "choice.json").read_text())["policy"]
    result = {}
    # Ten minutes per diagnostic profile. No threshold transfer to the reference.
    for role in ["dev", "cal"]:
        streams = {name: {} for name in arms}
        for c in CFG["conditions"] + CFG["profiles"]:
            ends = []
            labels = []
            chunks = []
            for x, _, rows, _ in scene(
                parts[role], "go", role, c, 10 if c in CFG["profiles"] else None
            ):
                labels.extend(rows)
                ends.extend(e["end"] for e in rows if e["target"])
                chunks.append(x)
            for name, (m, f) in arms.items():
                z = np.asarray([v for _, v in continuous(chunks, f, m)])
                streams[name][c] = dict(
                    z=z, hours=len(chunks) / 60, ends=ends, rows=labels
                )
            print(role, c, len(chunks), flush=True)
        for name, stream in streams.items():
            evidence = result.setdefault(name, {})
            evidence[role] = {c: summary(v, policy) for c, v in stream.items()}
            if role == "cal":
                leader, curve = sweep(stream, "cal")
                evidence["leader"] = leader
                evidence["retuned"] = {
                    c: summary(v, leader["policy"]) for c, v in stream.items()
                }
                compact(OUT / (name + "_control_curve.json.gz"), curve)
        save(
            OUT / ("quantized_control.json" if quantized else "fp_control.json"), result
        )
