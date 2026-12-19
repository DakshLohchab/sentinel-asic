"""Forced-check diagnostic on the historical mixed W0, no threshold search."""

import json
import torch
import numpy as np
from collections import Counter
from .data import corpus, WORK, OUT, VOCAB, CFG, encode, save
from .model import load
from .gate import tapes, noise_chunks, levels, arm
from .evaluate import odds, closed


@torch.inference_mode()
def run(name):
    torch.set_num_threads(1)
    policy = {
        w: json.loads((OUT / (name + "_" + w) / "choice.json").read_text())["policy"]
        for w in CFG["words"]
    }
    net, front = load(name)
    parts = corpus(WORK)
    state = (0.0, 0.0, 0.0, 0, 0)
    f = []
    ledger = Counter()
    carry = np.empty(0, "f")
    outputs = {w: [] for w in CFG["words"]}
    for k, x in enumerate(noise_chunks(parts, tapes(parts), "W0", 600)):
        # As in the pilot use the original signal for float gates, signed PCM for fixed.
        block, state = levels(x.astype(float), state)
        f.append(block)
        raw = np.concatenate((carry, encode(x, ledger, "W0")))
        n = 1 + (len(raw) - 16384) // 2048
        a = raw[: 16384 + (n - 1) * 2048]
        h = (
            net.sequence(front(torch.from_numpy(a))[None, None])[-1][0, :, 62::8]
            .mean(-1)
            .T
        )
        for w, z in outputs.items():
            z.extend(odds(net, h, VOCAB.index(w)).tolist())
        carry = raw[n * 2048 :].copy()
        if k % 100 == 99:
            print(k + 1, flush=True)
    f = np.concatenate(f, axis=1)
    result = dict(ledger=ledger)
    pilot = json.loads((OUT / "gate.json").read_text())["W0"]
    for gate in ["G4", "G4b", "G4b_fixed"]:
        live = arm(f, gate)[0]
        assert live.sum() == pilot[gate]["active"]
        result[gate] = {}
        for w, z in outputs.items():
            assert len(z) == 281243
            d, work = closed(z, live, policy[w])
            result[gate][w] = dict(work=work, wakes=d.wakes, stats=d.stats)
    save(OUT / (name + "_mixed.json"), result)
