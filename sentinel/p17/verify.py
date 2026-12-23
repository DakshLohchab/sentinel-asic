"""CPU preflight with public V2. Only aggregate statistics leave the process."""

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from sentinel.p13.data import scene
from sentinel.p14.fragments import audit_pairs

from .budget import estimate, service
from .decode import Decoder
from .loss import labels
from .model import activity, dense, stream
from .scenes import CFG, Draw, partitions, verify_audio
from .train import Trainer, samples


@torch.inference_mode()
def parity(net, front, x):
    rng = np.random.default_rng(CFG["seed"])
    chunks = np.split(x, np.sort(rng.integers(len(x), size=49)))
    z = dense(net, front, [x])
    alt = dense(net, front, chunks)
    np.testing.assert_allclose(z, alt, rtol=0, atol=1e-4)
    live = activity(chunks)
    rows = stream(net, front, chunks, live)
    ids = [r.index for r in rows]
    if ids != np.flatnonzero(live[63::8]).tolist():
        raise ValueError("gate disagreement")
    vals = np.array([r.score for r in rows])
    np.testing.assert_allclose(z[ids], vals, rtol=0, atol=1e-4)
    for h in (-1.0, 0.0, 1.0):
        traces = []
        for scores in (z[ids], alt[ids], vals):
            d = Decoder(h)
            for i, v in zip(ids, scores, strict=True):
                d.observe(i, v)
            traces.append(d.wakes)
        if traces[0] != traces[1] or traces[1] != traces[2]:
            raise ValueError("wake parity")
    cold = sum(r.cold for r in rows)
    return {
        "ticks": len(ids),
        "cold": cold,
        "fft": cold * 48 + 8 * len(ids),
        "max_error": float(abs(z[ids] - vals).max(initial=0)),
        "chunk_error": float(abs(z - alt).max(initial=0)),
    }


def coverage(train, batches):
    d = Draw(train, CFG["seed"])
    voices = set()
    ticks = 0
    worst = 0.0
    tail = 49152
    phases = set()
    examples = []
    for j in range(batches):
        batch = d.batch()
        y = labels(batch)
        ticks += int(y.negative.sum())
        for i, s in enumerate(batch):
            if np.abs(s.pcm).max() > 0.981 or (i >= 16 and not y.negative[i].all()):
                raise ValueError("invalid negative or clipped PCM")
            for end in s.ends:
                phases.add(end % 2048)
            for db in s.measured:
                worst = max(worst, abs(db - float(s.snr)))
            for _, end, path in s.competitors:
                tail = min(tail, 49152 - end)
                voices.add(path.split("/")[1].split("_")[0])
            for path in s.targets:
                voices.add(path.split("/")[1].split("_")[0])
            if i < 16:
                cut = batch[i + 16]
                if (
                    s.targets != cut.targets
                    or len(cut.cuts) != len(s.ends)
                    or s.competitors != cut.competitors
                ):
                    raise ValueError("unmatched cuts")
                if j == 0 and i < 7:
                    examples.append(
                        {
                            "scene": s.scene,
                            "snr": s.snr,
                            "context": s.context,
                            "ends": s.ends,
                            "cuts": cut.cuts,
                            "other_ends": [v[1] for v in s.competitors],
                        }
                    )
    if (
        tail < 12288
        or worst > 0.25
        or any(v for k, v in d.count.items() if k.endswith("_post_samples"))
    ):
        raise ValueError("tail, SNR or overflow")
    return {
        "batches": batches,
        "streams": 64 * batches,
        "negative_ticks": ticks,
        "voices": len(voices),
        "min_tail": tail,
        "phases": len(phases),
        "max_abs_target_snr_error": worst,
        "counts": dict(d.count),
        "examples": examples,
    }


def check(root, batches=120):
    start = time.monotonic()
    parts = partitions(root, dev=True)
    report = {
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "manifests": verify_audio(parts),
    }
    report["probe"] = audit_pairs(parts["dev"], "marvin")
    report["probe"]["no_energy"] = int(report["probe"]["no_energy"])
    if [report["probe"][k] for k in ("n", "empty_prefix", "no_energy")] != [103, 1, 0]:
        raise ValueError("p14 source regression")
    train = parts["train"]
    report["coverage"] = coverage(train, batches)
    t = Trainer(train, "cpu")
    with tempfile.TemporaryDirectory() as tmp:
        first = t.step()
        p = Path(tmp) / "smoke.pt"
        t.save(p)
        second = t.step()
        u = Trainer(train, "cpu", p)
        if second != u.step() or not all(
            torch.equal(v, u.net.state_dict()[k]) for k, v in t.net.state_dict().items()
        ):
            raise ValueError("non-identical CPU restart")
    report["optimizer"] = {"first": first, "second": second, "restart_exact": True}
    net = t.net.eval()
    front = t.front
    report["budget"] = estimate(net)
    for name, flags in {
        "restart": [True] * 28118,
        "warm": [True] + [False] * 28117,
        "bursts": [i % 11 == 0 for i in range(28118)],
    }.items():
        stats = service(range(len(flags)), flags, report["budget"])
        stats.pop("interrupts")
        if any(stats.values()):
            raise ValueError("missed deadline")
        report[name] = stats
    batch = t.draw.batch()
    with torch.inference_mode():
        z = net(front(samples(batch, "cpu"))[:, None]).numpy()
    report["parity"] = {}
    for i in (0, 1, 16, 32, 56, 57):
        s = batch[i]
        ref = dense(net, front, [s.pcm])
        np.testing.assert_allclose(z[i], ref, atol=1e-4, rtol=0)
        report["parity"][str(i)] = dict(
            **parity(net, front, s.pcm), batch_error=float(abs(z[i] - ref).max())
        )
    x = next(scene(train, "marvin", "train", "W3", 1))[0]
    report["parity"]["minute"] = parity(net, front, x)
    if not report["parity"]["minute"]["ticks"]:
        raise ValueError("no cache opportunity")
    report["elapsed_seconds"] = time.monotonic() - start
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--batches", type=int, default=120)
    args = parser.parse_args()
    print(json.dumps(check(args.root, args.batches), indent=2, allow_nan=False))
