"""Exercise the full development replay with invented scores, never trained weights."""

import csv
import json

import numpy as np
import pytest
import torch

from scripts.kaggle17 import recovery, review
from sentinel.download import digest
from sentinel.p14.model import Front
from sentinel.p17.budget import estimate
from sentinel.p17.evaluate import MODES, NEG, details, grid, select
from sentinel.p17.model import Wake


def write(path, value):
    path.write_text(json.dumps(review.plain(value)))


def make_review(root, epoch, cost):
    dest = root / f"dev_{epoch}"
    dest.mkdir()
    data, rows = {}, {}
    for c in review.CONDITIONS:
        live = np.ones((60 if c in NEG else 9) * 3750, dtype=bool)
        scores = np.full(len(live[63::8]), -5.0, dtype=np.float32)
        rows[c] = []
        if c not in NEG:
            rows[c] = [
                {
                    "target": True,
                    "scene": "synthetic",
                    "path": f"marvin/fixture_{j}",
                    "end": 16384 + 2048 * j * 32,
                }
                for j in range(103)
            ]
            if not c.endswith("_removed"):
                scores[np.arange(103) * 32] = 1
        data[c + "_live"] = live
        data[c + "_z"] = scores
    data["probe_z"] = np.full((721, 16), -5.0, dtype=np.float32)
    data["probe_live"] = np.ones((721, 16), bool)
    controls = [
        {
            "path": str(i),
            "kind": kind,
            "context": context,
            "meta": {"remaining": int(i > 0)},
        }
        for i in range(103)
        for context in ("silence", "noise", "speech", "legacy")
        for kind in (["full", "cut"] if context != "legacy" else ["cut"])
    ]
    write(dest / "meta.json", {"rows": rows, "probes": controls})
    np.savez_compressed(dest / "scores.npz", **data)
    streams, probes = review.stream_inputs(dest, cost)
    curve = grid(streams, probes, epoch)
    write(dest / "curve.json", curve)
    pick = max(curve, key=lambda r: (r["pass"], r["rank"]))
    assert pick["pass"]
    results = {
        c: {mode: details(v, g, pick["cutoff"]) for g, mode in enumerate(MODES)}
        for c, v in streams.items()
    }
    write(
        dest / "report.json",
        {
            "point": pick,
            "diagnostic_only": False,
            "isolated": 0,
            "saturation": False,
            "results": results,
        },
    )
    return pick


def test_replay_and_private_candidate_from_earlier_review(tmp_path):
    root = tmp_path / "sentinel17_fit"
    root.mkdir()
    write(
        root / "preflight.json",
        {"signature": recovery.PIN, "manifests": recovery.MANIFESTS},
    )
    history = [{"epoch": i, "updates": 120 * i, "loss": 2.0} for i in range(1, 61)]
    write(root / "history.json", history)
    cost = estimate(Wake())
    points = [make_review(root, epoch, cost) for epoch in (20, 40, 60)]
    decision = select(points)
    assert decision["epoch"] == 20
    write(root / "decision.json", decision)
    save = root / "epoch_20.pt"
    torch.save(
        {
            "net": Wake().state_dict(),
            "front": Front().state_dict(),
            "updates": 2400,
            "signature": recovery.LEGACY,
            "history": history[:20],
            "reviews": points[:1],
            "opt": {"test": 1},
        },
        save,
    )
    out = tmp_path / "replay"
    review.replay([root], out)
    assert json.loads((out / "summary.json").read_text())["decision"] == decision
    with (out / "conditions.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 78
    assert review.export_candidate([root], out, {"status": "failed"}) is None
    assert not list(out.glob("*.pt"))
    save.with_suffix(".sha256").write_text("broken")
    with pytest.raises(ValueError, match="digest"):
        review.export_candidate([root], out, decision)
    save.with_suffix(".sha256").write_text(digest(save))
    info = review.export_candidate([root], out, decision)
    checkpoint = torch.load(out / info["file"], weights_only=True, map_location="cpu")
    assert info["sha256"] == digest(out / info["file"])
    assert checkpoint["epoch"] == 20 and checkpoint["cutoff"] == decision["cutoff"]
    assert "opt" not in checkpoint and "sampler" not in checkpoint
    assert "front" in checkpoint and "net" in checkpoint
