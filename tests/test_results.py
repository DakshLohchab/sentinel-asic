"""Cross-check committed measurements against the underlying event logs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from sentinel.learn import Model, mlp
from sentinel.metrics import summarize

ROOT = Path("results/metrics")
pytestmark = pytest.mark.skipif(not (ROOT/"streams.csv").exists(), reason="Run full evaluation first")


def test_checkpoint_export():
    key = json.loads((ROOT/"training.json").read_text())["key"]
    model_path = Path("models/full")/key
    net = mlp(144, 16)
    net.load_state_dict(torch.load(model_path/"best.pt", map_location="cpu", weights_only=True))
    model = Model.load(model_path/"model.npz")
    x = np.random.default_rng(21).normal(size=(50,144)).astype("f")
    np.testing.assert_allclose(model.logits(x), net(torch.from_numpy(x)).detach().numpy(),
                               atol=2e-5, rtol=1e-5)


def test_all_stream_results():
    cfg = json.loads((ROOT/"config.json").read_text())
    a = cfg["audio"]
    data = pd.read_csv(ROOT/"streams.csv")
    for condition, rows in data.groupby("condition"):
        truth = pd.read_csv(ROOT/f"annotations_{condition}.csv.gz")
        events = pd.read_csv(ROOT/f"events_{condition}.csv.gz")
        assert rows.seconds.nunique() == 1 and len(rows) == 9
        assert len(truth)*cfg["evaluation"]["slot_frames"] == rows.frames.iloc[0]
        assert (truth.label == 0).sum() == (0 if condition == "negative" else 402)
        for r in rows.itertuples():
            times = events.loc[events.name == r.name, "sample"].to_numpy()
            assert np.all(np.diff(times) >= cfg["detector"]["cooldown"]*a["frame"])
            metrics = summarize(truth[truth.label == 0].onset.to_numpy(), times.tolist(), r.seconds, cfg)
            assert (r.tp, r.fp, r.fn) == (metrics["tp"], metrics["fp"], metrics["fn"])
            assert r.classifier_macs == r.classifications*2352
            if r.name == "A":
                assert r.bin_frames == 16*r.frames
                assert r.classifications == (r.frames-a["frames"])//cfg["evaluation"]["stride"]+1
            else:
                assert r.exit_4+r.exit_8+r.exit_16 == r.candidates
                assert r.candidate_bins == 4*r.exit_4+8*r.exit_8+16*r.exit_16
                assert r.bin_frames == r.candidate_bins*a["frames"]
                if r.name != "B":
                    assert r.classifications == r.exit_4+2*r.exit_8+3*r.exit_16
            assert r.recurrences == a["frame"]*(r.bin_frames+r.refreshes)
            if not r.name.startswith("D"):
                assert r.refreshes == 0


def test_calibration_provenance():
    policies = json.loads((ROOT/"tuned.json").read_text())
    validation = pd.read_csv(ROOT/"validation_grid.csv")
    assert policies["policies"]["D_SHARED"] == policies["policies"]["C_BALANCED"]
    for name, policy in policies["policies"].items():
        if name == "D_SHARED":
            continue
        subset = validation[validation.name == name]
        distance = (subset.recall-policies["target"]).abs()
        chosen = np.logical_and.reduce([np.isclose(subset[k],val) for k,val in policy.items()])
        assert chosen.sum() == 1
        assert distance[chosen].iloc[0] == pytest.approx(distance.min())
