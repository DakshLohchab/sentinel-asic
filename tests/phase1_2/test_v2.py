"""Offline checks on archived real V2 evidence, including checkpoint recovery."""

import json
from pathlib import Path
import shutil

import pytest
import torch

from scripts.verify_v2 import verify
from scripts.recover_v2 import STE
from scripts.screen_v2 import Tagged
from sentinel.p12.network import CNN, Front
from sentinel.p12.stream import match

ROOT = Path(__file__).resolve().parents[2] / "results/phase1_2/v2"
CAMPAIGN = json.loads((ROOT / "campaign.json").read_text())


@pytest.mark.parametrize("seed", sorted(CAMPAIGN["seeds"]))
def test_archive_recovery(seed):
    folder = ROOT / seed
    result = verify(folder, CAMPAIGN["seeds"][seed])
    settings = json.loads((folder / "lock.json").read_text())["settings"]
    model = torch.load(folder / "model.pt", weights_only=True, map_location="cpu")
    assert model["key"] == json.loads((folder / "run.json").read_text())["key"]
    net, front = CNN().eval(), Front()
    net.load_state_dict(model["net"])
    front.load_state_dict(model["front"])
    with torch.no_grad():
        assert torch.isfinite(net(front(torch.zeros(1, 16384))[:, None])).all()
    for arm in ("continuous", "gated", "pcm_continuous"):
        for name in settings["conditions"]:
            row = result[arm][name]
            ends = [event["end"] for event in row["waterfall"]["events"]]
            assert sorted(match(ends, row["events"])) == row["ids"]
            assert row["cost"]["serialized"]["hits"] == len(
                match(ends, row["cost"]["serialized"]["interrupts"])
            )


def test_modified_cutoff_is_rejected(tmp_path):
    folder = tmp_path / "7319"
    shutil.copytree(ROOT / "7319", folder)
    (folder / "choice.json").write_text("{}")
    with pytest.raises(ValueError, match="choice.json"):
        verify(folder, CAMPAIGN["seeds"]["7319"])


def test_recovery_gradient_excludes_saturated_values():
    values = torch.tensor([-140.0, -1.2, 0.0, 1.6, 130.0], requires_grad=True)
    rounded = STE(1.0)(values)
    torch.testing.assert_close(rounded, torch.tensor([-127.0, -1.0, 0.0, 2.0, 127.0]))
    rounded.sum().backward()
    torch.testing.assert_close(values.grad, torch.tensor([0.0, 1.0, 1.0, 1.0, 0.0]))


def test_auxiliary_labels_skip_background_overlap_and_truncation():
    from types import SimpleNamespace

    draw = SimpleNamespace(hard=[], stats={"truncated": 1})
    tag = Tagged(SimpleNamespace(words=[]), draw)
    tag.names = [[], ["go/a"], ["go/b", "off/d"], ["off/e"]]
    tag.cuts = [0, 0, 0, 0]
    assert tag.labels({"go": 1, "off": 2}).tolist() == [-100, 1, -100, -100]


def test_all_registered_seeds_and_interruption_are_accounted_for():
    import yaml

    cfg = yaml.safe_load(Path("configs/phase1_2.yaml").read_text())
    assert set(CAMPAIGN["seeds"]) == set(map(str, cfg["seeds"]))
    assert CAMPAIGN["primary"] == cfg["seeds"][0]
    last = ROOT / "7321"
    first = json.loads((last / "interrupted-attempt.json").read_text())
    replacement = json.loads((last / "attempt.json").read_text())
    assert first["lock"] == replacement["lock"] == CAMPAIGN["seeds"]["7321"]["lock"]
    assert first["started"] < replacement["started"]
