"""Use disposable CPU state and synthetic metadata, never private weights."""

import json
from pathlib import Path

import pytest
import torch

from scripts.kaggle17 import recovery as r
from scripts.kaggle17.diagnostics import same
from sentinel.download import digest
from sentinel.p17.train import Trainer

from .test_scenes import Synthetic


def write(p, x):
    p.write_text(json.dumps(x))


def interrupted(tmp_path):
    base = tmp_path / "run_001" / "sentinel17_fit"
    base.mkdir(parents=True)
    write(base / "preflight.json", {"signature": r.LEGACY, "manifests": r.MANIFESTS})
    history = [{"epoch": i, "updates": i * 120, "loss": 1.0} for i in range(1, 39)]
    write(base / "history.json", history)
    point = {"epoch": 20, "cutoff": 1.0}
    dev = base / "dev_20"
    dev.mkdir()
    for f in r.REVIEW_FILES:
        write(dev / f, {"point": point})
    t = Trainer(Synthetic(), "cpu")
    t.step()
    t.reviews = [point]
    for epoch in [20, 35]:
        t.history = history[:epoch]
        t.updates = epoch * 120
        t.draw.index = t.updates * 16
        p = base / f"epoch_{epoch}.pt"
        t.save(p)
        s = torch.load(p, map_location="cpu", weights_only=True)
        s["signature"] = r.LEGACY
        torch.save(s, p)
        p.with_suffix(".sha256").write_text(digest(p))
    return p, t


def test_recovery_keeps_earlier_review_and_restarts_exactly(tmp_path):
    p, t = interrupted(tmp_path)
    old = digest(p)
    assert r.discover([tmp_path], False) == p
    path, info = r.prepare(p, tmp_path / "staging", device="cpu")
    assert info["updates"] == 4200 and info["epoch"] == 35
    assert p != path and digest(p) == old
    a, b = (torch.load(x, map_location="cpu", weights_only=True) for x in (p, path))
    assert a.pop("signature") == r.LEGACY and b.pop("signature") == r.PIN
    assert same(a, b)
    with pytest.raises(ValueError, match="identical"):
        Trainer(Synthetic(), "cpu", p)
    target = t.step()
    u = Trainer(Synthetic(), "cpu", path)
    assert u.step() == target and u.updates == 4201
    assert same(t.net.state_dict(), u.net.state_dict())
    assert same(t.opt.state_dict(), u.opt.state_dict())
    out = tmp_path / "continued"
    out.mkdir()
    r.carry_forward(p, out)
    assert not list(out.iterdir())
    (out / "epoch_40.pt").touch()
    (out / "epoch_40.sha256").touch()
    r.carry_forward(p, out)
    assert digest(out / "epoch_20.pt") == digest(p.parent / "epoch_20.pt")
    assert (out / "dev_20" / "scores.npz").is_file()
    assert not (out / "epoch_35.pt").exists()


def test_recovery_guards(tmp_path):
    with pytest.raises(ValueError, match="No checkpoint"):
        r.discover([tmp_path], False)
    assert r.discover([tmp_path], True) is None
    p, _ = interrupted(tmp_path)
    with pytest.raises(ValueError, match="previous fit"):
        r.discover([tmp_path], True)
    with pytest.raises(ValueError, match="device type"):
        r.prepare(p, tmp_path / "staging")
    with pytest.raises(ValueError, match="source|digest|signature"):
        p.with_suffix(".sha256").write_text("wrong")
        r.verified_state(p, "cpu")
    assert not r.compatible("unknown", 35)
    assert not r.compatible(r.LEGACY, 40)
    write(p.parent / "decision.json", {"status": "failed"})
    with pytest.raises(ValueError, match="already exists"):
        r.discover([tmp_path], False)


def test_exact_bundle_and_default_no_launch(tmp_path):
    from scripts.build_phase1_7 import files
    from scripts.kaggle17.build import build

    n = build()
    assert n == json.loads(Path("notebooks/SENTINEL_1_7_Recovery.ipynb").read_text())
    ns = {}
    for c in n["cells"]:
        if c["cell_type"] == "code":
            exec("".join(c["source"]), ns)  # noqa: S102 - local builder output
            ns["_OUTPUT"] = tmp_path
    assert ns["AVAILABLE_HOURS"] is None and ns["FRESH_START"] is False
    assert not (tmp_path / "SENTINEL17").exists()
    ns["_unpack"](tmp_path)
    for p in files():
        assert (tmp_path / p).read_bytes() == Path(p).read_bytes()


def test_live_backup_is_private_and_repeatable(tmp_path):
    import zipfile

    from scripts.kaggle17.build import live_cell

    fit = tmp_path / "SENTINEL17/run_001/sentinel17_fit"
    fit.mkdir(parents=True)
    (fit / "epoch_35.pt").write_bytes(b"fixture")
    (fit / "partial.part").touch()
    program = live_cell().replace('Path("/kaggle/working")', repr(tmp_path))
    # Launching the live cell with default settings should only make a backup.
    ns = {"PosixPath": type(tmp_path)}
    exec(program, ns)  # noqa: S102
    original = tmp_path / "SENTINEL_1_7_PRIVATE_original.zip"
    with zipfile.ZipFile(original) as z:
        assert z.namelist() == ["sentinel17_fit/epoch_35.pt"]
        assert z.read(z.namelist()[0]) == b"fixture"
    before = original.stat().st_mtime_ns
    exec(program, ns)  # noqa: S102
    assert original.stat().st_mtime_ns == before
    assert not (fit.parent.parent / "run_002").exists()
    evaluation = fit.parent / "SENTINEL_1_7_evaluation"
    evaluation.mkdir()
    (evaluation / "candidate.pt").touch()
    archive = tmp_path / "new.zip"
    ns["_private_archive"](archive, fit, evaluation)
    with zipfile.ZipFile(archive) as z:
        assert "SENTINEL_1_7_evaluation/candidate.pt" in z.namelist()


def test_continuation_without_a_checkpoint_does_not_mask_source(tmp_path):
    p, _ = interrupted(tmp_path)
    fit = tmp_path / "run_002/sentinel17_fit"
    fit.mkdir(parents=True)
    write(fit / "history.json", [{"epoch": 1}])
    assert r.discover([tmp_path], False) == p
