"""Validate the interrupted fit. Bridge only the known b051a1b sampler defect."""

import json
import shutil

import torch

from sentinel.download import digest
from sentinel.p17.scenes import CFG
from sentinel.p17.train import signature

LEGACY = "f77c99528c203845162ef77fa67720c36cfa47320472ab3cb2fabbd809cf3756"
PIN = "98c327318738651e54841fe5610f240533f3087aee7d323aa9606d6e90e02f9e"
MANIFESTS = {
    "train": "2917af0adc13e3c5591ee0af5c7137dbfe232db88684027e8bfff1235712c6da",
    "dev": "9083ee42a7cd69332c5237ec2bcfe13eaffe73bde88a4234ef93924f41f79da0",
}
REVIEW_FILES = ("scores.npz", "meta.json", "curve.json", "report.json")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def compatible(source, epoch):
    return source == PIN or (source == LEGACY and 0 < epoch <= 35)


def discover(roots, fresh):
    """Only inspect the expected training output, never load arbitrary checkpoints."""
    folders = set()
    for root in roots:
        if not root.is_dir():
            continue
        for name in ("epoch_*.pt", "history.json", "decision.json"):
            for p in root.rglob(name):
                if p.parent.name == "sentinel17_fit":
                    folders.add(p.parent.resolve())
    if not folders:
        require(
            fresh,
            "No checkpoint visible. Use the live session or attach the full private sentinel17_fit folder. A fresh fit requires explicit opt-in.",
        )
        return None
    require(not fresh, "A previous fit is visible. Disable fresh start to protect it.")
    require(
        not any((base / "decision.json").exists() for base in folders),
        "A completed fit already exists. No retraining.",
    )
    choices = []
    for base in folders:
        for epoch in range(
            CFG["checkpoint_every"], CFG["epochs"] + 1, CFG["checkpoint_every"]
        ):
            path = base / f"epoch_{epoch:02d}.pt"
            if path.is_file() and path.with_suffix(".sha256").is_file():
                choices.append((epoch, path))
    require(
        choices,
        "No complete checkpoint pair. Keep epoch_35.pt and its .sha256 file together.",
    )
    last = max(epoch for epoch, _ in choices)
    paths = [p for epoch, p in choices if epoch == last]
    require(
        len(paths) == 1, "Multiple latest checkpoints. Attach just one trusted fit."
    )
    path = paths[0]
    # Separate incomplete sessions must belong to the same history.
    for base in folders - {path.parent}:
        epochs = [e for e, p in choices if p.parent == base]
        # A stopped continuation may have written history but no new checkpoint.
        if not epochs:
            continue
        existing = read(base / "history.json")
        prefix = read(path.parent / "history.json")
        require(
            existing[: max(epochs)] == prefix[: max(epochs)],
            "Mixed training histories",
        )
    return path


def verified_state(path, device):
    require(signature() == PIN, "Unrecognized training code")
    epoch = int(path.stem.split("_")[1])
    require(
        epoch in range(5, 61, 5) and path.name == f"epoch_{epoch:02d}.pt",
        "Invalid epoch file",
    )
    require(
        path.with_suffix(".sha256").read_text().strip() == digest(path),
        "Checkpoint digest mismatch",
    )
    s = torch.load(path, map_location="cpu", weights_only=True)
    require(
        compatible(s["signature"], epoch),
        "Unsupported checkpoint signature or past the last safe legacy checkpoint",
    )
    require(
        s["device"] == device and s["version"] == str(torch.__version__),
        "Resume with the same PyTorch version and device type",
    )
    steps = epoch * CFG["steps"]
    require(
        s["updates"] == steps
        and len(s["history"]) == epoch
        and s["sampler"]["index"] == steps * CFG["streams"][0]
        and s["opt"]["state"]
        and all(
            row["epoch"] == i and row["updates"] == i * CFG["steps"]
            for i, row in enumerate(s["history"], 1)
        ),
        "Incomplete optimizer, sampler or epoch state",
    )
    require(
        [r["epoch"] for r in s["reviews"]] == [i for i in CFG["review"] if i <= epoch],
        "Review history mismatch",
    )
    return s


def prepare(path, staging, device="cuda"):
    """Write a temporary compatible copy. Never edit the supplied checkpoint."""
    s = verified_state(path, device)
    base = path.parent
    info = read(base / "preflight.json")
    require(
        info["signature"] == s["signature"] and info["manifests"] == MANIFESTS,
        "Source or data manifest mismatch",
    )
    require(
        read(base / "history.json")[: len(s["history"])] == s["history"],
        "History prefix mismatch",
    )
    for point in s["reviews"]:
        epoch = point["epoch"]
        folder = base / f"dev_{epoch}"
        require(
            all((folder / f).is_file() for f in REVIEW_FILES),
            f"Missing dev_{epoch} files. Mount the entire training folder.",
        )
        require(read(folder / "report.json")["point"] == point, "Saved review mismatch")
        saved = verified_state(base / f"epoch_{epoch:02d}.pt", device)
        require(
            saved["history"] == s["history"][:epoch] and saved["reviews"][-1] == point,
            "Incompatible earlier checkpoint",
        )
    staging.mkdir(parents=True, exist_ok=False)
    copy = staging / path.name
    source = s["signature"]
    if source == LEGACY:
        # Sampler repairs first affect the pinned draw sequence
        # at batch 4577. Preserve tensors, RNGs, sampler and reviews.
        s["signature"] = PIN
        torch.save(s, copy)
    else:
        shutil.copyfile(path, copy)
    copy.with_suffix(".sha256").write_text(digest(copy))
    return copy, {
        "epoch": len(s["history"]),
        "updates": s["updates"],
        "source_signature": source,
        "source_sha256": digest(path),
        "resume_sha256": digest(copy),
        "target_signature": PIN,
    }


def carry_forward(path, out):
    """Consolidate completed review files alongside the new fit for future recovery."""
    base = path.parent
    epoch = int(path.stem.split("_")[1])
    # Without new state a copied old review would look like an independent fit.
    if not any(p.with_suffix(".sha256").exists() for p in out.glob("epoch_*.pt")):
        return
    for i in CFG["review"]:
        if i <= epoch:
            folder = out / f"dev_{i}"
            folder.mkdir(exist_ok=True)
            for name in REVIEW_FILES:
                src = base / f"dev_{i}" / name
                if not (folder / name).exists():
                    shutil.copyfile(src, folder / name)
            for suffix in [".pt", ".sha256"]:
                file = f"epoch_{i:02d}{suffix}"
                if not (out / file).exists():
                    shutil.copyfile(base / file, out / file)
