"""Build the standalone, output-free Kaggle notebook from a narrow allowlist."""

import base64
import hashlib
import json
import textwrap
import zlib
from pathlib import Path


def files():
    paths = [
        "sentinel/__init__.py",
        "sentinel/data.py",
        "sentinel/download.py",
        "configs/phase1_3.yaml",
        "configs/phase1_4.yaml",
        "configs/phase1_7.yaml",
        "results/phase1_3/partitions.json",
        "results/phase1_3/profile.json",
    ]
    for package, modules in {
        "p11": "bench",
        "p12": "network scenes stream",
        "p13": "data gate",
        "p14": "core fragments model stream",
        "p17": "budget decode evaluate loss model replay scenes train verify",
    }.items():
        paths.extend(
            f"sentinel/{package}/{name}.py" for name in ["__init__", *modules.split()]
        )
    return sorted(paths)


def build():
    cells = []

    def add(kind, source, key, hidden=False):
        cell = {
            "cell_type": kind,
            "id": key,
            "metadata": {},
            "source": source.strip().splitlines(True),
        }
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
            if hidden:
                cell["metadata"] = {"jupyter": {"source_hidden": True}}
        cells.append(cell)

    add(
        "markdown",
        """
# SENTINEL 1.7  /  MARVIN
**Private Kaggle runbook · Direction A · FP32 only**

An offline source snapshot is embedded below. No Git clone, Internet, credentials, historical checkpoint or installation step is needed. Use a fresh Kaggle Python image with PyTorch, NumPy, pandas, SciPy, numba, tqdm and PyYAML. Keep the notebook and any outputs private.

1. Leave **inspect** selected to verify source integrity and print the cost worksheet without any data or GPU.
2. For **cpu**, attach exactly one extracted Speech Commands v0.02 root (for example, `sylkaladin/speech-commands-v2`). This checks original train/dev WAV digests, one dry epoch of scenes and a disposable two-step CPU restart test. It cannot measure recall.
3. Only after separate owner approval, use a fresh private CUDA session, set **fit**, confirm authorization and enter actual remaining session hours. Run all cells once. This starts one fixed fit after data, device, cache, restore and estimated runtime checks. Do not enable public sharing.

To resume the same fit, mount its last completed five-epoch .pt and adjacent .sha256 sidecar, set RESUME to its absolute path and use the same Torch version. Keep the previous output folder. Never load a checkpoint from an unknown source.
""",
        "intro",
    )
    add(
        "code",
        """
MODE = "inspect"   # inspect | cpu | fit
AUTHORIZED = False
HOURS_REMAINING = 0.0
RESUME = ""
""",
        "settings",
    )
    add(
        "markdown",
        """
## 1  /  Install the pinned code locally
The next cell carries the exact source and small public split descriptors. The installer checks SHA-256, refuses changed files and writes only into a dedicated working directory. Expand it to inspect the archive. The code is available as plain Python in `sentinel17/sentinel/p17` after installation.
""",
        "snapshot",
    )
    blob = zlib.compress(
        json.dumps({p: Path(p).read_text() for p in files()}, sort_keys=True).encode(),
        9,
    )
    checksum = hashlib.sha256(blob).hexdigest()
    add(
        "code",
        '''import base64, hashlib, json, os, sys, zlib
from pathlib import Path

WORK = Path(os.environ.get("SENTINEL_WORK", "/kaggle/working")).resolve()
ROOT = WORK / "sentinel17"
payload = base64.b64decode("""\n'''
        + textwrap.fill(base64.b64encode(blob).decode(), 96)
        + '''\n""")
if hashlib.sha256(payload).hexdigest() != "'''
        + checksum
        + """":
    raise ValueError("Embedded source changed")
if "sentinel" in sys.modules:
    raise RuntimeError("Restart the kernel for a clean import")
for name, body in json.loads(zlib.decompress(payload)).items():
    dst = ROOT / name
    if not dst.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("Unsafe path")
    dst.parent.mkdir(exist_ok=True, parents=True)
    if dst.exists():
        if dst.read_text() != body:
            raise ValueError("Conflicting version. Start in a clean work directory.")
    else:
        dst.write_text(body)
(ROOT / "data/v2").mkdir(exist_ok=True, parents=True)
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
print("Source verified", hashlib.sha256(payload).hexdigest())
""",
        "install",
        True,
    )
    add(
        "markdown",
        """
## 2  /  Check the graph and inputs
The ring holds 1.024 s of audio. The frontend reads 56 frames on a cold job or eight new frames on a warm job. A fixed G4b sleep clears stale features. Only the ordered 192-to-1 wake head is deployed. The 36-way classifier is for training and diagnostics.
""",
        "architecture",
    )
    add(
        "code",
        """
import torch
from sentinel.p17.budget import estimate
from sentinel.p17.model import Wake
from sentinel.p17.train import fit, signature
from sentinel.p17.verify import check
from sentinel.p17.evaluate import select

if MODE not in {"inspect", "cpu", "fit"}:
    raise ValueError("Unknown mode")
if MODE == "fit" and (AUTHORIZED is not True or HOURS_REMAINING <= 0):
    raise PermissionError("Separate approval and remaining session budget required")
print("Torch", torch.__version__, "Phase 1.7 signature", signature())
cost = estimate(Wake())
print("Parameters", cost["deployed"], "deployed /", cost["training"], "training")
print("Estimated cold/warm ms", cost["cold"]["ms"], cost["warm"]["ms"])
if MODE != "inspect":
    inputs = Path(os.environ.get("SENTINEL_INPUT", "/kaggle/input"))
    roots = {p.parent.resolve() for p in inputs.rglob("validation_list.txt")
             if all((p.parent / name).exists() for name in ("testing_list.txt","marvin","_background_noise_"))}
    if len(roots) != 1:
        raise ValueError("Attach exactly one extracted Speech Commands V2 root")
    dataset = roots.pop()
    print("Input", dataset)
""",
        "graph",
    )
    add(
        "markdown",
        """
## 3  /  Run the selected mode
The fixed run uses seed 7319, 60 × 120 batches of 64 streams and 17 decisions per stream. Epochs 20, 40 and 60 share the full development protocol. Keep all checkpoint sidecars, reports, scores and logs private. If the session estimate fails, preserve the last complete checkpoint and stop. A development pass still requires separate calibration and confirmation.
""",
        "runbook",
    )
    add(
        "code",
        """
if MODE == "fit":
    result = fit(dataset, WORK / "sentinel17_fit", authorized=AUTHORIZED,
                 hours=HOURS_REMAINING, resume=Path(RESUME) if RESUME else None)
    print("Development decision", result)
elif MODE == "cpu":
    torch.set_num_threads(min(2, torch.get_num_threads()))
    report = check(dataset)
    with (WORK / "sentinel17_cpu.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print("CPU verification complete", report["optimizer"], report["parity"]["minute"])
else:
    print("Training disabled. Source and graph inspection only.")
""",
        "execute",
    )
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


if __name__ == "__main__":
    Path("notebooks").mkdir(exist_ok=True)
    Path("notebooks/SENTINEL_1_7.ipynb").write_text(
        json.dumps(build(), ensure_ascii=False, indent=1) + "\n"
    )
