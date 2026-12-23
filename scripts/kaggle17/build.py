"""Run python -m scripts.kaggle17.build from the repository root."""

import base64
import hashlib
import json
import textwrap
import zlib
from pathlib import Path

from scripts.build_phase1_7 import files

INTRO = """# SENTINEL 1.7 · Recover MARVIN training

**Repair for epoch 39 · seed 7319 · FP32 · private T4 session**

The original run stopped after update 4,576. Its last scheduled checkpoint was epoch 35, update 4,200. This notebook restores that checkpoint, repeats the 376 unsaved updates and finishes the same 60-epoch schedule. It checks the original files and writes a new output folder.

### Before you start
1. **Keep the old session open if possible.** If the interrupted run is still open, paste the provided recovery cell into that original notebook. Run only that cell. In a new session, attach your previous private output with **Add Input**. Keep the whole `sentinel17_fit` directory, including both epoch 20 and 35 checkpoints and checksums, `preflight.json`, `history.json` and `dev_20`. The small results ZIP alone has no weights.
2. Check the **T4 GPU** and **Speech Commands V2** input. Leave Internet off. Set `AVAILABLE_HOURS` below to a positive number within your session and weekly balance. For example, use `3.5` only if at least 3.5 hours remain.
3. **Keep `FRESH_START = False` for recovery.** Use **Save Version → Save & Run All** once when the old outputs are attached. For an existing interactive session, run the recovery cell there and download both ZIP files before closing it. Starting a new job cannot see files held only by another live session.

If no checkpoint survives, recovery is impossible. Only if you intentionally want to train again from epoch 1, set `FRESH_START = True` in a clean session with just Speech Commands V2. The notebook refuses a fresh start if a previous fit is attached."""
SETTINGS = """# Replace None with available session hours. The default starts nothing.
AVAILABLE_HOURS = None
FRESH_START = False  # False restores the latest checkpoint. True requests a new fit.
"""
GUIDE = """## Run the verified code

The code below includes the model, dataset checks, sampler repair, training and evaluation. No installation is needed. Recovery searches `/kaggle/working` and `/kaggle/input` for a trusted fit. A missing checkpoint or incompatible state stops the job before training.

Look for **VERIFIED · epoch 35 · 4200 saved updates**. After the GPU checks, **TRAINING · epoch 36/60 · batch 001/120** confirms the next real update. The critical batch is epoch 39, batch 17. Reviews pause training at epochs 40 and 60. The notebook reuses the recorded epoch 20 review and checks the final decision against all 678 operating points."""
FINISH = """## Save both downloads

Open **Output → SENTINEL17 → the newest run folder**. The log prints the exact location.

- **`SENTINEL_1_7_PRIVATE_restart.zip`** contains training weights, scores and any verified development candidate. Keep it private. Extract it with its folder structure intact for any future recovery.
- **`SENTINEL_1_7_results.zip`** contains the status, diagnostics and available summaries. This is the small file for reporting.
- **`development_passed`** means a checkpoint met the fixed development criteria. Keep the separate candidate, checksum and metadata in `SENTINEL_1_7_evaluation`. Independent validation is still needed.
- **`development_failed`** means the 60 epochs finished but no checkpoint passed. Preserve the diagnostic results. There is no automatic second fit.
- **`blocked`** means the log contains a specific failure. Save the output before closing the session. A completed Kaggle job alone does not establish model success."""
ENTRY = """import os, sys
from pathlib import Path
from time import perf_counter
started = perf_counter()
root = Path(__file__).resolve().parent
sys.path.insert(0, str(root))
os.chdir(root)
from scripts.kaggle17.worker import run_training
run_training(Path(sys.argv[1]), float(sys.argv[2]), sys.argv[3] == 'fresh', root / 'staging', started)
"""
RUN = "_start(AVAILABLE_HOURS, FRESH_START)"


def package():
    src = Path("scripts/kaggle17")
    data = {name: Path(name).read_text() for name in files()}
    for name in ("__init__", "diagnostics", "review", "recovery", "worker"):
        p = src / (name + ".py")
        data[p.as_posix()] = p.read_text()
    data["scripts/__init__.py"] = ""
    data["run_sentinel.py"] = ENTRY
    compressed = zlib.compress(json.dumps(data, sort_keys=True).encode(), 9)
    payload = "\n".join(textwrap.wrap(base64.b64encode(compressed).decode(), 110))
    return (
        (src / "launcher.py")
        .read_text()
        .replace('"BUNDLE_SHA"', json.dumps(hashlib.sha256(compressed).hexdigest()))
        .replace("BUNDLE_TEXT", "\n" + payload + "\n")
    )


def live_cell():
    return (
        "# ORIGINAL KAGGLE SESSION ONLY. Paste this whole file into ONE new code cell.\n"
        "# Do not restart the session or use Run All. Run this cell alone.\n"
        "# With None it just backs up the original epoch 35 fit if present. Download that ZIP.\n"
        "# Then set AVAILABLE_HOURS to your actual remaining hours and rerun this cell.\n"
        + SETTINGS
        + "\n"
        + package()
        + "\n_save_original()\n"
        + RUN
        + "\n"
    )


def build():
    cells = []

    def add(key, source, code=False, hidden=False):
        c = {
            "id": key,
            "cell_type": "code" if code else "markdown",
            "source": source.strip().splitlines(True),
            "metadata": {},
        }
        if code:
            c.update(outputs=[], execution_count=None)
        if hidden:
            c["metadata"]["jupyter"] = {"source_hidden": True}
        cells.append(c)

    add("start", INTRO)
    add("settings", SETTINGS, True)
    add("guide", GUIDE)
    add("verified", package(), True, True)
    add("run", RUN, True)
    add("results", FINISH)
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
    Path("notebooks/SENTINEL_1_7_Recovery.ipynb").write_text(
        json.dumps(build(), ensure_ascii=False, indent=1) + "\n"
    )
