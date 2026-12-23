import json
import os
import subprocess
import sys
from pathlib import Path


def test_payload_is_pinned_and_defaults_closed(tmp_path):
    from scripts.build_phase1_7 import build, files

    n = build()
    assert json.loads(Path("notebooks/SENTINEL_1_7.ipynb").read_text()) == n
    code = "\n".join(
        "".join(c["source"]) for c in n["cells"] if c["cell_type"] == "code"
    )
    # Run the installer and CPU-only default with no repository import path.
    run = subprocess.run(
        [sys.executable, "-I", "-"],
        input=code,
        text=True,
        capture_output=True,
        check=False,
        cwd=tmp_path,
        env={**os.environ, "SENTINEL_WORK": str(tmp_path), "CUDA_VISIBLE_DEVICES": ""},
    )
    assert run.returncode == 0, run.stderr
    assert "Training disabled" in run.stdout and not list(tmp_path.rglob("*.pt"))
    for f in files():
        assert (tmp_path / "sentinel17" / f).read_bytes() == Path(f).read_bytes()
