# Run in an isolated process without reusing cached Python modules.
# Keep the notebook process separate from all model imports.
import base64
import fcntl
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import zipfile
import zlib
from pathlib import Path

_OUTPUT = Path("/kaggle/working")
_BUNDLE_SHA = "BUNDLE_SHA"
_BUNDLE = """BUNDLE_TEXT"""


def _unpack(where):
    data = base64.b64decode(_BUNDLE)
    if hashlib.sha256(data).hexdigest() != _BUNDLE_SHA:
        raise ValueError(
            "The notebook package was edited or truncated. Restore the original notebook."
        )
    files = json.loads(zlib.decompress(data))
    for name, body in files.items():
        p = (where / name).resolve()
        if not p.is_relative_to(where.resolve()):
            raise ValueError("Invalid package path")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")
    (where / "data/v2").mkdir(parents=True, exist_ok=True)


def _looks_trained(folder):
    fit = folder / "sentinel17_fit"
    if any((fit / name).exists() for name in ("history.json", "decision.json")) or any(
        fit.glob("epoch_*.pt")
    ):
        return True
    status = folder / "SENTINEL_1_7_status.json"
    if not status.is_file():
        return False
    try:
        info = json.loads(status.read_text())
    except (OSError, ValueError):
        return True
    if info.get("train_updates", 0) > 0:
        return True
    return info.get("state") in {
        "training",
        "fit_requested",
        "development_replay",
        "development_passed",
        "development_failed",
    }


def _write_status(folder, info):
    file = folder / "SENTINEL_1_7_status.json"
    tmp = file.with_suffix(".part")
    tmp.write_text(json.dumps(info, indent=2) + "\n")
    tmp.replace(file)


def _reports(folder):
    # Small report bundle only. Raw data, predictions and weights stay out of this zip.
    names = [
        "SENTINEL_1_7_status.json",
        "SENTINEL_1_7_preflight.json",
        "SENTINEL_1_7_preflight.md",
        "sentinel17_fit/history.json",
        "sentinel17_fit/decision.json",
        "sentinel17_fit/preflight.json",
        "SENTINEL_1_7_evaluation/summary.json",
        "SENTINEL_1_7_evaluation/summary.md",
        "SENTINEL_1_7_evaluation/conditions.csv",
        "SENTINEL_1_7_evaluation/candidate.json",
    ]
    with zipfile.ZipFile(
        folder / "SENTINEL_1_7_results.zip", "x", compression=zipfile.ZIP_DEFLATED
    ) as z:
        for name in names:
            if (folder / name).is_file():
                z.write(folder / name, name)


def _private_archive(archive, fit, evaluation=None):
    # A single private download should include any inference candidate as well.
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_STORED) as z:
        for folder in (fit, evaluation):
            if folder is None or not folder.is_dir() or folder.is_symlink():
                continue
            for f in sorted(folder.rglob("*")):
                if f.is_file() and not f.is_symlink() and not f.name.endswith(".part"):
                    z.write(f, f.relative_to(folder.parent))
    print("Keep this backup private", archive, flush=True)


def _save_original():
    fit = _OUTPUT / "SENTINEL17/run_001/sentinel17_fit"
    if (fit / "epoch_35.pt").is_file():
        original = _OUTPUT / "SENTINEL_1_7_PRIVATE_original.zip"
        if not original.exists():
            _private_archive(original, fit)
        print(
            "Download your original backup before closing this session",
            original,
            flush=True,
        )


def _start(hours, fresh=False):
    if type(hours) not in (float, int) or not math.isfinite(hours) or hours <= 0:
        print(
            "TRAINING IS OFF. Set AVAILABLE_HOURS in the settings cell to a positive number of hours for this session. Save the edited version and run it once."
        )
        return
    root = _OUTPUT / "SENTINEL17"
    root.mkdir(exist_ok=True, parents=True)
    with (root / ".session.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("A job is already running. Follow the current log.")
            return
        earlier = sorted(root.glob("run_*"))
        for path in [_OUTPUT] + earlier:
            if _looks_trained(path) and fresh:
                print(
                    "Training already started here. A second fit was prevented. Preserve the results in",
                    path,
                )
                return
        index = 1
        while (root / f"run_{index:03d}").exists():
            index += 1
        folder = root / f"run_{index:03d}"
        folder.mkdir()
        status = folder / "SENTINEL_1_7_status.json"
        print(
            "SENTINEL 1.7  |  MARVIN  |  training requested  |  GPU hours available",
            hours,
            flush=True,
        )
        print("New output folder", folder, flush=True)
        print(
            "Step 1 of 3 · Looking for a restart checkpoint, then checking GPU and data.",
            flush=True,
        )
        _write_status(folder, {"state": "starting", "train_updates": 0})
        try:
            with tempfile.TemporaryDirectory(prefix="s17-") as tmp:
                source = Path(tmp).resolve()
                _unpack(source)
                cmd = [
                    sys.executable,
                    "-I",
                    "-u",
                    str(source / "run_sentinel.py"),
                    str(folder),
                    str(hours),
                    "fresh" if fresh is True else "resume",
                ]
                with (
                    (folder / "run.log").open("x") as log,
                    subprocess.Popen(
                        cmd,
                        cwd=source,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        errors="replace",
                        pass_fds=(lock.fileno(),),
                    ) as proc,
                ):
                    try:
                        for line in proc.stdout:
                            print(line, end="", flush=True)
                            log.write(line)
                            log.flush()
                        if proc.wait():
                            raise RuntimeError(
                                f"Worker exited with code {proc.returncode}. See run.log."
                            )
                    except BaseException:
                        if proc.poll() is None:
                            proc.terminate()
                            try:
                                proc.wait(timeout=8)
                            except subprocess.TimeoutExpired:
                                proc.kill()
                        raise
        except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 - preserve partial reports
            info = json.loads(status.read_text())
            info.update(
                state="blocked",
                stopped_during=info["state"],
                error=str(exc) or type(exc).__name__,
            )
            _write_status(folder, info)
        finally:
            _reports(folder)
            fit = folder / "sentinel17_fit"
            if any(p.with_suffix(".sha256").is_file() for p in fit.glob("epoch_*.pt")):
                archive = folder / "SENTINEL_1_7_PRIVATE_restart.zip"
                _private_archive(archive, fit, folder / "SENTINEL_1_7_evaluation")
            elif fit.is_dir():
                print("No new checkpoint saved. Keep your original backup.")
        result = json.loads(status.read_text())
        print(
            "\nFINAL STATUS ·",
            result["state"],
            "·",
            result.get("train_updates", 0),
            "training updates",
        )
        if result["state"] == "blocked":
            print("STOPPED ·", result.get("error", "See the status file"))
        print("Download", folder / "SENTINEL_1_7_results.zip")
        if result.get("candidate"):
            print(
                "Private development candidate",
                folder / "SENTINEL_1_7_evaluation" / result["candidate"]["file"],
            )
