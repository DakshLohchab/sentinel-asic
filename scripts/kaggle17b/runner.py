"""Isolated Kaggle GPU worker for Phase 1.7b experiments."""

import json
import os
import sys
import traceback
import zipfile
from pathlib import Path
from time import monotonic

import torch
import yaml


def find_v2():
    candidates = [
        Path("/kaggle/input/datasets/sylkaladin/speech-commands-v2"),
        Path("/kaggle/input/speech-commands-v2"),
    ]
    found = {
        p.resolve()
        for p in candidates
        if all(
            (p / f).exists()
            for f in ("validation_list.txt", "testing_list.txt", "marvin", "_background_noise_")
        )
    }
    if not found:
        found = {
            p.parent.resolve()
            for p in Path("/kaggle/input").rglob("validation_list.txt")
            if all(
                (p.parent / f).exists()
                for f in ("testing_list.txt", "marvin", "_background_noise_")
            )
        }
    if len(found) != 1:
        raise RuntimeError(f"Expected 1 Speech Commands V2 dataset, found {sorted(map(str, found))}")
    return found.pop()


def archive_outputs(out_dir, work_root):
    run_log = work_root / "run.log"
    if run_log.is_file():
        (out_dir / "run.log").write_bytes(run_log.read_bytes())
    # Small summary zip for fast API download inspection + full private archive with weights/scores.
    summary_zip = work_root / "summary_bundle.zip"
    full_zip = work_root / "private_full_bundle.zip"
    small_names = {
        "preflight.json",
        "history.json",
        "decision.json",
        "status.json",
        "run.log",
        "curve.json",
        "summary.json",
        "report.json",
    }
    with zipfile.ZipFile(summary_zip, "w", compression=zipfile.ZIP_DEFLATED) as zs:
        for f in sorted(out_dir.rglob("*")):
            if f.is_file() and (f.name in small_names or f.suffix in (".sha256", ".md", ".csv")):
                zs.write(f, f.relative_to(out_dir))
    with zipfile.ZipFile(full_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        for f in sorted(out_dir.rglob("*")):
            if f.is_file() and not f.name.endswith(".part"):
                zf.write(f, f.relative_to(out_dir))
    print(f"Archived {summary_zip} ({summary_zip.stat().st_size} B) and {full_zip} ({full_zip.stat().st_size} B)", flush=True)


def main():
    t0 = monotonic()
    root = Path(__file__).resolve().parent.parent.parent
    sys.path.insert(0, str(root))
    os.chdir(root)

    cfg_path = root / sys.argv[1]
    hours = float(sys.argv[2])
    work_root = Path("/kaggle/working/SENTINEL17B")
    work_root.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(cfg_path.read_text())
    out_dir = work_root / cfg.get("name", "exp")
    out_dir.mkdir(parents=True, exist_ok=True)

    status_file = out_dir / "status.json"
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required; refusing CPU training.")
        torch.set_num_threads(2)
        print(
            f"START {cfg.get('name')} | device={torch.cuda.get_device_name(0)} "
            f"| torch={torch.__version__} | python={sys.version.split()[0]} | gpus={torch.cuda.device_count()} | hours={hours}",
            flush=True,
        )
        data = find_v2()
        print("V2 root:", data, flush=True)

        from sentinel.p17.scenes import partitions, verify_audio
        from sentinel.p17b.train import fit_p17b

        v0 = monotonic()
        parts = partitions(data, dev=True)
        if bool(cfg.get("train", {}).get("skip_wav_sha256", False)):
            manifests = {
                "dev": "9083ee42a7cd69332c5237ec2bcfe13eaffe73bde88a4234ef93924f41f79da0",
                "train": "2917af0adc13e3c5591ee0af5c7137dbfe232db88684027e8bfff1235712c6da",
                "mode": "partitions_and_noise_sha_only_wav_sha_preverified",
            }
            print(f"Verified V2 partitions & noise SHA in {monotonic() - v0:.1f}s (skip_wav_sha256=True)", flush=True)
        else:
            manifests = verify_audio(parts)
            print(f"Verified V2 once in {monotonic() - v0:.1f}s: {manifests}", flush=True)

        wav_cache = None
        if bool(cfg.get("train", {}).get("cache_wavs", True)) and bool(
            cfg.get("train", {}).get("skip_wav_sha256", False)
        ):
            from concurrent.futures import ThreadPoolExecutor

            tp0 = monotonic()
            all_train = sorted(parts["train"].words[0] + parts["train"].words[1])
            with ThreadPoolExecutor(8) as pool:
                loaded = list(pool.map(lambda p: parts["train"].read(p, 16000), all_train))
            wav_cache = dict(zip(all_train, loaded, strict=True))
            print(f"Preloaded {len(wav_cache)} train WAVs in {monotonic() - tp0:.1f}s", flush=True)

        rem_hours = hours - (monotonic() - t0) / 3600.0
        status = fit_p17b(
            data,
            out_dir,
            cfg,
            authorized=True,
            hours=rem_hours,
            preverified=(parts, manifests),
            wav_cache=wav_cache,
        )
        print(json.dumps(status, indent=2), flush=True)
    except Exception as exc:
        err = {
            "name": cfg.get("name"),
            "state": "blocked",
            "error_type": type(exc).__name__,
            "error": str(exc)[:1000],
            "elapsed_seconds": monotonic() - t0,
        }
        status_file.write_text(json.dumps(err, indent=2))
        print("BLOCKED:", json.dumps(err, indent=2), flush=True)
        traceback.print_exc()
        raise
    finally:
        archive_outputs(out_dir, work_root)


if __name__ == "__main__":
    main()
