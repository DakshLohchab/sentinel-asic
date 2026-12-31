"""Isolated Kaggle GPU worker for Phase 1.8 INT8/UINT8 QAT (BN/SSN-folded BCWake)."""

import json
import os
import sys
import traceback
import zipfile
from concurrent.futures import ThreadPoolExecutor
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


def archive_outputs(out_dir: Path, work_root: Path):
    run_log = work_root / "run.log"
    if run_log.is_file():
        (out_dir / "run.log").write_bytes(run_log.read_bytes())
    summary_zip = work_root / "summary_bundle.zip"
    full_zip = work_root / "private_full_bundle.zip"
    small_names = {
        "budget.json",
        "front_stats.json",
        "config.yaml",
        "history.json",
        "status.json",
        "run.log",
        "curve.json",
        "report.json",
        "aux_summary.json",
        "integer_verify.json",
        "meta.json",
    }
    with zipfile.ZipFile(summary_zip, "w", compression=zipfile.ZIP_DEFLATED) as zs:
        for f in sorted(out_dir.rglob("*")):
            if f.is_file() and (
                f.name in small_names
                or f.name.startswith("int8_manifest_")
                or f.suffix in (".sha256", ".md", ".csv")
            ):
                zs.write(f, f.relative_to(out_dir))
    with zipfile.ZipFile(full_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        for f in sorted(out_dir.rglob("*")):
            if f.is_file() and not f.name.endswith(".part"):
                zf.write(f, f.relative_to(out_dir))
    print(f"Archived {summary_zip} and {full_zip}", flush=True)


def main():
    t0 = monotonic()
    root = Path(__file__).resolve().parent.parent.parent
    sys.path.insert(0, str(root))
    os.chdir(root)

    cfg_path = root / sys.argv[1]
    front_json = root / sys.argv[2]
    src_ckpt = root / sys.argv[3]
    work_root = Path("/kaggle/working/SENTINEL18_QAT")
    work_root.mkdir(parents=True, exist_ok=True)
    cfg_text = cfg_path.read_text(encoding="utf-8")
    cfg = yaml.safe_load(cfg_text)
    out_dir = work_root / cfg.get("name", "p18_qat")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(cfg_text, encoding="utf-8")
    status_file = out_dir / "status.json"
    max_wall = float(cfg.get("train", {}).get("max_wall_seconds", 3420.0))
    deadline = t0 + max_wall

    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required; refusing CPU training.")
        torch.set_num_threads(2)
        print(
            f"START {cfg.get('name')} | device={torch.cuda.get_device_name(0)} "
            f"| torch={torch.__version__} | max_wall_s={int(max_wall)}",
            flush=True,
        )
        data = find_v2()
        from sentinel.p17.scenes import partitions
        from sentinel.p18.qat import fit_p18_qat

        parts = partitions(data, dev=True)
        wav_cache = None
        if bool(cfg.get("train", {}).get("cache_wavs", True)):
            tp0 = monotonic()
            all_train = sorted(parts["train"].words[0] + parts["train"].words[1])
            with ThreadPoolExecutor(8) as pool:
                loaded = list(pool.map(lambda p: parts["train"].read(p, 16000), all_train))
            wav_cache = dict(zip(all_train, loaded, strict=True))
            print(f"Preloaded {len(wav_cache)} train WAVs in {monotonic() - tp0:.1f}s", flush=True)

        reviews = fit_p18_qat(
            parts["train"],
            parts["dev"],
            cfg,
            front_json,
            src_ckpt,
            out_dir,
            authorized=True,
            device="cuda",
            wav_cache=wav_cache,
            deadline_monotonic=deadline,
        )
        status = {
            "name": cfg.get("name"),
            "state": "completed",
            "source_checkpoint_sha256": cfg.get("source_checkpoint_sha256"),
            "qat_format": "folded_w8ch_a8u_relu_a8s_signed",
            "reviews": reviews,
            "elapsed_seconds": monotonic() - t0,
        }
        status_file.write_text(json.dumps(status, indent=2), encoding="utf-8")
        print(json.dumps(status, indent=2), flush=True)
    except Exception as exc:
        err = {
            "name": cfg.get("name"),
            "state": "blocked",
            "error_type": type(exc).__name__,
            "error": str(exc)[:1000],
            "elapsed_seconds": monotonic() - t0,
        }
        status_file.write_text(json.dumps(err, indent=2), encoding="utf-8")
        print("BLOCKED:", json.dumps(err, indent=2), flush=True)
        traceback.print_exc()
        raise
    finally:
        archive_outputs(out_dir, work_root)


if __name__ == "__main__":
    main()
