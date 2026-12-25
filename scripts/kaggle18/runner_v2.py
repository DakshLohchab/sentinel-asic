"""Isolated Kaggle GPU worker for Phase 1.8 Stage 1 v2 (fresh BCWake, zero cut loss)."""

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
        "preflight.json",
        "config.yaml",
        "history.json",
        "status.json",
        "run.log",
        "curve.json",
        "report.json",
        "meta.json",
    }
    with zipfile.ZipFile(summary_zip, "w", compression=zipfile.ZIP_DEFLATED) as zs:
        for f in sorted(out_dir.rglob("*")):
            if f.is_file() and (f.name in small_names or f.suffix in (".sha256", ".md", ".csv")):
                zs.write(f, f.relative_to(out_dir))
    with zipfile.ZipFile(full_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        for f in sorted(out_dir.rglob("*")):
            if f.is_file() and not f.name.endswith(".part"):
                zf.write(f, f.relative_to(out_dir))
    print(
        f"Archived {summary_zip} ({summary_zip.stat().st_size} B) "
        f"and {full_zip} ({full_zip.stat().st_size} B)",
        flush=True,
    )


def gpu_preflight_v2(parts, cfg, front_json: Path, out_dir: Path, wav_cache, remaining_budget_s: float):
    """Full GPU preflight + runtime projection guard before fitting."""
    import copy
    import hashlib
    import tempfile

    import numpy as np

    from sentinel.p13.data import scene
    from sentinel.p18.arch import dense_p18, parity_p18
    from sentinel.p18.recog_max import TrainerP18V2

    t0 = monotonic()
    tr, dev = parts["train"], parts["dev"]
    ref = json.loads(Path("results/phase1_3/partitions.json").read_text(encoding="utf-8"))
    tr_files = sorted(p for grp in tr.words for p in grp)
    dev_files = sorted(p for grp in dev.words for p in grp)
    tr_sha = hashlib.sha256("\n".join(tr_files).encode()).hexdigest()
    dev_sha = hashlib.sha256("\n".join(dev_files).encode()).hexdigest()
    if tr_sha != ref["train"]["files_sha"] or set(tr.noise) != set(ref["train"]["noise"]):
        raise RuntimeError("Train partition integrity mismatch")
    if dev_sha != ref["dev"]["files_sha"] or set(dev.noise) != set(ref["dev"]["noise"]):
        raise RuntimeError("Dev partition integrity mismatch")
    if not set(tr_files).isdisjoint(dev_files) or not set(tr.noise).isdisjoint(dev.noise):
        raise RuntimeError("Train/dev leakage detected")

    if float(cfg["loss"].get("cut_weight", 0.0)) != 0.0 or float(cfg["loss"].get("pair_rank_weight", 0.0)) != 0.0:
        raise RuntimeError("Stage 1 v2 forbids non-zero cut_weight or pair_rank_weight")

    torch.cuda.reset_peak_memory_stats()
    probe = TrainerP18V2(tr, cfg, front_json, "cuda", wav_cache=wav_cache)

    # Confirm EMA matches fresh init weights before stepping.
    for k, v in probe.net.state_dict().items():
        if not torch.equal(v, probe.ema_net.state_dict()[k]):
            raise RuntimeError(f"EMA init mismatch on {k}")

    # Warmup + timed dry backward pass (no optimizer step!).
    stats = probe.step(update=False, probe_spike_grad=True)
    probe.assert_front_frozen()
    grads = [p.grad for p in probe.net.parameters() if p.grad is not None]
    if not grads or not all(torch.isfinite(g).all() for g in grads):
        raise RuntimeError("Preflight gradients contain non-finite values")
    probe.opt.zero_grad(set_to_none=True)

    torch.cuda.synchronize()
    st0 = monotonic()
    for _ in range(4):
        probe.step(update=False)
    torch.cuda.synchronize()
    sec_per_step = (monotonic() - st0) / 4.0
    peak_mem_mb = float(torch.cuda.max_memory_allocated() / (1024 * 1024))

    # Project total runtime including reviews; refuse to fit if over cap!
    n_steps = int(cfg["epochs"]) * int(cfg["steps"])
    n_revs = len(cfg.get("review", [20, 40, 60]))
    rev_est = float(cfg.get("train", {}).get("estimated_review_seconds", 180.0))
    projected_s = n_steps * sec_per_step * 1.25 + n_revs * rev_est
    if projected_s > remaining_budget_s:
        raise RuntimeError(
            f"Projected Stage 1 v2 runtime {projected_s:.1f}s exceeds remaining budget {remaining_budget_s:.1f}s"
        )

    # GPU frontend + CacheP18 vs dense_p18 parity (<1e-5) + chunk invariance on real dev streams.
    ev_net = copy.deepcopy(probe.ema_net).eval()
    parity = {}
    for cond in ("clean", "10", "W3"):
        wav = next(scene(dev, "marvin", "dev", cond, 1 if cond == "W3" else None))[0]
        res = parity_p18(ev_net, probe.front, wav)
        if res["max_error"] >= 1e-5:
            raise RuntimeError(f"GPU parity failed on {cond}: {res}")
        # Chunk-boundary invariance check.
        d_full = dense_p18(ev_net, probe.front, [wav])
        mid = len(wav) // 2
        d_chunk = dense_p18(ev_net, probe.front, [wav[:mid], wav[mid:]])
        chunk_err = float(np.max(np.abs(d_full - d_chunk)))
        if chunk_err >= 1e-5:
            raise RuntimeError(f"Chunk invariance failed on {cond}: {chunk_err}")
        parity[cond] = {**res, "chunk_error": chunk_err}

    with tempfile.TemporaryDirectory(prefix="p18v2-ckpt-") as tmp:
        ck = Path(tmp) / "preflight.pt"
        probe.save(ck)
        loaded = torch.load(ck, map_location="cpu", weights_only=False)
        max_diff = max(
            float((loaded["net"][k].cpu() - v.detach().cpu()).abs().max().item())
            for k, v in probe.net.state_dict().items()
        )
        front_diff = max(
            float((loaded["front"][k].cpu() - v.detach().cpu()).abs().max().item())
            for k, v in probe.front.state_dict().items()
        )
        if max_diff != 0.0 or front_diff != 0.0:
            raise RuntimeError(f"Checkpoint round-trip diff net={max_diff} front={front_diff}")

    info = {
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda_version": torch.version.cuda,
        "signature": probe.sig,
        "train_files": len(tr_files),
        "dev_files": len(dev_files),
        "front_frozen": True,
        "front_source_ckpt_sha256": probe.front_payload["source_ckpt_sha256"],
        "front_stats_sha256": probe.front_payload["stats_sha256"],
        "cut_weight": float(cfg["loss"].get("cut_weight", 0.0)),
        "pair_rank_weight": float(cfg["loss"].get("pair_rank_weight", 0.0)),
        "preflight_stats": stats,
        "sec_per_dry_step": round(sec_per_step, 4),
        "projected_total_seconds": round(projected_s, 1),
        "remaining_budget_seconds": round(remaining_budget_s, 1),
        "peak_cuda_mem_mb": round(peak_mem_mb, 2),
        "gpu_parity": parity,
        "ckpt_roundtrip_max_diff": max_diff,
        "elapsed_seconds": round(monotonic() - t0, 2),
    }
    (out_dir / "preflight.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    del probe, ev_net
    torch.cuda.empty_cache()
    print("STAGE 1 V2 PREFLIGHT OK:", json.dumps(info, indent=2), flush=True)
    return info


def main():
    t0 = monotonic()
    root = Path(__file__).resolve().parent.parent.parent
    sys.path.insert(0, str(root))
    os.chdir(root)

    cfg_path = root / sys.argv[1]
    front_json = root / sys.argv[2]
    work_root = Path("/kaggle/working/SENTINEL18_V2")
    work_root.mkdir(parents=True, exist_ok=True)
    cfg_text = cfg_path.read_text(encoding="utf-8")
    cfg = yaml.safe_load(cfg_text)
    out_dir = work_root / cfg.get("name", "p18_stage1_v2")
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
            f"| torch={torch.__version__} | python={sys.version.split()[0]} "
            f"| gpus={torch.cuda.device_count()} | max_wall_s={int(max_wall)}",
            flush=True,
        )
        data = find_v2()
        print("V2 root:", data, flush=True)

        from sentinel.p17.scenes import partitions, verify_audio
        from sentinel.p18.recog_max import fit_p18_v2

        v0 = monotonic()
        parts = partitions(data, dev=True)
        if not bool(cfg.get("train", {}).get("skip_wav_sha256", False)):
            manifests = verify_audio(parts)
            print(f"Verified V2 WAV SHA256 in {monotonic() - v0:.1f}s: {manifests}", flush=True)
        else:
            print(f"Verified V2 partitions & noise SHA in {monotonic() - v0:.1f}s", flush=True)

        wav_cache = None
        if bool(cfg.get("train", {}).get("cache_wavs", True)):
            tp0 = monotonic()
            all_train = sorted(parts["train"].words[0] + parts["train"].words[1])
            with ThreadPoolExecutor(8) as pool:
                loaded = list(pool.map(lambda p: parts["train"].read(p, 16000), all_train))
            wav_cache = dict(zip(all_train, loaded, strict=True))
            print(f"Preloaded {len(wav_cache)} train WAVs in {monotonic() - tp0:.1f}s", flush=True)

        remaining_s = deadline - monotonic()
        gpu_preflight_v2(parts, cfg, front_json, out_dir, wav_cache, remaining_s)

        reviews = fit_p18_v2(
            parts["train"],
            parts["dev"],
            cfg,
            front_json,
            out_dir,
            authorized=True,
            device="cuda",
            wav_cache=wav_cache,
            deadline_monotonic=deadline,
        )
        status = {
            "name": cfg.get("name"),
            "state": "completed",
            "selection_rule": cfg.get("selection_rule"),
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
