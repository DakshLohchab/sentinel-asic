"""Isolated Kaggle GPU worker for Phase 1.8 Stage 1 recognition-first run."""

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


def gpu_preflight(parts, cfg, out_dir: Path, wav_cache):
    """Short GPU preflight: dataset integrity, finite grads, parity, VRAM, ckpt round-trip."""
    import copy
    import hashlib
    import tempfile

    import numpy as np

    from sentinel.p13.data import scene
    from sentinel.p18.arch import parity_p18
    from sentinel.p18.loss import labels_p18, objective_stage1
    from sentinel.p18.train import TrainerP18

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

    # Enforce zero cut / zero pair-ranking loss before touching GPU training.
    if float(cfg["loss"].get("cut_weight", 0.0)) != 0.0 or float(cfg["loss"].get("pair_rank_weight", 0.0)) != 0.0:
        raise RuntimeError("Stage 1 forbids non-zero cut_weight or pair_rank_weight")

    # Build temporary trainer on CUDA (does NOT modify real training RNG stream).
    torch.cuda.reset_peak_memory_stats()
    probe = TrainerP18(tr, cfg, "cuda", wav_cache=wav_cache)
    batch = probe.draw.batch()
    x = probe.front(torch.from_numpy(np.stack([s.pcm for s in batch])).to("cuda"))[:, None]
    probe.net.train()
    probe.opt.zero_grad(set_to_none=True)
    z, aux = probe.net(x, auxiliary=True)
    loss, stats = objective_stage1(z, aux, labels_p18(batch), cfg["loss"])
    if not torch.isfinite(loss):
        raise RuntimeError("Preflight loss is not finite")
    loss.backward()
    grads = [p.grad for p in probe.net.parameters() if p.grad is not None]
    if not grads or not all(torch.isfinite(g).all() for g in grads):
        raise RuntimeError("Preflight gradients contain non-finite values")
    gnorm = float(torch.nn.utils.clip_grad_norm_(probe.net.parameters(), float(cfg["clip"])).item())
    probe.opt.zero_grad(set_to_none=True)
    peak_mem_mb = float(torch.cuda.max_memory_allocated() / (1024 * 1024))

    # GPU frontend + CacheP18 vs dense_p18 parity on real dev streams.
    ev_net = copy.deepcopy(probe.net).eval()
    parity = {}
    for cond in ("clean", "10", "W3"):
        wav = next(scene(dev, "marvin", "dev", cond, 1 if cond == "W3" else None))[0]
        res = parity_p18(ev_net, probe.front, wav)
        if res["max_error"] >= 1e-4:
            raise RuntimeError(f"GPU parity failed on {cond}: {res}")
        parity[cond] = res

    # Checkpoint save + reload round-trip verification.
    with tempfile.TemporaryDirectory(prefix="p18-ckpt-") as tmp:
        ck = Path(tmp) / "preflight.pt"
        probe.save(ck)
        loaded = torch.load(ck, map_location="cpu", weights_only=False)
        max_diff = max(
            float((loaded["net"][k].cpu() - v.detach().cpu()).abs().max().item())
            for k, v in probe.net.state_dict().items()
        )
        if max_diff != 0.0:
            raise RuntimeError(f"Checkpoint round-trip diff={max_diff}")

    info = {
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda_version": torch.version.cuda,
        "train_files": len(tr_files),
        "dev_files": len(dev_files),
        "train_files_sha256": tr_sha,
        "dev_files_sha256": dev_sha,
        "train_noise": sorted(tr.noise),
        "dev_noise": sorted(dev.noise),
        "cut_weight": float(cfg["loss"].get("cut_weight", 0.0)),
        "pair_rank_weight": float(cfg["loss"].get("pair_rank_weight", 0.0)),
        "preflight_loss": float(loss.detach().item()),
        "preflight_grad_norm": gnorm,
        "preflight_stats": stats,
        "front_stats": probe.front_stats,
        "peak_cuda_mem_mb": round(peak_mem_mb, 2),
        "gpu_parity": parity,
        "ckpt_roundtrip_max_diff": max_diff,
        "elapsed_seconds": round(monotonic() - t0, 2),
    }
    (out_dir / "preflight.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    del probe, ev_net, x, z, aux, loss
    torch.cuda.empty_cache()
    print("PREFLIGHT OK:", json.dumps(info, indent=2), flush=True)
    return info


def main():
    t0 = monotonic()
    root = Path(__file__).resolve().parent.parent.parent
    sys.path.insert(0, str(root))
    os.chdir(root)

    cfg_path = root / sys.argv[1]
    work_root = Path("/kaggle/working/SENTINEL18")
    work_root.mkdir(parents=True, exist_ok=True)
    cfg_text = cfg_path.read_text(encoding="utf-8")
    cfg = yaml.safe_load(cfg_text)
    out_dir = work_root / cfg.get("name", "p18_stage1")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(cfg_text, encoding="utf-8")
    status_file = out_dir / "status.json"
    # Hard 1.0 GPU hour cap (leave ~3 min buffer for final archive).
    deadline = t0 + 3420.0

    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required; refusing CPU training.")
        torch.set_num_threads(2)
        print(
            f"START {cfg.get('name')} | device={torch.cuda.get_device_name(0)} "
            f"| torch={torch.__version__} | python={sys.version.split()[0]} "
            f"| gpus={torch.cuda.device_count()} | max_wall_s=3420",
            flush=True,
        )
        data = find_v2()
        print("V2 root:", data, flush=True)

        from sentinel.p17.scenes import partitions, verify_audio
        from sentinel.p18.train import fit_p18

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

        gpu_preflight(parts, cfg, out_dir, wav_cache)

        reviews = fit_p18(
            parts["train"],
            parts["dev"],
            cfg,
            out_dir,
            authorized=True,
            device="cuda",
            wav_cache=wav_cache,
            deadline_monotonic=deadline,
        )
        status = {
            "name": cfg.get("name"),
            "state": "completed",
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
