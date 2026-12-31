"""Build a standalone private Kaggle GPU notebook package for Phase 1.8 Verifier v4.

Usage:
    python -m scripts.kaggle18.build_ver4 configs/p18_verifier_v4.yaml /path/to/out \
        --slug sentinel-18-verifier-v4 --owner dakshlohchab886
"""

import argparse
import base64
import hashlib
import json
import textwrap
import zlib
from pathlib import Path

import yaml

from scripts.build_phase1_7 import files as p17_files
from sentinel.download import digest

DOCKER_IMAGE = (
    "gcr.io/kaggle-private-byod/python@sha256:"
    "fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf"
)

LAUNCHER = '''import base64, hashlib, json, subprocess, sys, tempfile, zlib
from pathlib import Path

_BUNDLE_SHA = "BUNDLE_SHA"
_BUNDLE = """__BUNDLE_PAYLOAD__"""
_BASE_SHA = "BASE_SHA"
_BASE_CKPT = """__BASE_CKPT_Z_PAYLOAD__"""
_CFG_REL = "CFG_REL"

with tempfile.TemporaryDirectory(prefix="s18ver4-") as tmp:
    where = Path(tmp).resolve()
    data = base64.b64decode(_BUNDLE)
    if hashlib.sha256(data).hexdigest() != _BUNDLE_SHA:
        raise ValueError("Bundle checksum mismatch")
    files = json.loads(zlib.decompress(data))
    for name, body in files.items():
        p = (where / name).resolve()
        if not p.is_relative_to(where):
            raise ValueError("Invalid bundle path")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")
    ckpt_raw = zlib.decompress(base64.b64decode(_BASE_CKPT))
    if hashlib.sha256(ckpt_raw).hexdigest() != _BASE_SHA:
        raise ValueError("Embedded base checkpoint SHA-256 mismatch")
    ckpt_file = where / "base_ckpt.pt"
    ckpt_file.write_bytes(ckpt_raw)
    ckpt_file.with_suffix(".sha256").write_text(_BASE_SHA, encoding="utf-8")
    (where / "data/v2").mkdir(parents=True, exist_ok=True)
    log_dir = Path("/kaggle/working/SENTINEL18_VER4")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "run.log"
    cmd = [
        sys.executable, "-I", "-u",
        str(where / "scripts/kaggle18/runner_ver4.py"),
        _CFG_REL, "base_ckpt.pt",
    ]
    with log_file.open("w", encoding="utf-8") as log, subprocess.Popen(
        cmd, cwd=where, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"
    ) as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        rc = proc.wait()
    if rc:
        raise RuntimeError(f"Runner exited with code {rc}. See {log_file}")
'''


def build_notebook_ver4(cfg_path: str, base_ckpt: str | None = None):
    cfg_rel = Path(cfg_path).as_posix()
    cfg_text = Path(cfg_path).read_text(encoding="utf-8")
    cfg = yaml.safe_load(cfg_text)

    ckpt_path = Path(base_ckpt or cfg["base_checkpoint_path"])
    actual_sha = digest(ckpt_path)
    expected_sha = cfg.get("base_checkpoint_sha256")
    if expected_sha and actual_sha != expected_sha:
        raise ValueError(f"Base ckpt SHA mismatch: {actual_sha} != {expected_sha}")

    data = {name: Path(name).read_text(encoding="utf-8") for name in p17_files()}
    for pkg in ("sentinel/p17b", "sentinel/p18", "scripts/kaggle18"):
        for p in sorted(Path(pkg).glob("*.py")):
            data[p.as_posix()] = p.read_text(encoding="utf-8")
    data["scripts/__init__.py"] = ""
    data[cfg_rel] = cfg_text
    part_rel = "results/phase1_3/partitions.json"
    if part_rel not in data:
        data[part_rel] = Path(part_rel).read_text(encoding="utf-8")

    compressed = zlib.compress(json.dumps(data, sort_keys=True).encode("utf-8"), 9)
    bundle_sha = hashlib.sha256(compressed).hexdigest()
    bundle_b64 = "\n".join(textwrap.wrap(base64.b64encode(compressed).decode("ascii"), 110))
    import io

    import torch

    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    compact = {
        "ema_net": state["ema_net"],
        "front": state["front"],
        "front_stats": state.get("front_stats", {}),
        "source_ckpt_sha256": actual_sha,
        "n_classes": state.get("n_classes", 36),
    }
    buf = io.BytesIO()
    torch.save(compact, buf)
    ckpt_bytes = buf.getvalue()
    pay_sha = hashlib.sha256(ckpt_bytes).hexdigest()
    ckpt_b64 = "\n".join(textwrap.wrap(base64.b64encode(zlib.compress(ckpt_bytes, 9)).decode("ascii"), 110))
    code = (
        LAUNCHER.replace('"BUNDLE_SHA"', json.dumps(bundle_sha))
        .replace("__BUNDLE_PAYLOAD__", "\n" + bundle_b64 + "\n")
        .replace('"BASE_SHA"', json.dumps(pay_sha))
        .replace("__BASE_CKPT_Z_PAYLOAD__", "\n" + ckpt_b64 + "\n")
        .replace('"CFG_REL"', json.dumps(cfg_rel))
    )
    nb = {
        "cells": [
            {
                "id": "header",
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    f"# SENTINEL 1.8 Verifier v4 · `{cfg_rel}`\n",
                    "\n",
                    "Order-preserving temporal pyramid verifier `V4_9k_mel32_ord` (512 ms Mel, single stride-2, 4-segment + last frame, 4-class logit export) on frozen Stage 1 v3 epoch 60.\n",
                ],
            },
            {
                "id": "run",
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": code.splitlines(True),
            },
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return nb, bundle_sha, actual_sha, len(ckpt_bytes), len(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("outdir")
    ap.add_argument("--base-ckpt", default=None)
    ap.add_argument("--slug", default="sentinel-18-verifier-v4")
    ap.add_argument("--title", default=None)
    ap.add_argument("--owner", required=True)
    args = ap.parse_args()

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    nb, bsha, csha, cbytes, n_files = build_notebook_ver4(args.config, args.base_ckpt)
    nb_file = f"{args.slug}.ipynb"
    (out / nb_file).write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    meta = {
        "id": f"{args.owner}/{args.slug}",
        "title": args.title or args.slug,
        "code_file": nb_file,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": [],
        "dataset_sources": ["sylkaladin/speech-commands-v2"],
        "kernel_sources": [],
        "competition_sources": [],
        "model_sources": [],
        "docker_image": DOCKER_IMAGE,
        "machine_shape": "NvidiaTeslaT4",
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "notebook": str(out / nb_file),
        "bundle_sha256": bsha,
        "base_ckpt_sha256": csha,
        "base_ckpt_bytes": cbytes,
        "files": n_files,
        "title": meta["title"],
    }))


if __name__ == "__main__":
    main()
