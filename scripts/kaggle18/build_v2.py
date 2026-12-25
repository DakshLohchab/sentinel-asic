"""Build a standalone private Kaggle GPU notebook package for Phase 1.8 Stage 1 v2.

Embeds ONLY the frozen Stage 1 FrontV2 normalization statistics JSON (NOT Stage 1
model weights — BCWake is freshly initialized from seed 2026!).

Usage:
    python -m scripts.kaggle18.build_v2 configs/p18_stage1_v2.yaml /path/to/out \
        --slug sentinel-18-stage1-v2 --owner <kaggle_username>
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
from sentinel.p18.recog_max import extract_frozen_front_payload

DOCKER_IMAGE = (
    "gcr.io/kaggle-private-byod/python@sha256:"
    "fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf"
)

LAUNCHER = '''import base64, hashlib, json, subprocess, sys, tempfile, zlib
from pathlib import Path

_BUNDLE_SHA = "BUNDLE_SHA"
_BUNDLE = """__BUNDLE_PAYLOAD__"""
_CFG_REL = "CFG_REL"
_FRONT_REL = "FRONT_REL"

with tempfile.TemporaryDirectory(prefix="s18v2-") as tmp:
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
    (where / "data/v2").mkdir(parents=True, exist_ok=True)
    log_dir = Path("/kaggle/working/SENTINEL18_V2")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "run.log"
    cmd = [
        sys.executable, "-I", "-u",
        str(where / "scripts/kaggle18/runner_v2.py"),
        _CFG_REL, _FRONT_REL,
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


def collect_bundle(cfg_path: str, front_ckpt: str | None = None):
    cfg_rel = Path(cfg_path).as_posix()
    cfg_text = Path(cfg_path).read_text(encoding="utf-8")
    cfg = yaml.safe_load(cfg_text)

    ckpt_path = Path(front_ckpt or cfg["frozen_front_checkpoint_path"])
    expected_sha = cfg.get("frozen_front_checkpoint_sha256")
    front_payload = extract_frozen_front_payload(ckpt_path, expected_ckpt_sha=expected_sha)
    front_rel = str(cfg.get("frozen_front_json", "configs/p18_stage1_frozen_front.json"))

    data = {name: Path(name).read_text(encoding="utf-8") for name in p17_files()}
    for pkg in ("sentinel/p17b", "sentinel/p18", "scripts/kaggle18"):
        for p in sorted(Path(pkg).glob("*.py")):
            data[p.as_posix()] = p.read_text(encoding="utf-8")
    data["scripts/__init__.py"] = ""
    data[cfg_rel] = cfg_text
    data[front_rel] = json.dumps(front_payload, indent=2, sort_keys=True) + "\n"
    part_rel = "results/phase1_3/partitions.json"
    if part_rel not in data:
        data[part_rel] = Path(part_rel).read_text(encoding="utf-8")
    return data, cfg_rel, front_rel, front_payload


def build_notebook_v2(cfg_path: str, front_ckpt: str | None = None):
    data, cfg_rel, front_rel, front_payload = collect_bundle(cfg_path, front_ckpt)
    compressed = zlib.compress(json.dumps(data, sort_keys=True).encode("utf-8"), 9)
    bundle_sha = hashlib.sha256(compressed).hexdigest()
    bundle_b64 = "\n".join(textwrap.wrap(base64.b64encode(compressed).decode("ascii"), 110))
    code = (
        LAUNCHER.replace('"BUNDLE_SHA"', json.dumps(bundle_sha))
        .replace("__BUNDLE_PAYLOAD__", "\n" + bundle_b64 + "\n")
        .replace('"CFG_REL"', json.dumps(cfg_rel))
        .replace('"FRONT_REL"', json.dumps(front_rel))
    )
    nb = {
        "cells": [
            {
                "id": "header",
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    f"# SENTINEL 1.8 Stage 1 v2 · `{cfg_rel}`\n",
                    "\n",
                    f"Single bounded fresh FP32 BCWake (`C56_h24`, `seed=2026`, zero cut/pair losses, frozen Stage 1 FrontV2 stats from `{front_payload['source_ckpt_sha256'][:12]}...`, no inherited model weights, hard 1.0 GPU hour cap).\n",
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
    return nb, bundle_sha, front_payload["stats_sha256"], len(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("outdir")
    ap.add_argument("--front-ckpt", default=None)
    ap.add_argument("--slug", default="sentinel-18-stage1-v2")
    ap.add_argument("--title", default=None)
    ap.add_argument("--owner", required=True)
    args = ap.parse_args()

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    nb, bsha, fsha, n_files = build_notebook_v2(args.config, args.front_ckpt)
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
        "front_stats_sha256": fsha,
        "files": n_files,
        "title": meta["title"],
    }))


if __name__ == "__main__":
    main()
