"""Build a standalone private Kaggle GPU notebook for Phase 1.8 Verifier v2.

Supports `--base-ckpt <path>` so the exact same builder can target Stage 1 E40
now and Stage 1 v3 later (updating aux_dim / base_checkpoint_sha256 automatically
when `--base-ckpt` is passed).

Usage:
    python -m scripts.kaggle18.build_ver2 configs/p18_verifier_v2.yaml /path/to/out \
        --slug sentinel-18-verifier-v2 --owner <kaggle_username>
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

DOCKER_IMAGE = (
    "gcr.io/kaggle-private-byod/python@sha256:"
    "fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf"
)

LAUNCHER = '''import base64, hashlib, json, subprocess, sys, tempfile, zlib
from pathlib import Path

_BUNDLE_SHA = "BUNDLE_SHA"
_BUNDLE = """__BUNDLE_PAYLOAD__"""
_BASE_CKPT_REL = "BASE_CKPT_REL"
_BASE_CKPT_SHA = "BASE_CKPT_SHA"
_BASE_CKPT_Z = """__BASE_CKPT_Z_PAYLOAD__"""
_CFG_REL = "CFG_REL"

with tempfile.TemporaryDirectory(prefix="s18ver2-") as tmp:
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

    ckpt_bytes = zlib.decompress(base64.b64decode(_BASE_CKPT_Z))
    if hashlib.sha256(ckpt_bytes).hexdigest() != _BASE_CKPT_SHA:
        raise ValueError("Embedded base checkpoint SHA-256 mismatch")
    ckpt_path = (where / _BASE_CKPT_REL).resolve()
    if not ckpt_path.is_relative_to(where):
        raise ValueError("Invalid checkpoint path")
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path.write_bytes(ckpt_bytes)
    ckpt_path.with_suffix(".sha256").write_text(_BASE_CKPT_SHA, encoding="utf-8")

    (where / "data/v2").mkdir(parents=True, exist_ok=True)
    log_dir = Path("/kaggle/working/SENTINEL18_VER2")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "run.log"
    cmd = [
        sys.executable, "-I", "-u",
        str(where / "scripts/kaggle18/runner_ver2.py"),
        _CFG_REL, _BASE_CKPT_REL,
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


def collect_bundle(cfg_path: str, cfg_override_text: str | None = None):
    data = {name: Path(name).read_text(encoding="utf-8") for name in p17_files()}
    for pkg in ("sentinel/p17b", "sentinel/p18", "scripts/kaggle18"):
        for p in sorted(Path(pkg).glob("*.py")):
            data[p.as_posix()] = p.read_text(encoding="utf-8")
    data["scripts/__init__.py"] = ""
    cfg_rel = Path(cfg_path).as_posix()
    data[cfg_rel] = cfg_override_text if cfg_override_text is not None else Path(cfg_rel).read_text(encoding="utf-8")
    part_rel = "results/phase1_3/partitions.json"
    if part_rel not in data:
        data[part_rel] = Path(part_rel).read_text(encoding="utf-8")
    return data, cfg_rel


def build_notebook_ver2(cfg_path: str, base_ckpt: str | None = None, *, allow_override_sha: bool = False):
    cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    ckpt_file = Path(base_ckpt or cfg["base_checkpoint_path"])
    ckpt_bytes = ckpt_file.read_bytes()
    ckpt_sha = hashlib.sha256(ckpt_bytes).hexdigest()
    exp_sha = cfg.get("base_checkpoint_sha256")
    cfg_override_text = None
    if base_ckpt is not None and allow_override_sha:
        cfg["base_checkpoint_sha256"] = ckpt_sha
        cfg_override_text = yaml.safe_dump(cfg, sort_keys=False)
    elif exp_sha and ckpt_sha != exp_sha:
        raise ValueError(f"Base checkpoint SHA mismatch: {ckpt_sha} != {exp_sha}")
    ckpt_rel = f"base_checkpoint/{ckpt_file.name}"
    ckpt_z = zlib.compress(ckpt_bytes, 9)

    data, cfg_rel = collect_bundle(cfg_path, cfg_override_text=cfg_override_text)
    compressed = zlib.compress(json.dumps(data, sort_keys=True).encode("utf-8"), 9)
    bundle_sha = hashlib.sha256(compressed).hexdigest()
    bundle_b64 = "\n".join(textwrap.wrap(base64.b64encode(compressed).decode("ascii"), 110))
    ckpt_b64 = "\n".join(textwrap.wrap(base64.b64encode(ckpt_z).decode("ascii"), 110))

    code = (
        LAUNCHER.replace('"BUNDLE_SHA"', json.dumps(bundle_sha))
        .replace("__BUNDLE_PAYLOAD__", "\n" + bundle_b64 + "\n")
        .replace('"BASE_CKPT_REL"', json.dumps(ckpt_rel))
        .replace('"BASE_CKPT_SHA"', json.dumps(ckpt_sha))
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
                    f"# SENTINEL 1.8 Verifier v2 · `{cfg_rel}`\n",
                    "\n",
                    f"Shortcut-free Conditional Endpoint Verifier (`V_4k_mel24_aux38`) trained on matched-SNR `(full, cut)` pairs and 10x richer hard negatives mined from frozen base (`{ckpt_sha[:12]}...`).\n",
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
    return nb, bundle_sha, ckpt_sha, len(data), len(ckpt_bytes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("outdir")
    ap.add_argument("--base-ckpt", default=None)
    ap.add_argument("--allow-override-sha", action="store_true")
    ap.add_argument("--slug", default="sentinel-18-verifier-v2")
    ap.add_argument("--title", default=None)
    ap.add_argument("--owner", required=True)
    args = ap.parse_args()

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    nb, bsha, csha, n_files, ckpt_size = build_notebook_ver2(
        args.config, args.base_ckpt, allow_override_sha=args.allow_override_sha
    )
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
        "base_ckpt_bytes": ckpt_size,
        "files": n_files,
        "title": meta["title"],
    }))


if __name__ == "__main__":
    main()
