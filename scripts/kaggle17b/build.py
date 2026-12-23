"""Build a standalone private Kaggle GPU notebook package for a Phase 1.7b config.

Usage:
    python -m scripts.kaggle17b.build configs/p17b_exp1.yaml /tmp/kaggle_p17b_exp1 --slug sentinel-17b-exp1
"""

import argparse
import base64
import hashlib
import json
import textwrap
import zlib
from pathlib import Path

from scripts.build_phase1_7 import files as p17_files

DOCKER_IMAGE = (
    "gcr.io/kaggle-private-byod/python@sha256:"
    "fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf"
)

LAUNCHER = '''import base64, hashlib, json, subprocess, sys, tempfile, zipfile, zlib
from pathlib import Path

_BUNDLE_SHA = "BUNDLE_SHA"
_BUNDLE = """BUNDLE_TEXT"""
_CFG_REL = "CFG_REL"
_HOURS = HOURS_VAL

with tempfile.TemporaryDirectory(prefix="s17b-") as tmp:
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
    log_dir = Path("/kaggle/working/SENTINEL17B")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "run.log"
    cmd = [sys.executable, "-I", "-u", str(where / "scripts/kaggle17b/runner.py"), _CFG_REL, str(_HOURS)]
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


def collect_bundle(cfg_path: str):
    data = {name: Path(name).read_text(encoding="utf-8") for name in p17_files()}
    for p in sorted(Path("sentinel/p17b").glob("*.py")):
        data[p.as_posix()] = p.read_text(encoding="utf-8")
    for p in sorted(Path("scripts/kaggle17b").glob("*.py")):
        data[p.as_posix()] = p.read_text(encoding="utf-8")
    data["scripts/__init__.py"] = ""
    cfg_rel = Path(cfg_path).as_posix()
    data[cfg_rel] = Path(cfg_rel).read_text(encoding="utf-8")
    return data, cfg_rel


def build_notebook(cfg_path: str, hours: float):
    data, cfg_rel = collect_bundle(cfg_path)
    compressed = zlib.compress(json.dumps(data, sort_keys=True).encode("utf-8"), 9)
    sha = hashlib.sha256(compressed).hexdigest()
    payload = "\n".join(textwrap.wrap(base64.b64encode(compressed).decode("ascii"), 110))
    code = (
        LAUNCHER.replace('"BUNDLE_SHA"', json.dumps(sha))
        .replace("BUNDLE_TEXT", "\n" + payload + "\n")
        .replace('"CFG_REL"', json.dumps(cfg_rel))
        .replace("HOURS_VAL", repr(float(hours)))
    )
    nb = {
        "cells": [
            {
                "id": "header",
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    f"# SENTINEL 1.7b · `{cfg_rel}`\n",
                    "\n",
                    "Autonomous FP32 Kaggle GPU run preserving frozen G4b gate, frontend, sparse cache, Wake architecture (31,533 deployed), and evaluation acceptance rules.\n",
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
    return nb, sha, len(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("outdir")
    ap.add_argument("--slug", required=True)
    ap.add_argument("--title", default=None)
    ap.add_argument("--owner", default="regqfc")
    ap.add_argument("--hours", type=float, default=6.0)
    args = ap.parse_args()

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    nb, sha, n_files = build_notebook(args.config, args.hours)
    nb_file = f"{args.slug}.ipynb"
    (out / nb_file).write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    meta = {
        "id": f"{args.owner}/{args.slug}",
        "title": args.title or args.slug.replace("-", " ").title(),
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
    print(json.dumps({"notebook": str(out / nb_file), "bundle_sha256": sha, "files": n_files}))


if __name__ == "__main__":
    main()
