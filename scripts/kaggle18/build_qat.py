"""Build standalone private Kaggle GPU notebook for Phase 1.8 INT8/UINT8 QAT.

Usage:
    python -m scripts.kaggle18.build_qat configs/p18_qat_v8_c64.yaml /path/to/out \
        --slug sentinel-18-qat-v8-c64 --owner dakshlohchab886
"""

import argparse
import base64
import hashlib
import io
import json
import textwrap
import zlib
from pathlib import Path

import torch
import yaml

from scripts.build_phase1_7 import files as p17_files
from sentinel.download import digest
from sentinel.p18.recog_max import extract_frozen_front_payload

DOCKER_IMAGE = (
    "gcr.io/kaggle-private-byod/python@sha256:"
    "fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf"
)

LAUNCHER = '''import base64, hashlib, json, subprocess, sys, tempfile, zlib
from pathlib import Path

_BUNDLE_SHA = "BUNDLE_SHA"
_BUNDLE = """__BUNDLE_PAYLOAD__"""
_SRC_SHA = "SRC_SHA"
_SRC = """__SRC_PAYLOAD__"""
_CFG_REL = "CFG_REL"
_FRONT_REL = "FRONT_REL"

with tempfile.TemporaryDirectory(prefix="s18qat-") as tmp:
    where = Path(tmp).resolve()
    data = base64.b64decode(_BUNDLE)
    if hashlib.sha256(data).hexdigest() != _BUNDLE_SHA:
        raise ValueError("Bundle checksum mismatch")
    for name, body in json.loads(zlib.decompress(data)).items():
        p = (where / name).resolve()
        if not p.is_relative_to(where):
            raise ValueError("Invalid bundle path")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")
    raw = zlib.decompress(base64.b64decode(_SRC))
    if hashlib.sha256(raw).hexdigest() != _SRC_SHA:
        raise ValueError("Source checkpoint payload SHA-256 mismatch")
    (where / "src.pt").write_bytes(raw)
    (where / "data/v2").mkdir(parents=True, exist_ok=True)
    log_dir = Path("/kaggle/working/SENTINEL18_QAT")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "run.log"
    cmd = [
        sys.executable, "-I", "-u",
        str(where / "scripts/kaggle18/runner_qat.py"),
        _CFG_REL, _FRONT_REL, "src.pt",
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


def _pack_source_ema(ckpt_path: Path, expected_sha: str) -> tuple[bytes, str, str]:
    full_sha = digest(ckpt_path)
    if full_sha != expected_sha:
        raise ValueError(f"Source SHA mismatch for {ckpt_path}: {full_sha} != {expected_sha}")
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    compact = {
        "ema_net": state["ema_net"],
        "source_ckpt_sha256": full_sha,
        "n_classes": state.get("n_classes", 36),
        "arch": state["config"]["arch"] if isinstance(state.get("config"), dict) and "arch" in state["config"] else None,
    }
    buf = io.BytesIO()
    torch.save(compact, buf)
    raw = buf.getvalue()
    return raw, hashlib.sha256(raw).hexdigest(), full_sha


def build_notebook_qat(cfg_path: str):
    cfg_rel = Path(cfg_path).as_posix()
    cfg_text = Path(cfg_path).read_text(encoding="utf-8")
    cfg = yaml.safe_load(cfg_text)

    front_payload = extract_frozen_front_payload(
        Path(cfg["frozen_front_checkpoint_path"]),
        expected_ckpt_sha=cfg.get("frozen_front_checkpoint_sha256"),
    )
    front_rel = str(cfg.get("frozen_front_json", "configs/p18_stage1_frozen_front.json"))
    src_raw, src_pay_sha, src_sha = _pack_source_ema(
        Path(cfg["source_checkpoint_path"]), cfg["source_checkpoint_sha256"]
    )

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

    comp = zlib.compress(json.dumps(data, sort_keys=True).encode("utf-8"), 9)
    bsha = hashlib.sha256(comp).hexdigest()
    b64 = lambda b: "\n".join(textwrap.wrap(base64.b64encode(b).decode("ascii"), 110))
    code = (
        LAUNCHER.replace('"BUNDLE_SHA"', json.dumps(bsha))
        .replace("__BUNDLE_PAYLOAD__", "\n" + b64(comp) + "\n")
        .replace('"SRC_SHA"', json.dumps(src_pay_sha))
        .replace("__SRC_PAYLOAD__", "\n" + b64(zlib.compress(src_raw, 9)) + "\n")
        .replace('"CFG_REL"', json.dumps(cfg_rel))
        .replace('"FRONT_REL"', json.dumps(front_rel))
    )
    nb = {
        "cells": [
            {
                "id": "header",
                "cell_type": "markdown",
                "metadata": {},
                "source": [f"# SENTINEL Phase 1.8 INT8/UINT8 QAT — `{cfg['name']}`\n"],
            },
            {
                "id": "run",
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [line + "\n" for line in code.splitlines()],
            },
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return nb, bsha, src_sha, len(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("out_dir")
    ap.add_argument("--slug", required=True)
    ap.add_argument("--owner", required=True)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    nb, bsha, src_sha, n_files = build_notebook_qat(args.config)
    nb_path = out / f"{args.slug}.ipynb"
    nb_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    meta = {
        "id": f"{args.owner}/{args.slug}",
        "title": args.slug,
        "code_file": nb_path.name,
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
    print(
        json.dumps(
            {
                "notebook": str(nb_path),
                "bytes": nb_path.stat().st_size,
                "bundle_sha256": bsha,
                "src_sha": src_sha[:12],
                "files": n_files,
                "title": args.slug,
            }
        )
    )


if __name__ == "__main__":
    main()
