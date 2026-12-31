"""Build standalone private Kaggle GPU notebook for Phase 1.8 Stage 1 v5 (2-teacher distillation).

Usage:
    python -m scripts.kaggle18.build_v5 configs/p18_distill_v5.yaml /path/to/out \
        --slug sentinel-18-stage1-v5-kd --owner dakshlohchab886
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
from sentinel.p18.recog_max import extract_frozen_front_payload

DOCKER_IMAGE = (
    "gcr.io/kaggle-private-byod/python@sha256:"
    "fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf"
)

LAUNCHER = '''import base64, hashlib, json, subprocess, sys, tempfile, zlib
from pathlib import Path

_BUNDLE_SHA = "BUNDLE_SHA"
_BUNDLE = """__BUNDLE_PAYLOAD__"""
_T1_SHA = "T1_SHA"
_T1 = """__T1_PAYLOAD__"""
_T2_SHA = "T2_SHA"
_T2 = """__T2_PAYLOAD__"""
_CFG_REL = "CFG_REL"
_FRONT_REL = "FRONT_REL"

with tempfile.TemporaryDirectory(prefix="s18v5-") as tmp:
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
    for fname, payload, exp in (("teacher1.pt", _T1, _T1_SHA), ("teacher2.pt", _T2, _T2_SHA)):
        raw = zlib.decompress(base64.b64decode(payload))
        if hashlib.sha256(raw).hexdigest() != exp:
            raise ValueError(f"{fname} SHA-256 mismatch")
        (where / fname).write_bytes(raw)
    (where / "data/v2").mkdir(parents=True, exist_ok=True)
    log_dir = Path("/kaggle/working/SENTINEL18_V5")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "run.log"
    cmd = [
        sys.executable, "-I", "-u",
        str(where / "scripts/kaggle18/runner_v5.py"),
        _CFG_REL, _FRONT_REL, "teacher1.pt", "teacher2.pt",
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


def _pack_teacher_ema(ckpt_path: Path, expected_sha: str) -> tuple[bytes, str, str]:
    import io

    import torch

    full_sha = digest(ckpt_path)
    if full_sha != expected_sha:
        raise ValueError(f"Teacher SHA mismatch for {ckpt_path}: {full_sha} != {expected_sha}")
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


def build_notebook_v5(cfg_path: str):
    cfg_rel = Path(cfg_path).as_posix()
    cfg_text = Path(cfg_path).read_text(encoding="utf-8")
    cfg = yaml.safe_load(cfg_text)

    front_payload = extract_frozen_front_payload(
        Path(cfg["frozen_front_checkpoint_path"]),
        expected_ckpt_sha=cfg.get("frozen_front_checkpoint_sha256"),
    )
    front_rel = str(cfg.get("frozen_front_json", "configs/p18_stage1_frozen_front.json"))

    t1_raw, t1_pay_sha, t1_sha = _pack_teacher_ema(Path(cfg["teacher1_path"]), cfg["teacher1_sha256"])
    t2_raw, t2_pay_sha, t2_sha = _pack_teacher_ema(Path(cfg["teacher2_path"]), cfg["teacher2_sha256"])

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
        .replace('"T1_SHA"', json.dumps(t1_pay_sha))
        .replace("__T1_PAYLOAD__", "\n" + b64(zlib.compress(t1_raw, 9)) + "\n")
        .replace('"T2_SHA"', json.dumps(t2_pay_sha))
        .replace("__T2_PAYLOAD__", "\n" + b64(zlib.compress(t2_raw, 9)) + "\n")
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
                    f"# SENTINEL 1.8 Stage 1 v5 KD · `{cfg_rel}`\n",
                    "\n",
                    "2-teacher distillation (`0.5*V3_e60 + 0.5*V4_e70`) into ONE single hardware-identical `BCWake C56_h24` (`aux36`) student.\n",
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
    return nb, bsha, t1_sha, t2_sha, len(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("outdir")
    ap.add_argument("--slug", default="sentinel-18-stage1-v5-kd")
    ap.add_argument("--title", default=None)
    ap.add_argument("--owner", required=True)
    args = ap.parse_args()

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    nb, bsha, t1s, t2s, n_files = build_notebook_v5(args.config)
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
    print(json.dumps({"notebook": str(out / nb_file), "bundle_sha256": bsha, "t1_sha": t1s[:12], "t2_sha": t2s[:12], "files": n_files, "title": meta["title"]}))


if __name__ == "__main__":
    main()
