"""Generate bit-exact golden Verilog test vectors from real exported QAT weights & audio.

Generates:
  - mac_req_vectors.hex  (for tb_mac_vectors.v: acc, req_m, req_shift, u_out, exp_out)
  - g4b_pcm_vectors.hex  (optional real train WAV PCM samples + expected HP env per frame)
Zero dev/cal/test leakage when given train-only PCM or synthetic waveforms.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _req_scalar_i64(acc: int, m: int, sh: int, unsigned_out: bool) -> int:
    rnd = (1 << (sh - 1)) if sh > 0 else 0
    val = (acc * m + rnd) >> sh
    qmin, qmax = (0, 255) if unsigned_out else (-127, 127)
    return max(qmin, min(qmax, val))


def generate_mac_vectors(npz_path: Path, out_hex: Path, *, n_per_layer: int = 16, seed: int = 2026) -> int:
    arrays = np.load(npz_path)
    rng = np.random.default_rng(seed)
    lines: list[str] = []
    # Map layer prefix -> unsigned post-ReLU flag matching FoldedQATBCWake.
    unsigned_layers = {"stem", "proj", "wake_lin0"}
    for k in sorted(arrays.files):
        if not k.endswith(".req_m"):
            continue
        prefix = k[: -len(".req_m")]
        ms = arrays[k].astype(np.int64).ravel()
        shs = arrays[f"{prefix}.req_shift"].astype(np.int64).ravel()
        bs = arrays[f"{prefix}.b_int32"].astype(np.int64).ravel()
        is_unsigned = prefix in unsigned_layers or prefix.endswith((".trans_pw", ".t_dw"))
        idxs = rng.choice(len(ms), size=min(n_per_layer, len(ms)), replace=False)
        for ch in idxs:
            m = int(ms[ch])
            sh = int(shs[ch])
            b = int(bs[ch])
            # Mix realistic bias-centered, edge-clamping, and extreme accumulators within INT32.
            cands = [b, b + int(rng.integers(-50000, 50001)), -b, int(rng.integers(-200000, 200001))]
            acc = int(np.clip(cands[int(rng.integers(0, len(cands)))], -(1 << 30), (1 << 30) - 1))
            exp = _req_scalar_i64(acc, m, sh, is_unsigned)
            # Pack line as hex fields: acc(32) m(32) sh(8) u_out(8) exp(16)
            lines.append(
                f"{acc & 0xFFFFFFFF:08x} {m & 0xFFFFFFFF:08x} {sh & 0xFF:02x} {int(is_unsigned):02x} {exp & 0xFFFF:04x}"
            )
    out_hex.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


def generate_g4b_vectors(pcm_i16: np.ndarray, out_dir: Path, *, max_frames: int = 24) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    n_frames = min(max_frames, len(pcm_i16) // 256)
    samples = pcm_i16[: n_frames * 256].astype(np.int16)
    (out_dir / "g4b_pcm.hex").write_text(
        "\n".join(f"{int(v) & 0xFFFF:04x}" for v in samples) + "\n", encoding="utf-8"
    )
    # Mirror sentinel/p13/gate.py:fixed() bit-for-bit.
    y = 0
    prev = 0
    envs: list[int] = []
    for f in range(n_frames):
        abs_acc = 0
        for v in samples[f * 256 : (f + 1) * 256]:
            iv = int(v)
            y = min(8388607, max(-8388608, ((iv - prev) << 6) + y - (y >> 6)))
            prev = iv
            abs_acc += abs(y)
        envs.append(abs_acc >> 8)
    (out_dir / "g4b_env_exp.hex").write_text(
        "\n".join(f"{e & 0xFFFFFF:06x}" for e in envs) + "\n", encoding="utf-8"
    )
    return {"frames": n_frames, "samples": len(samples), "env_min": min(envs), "env_max": max(envs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("out_dir")
    ap.add_argument("--n-per-layer", type=int, default=16)
    ap.add_argument("--wav", default=None)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_vec = generate_mac_vectors(Path(args.npz), out / "mac_req_vectors.hex", n_per_layer=args.n_per_layer)
    info = {"mac_vectors": n_vec}
    if args.wav:
        import wave

        with wave.open(args.wav, "rb") as wf:
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")
        info["g4b"] = generate_g4b_vectors(pcm, out)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
