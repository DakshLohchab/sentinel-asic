"""Pack Phase 1.8 INT8 QAT export (.npz + .json) into Verilog $readmemh SRAM bank images.

Maps exported weights/biases/requant multipliers into the 3 x RM_IHPSG13_1P_8192x32_c4
(32 KiB each = 8,192 x 32-bit words) bank architecture documented in rtl/sentinel_p18/README.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

BANK_WORDS = 8192  # RM_IHPSG13_1P_8192x32_c4 = 8,192 x 32-bit = 32,768 B


def _pack_bytes_to_u32(blob: bytes) -> list[int]:
    pad = (-len(blob)) % 4
    data = blob + (b"\x00" * pad)
    return [int.from_bytes(data[i : i + 4], "little", signed=False) for i in range(0, len(data), 4)]


def pack_to_memh(npz_path: Path, json_path: Path, out_dir: Path, *, include_aux: bool = True) -> dict:
    arrays = np.load(npz_path)
    man = json.loads(json_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)

    w_bytes = bytearray()
    shift_bytes = bytearray()
    meta_words: list[int] = []
    table: dict = {"arch": man["arch"], "weights": {}, "shifts": {}, "meta": {}}

    for key in sorted(arrays.files):
        if key.endswith(".w_int8"):
            if not include_aux and key.startswith("aux_head."):
                continue
            off = len(w_bytes)
            arr = arrays[key]
            w_bytes.extend(arr.tobytes())
            table["weights"][key] = {"byte_offset": off, "nbytes": int(arr.size), "shape": list(arr.shape)}
        elif key.endswith(".req_shift"):
            if not include_aux and key.startswith("aux_head."):
                continue
            off = len(shift_bytes)
            arr = arrays[key].astype(np.uint8).ravel()
            shift_bytes.extend(arr.tobytes())
            table["shifts"][key] = {"byte_offset": off, "nbytes": int(arr.size)}
        elif key.endswith((".b_int32", ".req_m")):
            if not include_aux and key.startswith("aux_head."):
                continue
            off = len(meta_words)
            arr = arrays[key].astype(np.int32).ravel()
            meta_words.extend(int(v) & 0xFFFFFFFF for v in arr)
            table["meta"][key] = {"word_offset": off, "nwords": int(arr.size)}

    w_words = _pack_bytes_to_u32(bytes(w_bytes))
    sh_words = _pack_bytes_to_u32(bytes(shift_bytes))
    if len(w_words) + len(sh_words) + len(meta_words) > BANK_WORDS + 4096:
        raise ValueError(
            f"Weights ({len(w_words)} w) + shifts ({len(sh_words)} w) + meta ({len(meta_words)} w) exceed expected Bank1+spill budget"
        )

    # Bank 1 holds primary W8 weights (up to 8192 words = 32 KiB).
    # Spill + INT32 biases/Q31 multipliers + packed UINT8 shifts go into Bank 2 low addresses.
    bank1 = w_words[:BANK_WORDS]
    spill = w_words[BANK_WORDS:]
    bank2 = spill + meta_words + sh_words

    (out_dir / "bank1_weights.memh").write_text("\n".join(f"{w:08x}" for w in bank1) + "\n", encoding="utf-8")
    (out_dir / "bank2_spill_meta.memh").write_text("\n".join(f"{w:08x}" for w in bank2) + "\n", encoding="utf-8")
    summary = {
        "w_int8_bytes": len(w_bytes),
        "shift_uint8_bytes": len(shift_bytes),
        "w_words_total": len(w_words),
        "bank1_words_used": len(bank1),
        "bank1_words_free": BANK_WORDS - len(bank1),
        "bank2_spill_words": len(spill),
        "bank2_meta_words": len(meta_words),
        "bank2_shift_words": len(sh_words),
        "bank2_low_bytes_used": len(bank2) * 4,
        "bank2_words_free": BANK_WORDS - len(bank2),
        "include_aux": include_aux,
        "table": table,
    }
    (out_dir / "addr_map.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("manifest")
    ap.add_argument("out_dir")
    ap.add_argument("--no-aux", action="store_true")
    args = ap.parse_args()
    s = pack_to_memh(Path(args.npz), Path(args.manifest), Path(args.out_dir), include_aux=not args.no_aux)
    print(json.dumps({k: v for k, v in s.items() if k != "table"}, indent=2))


if __name__ == "__main__":
    main()
