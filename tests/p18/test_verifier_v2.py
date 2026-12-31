"""Phase 1.8 Verifier v2 CPU-only unit tests (shortcut parity, miner, bundle round-trip)."""

import ast
import base64
import hashlib
import json
import zlib
from pathlib import Path

import pytest
import yaml

from scripts.kaggle18.build_ver2 import build_notebook_ver2
from sentinel.p17.scenes import partitions
from sentinel.p18.verifier_v2 import (
    load_frozen_stage1,
    mine_verifier_v2_dataset,
)

V2_ROOT = Path("/home/antigravity/sentinel17_baseline/v2_data/extracted")
CFG_PATH = Path("configs/p18_verifier_v2.yaml")
BASE_CKPT = Path(
    "/home/antigravity/sentinel17_baseline/p18_stage1_out/SENTINEL18/p18_stage1_bcresnet_recog/epoch_40.pt"
)


def _cfg():
    return yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))


@pytest.mark.skipif(not BASE_CKPT.exists(), reason="Stage 1 epoch_40.pt not present locally")
def test_build_ver2_bundle_roundtrip():
    cfg = _cfg()
    nb, bsha, csha, n_files, ckpt_size = build_notebook_ver2(str(CFG_PATH), str(BASE_CKPT))
    assert n_files > 25 and ckpt_size == BASE_CKPT.stat().st_size
    assert csha == cfg["base_checkpoint_sha256"]
    code = "".join(nb["cells"][1]["source"])
    ast.parse(code)
    assert f'_BUNDLE_SHA = "{bsha}"' in code
    assert f'_BASE_CKPT_SHA = "{csha}"' in code
    b0 = code.index('_BUNDLE = """\n') + len('_BUNDLE = """\n')
    b1 = code.index('\n"""\n_BASE_CKPT_REL')
    raw_b = base64.b64decode(code[b0:b1])
    assert hashlib.sha256(raw_b).hexdigest() == bsha
    files = json.loads(zlib.decompress(raw_b))
    assert "sentinel/p18/verifier_v2.py" in files
    assert "configs/p18_verifier_v2.yaml" in files
    assert "scripts/kaggle18/runner_ver2.py" in files
    assert not any(k.endswith((".pt", ".npz", ".wav")) for k in files)
    c0 = code.index('_BASE_CKPT_Z = """\n') + len('_BASE_CKPT_Z = """\n')
    c1 = code.index('\n"""\n_CFG_REL')
    raw_c = zlib.decompress(base64.b64decode(code[c0:c1]))
    assert hashlib.sha256(raw_c).hexdigest() == csha
    assert raw_c == BASE_CKPT.read_bytes()


@pytest.mark.skipif(
    not (V2_ROOT.exists() and BASE_CKPT.exists()),
    reason="V2 or Stage 1 epoch_40.pt not present locally",
)
def test_verifier_v2_no_clean_vs_noisy_shortcut():
    """Verify matched SNR beds eliminate the v1 clean-vs-noisy shortcut across full vs cut classes."""
    cfg = json.loads(json.dumps(_cfg()))
    # Small fast CPU slice: 64 pos + 160 pairs + 8 min chatter
    cfg["mining"]["n_pos_streams"] = 64
    cfg["mining"]["n_cut_pairs"] = 160
    cfg["mining"]["n_neg_minutes"] = 8
    cfg["mining"]["max_neg_ticks"] = 500
    parts = partitions(V2_ROOT, dev=True)
    net, front, _sha, _ = load_frozen_stage1(BASE_CKPT, cfg, "cpu")
    data, info = mine_verifier_v2_dataset(net, front, parts["train"], cfg, device="cpu")
    assert info["total_candidates"] > 0
    stats = info["class_balance_stats"]
    print("V2 MINE BALANCE STATS:", json.dumps(stats, indent=2))
    # Both cut_ab (1) and cut_co (2) must have noisy AND clean examples (NO 100% digital-zero cliff!)
    for cls_k in ("1", "2", "3"):
        st = stats[cls_k]
        assert st["count"] > 0, f"missing class {cls_k}"
        assert 0.05 <= st["clean_frac"] <= 0.70, f"class {cls_k} clean_frac={st['clean_frac']} skewed!"
        assert st["bed_rms_p10_p50_p90"][2] > 1e-3, f"class {cls_k} missing noisy beds!"
    # Parity between full (3) and cut_ab (1) / cut_co (2) must be tight (not 0.0 vs 0.70 like v1!).
    assert abs(stats["1"]["clean_frac"] - stats["3"]["clean_frac"]) < 0.25
    assert abs(stats["2"]["clean_frac"] - stats["3"]["clean_frac"]) < 0.25
    assert data["mel_tail"].shape[1:] == (24, 32)
    assert data["emb"].shape[1:] == (4, 56)
    assert data["aux"].shape[1:] == (35,)
