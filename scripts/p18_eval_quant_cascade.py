"""End-to-end quantized cascade evaluation on dev (Stage-1 QAT + Verif BN-folded INT8/UINT8 PTQ).

Zero training, zero cal/test access, zero changes to frozen p14 acceptance criteria or G4b_fixed.
Calibrates FoldedVerifPTQ strictly on train-only mined candidates from the quantized Stage-1 proposer.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sentinel.p17.decode import FIRST, STEP, matches
from sentinel.p17.evaluate import NEG, PRIMARY
from sentinel.p17.scenes import partitions
from sentinel.p18.front import FrontV2
from sentinel.p18.qat import FoldedQATBCWake
from sentinel.p18.recog_v3 import build_p18_v3_net
from sentinel.p18.ver_ptq import FoldedVerifPTQ, export_verif_int8
from sentinel.p18.verifier import (
    CLS_CUT_AB,
    CLS_CUT_CO,
    CLS_FULL,
    CLS_NEG,
    decode_verifier_stream,
)
from sentinel.p18.verifier_v2 import (
    mine_verifier_v2_dataset,
    precompute_dev_bcwake_features,
)
from sentinel.p18.verifier_v4 import build_verifier_v4, export_4class_logits_npz


def _lse(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))).squeeze(axis)


def _score_matrix(lg4: np.ndarray, zw: np.ndarray, rule: str) -> np.ndarray:
    """Compute scalar acceptance score from 4-class [neg, cut_ab, cut_co, full] logits + z_wake."""
    out = np.full(zw.shape, -np.inf, dtype=np.float32)
    valid = np.isfinite(lg4[..., 0])
    if not valid.any():
        return out
    l = lg4[valid]
    z = zw[valid]
    lf = l[:, CLS_FULL]
    ln = l[:, CLS_NEG]
    lc = np.maximum(l[:, CLS_CUT_AB], l[:, CLS_CUT_CO])
    sv = lf - _lse(l[:, :CLS_FULL], axis=-1)
    m_neg = lf - ln
    m_cut = lf - lc
    if rule == "sv_only":
        s = sv
    elif rule == "0.5zw+0.5sv":
        s = 0.5 * z + 0.5 * sv
    elif rule == "0.4zw+0.3neg+0.3cut":
        s = 0.4 * z + 0.3 * m_neg + 0.3 * m_cut
    elif rule == "min_neg_cut":
        s = np.minimum(m_neg, m_cut)
    elif rule == "m_cut_only":
        s = m_cut
    elif rule == "zw+neg_cut>=1.5":
        s = np.where((m_neg >= 1.5) & (m_cut >= 1.5), z, -1e9)
    else:
        raise ValueError(f"Unknown rule: {rule}")
    out[valid] = s.astype(np.float32)
    return out


def eval_npz_rules(npz_path: Path, p_meta: list[dict], cand_cutoff: float) -> dict:
    """Evaluate decoupled immediate-fire (imm) rules under frozen p14 + UI-46 on gated streams."""
    z = np.load(npz_path)
    rules = ["sv_only", "0.5zw+0.5sv", "0.4zw+0.3neg+0.3cut", "min_neg_cut", "m_cut_only", "zw+neg_cut>=1.5"]
    # Load event end times from metadata json if saved alongside npz
    ends_map = json.loads(npz_path.with_suffix(".ends.json").read_text(encoding="utf-8"))
    results = {}
    taus = np.arange(-2.5, 4.51, 0.125)
    for rule in rules:
        s_streams = {c: _score_matrix(z[f"{c}_lg4"], z[f"{c}_zw"], rule) for c in list(PRIMARY) + list(NEG)}
        p_sv = _score_matrix(z["probe_lg4"], z["probe_zw"], rule)
        p_zw = z["probe_zw"]
        p_live = z["probe_live"]
        rows = []
        for tau in taus:
            hits, fa, extra = [], [], 0
            for c in list(PRIMARY) + list(NEG):
                zw_c = z[f"{c}_zw"]
                lv_c = z[f"{c}_live"]
                wakes, _ = decode_verifier_stream(
                    zw_c, s_streams[c], lv_c, cand_cutoff=cand_cutoff, tau_acc=float(tau), ext1=False, gated=True
                )
                if c in PRIMARY:
                    wt = [FIRST + STEP * i for i in wakes]
                    m = matches(ends_map[c], wt)
                    hits.append(m["hits"])
                    extra += len(m["extras"])
                else:
                    fa.append(len(wakes))
            by_src = {}
            for i, pm in enumerate(p_meta):
                if pm["kind"] != "cut" or pm["context"] == "legacy":
                    continue
                wk, _ = decode_verifier_stream(
                    p_zw[i], p_sv[i], p_live[i], cand_cutoff=cand_cutoff, tau_acc=float(tau), ext1=False, gated=True
                )
                row = by_src.setdefault(pm["path"], {"meta": pm["meta"]})
                row[pm["context"]] = len(wk) > 0
            ab103 = sum(int(r["silence"] or r["noise"]) for r in by_src.values())
            co103 = sum(int(r["speech"]) for r in by_src.values())
            ui = [
                r
                for r in by_src.values()
                if r["meta"]["remaining"] > 0
                and r["meta"]["cut_samples"] >= 2400
                and r["meta"]["removed_rms"] >= 0.020
                and (r["meta"]["remaining"] / max(1, r["meta"]["remaining"] + r["meta"]["cut_samples"])) < 0.75
            ]
            ui_ab = sum(int(r["silence"] or r["noise"]) for r in ui)
            ui_co = sum(int(r["speech"]) for r in ui)
            rows.append(
                {
                    "tau": float(tau),
                    "hits": hits,
                    "sum": sum(hits),
                    "fa": fa,
                    "extra": extra,
                    "cuts": [ab103, co103],
                    "ui46": [ui_ab, ui_co],
                }
            )
        pick = {}
        for label, lim in (("FA==0", 0), ("FA<=1", 1), ("FA<=5", 5)):
            cand = [r for r in rows if max(r["fa"]) <= lim]
            if cand:
                pick[label] = max(cand, key=lambda r: (min(r["hits"]), r["sum"], -r["extra"], -max(r["fa"])))
        ui0 = [r for r in rows if max(r["fa"]) <= 1 and max(r["ui46"]) == 0]
        if ui0:
            pick["FA<=1 & UI46==0"] = max(ui0, key=lambda r: (min(r["hits"]), r["sum"], -r["extra"]))
        results[rule] = pick
    return results


def _corr_stats(a: np.ndarray, b: np.ndarray) -> dict:
    ok = np.isfinite(a) & np.isfinite(b)
    av, bv = a[ok].ravel(), b[ok].ravel()
    diff = av - bv
    r = float(np.corrcoef(av, bv)[0, 1]) if av.size > 1 else math.nan
    return {
        "n": int(av.size),
        "pearson_r": round(r, 6),
        "rmse": round(float(np.sqrt(np.mean(diff * diff))), 5),
        "max_abs_err": round(float(np.max(np.abs(diff))), 5),
    }


def load_qat_stage1(qat_ckpt: Path, device: str):
    state = torch.load(qat_ckpt, map_location="cpu", weights_only=False)
    cfg = state["config"]
    raw_net = build_p18_v3_net(cfg)
    net = FoldedQATBCWake(raw_net, learnable_act=True, quant_w=True).to(device)
    net.load_state_dict(state["ema_net"], strict=True)
    net.set_quant(quant_w=True, quant_a=True)
    net.eval()
    front = FrontV2(power_floor=float(cfg["frontend"].get("power_floor", 1e-6))).to(device)
    front.load_state_dict(state["front"], strict=True)
    front.eval()
    return net, front, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--qat-ckpt", required=True)
    ap.add_argument("--ver-ckpt", required=True)
    ap.add_argument("--ver-cfg", required=True)
    ap.add_argument("--data", default="/home/antigravity/sentinel17_baseline/v2_data/extracted")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-pos", type=int, default=300)
    ap.add_argument("--n-cut", type=int, default=300)
    ap.add_argument("--n-neg-min", type=int, default=30)
    ap.add_argument("--quantile", type=float, default=0.9999)
    ap.add_argument("--margin", type=float, default=1.05)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = "cpu"
    torch.set_num_threads(4)

    print(f"[{args.name}] Loading partitions (train + dev ONLY)...", flush=True)
    parts = partitions(Path(args.data), dev=True)
    net, front, _qat_cfg = load_qat_stage1(Path(args.qat_ckpt), device)

    vcfg = yaml.safe_load(Path(args.ver_cfg).read_text(encoding="utf-8"))
    ver = build_verifier_v4(vcfg).to(device)
    vst = torch.load(args.ver_ckpt, map_location="cpu", weights_only=False)
    ver.load_state_dict(vst.get("ema_ver") or vst["ver"], strict=True)
    ver.eval()

    fver = FoldedVerifPTQ(ver).to(device).eval()

    # Check BN-fold equivalence on synthetic probe before calibration
    with torch.inference_mode():
        mt = torch.randn(4, 1, int(vcfg["verifier"]["mel_frames"]), 32)
        em = torch.rand(4, 4, int(vcfg["verifier"]["emb_dim"]))
        zw = torch.randn(4)
        ax = torch.randn(4, int(vcfg["verifier"]["aux_dim"]))
        fold_diff = float((ver(mt, em, zw, ax) - fver(mt, em, zw, ax)).abs().max())
    print(f"[{args.name}] Verif BN-fold max_diff={fold_diff:.2e}", flush=True)

    # Train-only calibration using real quantized Stage-1 proposer (zero dev/cal/test leakage!)
    cal_cfg = copy.deepcopy(vcfg)
    cal_cfg["mining"]["n_pos_streams"] = args.n_pos
    cal_cfg["mining"]["n_cut_pairs"] = args.n_cut
    cal_cfg["mining"]["n_neg_minutes"] = args.n_neg_min
    cal_cfg["mining"]["max_neg_ticks"] = max(400, args.n_neg_min * 15)
    print(f"[{args.name}] Mining train-only calib set (pos={args.n_pos}, cut={args.n_cut}, neg_min={args.n_neg_min})...", flush=True)
    cal_data, _ = mine_verifier_v2_dataset(net, front, parts["train"], cal_cfg, device=device)

    fver._calib = {}
    n_cal = len(cal_data["z_wake"])
    print(f"[{args.name}] Calibrating FoldedVerifPTQ on {n_cal} train-only candidates...", flush=True)
    with torch.inference_mode():
        for i in range(0, n_cal, 256):
            _ = fver(
                torch.as_tensor(cal_data["mel_tail"][i : i + 256], dtype=torch.float32),
                torch.as_tensor(cal_data["emb"][i : i + 256], dtype=torch.float32),
                torch.as_tensor(cal_data["z_wake"][i : i + 256], dtype=torch.float32),
                torch.as_tensor(cal_data["aux"][i : i + 256], dtype=torch.float32),
            )
    fver.finish_calib(quantile=args.quantile, margin=args.margin)
    fver.quant_w = True
    fver.quant_a = True
    man = export_verif_int8(fver, out / "ver_int8_export.npz", out / "ver_int8_manifest.json")
    print(f"[{args.name}] Exported verifier INT8: w={man['w_int8_bytes']}B meta={man['meta_bytes']}B", flush=True)

    # Precompute dev features with REAL quantized Stage-1 QAT model (G4b_fixed)
    print(f"[{args.name}] Precomputing dev features with Stage-1 QAT...", flush=True)
    pre = precompute_dev_bcwake_features(net, front, parts["dev"], vcfg, device=device)
    ends_map = {c: pre["streams"][c]["ends"] for c in PRIMARY}
    p_meta = pre["probes"]["meta"]

    fp_npz = out / "cascade_fp32ver.npz"
    pq_npz = out / "cascade_ptqver.npz"
    export_4class_logits_npz(ver, pre, vcfg, fp_npz, device=device)
    export_4class_logits_npz(fver, pre, vcfg, pq_npz, device=device)
    for p in (fp_npz, pq_npz):
        p.with_suffix(".ends.json").write_text(json.dumps(ends_map), encoding="utf-8")

    # Compare FP32 Verif vs BN-folded W8A8/UINT8 Verif on all real dev candidates
    zf, zq = np.load(fp_npz), np.load(pq_npz)
    all_f = np.concatenate([zf[f"{c}_lg4"].reshape(-1, 4) for c in list(PRIMARY) + list(NEG) + ["probe"]], axis=0)
    all_q = np.concatenate([zq[f"{c}_lg4"].reshape(-1, 4) for c in list(PRIMARY) + list(NEG) + ["probe"]], axis=0)
    parity = _corr_stats(all_f, all_q)
    print(f"[{args.name}] Dev W8A8_Verif vs FP32_Verif: {parity}", flush=True)

    res_fp = eval_npz_rules(fp_npz, p_meta, float(vcfg["cand_cutoff"]))
    res_pq = eval_npz_rules(pq_npz, p_meta, float(vcfg["cand_cutoff"]))
    summary = {
        "name": args.name,
        "qat_ckpt": args.qat_ckpt,
        "ver_ckpt": args.ver_ckpt,
        "n_calib": n_cal,
        "fold_diff": fold_diff,
        "ver_export": {"w_int8_bytes": man["w_int8_bytes"], "meta_bytes": man["meta_bytes"]},
        "ver_w8a8_vs_fp32_dev": parity,
        "cascade_fp32_ver": res_fp,
        "cascade_ptq_ver": res_pq,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for tag, res in (("Stage1-QAT + FP32-Verif", res_fp), ("Stage1-QAT + W8A8-Verif", res_pq)):
        print(f"\n=== {args.name} :: {tag} ===", flush=True)
        for rule, pick in res.items():
            line = f"  {rule:20s}"
            for k in ("FA==0", "FA<=1", "FA<=5", "FA<=1 & UI46==0"):
                if k in pick:
                    r = pick[k]
                    line += f" | {k}: {r['hits']}({r['sum']}) c={r['cuts']} ui={r['ui46']} fa={r['fa']}"
            print(line, flush=True)


if __name__ == "__main__":
    main()
