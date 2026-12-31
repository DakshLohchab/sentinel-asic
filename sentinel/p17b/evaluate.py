"""Phase 1.7b evaluation wrapper preserving frozen acceptance rules and reporting Pareto diagnostics."""

import json
from pathlib import Path

import numpy as np
import torch

from sentinel.download import digest
from sentinel.p13.data import scene
from sentinel.p17.evaluate import (
    MODES,
    NEG,
    PRIMARY,
    collect,
    controls,
    details,
    grid,
    isolated,
    select,
)
from sentinel.p17.scenes import CFG as P17_CFG
from sentinel.p17.verify import parity


def _safe_auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return None
    s = np.concatenate([pos, neg]).astype(np.float64)
    if not np.isfinite(s).all():
        return None
    # Exact tie-aware Mann-Whitney U / ROC AUC without sklearn dependency.
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s[order[j]] == s[order[i]]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    n_pos = len(pos)
    n_neg = len(neg)
    pos_rank_sum = ranks[:n_pos].sum()
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _pareto(curve, streams, probes):
    """Diagnostic summaries across all 226 thresholds (never alters pass/fail)."""
    def pick_best(cond):
        rows = [r for r in curve if cond(r)]
        if not rows:
            return None
        best = max(rows, key=lambda r: (r["rank"][0], r["rank"][1], r["rank"][2], r["rank"][3]))
        return {
            "cutoff": best["cutoff"],
            "pass": best["pass"],
            "cont_hits": best["modes"][0]["hits"],
            "fix_hits": best["modes"][1]["hits"],
            "cont_fa": best["modes"][0]["fa"],
            "fix_fa": best["modes"][1]["fa"],
            "cont_cuts": best["modes"][0]["cuts"],
            "fix_cuts": best["modes"][1]["cuts"],
            "cont_extra": best["modes"][0]["extra"],
        }

    # Fragment AUCs (full vs cut peak per context)
    pz, _, pmeta = probes
    peaks = pz.max(1)
    by_ctx = {}
    for peak, m in zip(peaks, pmeta, strict=True):
        by_ctx.setdefault((m["context"], m["kind"]), []).append(float(peak))
    frag_auc = {}
    frag_med = {}
    for ctx in ("silence", "noise", "speech"):
        f_vals = np.asarray(by_ctx.get((ctx, "full"), []), dtype=np.float64)
        c_vals = np.asarray(by_ctx.get((ctx, "cut"), []), dtype=np.float64)
        frag_auc[ctx] = _safe_auc(f_vals, c_vals)
        if len(f_vals) and len(c_vals):
            frag_med[ctx] = {
                "full_p50": float(np.median(f_vals)),
                "cut_p50": float(np.median(c_vals)),
                "diff_p50": float(np.median(f_vals - c_vals)),
                "cut_ge_full": int((c_vals >= f_vals).sum()),
            }

    # W3 max/p99.9 and primary peak-in-[0,+256]ms AUC vs W3
    w3_z = streams["W3"]["z"]
    pos_auc = {}
    for c in PRIMARY + ("0", "-5"):
        v = streams[c]
        from sentinel.p17.decode import FIRST, STEP
        times = FIRST + STEP * np.arange(len(v["z"]))
        pks = []
        for e in v["ends"]:
            m = (times >= e) & (times <= e + 2 * STEP)
            if m.any():
                pks.append(float(v["z"][m].max()))
        pos_auc[f"AUC_W3_{c}"] = _safe_auc(np.asarray(pks, np.float64), w3_z)

    return {
        "max_hits_fa_le_1": pick_best(lambda r: max(max(m["fa"]) for m in r["modes"]) <= 1),
        "max_hits_fa_eq_0": pick_best(lambda r: max(max(m["fa"]) for m in r["modes"]) == 0),
        "max_hits_cuts_le_1": pick_best(lambda r: max(max(m["cuts"]) for m in r["modes"]) <= 1),
        "max_hits_fa_le_5": pick_best(lambda r: max(max(m["fa"]) for m in r["modes"]) <= 5),
        "frag_auc": frag_auc,
        "frag_med": frag_med,
        "W3_max": float(w3_z.max()),
        "W3_p99_9": float(np.quantile(w3_z, 0.999)),
        "W2_max": float(streams["W2"]["z"].max()),
        "W1_max": float(streams["W1"]["z"].max()),
        **pos_auc,
    }


def review_p17b(net, front, part, out, epoch, cost, *, tag=None, sig=None, parity_fn=None):
    """Score all dev conditions with frozen rules; optionally tag subdir (e.g. ema/raw)."""
    if set(part.noise) != {"running_tap"}:
        raise ValueError("development only")
    par_fn = parity if parity_fn is None else parity_fn
    name = f"dev_{epoch}" if tag is None else f"dev_{epoch}_{tag}"
    folder = Path(out) / name
    folder.mkdir(parents=True, exist_ok=False)

    net.eval()
    streams = {
        c: collect(net, front, part, c, cost) for c in PRIMARY + NEG + ("0", "-5")
    }
    for c in PRIMARY:
        streams[c + "_removed"] = collect(net, front, part, c, cost, True)
    probes = controls(net, front, part)
    arrays = {c + "_" + k: v[k] for c, v in streams.items() for k in ("z", "live")}
    np.savez_compressed(
        folder / "scores.npz", **arrays, probe_z=probes[0], probe_live=probes[1]
    )

    def write(fname, value):
        (folder / fname).write_text(
            json.dumps(value, allow_nan=False, default=lambda x: x.item())
        )

    write(
        "meta.json",
        {"rows": {k: v["rows"] for k, v in streams.items()}, "probes": probes[2]},
    )
    curve = grid(streams, probes, epoch)
    write("curve.json", curve)
    pick = max(curve, key=lambda r: (r["pass"], r["rank"]))
    h = pick["cutoff"] if pick["cutoff"] is not None else np.inf
    lo, hi, _ = P17_CFG["grid"]
    score_range = [
        min(float(v["z"].min()) for v in streams.values()),
        max(float(v["z"].max()) for v in streams.values()),
    ]
    probe_range = [float(probes[0].min()), float(probes[0].max())]
    checks = {}
    for c in ("clean", "10", "W3"):
        x = next(scene(part, "marvin", "dev", c, 1 if c == "W3" else None))[0]
        checks[c] = par_fn(net, front, x)
    iso = isolated(net, front, part)
    pareto = _pareto(curve, streams, probes)
    report = {
        "signature": sig,
        "tag": tag or "default",
        "point": pick,
        "diagnostic_only": not pick["pass"],
        "parity": checks,
        "score_range": score_range,
        "probe_range": probe_range,
        "saturation": (
            score_range[0] < lo
            or score_range[1] > hi
            or probe_range[0] < lo
            or probe_range[1] > hi
            or h in (lo, hi)
        ),
        "isolated": iso,
        "pareto": pareto,
        "voices": len(
            {
                r["path"].split("/")[1].split("_")[0]
                for v in streams.values()
                for r in v["rows"]
                if r["target"]
            }
        ),
        "noise_sources": len(part.noise),
        "results": {
            c: {mode: details(v, g, h) for g, mode in enumerate(MODES)}
            for c, v in streams.items()
        },
    }
    write("report.json", report)
    # Compact console summary line
    p1 = pareto["max_hits_fa_le_1"] or {}
    c1 = pareto["max_hits_cuts_le_1"] or {}
    print(
        f"REVIEW ep={epoch} tag={tag or 'default'} PASS={pick['pass']} "
        f"diag_c={pick['cutoff']} hits={pick['modes'][0]['hits']} fa={pick['modes'][0]['fa']} cuts={pick['modes'][0]['cuts']} | "
        f"FA<=1@c={p1.get('cutoff')}: hits={p1.get('cont_hits')} cuts={p1.get('cont_cuts')} | "
        f"cuts<=1@c={c1.get('cutoff')}: hits={c1.get('cont_hits')} fa={c1.get('cont_fa')} | "
        f"fragAUC={ {k: round(v, 4) if v is not None else None for k, v in pareto['frag_auc'].items()} } "
        f"W3max={pareto['W3_max']:.2f} range={tuple(round(v, 2) for v in score_range)} sat={report['saturation']} iso={iso}",
        flush=True,
    )
    return pick, report


def export_if_passed(decision, out, net_cls, front_cls, cfg, sig):
    """Export verified FP32 inference weights and checksum if a checkpoint passed."""
    eval_dir = Path(out) / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "signature": sig,
        "config": cfg.get("name"),
        "decision": decision,
    }
    (eval_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    if decision.get("status") == "failed":
        return None
    ep = decision["epoch"]
    ckpt_path = Path(out) / f"epoch_{ep:02d}_eval.pt"
    if not ckpt_path.is_file():
        ckpt_path = Path(out) / f"epoch_{ep:02d}.pt"
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    export = {
        "net": state["eval_net"] if "eval_net" in state else state["net"],
        "front": state["front"],
        "cutoff": decision["cutoff"],
        "epoch": ep,
        "signature": sig,
        "config": cfg,
        "decoder": {"rearm_timeout": 20, "cooldown": 2, "start_armed": True},
        "gate": "G4b_fixed",
    }
    target = eval_dir / f"{cfg.get('name', 'p17b')}_ep{ep:02d}_fp32.pt"
    torch.save(export, target)
    target.with_suffix(".sha256").write_text(digest(target))
    # Reload check + finite weights + logit parity verification
    reloaded = torch.load(target, map_location="cpu", weights_only=True)
    m_orig = net_cls()
    m_orig.load_state_dict(export["net"])
    m_orig.eval()
    m = net_cls()
    m.load_state_dict(reloaded["net"])
    m.eval()
    f = front_cls()
    f.load_state_dict(reloaded["front"])
    for k, v in reloaded["net"].items():
        if v.is_floating_point() and not torch.isfinite(v).all():
            raise ValueError(f"Nonfinite exported weight: {k}")
    probe = torch.zeros(1, 1, 184, 32)
    with torch.inference_mode():
        diff = float((m_orig(probe) - m(probe)).abs().max().item())
    if diff != 0.0:
        raise ValueError(f"Reloaded export logit mismatch: {diff}")
    return {
        "file": target.name,
        "sha256": digest(target),
        "epoch": ep,
        "cutoff": decision["cutoff"],
        "reload_max_diff": diff,
    }


__all__ = ["export_if_passed", "review_p17b", "select"]
