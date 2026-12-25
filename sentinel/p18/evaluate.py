"""Phase 1.8 evaluation: deployed wake head first, unchanged frozen p14, plus tiered report."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from sentinel.p13.data import bounds, encode, scene, sources
from sentinel.p14.core import TARGET
from sentinel.p14.fragments import cases
from sentinel.p17.decode import STEP
from sentinel.p17.evaluate import MODES, NEG, PRIMARY, details, grid
from sentinel.p17.model import activity
from sentinel.p17.scenes import CFG as P17_CFG
from sentinel.p17b.evaluate import _safe_auc

from .arch import RING_FRAMES, dense_p18, parity_p18


@torch.inference_mode()
def collect_p18(net, front, part, c, cost, removed=False):
    chunks, labels = [], []
    for x, twin, rows, ledger in scene(part, "marvin", "dev", c, 60 if c in NEG else None):
        if ledger["mix_post_samples"] or ledger["twin_post_samples"]:
            raise ValueError("clipping")
        chunks.append(twin if removed else x)
        labels.extend(rows)
    ends = [r["end"] for r in labels if r["target"] and not removed]
    if len(ends) != (0 if removed or c in NEG else 103) or (c in NEG and len(chunks) != 60):
        raise ValueError("incomplete development run")
    z = dense_p18(net, front, chunks)
    live = activity(chunks)
    if len(z) != len(live[63::8]) or not np.isfinite(z).all():
        raise ValueError("invalid stream")
    from sentinel.p17.evaluate import schedule
    return {
        "z": z,
        "live": live,
        "ends": ends,
        "rows": labels,
        "schedules": [schedule(live, g, cost) for g in (False, True)],
    }


@torch.inference_mode()
def controls_p18(net, front, part):
    meta, audio, masks = [], [], []
    for p, c, u, x, g, info in cases(part, "marvin"):
        x = encode(x, Counter(), c, g)
        audio.append(x)
        masks.append(activity([x])[63::8])
        meta.append({"path": p, "context": c, "kind": u, "meta": info})
    ring_offset = (RING_FRAMES - net.rf_frames) * 256
    z = []
    for i in range(0, len(audio), 32):
        pcm = torch.as_tensor(
            np.stack(audio[i : i + 32])[:, ring_offset:], device=front.mean.device
        )
        z.append(net(front(pcm)[:, None]).cpu().numpy())
    values = np.concatenate(z)
    masks = np.stack(masks)
    if not np.isfinite(values).all() or masks.shape != values.shape:
        raise ValueError("invalid control scores")
    return values, masks, meta


@torch.inference_mode()
def isolated_both_heads(net, front, part, cutoff=0.0):
    """Evaluate BOTH the deployed binary wake head AND the training-only aux head."""
    n_pcm = (net.rf_frames + 1) * 256
    clips = []
    for p in sources(part, "marvin")[0]:
        x = part.read(p, 16000)
        t = bounds(x)[1] + STEP
        padded = np.pad(x, (n_pcm, STEP))
        clips.append(padded[t : t + n_pcm])
    pcm = torch.as_tensor(np.stack(clips), device=front.mean.device)
    z_wake, aux = net(front(pcm)[:, None], auxiliary=True)
    zw = z_wake[:, 0].cpu().numpy()
    return {
        "isolated_aux_top1": int((aux[:, 0].argmax(1) == TARGET).sum()),
        "isolated_wake_ge_0": int((zw >= 0.0).sum()),
        "isolated_wake_ge_cutoff": int((zw >= cutoff).sum()),
        "isolated_wake_p10_p50_p90": [float(v) for v in np.quantile(zw, [0.1, 0.5, 0.9])],
    }


def supplementary_tiers(probes, cutoff):
    """Report tiered fragment diagnostics alongside (never replacing) frozen p14."""
    pz, _, pmeta = probes
    by_src = {}
    for i, m in enumerate(pmeta):
        if m["kind"] == "cut" and m["context"] != "legacy":
            d = by_src.setdefault(m["path"], {"meta": m["meta"]})
            d[m["context"]] = float(pz[i].max())

    def stats_for(pred):
        sub = [v for v in by_src.values() if pred(v["meta"])]
        ab = sum(1 for v in sub if max(v["silence"], v["noise"]) >= cutoff)
        co = sum(1 for v in sub if v["speech"] >= cutoff)
        return {"sources": len(sub), "aborted_triggered": ab, "continued_triggered": co}

    return {
        "note": "Supplementary diagnostic only; NEVER overrides frozen p14 pass/fail or denominators.",
        "cutoff": cutoff,
        "unambiguous_incomplete": stats_for(
            lambda m: m["remaining"] > 0
            and m["cut_samples"] >= 2400
            and m["removed_rms"] >= 0.020
            and (m["remaining"] / max(1, m["remaining"] + m["cut_samples"])) < 0.75
        ),
        "faint_tail_lt_noise": stats_for(lambda m: m["removed_rms"] < 0.012),
        "nearly_complete_ge_075": stats_for(
            lambda m: (m["remaining"] / max(1, m["remaining"] + m["cut_samples"])) >= 0.75
        ),
        "short_cut_lt_150ms": stats_for(lambda m: m["cut_samples"] < 2400),
        "empty_prefix": stats_for(lambda m: m["remaining"] == 0),
    }


def review_p18(net, front, part, out, epoch, cost, *, stage1_target=85):
    if set(part.noise) != {"running_tap"}:
        raise ValueError("development only")
    folder = Path(out) / f"dev_{epoch}"
    folder.mkdir(parents=True, exist_ok=False)
    net.eval()
    streams = {c: collect_p18(net, front, part, c, cost) for c in PRIMARY + NEG + ("0", "-5")}
    probes = controls_p18(net, front, part)
    arrays = {c + "_" + k: v[k] for c, v in streams.items() for k in ("z", "live")}
    np.savez_compressed(folder / "scores.npz", **arrays, probe_z=probes[0], probe_live=probes[1])

    def write(name, val):
        (folder / name).write_text(json.dumps(val, allow_nan=False, default=lambda x: x.item()))

    write("meta.json", {"rows": {k: v["rows"] for k, v in streams.items()}, "probes": probes[2]})
    curve = grid(streams, probes, epoch)
    write("curve.json", curve)

    # Best FA<=1 (Stage 1 milestone check) and best frozen-bar candidate.
    def best(pred):
        rows = [r for r in curve if r["cutoff"] is not None and pred(r)]
        return max(rows, key=lambda r: (r["rank"][0], r["rank"][1], r["rank"][2], r["rank"][3])) if rows else None

    b_fa1 = best(lambda r: max(max(m["fa"]) for m in r["modes"]) <= 1)
    b_fa0 = best(lambda r: max(max(m["fa"]) for m in r["modes"]) == 0)
    b_both = best(lambda r: max(max(m["fa"]) for m in r["modes"]) <= 1 and max(max(m["cuts"]) for m in r["modes"]) <= 1)
    frozen_pick = max(curve, key=lambda r: (r["pass"], r["rank"]))
    ref_c = b_fa1["cutoff"] if b_fa1 else (frozen_pick["cutoff"] if frozen_pick["cutoff"] is not None else 0.0)
    iso = isolated_both_heads(net, front, part, cutoff=ref_c)

    # Stream AUCs vs W3 and W2
    from sentinel.p17.decode import FIRST
    w3_z, w2_z = streams["W3"]["z"], streams["W2"]["z"]
    aucs = {}
    for c in PRIMARY:
        times = FIRST + STEP * np.arange(len(streams[c]["z"]))
        pks = np.asarray([float(streams[c]["z"][(times >= e) & (times <= e + 2 * STEP)].max()) for e in streams[c]["ends"]])
        aucs[f"AUC_W3_{c}"] = _safe_auc(pks, w3_z)
        aucs[f"AUC_W2_{c}"] = _safe_auc(pks, w2_z)

    stage1_ok = bool(b_fa1 and min(min(m["hits"]) for m in b_fa1["modes"]) >= stage1_target)
    checks = {}
    for c in ("clean", "10", "W3"):
        x = next(scene(part, "marvin", "dev", c, 1 if c == "W3" else None))[0]
        checks[c] = parity_p18(net, front, x)

    lo, hi, _ = P17_CFG["grid"]
    score_range = [min(float(v["z"].min()) for v in streams.values()), max(float(v["z"].max()) for v in streams.values())]
    report = {
        "frozen_pass": bool(frozen_pick["pass"]),
        "frozen_pick": frozen_pick,
        "stage1_milestone_target": stage1_target,
        "stage1_milestone_met": stage1_ok,
        "best_fa_le_1": b_fa1,
        "best_fa_eq_0": b_fa0,
        "best_both_fa1_cuts1": b_both,
        "isolated": iso,
        "aucs": aucs,
        "supplementary_tiers_at_fa1": supplementary_tiers(probes, ref_c),
        "parity": checks,
        "score_range": score_range,
        "saturation": score_range[0] < lo or score_range[1] > hi,
        "results_at_fa1": {
            c: {mode: details(v, g, ref_c) for g, mode in enumerate(MODES)}
            for c, v in streams.items()
        },
    }
    write("report.json", report)
    f1_hits = b_fa1["modes"][0]["hits"] if b_fa1 else None
    f1_cuts = b_fa1["modes"][0]["cuts"] if b_fa1 else None
    print(
        f"P18 REVIEW ep={epoch} FROZEN_PASS={frozen_pick['pass']} S1_MET={stage1_ok} | "
        f"FA<=1@c={ref_c}: hits={f1_hits} cuts={f1_cuts} | "
        f"iso(aux/wake@0/wake@c)={iso['isolated_aux_top1']}/{iso['isolated_wake_ge_0']}/{iso['isolated_wake_ge_cutoff']} | "
        f"W3_AUC10={aucs['AUC_W3_10']:.3f} range={tuple(round(v,2) for v in score_range)}",
        flush=True,
    )
    return frozen_pick, report
