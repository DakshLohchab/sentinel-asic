"""CPU-only comparison tool for Phase 1.7 / 1.7b / 1.8 dev evaluation archives.

Strictly read-only on dev archives; never accesses cal/test partitions or runs training.
Recomputes operating points and breakdowns directly from scores.npz + meta.json using
sentinel.p17.evaluate matching/decoding semantics and sentinel.p18.evaluate fragment tiers.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sentinel.p14.core import match14
from sentinel.p17.decode import FIRST, STEP, Decoder, matches
from sentinel.p17.evaluate import MODES, NEG, PRIMARY, candidate, cut_counts, emit
from sentinel.p17.scenes import CFG as P17_CFG
from sentinel.p18.evaluate import supplementary_tiers

STRESS = ("0", "-5")
TARGET_CONDS = PRIMARY + NEG[:0] + STRESS  # clean, 20, 10, 0, -5
CORE_STREAMS = PRIMARY + NEG + STRESS  # 10 streams present in p17, p17b, and p18
REMOVED_STREAMS = tuple(f"{c}_removed" for c in PRIMARY)
FA_LIMITS = (0, 1, 5, 10)
DURATION_BINS = (
    ("<350", 0.0, 350.0),
    ("350-650", 350.0, 650.0),
    ("650-800", 650.0, 800.0),
    (">=800", 800.0, math.inf),
)
FORBIDDEN_PARTS = frozenset({"cal", "calibration", "test", "holdout", "unused"})
DENOM = 103
SAMPLE_RATE_KHZ = 16.0  # 16,000 samples / sec => 16 samples / ms


def _assert_dev_only(path: Path) -> None:
    """Reject paths pointing at held-out partitions."""
    lower_parts = {p.lower() for p in path.resolve().parts}
    bad = lower_parts & FORBIDDEN_PARTS
    if bad:
        raise ValueError(f"Refusing non-dev path {path} (matched forbidden component: {sorted(bad)})")


def _parse_epoch(folder: Path, report: dict[str, Any] | None, curve: list[dict[str, Any]] | None) -> int | None:
    m = re.fullmatch(r"dev_(\d+)", folder.name)
    if m:
        return int(m.group(1))
    if curve and isinstance(curve[0].get("epoch"), int):
        return int(curve[0]["epoch"])
    if report:
        for key in ("point", "frozen_pick"):
            node = report.get(key)
            if isinstance(node, dict) and isinstance(node.get("epoch"), int):
                return int(node["epoch"])
    return None


def resolve_dev_dirs(path_str: str) -> list[Path]:
    """Accept either a single dev_<epoch> directory or a parent containing dev_* subdirs."""
    root = Path(path_str)
    _assert_dev_only(root)
    if not root.exists():
        raise FileNotFoundError(f"Archive directory not found: {root}")
    if (root / "scores.npz").is_file() and (root / "meta.json").is_file():
        return [root]

    found: list[tuple[int, str, Path]] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        _assert_dev_only(child)
        if not (child / "scores.npz").is_file() or not (child / "meta.json").is_file():
            continue
        m = re.fullmatch(r"dev_(\d+)", child.name)
        if m:
            found.append((int(m.group(1)), child.name, child))
    if not found:
        raise ValueError(f"No dev archive (scores.npz + meta.json) found at or under {root}")
    found.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in found]


def _extract_isolated(report: dict[str, Any] | None) -> dict[str, Any]:
    """Extract aux-head and deployed wake-head isolated accuracy separately when available."""
    base: dict[str, Any] = {
        "denominator": DENOM,
        "aux_head_top1": None,
        "wake_head_ge_0": None,
        "wake_head_ge_cutoff": None,
        "wake_head_p10_p50_p90": None,
        "source_schema": "missing",
    }
    if not report or "isolated" not in report or report["isolated"] is None:
        return base
    iso = report["isolated"]
    if isinstance(iso, (int, float)) and not isinstance(iso, bool):
        base["aux_head_top1"] = int(iso)
        base["source_schema"] = "p17_int_aux_only"
        return base
    if isinstance(iso, dict):
        base["aux_head_top1"] = int(iso["isolated_aux_top1"]) if iso.get("isolated_aux_top1") is not None else None
        base["wake_head_ge_0"] = (
            int(iso["isolated_wake_ge_0"]) if iso.get("isolated_wake_ge_0") is not None else None
        )
        base["wake_head_ge_cutoff"] = (
            int(iso["isolated_wake_ge_cutoff"]) if iso.get("isolated_wake_ge_cutoff") is not None else None
        )
        if iso.get("isolated_wake_p10_p50_p90") is not None:
            base["wake_head_p10_p50_p90"] = [float(v) for v in iso["isolated_wake_p10_p50_p90"]]
        base["source_schema"] = "p18_dict_both_heads"
        return base
    base["source_schema"] = f"unknown:{type(iso).__name__}"
    return base


def _load_archive(folder: Path, label_prefix: str) -> dict[str, Any]:
    """Load dev archive strictly from scores.npz, meta.json, and optional report.json / curve.json."""
    _assert_dev_only(folder)
    scores_path = folder / "scores.npz"
    meta_path = folder / "meta.json"
    report_path = folder / "report.json"
    curve_path = folder / "curve.json"

    meta = json.loads(meta_path.read_text())
    report = json.loads(report_path.read_text()) if report_path.is_file() else None
    saved_curve = json.loads(curve_path.read_text()) if curve_path.is_file() else None

    with np.load(scores_path) as data:
        missing = [f"{c}_{k}" for c in CORE_STREAMS for k in ("z", "live") if f"{c}_{k}" not in data.files]
        for k in ("probe_z", "probe_live"):
            if k not in data.files:
                missing.append(k)
        if missing:
            raise ValueError(f"{scores_path} missing required keys: {missing}")

        streams: dict[str, dict[str, Any]] = {}
        present_streams = list(CORE_STREAMS)
        for c in REMOVED_STREAMS:
            if f"{c}_z" in data.files and f"{c}_live" in data.files and c in meta.get("rows", {}):
                present_streams.append(c)

        for c in present_streams:
            z = np.asarray(data[f"{c}_z"], dtype=np.float32)
            live = np.asarray(data[f"{c}_live"], dtype=bool)
            if not np.isfinite(z).all():
                raise ValueError(f"Non-finite scores in {scores_path}:{c}_z")
            active_cont = np.ones(len(z), dtype=bool)
            active_fixed = np.ascontiguousarray(live[63::8])
            if len(active_fixed) != len(z):
                raise ValueError(
                    f"Length mismatch in {folder}:{c}: z={len(z)} vs live[63::8]={len(active_fixed)}"
                )
            rows = meta["rows"][c]
            target_rows = [r for r in rows if r.get("target")] if not c.endswith("_removed") else []
            ends = [int(r["end"]) for r in target_rows]
            if c in TARGET_CONDS and len(ends) != DENOM:
                raise ValueError(f"Expected {DENOM} targets in {folder}:{c}, got {len(ends)}")
            if c in NEG and len(ends) != 0:
                raise ValueError(f"Expected 0 targets in negative stream {folder}:{c}, got {len(ends)}")
            streams[c] = {
                "z": z,
                "active": (active_cont, active_fixed),
                "rows": rows,
                "target_rows": target_rows,
                "ends": ends,
            }

        probe_z = np.asarray(data["probe_z"], dtype=np.float32)
        probe_live = np.asarray(data["probe_live"], dtype=bool)
        if not np.isfinite(probe_z).all() or probe_z.shape != probe_live.shape:
            raise ValueError(f"Invalid probe arrays in {scores_path}")

    pmeta = meta["probes"]
    if len(pmeta) != len(probe_z):
        raise ValueError(f"Probe meta/array mismatch in {folder}: {len(pmeta)} vs {len(probe_z)}")

    epoch = _parse_epoch(folder, report, saved_curve)
    if label_prefix.endswith(f"_e{epoch}") or (epoch is not None and folder.name == f"dev_{epoch}" and re.search(rf"e{epoch}$", label_prefix)):
        label = label_prefix
    elif epoch is not None and folder.name == f"dev_{epoch}":
        label = f"{label_prefix}_e{epoch}"
    else:
        label = label_prefix

    has_removed = all(c in streams for c in REMOVED_STREAMS)
    schema = "p18_dict" if isinstance((report or {}).get("isolated"), dict) else ("p17_13stream" if has_removed else "p17_10stream")

    return {
        "label": label,
        "path": str(folder.resolve()),
        "epoch": epoch,
        "schema": schema,
        "stream_count": len(present_streams),
        "has_removed_streams": has_removed,
        "streams": streams,
        "probes": (probe_z, probe_live, pmeta),
        "report": report,
        "saved_curve": saved_curve,
    }


def _recompute_curve(archive: dict[str, Any]) -> tuple[list[dict[str, Any]], list[tuple[str, str, bool]], list[np.ndarray]]:
    """Recompute exact p17 threshold sweep from scores.npz + meta.json."""
    streams = archive["streams"]
    probe_z, probe_live, pmeta = archive["probes"]
    keys = [
        (i, (r["path"], r["context"], r["meta"]["remaining"] > 0))
        for i, r in enumerate(pmeta)
        if r["kind"] == "cut" and r["context"] != "legacy"
    ]
    indices, items = zip(*keys, strict=True)
    idx_list = list(indices)
    peaks = [probe_z[idx_list].max(1), np.where(probe_live, probe_z, -np.inf)[idx_list].max(1)]

    lo, hi, step = P17_CFG["grid"]
    epoch = archive["epoch"] if archive["epoch"] is not None else 0
    curve: list[dict[str, Any]] = []
    for threshold in np.arange(lo, hi + 2 * step, step):
        h = float(threshold) if threshold <= hi else math.inf
        modes = []
        for g in (0, 1):
            hits, fa = [], []
            extra = 0
            for c in PRIMARY + NEG:
                v = streams[c]
                ticks = emit(v["z"], v["active"][g], h)
                if c in PRIMARY:
                    count = len(match14(v["ends"], (FIRST + STEP * ticks).tolist()))
                    hits.append(count)
                    extra += len(ticks) - count
                else:
                    fa.append(len(ticks))
            modes.append(
                {
                    "hits": hits,
                    "fa": fa,
                    "extra": extra,
                    "cuts": cut_counts(items, peaks[g], h),
                }
            )
        curve.append(candidate(modes, epoch, h if math.isfinite(h) else None))
    return curve, list(items), peaks


def _verify_saved_curve(recomputed: list[dict[str, Any]], saved: list[dict[str, Any]] | None) -> dict[str, Any]:
    if saved is None:
        return {"present": False, "exact_match": None, "mismatches": None}
    if len(recomputed) != len(saved):
        return {"present": True, "exact_match": False, "mismatches": -1, "len_recomputed": len(recomputed), "len_saved": len(saved)}
    mismatches = 0
    first_diff = None
    for a, b in zip(recomputed, saved, strict=True):
        same_cut = a["cutoff"] == b["cutoff"]
        same_pass = bool(a["pass"]) == bool(b["pass"])
        same_modes = a["modes"] == b["modes"]
        if not (same_cut and same_pass and same_modes):
            mismatches += 1
            if first_diff is None:
                first_diff = {"cutoff_recomputed": a["cutoff"], "cutoff_saved": b["cutoff"], "recomputed": a["modes"], "saved": b["modes"]}
    return {"present": True, "exact_match": mismatches == 0, "mismatches": mismatches, "first_diff": first_diff}


def _decode_stream(stream: dict[str, Any], g: int, cutoff: float) -> tuple[list[int], dict[str, Any]]:
    """Run stateful Decoder and cross-check against numba emit()."""
    active = stream["active"][g]
    z = stream["z"]
    dec = Decoder(cutoff)
    for i in np.flatnonzero(active):
        dec.observe(int(i), float(z[i]))
    fast = emit(z, active, cutoff).tolist()
    if dec.wakes != fast:
        raise RuntimeError(f"Decoder vs emit mismatch at cutoff={cutoff}")
    times = [FIRST + STEP * i for i in dec.wakes]
    return times, matches(stream["ends"], times)


def _latency_stats(delays_samples: list[int]) -> dict[str, Any]:
    if not delays_samples:
        return {
            "count": 0,
            "min_ms": None,
            "p10_ms": None,
            "p25_ms": None,
            "p50_ms": None,
            "p75_ms": None,
            "p90_ms": None,
            "max_ms": None,
            "mean_ms": None,
            "early_lt_0ms": 0,
            "ontime_ge_0ms": 0,
        }
    ms = np.asarray(delays_samples, dtype=np.float64) / SAMPLE_RATE_KHZ
    return {
        "count": len(ms),
        "min_ms": float(ms.min()),
        "p10_ms": float(np.percentile(ms, 10)),
        "p25_ms": float(np.percentile(ms, 25)),
        "p50_ms": float(np.percentile(ms, 50)),
        "p75_ms": float(np.percentile(ms, 75)),
        "p90_ms": float(np.percentile(ms, 90)),
        "max_ms": float(ms.max()),
        "mean_ms": float(ms.mean()),
        "early_lt_0ms": int((ms < 0.0).sum()),
        "ontime_ge_0ms": int((ms >= 0.0).sum()),
    }


def _duration_bin(dur_ms: float) -> str:
    for name, lo, hi in DURATION_BINS:
        if lo <= dur_ms < hi:
            return name
    return ">=800"


def _breakdown_for_cond(target_rows: list[dict[str, Any]], m: dict[str, Any]) -> dict[str, Any]:
    hit_ids = set(m["ids"].keys())
    by_dur: dict[str, dict[str, Any]] = {name: {"hits": 0, "total": 0} for name, _, _ in DURATION_BINS}
    by_scene: dict[str, dict[str, Any]] = defaultdict(lambda: {"hits": 0, "total": 0})
    by_speaker: dict[str, dict[str, Any]] = defaultdict(lambda: {"hits": 0, "total": 0})

    for i, r in enumerate(target_rows):
        hit = int(i in hit_ids)
        dur_ms = (int(r["end"]) - int(r["onset"])) / SAMPLE_RATE_KHZ
        b = _duration_bin(dur_ms)
        by_dur[b]["hits"] += hit
        by_dur[b]["total"] += 1

        sc = str(r.get("scene", "unknown"))
        by_scene[sc]["hits"] += hit
        by_scene[sc]["total"] += 1

        sp = str(r["path"]).split("/")[1].split("_")[0]
        by_speaker[sp]["hits"] += hit
        by_speaker[sp]["total"] += 1

    def finalize(d: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        out = {}
        for k, v in d.items():
            tot = v["total"]
            out[k] = {
                "hits": v["hits"],
                "total": tot,
                "recall": (v["hits"] / tot) if tot else None,
            }
        return out

    dur_fin = finalize(by_dur)
    scene_fin = finalize(dict(sorted(by_scene.items())))
    spk_fin = finalize(dict(sorted(by_speaker.items())))
    missed_speakers = {k: v for k, v in spk_fin.items() if v["hits"] < v["total"]}

    return {
        "hits": int(m["hits"]),
        "total": len(target_rows),
        "recall": float(m["hits"]) / len(target_rows),
        "strict_hits_ge_0ms": int(m["strict_hits"]),
        "duplicates": len(m["duplicates"]),
        "premature": len(m["premature"]),
        "extras": len(m["extras"]),
        "by_duration": dur_fin,
        "short_lt_350ms": dur_fin["<350"],
        "long_ge_800ms": dur_fin[">=800"],
        "by_scene": scene_fin,
        "by_speaker": spk_fin,
        "missed_speakers": missed_speakers,
        "latency_ms": _latency_stats(m["delays"]),
    }


def _evaluate_operating_point(
    archive: dict[str, Any],
    point: dict[str, Any] | None,
    items: list[tuple[str, str, bool]],
    peaks: list[np.ndarray],
) -> dict[str, Any] | None:
    if point is None or point["cutoff"] is None:
        return None
    cutoff = float(point["cutoff"])
    streams = archive["streams"]
    probe_z, probe_live, pmeta = archive["probes"]

    modes_out: dict[str, Any] = {}
    for g, mode in enumerate(MODES):
        recalls: dict[str, int] = {}
        recall_rates: dict[str, float] = {}
        breakdowns: dict[str, Any] = {}
        extras_primary = 0
        for c in TARGET_CONDS:
            _, m = _decode_stream(streams[c], g, cutoff)
            recalls[c] = int(m["hits"])
            recall_rates[c] = float(m["hits"]) / DENOM
            breakdowns[c] = _breakdown_for_cond(streams[c]["target_rows"], m)
            if c in PRIMARY:
                extras_primary += len(m["extras"])

        fa_by_profile: dict[str, int] = {}
        for c in NEG:
            times, _ = _decode_stream(streams[c], g, cutoff)
            fa_by_profile[c] = len(times)

        removed_fa: dict[str, int] = {}
        for c in REMOVED_STREAMS:
            if c in streams:
                times, _ = _decode_stream(streams[c], g, cutoff)
                removed_fa[c] = len(times)

        ab103, co103, ab102, co102 = cut_counts(items, peaks[g], cutoff)
        tier_pz = probe_z if g == 0 else np.where(probe_live, probe_z, -np.inf)
        tiers = supplementary_tiers((tier_pz, probe_live, pmeta), cutoff)

        modes_out[mode] = {
            "hits_by_noise": recalls,
            "recall_by_noise": recall_rates,
            "min_primary_hits": min(recalls[c] for c in PRIMARY),
            "sum_primary_hits": sum(recalls[c] for c in PRIMARY),
            "extra_primary": extras_primary,
            "fa_by_profile": fa_by_profile,
            "worst_fa": max(fa_by_profile.values()),
            "removed_fa": removed_fa if removed_fa else None,
            "frozen_p14_cuts": {
                "aborted_103": int(ab103),
                "continued_103": int(co103),
                "aborted_102": int(ab102),
                "continued_102": int(co102),
            },
            "supplementary_tiers": tiers,
            "breakdowns": breakdowns,
        }

    # Verify agreement with curve row
    for g, mode in enumerate(MODES):
        c_row = point["modes"][g]
        m_row = modes_out[mode]
        if [m_row["hits_by_noise"][c] for c in PRIMARY] != c_row["hits"]:
            raise RuntimeError(f"Hits mismatch between Decoder and curve for {archive['label']} {mode} @ {cutoff}")
        if [m_row["fa_by_profile"][c] for c in NEG] != c_row["fa"]:
            raise RuntimeError(f"FA mismatch between Decoder and curve for {archive['label']} {mode} @ {cutoff}")

    gated_loss = max(
        modes_out["continuous"]["hits_by_noise"][c] - modes_out["fixed"]["hits_by_noise"][c]
        for c in PRIMARY
    )

    return {
        "cutoff": cutoff,
        "frozen_pass": bool(point["pass"]),
        "rank": point["rank"],
        "max_gated_loss_primary_words": int(gated_loss),
        "max_gated_loss_primary_pp": float(gated_loss) * 100.0 / DENOM,
        "modes": modes_out,
    }


def _select_at_fa_limit(curve: list[dict[str, Any]], limit: int) -> dict[str, Any] | None:
    """Single joint cutoff across continuous and fixed with worst FA/h <= limit."""
    rows = [
        r
        for r in curve
        if r["cutoff"] is not None and max(max(m["fa"]) for m in r["modes"]) <= limit
    ]
    if not rows:
        return None
    return max(rows, key=lambda r: (r["rank"][0], r["rank"][1], r["rank"][2], r["rank"][3]))


def _pareto_points(curve: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pts = []
    for r in curve:
        if r["cutoff"] is None:
            continue
        cont, fix = r["modes"][0], r["modes"][1]
        pts.append(
            {
                "cutoff": float(r["cutoff"]),
                "cont_min_hits": min(cont["hits"]),
                "fixed_min_hits": min(fix["hits"]),
                "joint_min_hits": min(min(cont["hits"]), min(fix["hits"])),
                "cont_worst_fa": max(cont["fa"]),
                "fixed_worst_fa": max(fix["fa"]),
                "joint_worst_fa": max(max(cont["fa"]), max(fix["fa"])),
                "cont_cuts_103": cont["cuts"][:2],
                "fixed_cuts_103": fix["cuts"][:2],
                "max_cut_103": max(cont["cuts"][0], cont["cuts"][1], fix["cuts"][0], fix["cuts"][1]),
                "pass": bool(r["pass"]),
            }
        )
    return pts


def _analyze_archive(archive: dict[str, Any]) -> dict[str, Any]:
    curve, items, peaks = _recompute_curve(archive)
    curve_check = _verify_saved_curve(curve, archive["saved_curve"])
    op_points: dict[str, Any] = {}
    for lim in FA_LIMITS:
        pick = _select_at_fa_limit(curve, lim)
        op_points[f"fa_le_{lim}"] = _evaluate_operating_point(archive, pick, items, peaks)

    all_z = [archive["streams"][c]["z"] for c in CORE_STREAMS]
    score_range = [min(float(z.min()) for z in all_z), max(float(z.max()) for z in all_z)]
    probe_range = [float(archive["probes"][0].min()), float(archive["probes"][0].max())]
    lo, hi, _ = P17_CFG["grid"]

    return {
        "label": archive["label"],
        "path": archive["path"],
        "epoch": archive["epoch"],
        "schema": archive["schema"],
        "stream_count": archive["stream_count"],
        "has_removed_streams": archive["has_removed_streams"],
        "denominator": DENOM,
        "score_range_core": score_range,
        "probe_range": probe_range,
        "saturated_core": bool(score_range[0] < lo or score_range[1] > hi),
        "isolated": _extract_isolated(archive["report"]),
        "curve_verification": curve_check,
        "operating_points": op_points,
        "pareto": _pareto_points(curve),
    }


def _make_plot(results: list[dict[str, Any]], out_path: Path) -> None:
    """Save 2x3 Pareto + bar comparison plot."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10.5))
    fig.suptitle(
        "Phase 1.7 / 1.7b / 1.8 Dev Comparison (Frozen p14 Matching & Cuts, n=103)",
        fontsize=14,
        fontweight="bold",
    )
    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    colors = {r["label"]: palette[i % len(palette)] for i, r in enumerate(results)}

    # (0,0) Pareto: Recall vs Joint Worst FA/h (continuous & fixed)
    ax = axes[0, 0]
    for r in results:
        pts = r["pareto"]
        x = [p["joint_worst_fa"] for p in pts]
        y = [p["joint_min_hits"] for p in pts]
        ax.plot(x, y, "-o", markersize=2.5, linewidth=1.6, label=r["label"], color=colors[r["label"]])
    for lim in FA_LIMITS:
        ax.axvline(lim, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.set_xscale("symlog", linthresh=1.0)
    ax.set_xlim(-0.2, 200)
    ax.set_ylim(0, 106)
    ax.set_xlabel("Joint Worst FA/h across {silence, W0..W3}, cont & fixed (symlog)")
    ax.set_ylabel("Min Recall / 103 (clean/+20/+10, cont & fixed)")
    ax.set_title("Pareto: Complete-Word Recall vs FA/h")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")

    # (0,1) Pareto: Recall vs Max Frozen p14 Cut (103)
    ax = axes[0, 1]
    for r in results:
        pts = r["pareto"]
        x = [p["max_cut_103"] for p in pts]
        y = [p["joint_min_hits"] for p in pts]
        ax.plot(x, y, "-o", markersize=2.5, linewidth=1.6, label=r["label"], color=colors[r["label"]])
    ax.axvline(1, color="crimson", linestyle="--", linewidth=1.0, label="Frozen cut limit (<=1)")
    ax.axhline(98, color="darkgreen", linestyle=":", linewidth=1.0, label="Frozen recall bar (>=98)")
    ax.set_xlim(-1, 105)
    ax.set_ylim(0, 106)
    ax.set_xlabel("Max p14 Cut Count / 103 (Aborted or Continued)")
    ax.set_ylabel("Min Recall / 103 (clean/+20/+10, cont & fixed)")
    ax.set_title("Pareto: Recall vs Frozen p14 Cuts")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")

    # (0,2) Bar: Complete-word recall by noise level at FA/h <= 1
    ax = axes[0, 2]
    x_pos = np.arange(len(TARGET_CONDS))
    n = len(results)
    w = min(0.8 / max(1, n), 0.28)
    for i, r in enumerate(results):
        op = r["operating_points"]["fa_le_1"]
        vals_c = [op["modes"]["continuous"]["hits_by_noise"][c] if op else 0 for c in TARGET_CONDS]
        vals_f = [op["modes"]["fixed"]["hits_by_noise"][c] if op else 0 for c in TARGET_CONDS]
        offset = (i - (n - 1) / 2.0) * w
        bars = ax.bar(x_pos + offset, vals_c, width=w * 0.92, color=colors[r["label"]], alpha=0.9, label=f"{r['label']} (cont)")
        ax.scatter(x_pos + offset, vals_f, marker="_", s=120, linewidths=2.0, color="black", zorder=4)
        for b, vc in zip(bars, vals_c, strict=True):
            ax.text(b.get_x() + b.get_width() / 2, vc + 1.2, str(vc), ha="center", va="bottom", fontsize=7)
    ax.axhline(98, color="darkgreen", linestyle=":", linewidth=1.0)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["clean", "+20 dB", "+10 dB", "0 dB", "-5 dB"])
    ax.set_ylim(0, 112)
    ax.set_ylabel("Hits / 103 (bar=cont, tick=G4b_fixed)")
    ax.set_title("Recall by Noise Level @ FA/h <= 1")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=7, loc="upper right")

    # (1,0) Bar: Duration bin recall (avg across clean/+20/+10, continuous) @ FA/h <= 1
    ax = axes[1, 0]
    bin_names = [b[0] for b in DURATION_BINS]
    x_pos = np.arange(len(bin_names))
    for i, r in enumerate(results):
        op = r["operating_points"]["fa_le_1"]
        vals = []
        for bn in bin_names:
            if not op:
                vals.append(0.0)
            else:
                bds = [op["modes"]["continuous"]["breakdowns"][c]["by_duration"][bn] for c in PRIMARY]
                tot = sum(b["total"] for b in bds)
                hits = sum(b["hits"] for b in bds)
                vals.append(100.0 * hits / tot if tot else 0.0)
        offset = (i - (n - 1) / 2.0) * w
        bars = ax.bar(x_pos + offset, vals, width=w * 0.92, color=colors[r["label"]], alpha=0.9, label=r["label"])
        for b, v in zip(bars, vals, strict=True):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7)
    ax.axvspan(-0.5, 0.5, color="gold", alpha=0.12)
    ax.axvspan(2.5, 3.5, color="coral", alpha=0.12)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["<350 ms\n(short, n=10)", "350-650 ms\n(n=67)", "650-800 ms\n(n=14)", ">=800 ms\n(long, n=12)"])
    ax.set_ylim(0, 114)
    ax.set_ylabel("Mean Recall % across clean/+20/+10 (cont)")
    ax.set_title("Recall by Word Duration @ FA/h <= 1")
    ax.grid(True, axis="y", alpha=0.25)

    # (1,1) Bar: Scene type recall (avg across clean/+20/+10, continuous) @ FA/h <= 1
    ax = axes[1, 1]
    all_scenes = sorted(
        {
            sc
            for r in results
            if r["operating_points"]["fa_le_1"]
            for c in PRIMARY
            for sc in r["operating_points"]["fa_le_1"]["modes"]["continuous"]["breakdowns"][c]["by_scene"]
        }
    )
    x_pos = np.arange(len(all_scenes))
    for i, r in enumerate(results):
        op = r["operating_points"]["fa_le_1"]
        vals = []
        for sc in all_scenes:
            if not op:
                vals.append(0.0)
            else:
                bds = [op["modes"]["continuous"]["breakdowns"][c]["by_scene"].get(sc, {"hits": 0, "total": 0}) for c in PRIMARY]
                tot = sum(b["total"] for b in bds)
                hits = sum(b["hits"] for b in bds)
                vals.append(100.0 * hits / tot if tot else 0.0)
        offset = (i - (n - 1) / 2.0) * w
        ax.bar(x_pos + offset, vals, width=w * 0.92, color=colors[r["label"]], alpha=0.9, label=r["label"])
    ax.set_xticks(x_pos)
    ax.set_xticklabels(all_scenes, rotation=25, ha="right", fontsize=8)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Mean Recall % across clean/+20/+10 (cont)")
    ax.set_title("Recall by Scene Type @ FA/h <= 1")
    ax.grid(True, axis="y", alpha=0.25)

    # (1,2) Bar: Cuts (aborted/continued / 103) + Isolated (aux vs wake) @ FA/h <= 1
    ax = axes[1, 2]
    cats = ["Aborted\ncut/103", "Continued\ncut/103", "Iso aux\ntop-1/103", "Iso wake\n>=0/103"]
    x_pos = np.arange(len(cats))
    for i, r in enumerate(results):
        op = r["operating_points"]["fa_le_1"]
        iso = r["isolated"]
        vals = [
            op["modes"]["continuous"]["frozen_p14_cuts"]["aborted_103"] if op else 0,
            op["modes"]["continuous"]["frozen_p14_cuts"]["continued_103"] if op else 0,
            iso["aux_head_top1"] if iso["aux_head_top1"] is not None else 0,
            iso["wake_head_ge_0"] if iso["wake_head_ge_0"] is not None else 0,
        ]
        avail = [
            op is not None,
            op is not None,
            iso["aux_head_top1"] is not None,
            iso["wake_head_ge_0"] is not None,
        ]
        offset = (i - (n - 1) / 2.0) * w
        bars = ax.bar(x_pos + offset, vals, width=w * 0.92, color=colors[r["label"]], alpha=0.9, label=r["label"])
        for b, v, ok in zip(bars, vals, avail, strict=True):
            txt = str(v) if ok else "n/a"
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, txt, ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(cats, fontsize=8)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Count / 103 (continuous cuts)")
    ax.set_title("Frozen p14 Cuts & Isolated Heads @ FA/h <= 1")
    ax.grid(True, axis="y", alpha=0.25)

    plt.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _print_summary(results: list[dict[str, Any]]) -> None:
    print("=== P18 Stage-1 Comparison (identical p17 match14 & frozen p14 cuts, n=103) ===")
    for r in results:
        iso = r["isolated"]
        cv = r["curve_verification"]
        print(
            f"\n[{r['label']}] schema={r['schema']} streams={r['stream_count']} "
            f"curve_match={cv['exact_match']} range={tuple(round(v, 2) for v in r['score_range_core'])}"
        )
        print(
            f"  Isolated (/103): aux_top1={iso['aux_head_top1']} "
            f"wake>=0={iso['wake_head_ge_0']} wake>=c={iso['wake_head_ge_cutoff']} "
            f"({iso['source_schema']})"
        )
        for lim in FA_LIMITS:
            op = r["operating_points"][f"fa_le_{lim}"]
            if not op:
                print(f"  FA/h<={lim:<2}: no finite threshold")
                continue
            mc = op["modes"]["continuous"]
            mf = op["modes"]["fixed"]
            hc = "/".join(str(mc["hits_by_noise"][c]) for c in TARGET_CONDS)
            hf = "/".join(str(mf["hits_by_noise"][c]) for c in TARGET_CONDS)
            cc = mc["frozen_p14_cuts"]
            cf = mf["frozen_p14_cuts"]
            print(
                f"  FA/h<={lim:<2} @ c={op['cutoff']:>6.3f} | "
                f"cont hits(c/20/10/0/-5)={hc:<17} FA={mc['worst_fa']:<2} "
                f"cuts103={cc['aborted_103']}/{cc['continued_103']} | "
                f"fix hits={hf:<17} FA={mf['worst_fa']:<2} "
                f"cuts103={cf['aborted_103']}/{cf['continued_103']}"
            )
        op1 = r["operating_points"]["fa_le_1"]
        if op1:
            print("  Breakdown @ FA/h<=1 (continuous, clean / +20 / +10):")
            for c in PRIMARY:
                bd = op1["modes"]["continuous"]["breakdowns"][c]
                s, lg, lat = bd["short_lt_350ms"], bd["long_ge_800ms"], bd["latency_ms"]
                durs = " ".join(
                    f"{bn}={bd['by_duration'][bn]['hits']}/{bd['by_duration'][bn]['total']}"
                    for bn, _, _ in DURATION_BINS
                )
                print(
                    f"    {c:>5}: {durs} | SHORT(<350)={s['hits']}/{s['total']} "
                    f"LONG(>=800)={lg['hits']}/{lg['total']} | "
                    f"lat_p50={lat['p50_ms']:.0f}ms p90={lat['p90_ms']:.0f}ms"
                    if lat["p50_ms"] is not None
                    else f"    {c:>5}: {durs} | SHORT(<350)={s['hits']}/{s['total']} LONG(>=800)={lg['hits']}/{lg['total']} | lat=n/a"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare p17, p17b exp18, and optional p18 dev archives (CPU-only).")
    parser.add_argument("--p17-dir", required=True, help="Path to p17 baseline dev archive (or parent with dev_*).")
    parser.add_argument("--exp18-dir", required=True, help="Path to p17b exp18 dev archive (or parent with dev_*).")
    parser.add_argument("--p18-dir", default=None, help="Optional path to p18 archive dir containing dev_20/dev_40/dev_60.")
    parser.add_argument("--out-dir", required=True, help="Output directory for JSON and PNG comparison artifacts.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    groups: list[tuple[str, list[Path]]] = [
        ("p17_base", resolve_dev_dirs(args.p17_dir)),
        ("p17b_exp18", resolve_dev_dirs(args.exp18_dir)),
    ]
    if args.p18_dir:
        groups.append(("p18", resolve_dev_dirs(args.p18_dir)))

    results = []
    for prefix, dirs in groups:
        for d in dirs:
            arch = _load_archive(d, prefix)
            results.append(_analyze_archive(arch))

    p18_entries = [r for r in results if r["label"].startswith("p18")]
    best_p18 = None
    if p18_entries:
        ranked = [r for r in p18_entries if r["operating_points"]["fa_le_1"] is not None]
        if ranked:
            best_p18 = max(
                ranked,
                key=lambda r: tuple(r["operating_points"]["fa_le_1"]["rank"][:4]),
            )["label"]

    payload = {
        "protocol": {
            "matching": "sentinel.p17.evaluate / sentinel.p14.core.match14 ([-128, +512] ms)",
            "decoder": "sentinel.p17.decode.Decoder verified against sentinel.p17.evaluate.emit",
            "cuts": "frozen p14 cut_counts (103 all, 102 nonempty) + supplementary_tiers (diagnostic only)",
            "fa_limits": list(FA_LIMITS),
            "fa_selection_rule": "single joint cutoff across continuous and G4b_fixed with max(FA/h)<=limit",
            "primary_conditions": list(PRIMARY),
            "stress_conditions": list(STRESS),
            "negative_profiles": list(NEG),
            "denominator": DENOM,
        },
        "inputs": {
            "p17_dir": str(Path(args.p17_dir).resolve()),
            "exp18_dir": str(Path(args.exp18_dir).resolve()),
            "p18_dir": str(Path(args.p18_dir).resolve()) if args.p18_dir else None,
        },
        "best_p18_at_fa_le_1": best_p18,
        "runs": results,
    }

    json_path = out_dir / "p18_stage1_compare.json"
    png_path = out_dir / "p18_stage1_compare.png"
    json_path.write_text(json.dumps(payload, indent=2, allow_nan=False))
    _make_plot(results, png_path)
    _print_summary(results)
    print(f"\nSaved JSON: {json_path}")
    print(f"Saved PNG:  {png_path}")


if __name__ == "__main__":
    main()
