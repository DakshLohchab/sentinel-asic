"""Recompute the scheduled development decision from scores before exporting weights."""

import csv
import json
import math

import numpy as np
import torch

from sentinel.download import digest
from sentinel.p14.model import Front
from sentinel.p17.budget import estimate
from sentinel.p17.evaluate import MODES, NEG, PRIMARY, details, grid, schedule, select
from sentinel.p17.model import Wake
from sentinel.p17.scenes import CFG
from sentinel.p17.train import signature

from .diagnostics import flush, same
from .recovery import MANIFESTS, PIN, compatible, read, require

CONDITIONS = PRIMARY + NEG + ("0", "-5") + tuple(c + "_removed" for c in PRIMARY)


def plain(value):
    return json.loads(json.dumps(value, allow_nan=False, default=lambda x: x.item()))


def locate(inputs):
    require(signature() == PIN and len(inputs) == 1, "Expected one consolidated fit")
    base = inputs[0]
    p = read(base / "preflight.json")
    require(
        p["signature"] == PIN and p["manifests"] == MANIFESTS,
        "Incompatible training data or model",
    )
    history = read(base / "history.json")
    require(
        len(history) == CFG["epochs"]
        and all(
            h["epoch"] == i
            and h["updates"] == i * CFG["steps"]
            and math.isfinite(h["loss"])
            for i, h in enumerate(history, 1)
        ),
        "Incomplete fit",
    )
    return {e: base / f"dev_{e}" for e in CFG["review"]}, read(base / "decision.json")


def stream_inputs(folder, cost):
    meta = read(folder / "meta.json")
    streams = {}
    with np.load(folder / "scores.npz", allow_pickle=False) as data:
        for c in CONDITIONS:
            z, live = data[c + "_z"], data[c + "_live"]
            require(
                live.dtype == np.bool_
                and live.shape == ((60 if c in NEG else 9) * 3750,),
                f"{c} gate duration",
            )
            require(
                z.shape == live[63::8].shape and np.isfinite(z).all(),
                f"{c} invalid scores",
            )
            rows = meta["rows"][c]
            ends = (
                []
                if c.endswith("_removed")
                else [r["end"] for r in rows if r["target"]]
            )
            require(
                len(ends) == (103 if c in PRIMARY + ("0", "-5") else 0),
                f"{c} endpoint count",
            )
            streams[c] = {
                "z": z,
                "rows": rows,
                "ends": ends,
                "schedules": [schedule(live, g, cost) for g in (False, True)],
            }
        z, m, probes = data["probe_z"], data["probe_live"], meta["probes"]
        require(
            z.shape == m.shape == (721, 16)
            and len(probes) == 721
            and m.dtype == np.bool_
            and np.isfinite(z).all(),
            "Control shape or values",
        )
    return streams, (z, m, probes)


def replay_epoch(epoch, folder, cost):
    print(f"Replaying development epoch {epoch}", flush=True)
    streams, probes = stream_inputs(folder, cost)
    curve = grid(streams, probes, epoch)
    require(
        len(curve) == 226 and plain(curve) == read(folder / "curve.json"),
        f"Threshold sweep mismatch at {epoch}",
    )
    pick = max(curve, key=lambda row: (row["pass"], row["rank"]))
    report = read(folder / "report.json")
    require(
        report["point"] == plain(pick)
        and report["diagnostic_only"] == (not pick["pass"]),
        f"Operating point mismatch at {epoch}",
    )
    h = pick["cutoff"] if pick["cutoff"] is not None else np.inf
    rows = []
    for c, v in streams.items():
        for i, mode in enumerate(MODES):
            d = details(v, i, h)
            ref = report["results"][c][mode]
            for key in ("wakes", "interrupts", "work"):
                require(
                    plain(d[key]) == ref[key], f"{epoch} {c} {mode} mismatch in {key}"
                )
            for clock in ("raw", "timed"):
                for key in (
                    "hits",
                    "strict_hits",
                    "extras",
                    "delays",
                    "duplicates",
                    "premature",
                ):
                    require(
                        plain(d[clock][key]) == ref[clock][key],
                        f"{epoch} {c} {mode} mismatch in {clock} {key}",
                    )
            raw, timed = d["raw"], d["timed"]
            rows.append(
                {
                    "epoch": epoch,
                    "development_pass": pick["pass"],
                    "cutoff": pick["cutoff"]
                    if pick["cutoff"] is not None
                    else "reject all",
                    "condition": c,
                    "mode": mode,
                    "targets": len(v["ends"]),
                    "hits": raw["hits"],
                    "strict_hits": raw["strict_hits"],
                    "unmatched": len(raw["extras"]),
                    "premature": len(raw["premature"]),
                    "duplicates": len(raw["duplicates"]),
                    "timed_hits": timed["hits"],
                    "timed_strict_hits": timed["strict_hits"],
                    "timed_unmatched": len(timed["extras"]),
                    "false_alarms_per_hour": len(d["wakes"]) if c in NEG else "",
                    "duty": d["work"]["duty"],
                    "cold": d["work"]["cold"],
                    "ticks": d["work"]["ticks"],
                }
            )
    return (
        pick,
        rows,
        {
            "isolated_from_saved_report": report["isolated"],
            "saturation_from_saved_report": report["saturation"],
        },
    )


def replay(inputs, dest):
    dirs, original = locate(inputs)
    cost = estimate(Wake())
    points, records, notes = [], [], {}
    for epoch, folder in dirs.items():
        point, rows, extra = replay_epoch(epoch, folder, cost)
        points.append(point)
        records.extend(rows)
        notes[epoch] = extra
    chosen = select(points)
    require(
        plain(chosen) == original, "Replayed decision disagrees with the saved decision"
    )
    outcome = "No point passed the frozen development criteria."
    if chosen["status"] == "development only":
        outcome = f"Development only. Epoch {chosen['epoch']} at cutoff {chosen['cutoff']}. Keep epoch_{chosen['epoch']:02d}.pt and its .sha256 file private."
    lines = [
        "# SENTINEL 1.7 · Development replay",
        "",
        outcome,
        "",
        "Each row uses its epoch’s original operating point. Failed rows are diagnostic only.",
        "",
        "| Epoch | Passed | Cutoff | Mode | Hits clean / +20 / +10 | FA/h silence / W0 / W1 / W2 / W3 | Cuts all A / C | Cuts nonempty A / C |",
        "|---|---|---|---|---|---|---|---|",
    ]

    def fmt(ns):
        return " / ".join(map(str, ns))

    for p in points:
        for name, m in zip(MODES, p["modes"], strict=True):
            threshold = p["cutoff"] if p["cutoff"] is not None else "reject all"
            lines.append(
                f"| {p['epoch']} | {'yes' if p['pass'] else 'no'} | {threshold} | {name} | {fmt(m['hits'])} | {fmt(m['fa'])} | {fmt(m['cuts'][:2])} | {fmt(m['cuts'][2:])} |"
            )
    lines += [
        "",
        "Hits are out of 103 per primary condition. Each negative profile spans one hour. A counts aborted sources and C counts continued sources. The cohorts have 103 and 102 recordings.",
        "",
        "The CSV also includes strict matches, modeled interrupt timing, unmatched wakes, stress conditions and target-removed controls. The JSON carries forward the isolated and saturation diagnostics from the saved reports.",
        "",
        "All 678 threshold rows, per-condition decoder traces and the saved decision agree. This replay uses stored predictions. It cannot establish GPU parity, recheck the weights or confirm performance on independent data.",
    ]
    body = "\n".join(lines) + "\n"
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "summary.md").write_text(body)
    (dest / "summary.json").write_text(
        json.dumps(
            plain(
                {
                    "signature": PIN,
                    "decision": chosen,
                    "points": points,
                    "diagnostics": notes,
                }
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    with (dest / "conditions.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    return body


def export_candidate(roots, dest, decision):
    """Only a passing, replayed development decision can yield an inference file."""
    if decision["status"] == "failed":
        return None
    require(
        decision["status"] == "development only" and decision["pass"] is True,
        "No valid candidate",
    )
    epoch = decision["epoch"]
    filename = f"epoch_{epoch:02d}.pt"
    dirs, stored = locate(roots)
    require(stored == decision, "Inconsistent candidate decision")
    source = dirs[epoch].parent / filename
    source_hash = digest(source)
    require(
        source.with_suffix(".sha256").read_text().strip() == source_hash,
        "Checkpoint digest mismatch",
    )
    s = torch.load(source, map_location="cpu", weights_only=True)
    require(
        compatible(s["signature"], epoch)
        and s["updates"] == epoch * CFG["steps"]
        and s["history"] == read(source.parent / "history.json")[:epoch]
        and s["reviews"][-1] == {k: v for k, v in decision.items() if k != "status"},
        "Checkpoint history or development point mismatch",
    )
    original = Wake().eval()
    front = Front().eval()
    original.load_state_dict(s["net"], strict=True)
    front.load_state_dict(s["front"], strict=True)
    require(
        all(
            bool(torch.isfinite(x).all())
            for d in (s["net"], s["front"])
            for x in d.values()
        ),
        "Nonfinite checkpoint",
    )
    require(bool((front.std > 0).all()), "Invalid feature normalization")
    meta = {
        "checkpoint_signature": s["signature"],
        "signature": PIN,
        "keyword": "marvin",
        "gate": "G4b_fixed",
        "epoch": epoch,
        "cutoff": decision["cutoff"],
        "checkpoint_sha256": source_hash,
        "scope": "development only",
        "rate_hz": 16000,
        "first_sample": 16384,
        "step_samples": 2048,
    }
    # Keep the exact Wake graph and normalization, without AdamW, RNG or speaker state.
    temp = dest / "candidate.part"
    target = dest / "SENTINEL_1_7_development_candidate.pt"
    require(not temp.exists() and not target.exists(), "Existing candidate")
    try:
        torch.save(
            dict(meta, net=original.state_dict(), front=front.state_dict()), temp
        )
        restored = torch.load(temp, map_location="cpu", weights_only=True)
        other = Wake().eval()
        other_front = Front().eval()
        other.load_state_dict(restored["net"], strict=True)
        other_front.load_state_dict(restored["front"], strict=True)
        require(
            same(original.state_dict(), other.state_dict())
            and same(front.state_dict(), other_front.state_dict()),
            "Reload changed tensors",
        )
        with torch.inference_mode():
            # Synthetic deterministic waveform, no further evaluation dataset.
            x = (
                0.1
                * torch.sin(torch.arange(49152 - 1792, dtype=torch.float32) * 0.11)[
                    None
                ]
            )
            z = original(front(x)[:, None])
            replay_z = other(other_front(x)[:, None])
            require(
                torch.isfinite(z).all().item()
                and torch.equal(z, replay_z)
                and z.shape == (1, 17),
                "Reload changed logits",
            )
        temp.rename(target)
    finally:
        temp.unlink(missing_ok=True)
    sha = digest(target)
    target.with_suffix(".sha256").write_text(sha + "\n")
    info = dict(meta, file=target.name, sha256=sha, reload_exact=True)
    flush(dest / "candidate.json", info)
    return info


def finish(roots, EVALUATION):
    body = replay(roots, EVALUATION)
    decision = read(EVALUATION / "summary.json")["decision"]
    print(body)
    candidate = export_candidate(roots, EVALUATION, decision)
    if candidate is not None:
        print("Development candidate verified", candidate["file"], candidate["sha256"])
    else:
        print("No qualifying model. Diagnostics saved. No retraining.")
    return decision, candidate
