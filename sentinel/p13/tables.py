"""Rebuild tables without raw audio or fitting."""

import csv
import gzip
import json
from .data import OUT, CFG


def read(p):
    return json.loads(p.read_bytes())


def write(name, rows):
    with (OUT / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def generate():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gate = read(OUT / "gate.json")
    gates = []
    for workload, arms in gate.items():
        for name, v in arms.items():
            gates.append(
                dict(
                    workload=workload,
                    arm=name,
                    **{
                        k: v[k]
                        for k in [
                            "active",
                            "frames",
                            "duty",
                            "cold",
                            "ticks",
                            "fft",
                            "updates",
                            "edges",
                        ]
                    },
                )
            )
    write("gates", gates)
    rows = []
    policies = []
    for name in ["reference", "corrected"]:
        for word in CFG["words"]:
            folder = OUT / (name + "_" + word)
            if not (folder / "events.json").exists():
                continue
            trials = read(folder / "events.json")
            choice = read(folder / "choice.json")
            curve = json.loads(gzip.decompress((folder / "curve.json.gz").read_bytes()))
            assert choice == max(curve, key=lambda r: r["rank"])
            for r in curve:
                policies.append(
                    dict(
                        model=name,
                        word=word,
                        high=r["policy"]["high"],
                        medium=r["policy"].get("medium"),
                        low=r["policy"].get("low", -4),
                        worst_fah=max(r["rates"]),
                        min_recall=min(r["hits"]),
                        leader=int(r == choice),
                    )
                )
            for c, v in trials.items():
                meta = json.loads(
                    gzip.decompress((folder / (c + ".json.gz")).read_bytes())
                )["placements"]
                assert all(
                    p["target"] == p["path"].startswith(word + "/") for p in meta
                )
                if c in CFG["profiles"]:
                    assert not any(p["target"] for p in meta)
                for arm in ["continuous", "G0", "G3", "G4", "G4b", "G4b_fixed"]:
                    s = v[arm]
                    rows.append(
                        dict(
                            model=name,
                            word=word,
                            profile=c,
                            arm=arm,
                            hours=s["hours"],
                            placements=len(meta),
                            unique_paths=len({p["path"] for p in meta}),
                            hits=s["hits"],
                            total=s["total"],
                            recall=s["hits"] / s["total"] if s["total"] else None,
                            extras=s["extras"],
                            early=s["early"],
                            duplicate=s["duplicate"],
                            late=s["late"],
                            lost=len(s.get("lost", [])),
                            gained=len(s.get("gained", [])),
                            suppressed=len(s["suppressed"]),
                            median_ms=next(iter(s["delay_ms"]), None),
                            p95_ms=s["delay_ms"][-1] if s["delay_ms"] else None,
                            rate=s["rate"],
                            upper95=s["upper95"],
                            ticks=s["work"]["ticks"],
                            cold=s["work"]["cold"],
                            fft=s["work"]["fft"],
                            forced=s["work"].get("forced_frames", 0),
                            activity=s["work"].get("duty", 1.0),
                        )
                    )
    if not rows:
        return
    write("profiles", rows)
    write("policies", policies)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    for name, style in [("reference", "-"), ("corrected", "--")]:
        for word, color in [("go", "#126e84"), ("marvin", "#b54820")]:
            src = [
                v
                for v in rows
                if v["arm"] == "continuous"
                and v["model"] == name
                and v["word"] == word
                and v["total"]
            ]
            if src:
                ax.plot(
                    [r["profile"] for r in src],
                    [100 * r["recall"] for r in src],
                    style,
                    marker="o",
                    color=color,
                    label=word.upper() + " " + name,
                )
    ax.axhline(95, ls=":", color="gray")
    ax.set(
        title="Development recall at chosen cutoffs",
        ylabel="Matched commands (%)",
        xlabel="Condition (dB)",
        ylim=(-3, 103),
    )
    ax.legend(fontsize=8, frameon=False)
    arms = ["G0", "G1", "G2", "G3", "G4", "G4b", "G4b_fixed"]
    for i, k in enumerate(arms):
        v = 100 * gate["W0"][k]["duty"]
        bx.barh(i, v, color="#126e84" if v <= 30 else "#b54820")
        bx.text(v + 1, i, f"{v:.2f}%", va="center", fontsize=9)
    bx.axvline(30, color="gray", ls=":")
    bx.set(
        yticks=range(len(arms)),
        yticklabels=arms,
        xlabel="Active frames (%)",
        title="Ten-hour mixed W0 • natural activity",
        xlim=(0, 118),
    )
    bx.invert_yaxis()
    for a in [ax, bx]:
        a.spines[["right", "top"]].set_visible(False)
    fig.savefig(OUT / "screen.png", dpi=150)
    plt.close(fig)
