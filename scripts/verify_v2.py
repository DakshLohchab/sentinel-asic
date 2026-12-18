"""Check archived V2 locks, emit cross-seed tables and plot calibration evidence."""

import argparse
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sentinel.p12.diagnostics import verdict


def read(path):
    return json.loads(path.read_bytes())


def verify(folder, record):
    lock = read(folder / "lock.json")
    key = sha256((folder / "lock.json").read_bytes()).hexdigest()
    assert key == record["lock"] == read(folder / "attempt.json")["lock"]
    for name, h in lock["sha256"].items():
        if sha256((folder / name).read_bytes()).hexdigest() != h:
            raise ValueError(f"changed {name}")
    payload = gzip.decompress((folder / "confirmed.json.gz").read_bytes())
    assert sha256(payload).hexdigest() == record["digest"]
    result = json.loads(payload)
    run = read(folder / "run.json")
    assert result["lock"] == key and result["source"] == run["source"]
    assert run["key"] == lock["key"] and str(lock["seed"]) == folder.name
    cfg = lock["settings"]
    assert result["verdict"] == record["verdict"] == verdict(result, cfg, False)
    assert max(read(folder / "curve.json"), key=lambda row: row["rank"]) == read(
        folder / "choice.json"
    )
    for arm in lock["arms"]:
        for k, row in result[arm].items():
            assert row["hits"] + row["misses"] == row["total"]
            assert row["hits"] + row["extras"] == len(row["events"])
            if k in cfg["profiles"]:
                assert row["exposure_h"] == 10
            if k in cfg["conditions"]:
                assert sum(row["waterfall"]["counts"].values()) == row["total"] == 330
            c = row["cost"]
            assert row["ticks"] == c["cold"] + c["warm"]
            assert c["fft"] == 63 * c["cold"] + 8 * c["warm"]
            assert c["mac"] == 526368 * c["cold"] + 97440 * c["warm"]
    for k in cfg["conditions"]:
        a, b = [set(result[arm][k]["ids"]) for arm in ("continuous", "gated")]
        assert sorted(a - b) == result["paired"][k]["lost"]
        assert sorted(b - a) == result["paired"][k]["gained"]
    return result


def tables(base, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    campaign = read(base / "campaign.json")
    assert not campaign["synthetic"] and campaign["primary"] == 7319
    out.mkdir(exist_ok=True, parents=True)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
    with (out / "profiles.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            "seed arm profile hits total misses extras hours per_hour upper95 median_ms p95_ms ticks cold fft mac late drops delayed_hits".split()
        )
        for seed, record in campaign["seeds"].items():
            folder = base / seed
            result = verify(folder, record)
            cfg = read(folder / "lock.json")["settings"]
            print(seed, "verified", record["digest"])
            for arm in ("continuous", "gated", "pcm_continuous"):
                for k, v in result[arm].items():
                    c = v["cost"]
                    s = c["serialized"]
                    w.writerow(
                        [
                            seed,
                            arm,
                            k,
                            v["hits"],
                            v["total"],
                            v["misses"],
                            v["extras"],
                            v["exposure_h"],
                            v["rate"],
                            v["upper95"],
                            *(v["delay_ms"] or ["", ""]),
                            v["ticks"],
                            c["cold"],
                            c["fft"],
                            c["mac"],
                            s["late"],
                            s["drops"],
                            s["hits"],
                        ]
                    )
            curve = read(folder / "curve.json")
            point = read(folder / "choice.json")

            def xy(r):
                return max(r["rates"]), 100 * r["rank"][1]

            pts = sorted(set(map(xy, curve)))
            color = {"7319": "#006d77", "7320": "#b84419", "7321": "#63439a"}[seed]
            ax.scatter(*zip(*pts), s=15, alpha=0.55, color=color)
            ax.scatter(
                *xy(point),
                marker="*",
                s=140,
                color=color,
                edgecolor="black",
                linewidth=0.5,
            )
            bx.plot(
                cfg["conditions"],
                [
                    100 * result["continuous"][k]["hits"] / 330
                    for k in cfg["conditions"]
                ],
                color=color,
                label=seed,
                marker="o",
            )
    ax.set_xscale("symlog", linthresh=1)
    ax.axvline(1, color="gray", ls="--")
    ax.set(
        xlabel="Worst false wakes/h (linear through 1, then log)",
        ylabel="Minimum primary recall (%)",
        title="Calibration • stars mark locked choices",
    )
    bx.set(
        xlabel="Target condition (dB)",
        ylabel="Continuous recall (%)",
        title="Locked evaluation • 330 commands each",
    )
    bx.legend(frameon=False)
    for a in (ax, bx):
        a.axhline(95, color="gray", ls="--")
        a.set_ylim(-3, 101)
        a.grid(axis="y", alpha=0.2)
        a.spines[["right", "top"]].set_visible(False)
    fig.savefig(out / "performance.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    tables(ROOT / "results/phase1_2/v2", args.output)
