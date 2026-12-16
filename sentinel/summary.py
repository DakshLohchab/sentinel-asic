"""Derived tables for auditing and a self-contained comparison view with local SVGs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

from .figures import aggregate
from .metrics import interval


def summarize_results(out: Path, cfg: dict) -> None:
    metrics = out/"metrics"
    from .diagnostics import diagnose
    diagnose(metrics, cfg)
    df = pd.read_csv(metrics/"streams.csv")
    pooled = aggregate(df)
    pooled["recurrence_rate"] = pooled.pop("rate")
    pooled["missed_rate"] = 1-pooled.recall
    pooled["low95"], pooled["high95"] = zip(*[interval(r.fp, r.seconds/3600) for _,r in pooled.iterrows()])
    latency = pd.read_csv(metrics/"latency.csv").groupby("name").ms
    pooled["median_ms"] = latency.median()
    pooled["p95_ms"] = latency.quantile(.95)
    pooled["condition"] = "pooled"
    pooled.to_csv(metrics/"pooled.csv")
    rows = []
    for name, series in pooled.iterrows():
        # Equal-event count is a bookkeeping convention. Vary the memory term only.
        memory = sum(series[c] for c in ["ring_reads","ring_writes","candidate_writes",
                                        "window_reads","window_writes"])
        for weight in (0, .1, 1, 10):
            rows.append([name, weight, (series.tracked_ops+(weight-1)*memory)/series.seconds])
    pd.DataFrame(rows,columns=["name","memory_weight","weighted_count_per_second"]).to_csv(
        metrics/"sensitivity.csv", index=False)
    a = cfg["audio"]
    n, f, g = len(a["bins"]), a["frame"], a["groups"]
    h, dim = cfg["train"]["hidden"], n*(1+g)
    components = {
        "model parameters":4*((dim+1)*h+(h+1)*3),
        "mean, std, importance":4*(2*n*g+n),
        "current frame":4*f,
        "sample history":4*a["history"],
        "candidate":4*f*a["frames"],
        "coefficients and Hann":8*(n+f),
        "recurrence state":8*2*n,
        "noise and freshness":8*2*n,
        "bin order and validity":9*n,
        "feature cache":4*n*g,
        "network input, hidden and logits":4*(dim+h+3),
        "full power scratch":8*n*a["frames"],
    }
    (metrics/"memory.json").write_text(json.dumps(dict(components=components, bytes=sum(components.values())), indent=2))
    use = ["name","condition","recall","f1","false_per_hour","mean_bins","recurrence_rate","seconds",
           "keywords","candidates","exit_4","exit_8","exit_16","tp","fp","median_ms"]
    records = pd.concat([pooled.reset_index(), df])[use]
    template = Path(__file__).with_name("explorer.html").read_text(encoding="utf8")
    template = template.replace("%%MODE%%",cfg["mode"].upper()).replace("%%RECORDS%%",records.to_json(orient="records"))
    html = template.replace("%%CHARTS%%",(metrics/"figures.json").read_text())
    (out/"index.html").write_text(html,encoding="utf8")
