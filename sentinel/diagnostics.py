"""Audit wake timing and estimate paired uncertainty without selecting new policies."""
from pathlib import Path

import numpy as np
import pandas as pd


def diagnose(metrics: Path, cfg: dict) -> None:
    a, ev = cfg["audio"], cfg["evaluation"]
    rate = a["rate"]
    low, high = [round(v*rate) for v in ev["match_seconds"]]
    slot = ev["slot_frames"]*a["frame"]
    if high-low >= slot:
        raise ValueError("Diagnostic requires disjoint wake windows")
    delay = a["frames"]*a["frame"] - a["history"]
    names = ["A","B","C_BALANCED","D_BALANCED","D_ECO","D_PRECISION","D_SHARED"]
    rows = []
    for condition in map(str, ev["snrs"]):
        labels = pd.read_csv(metrics / f"annotations_{condition}.csv.gz")
        events = pd.read_csv(metrics / f"events_{condition}.csv.gz")
        truth = labels[labels.label == 0]
        onset = truth.onset.to_numpy()
        details = pd.DataFrame(dict(condition=condition, speech=truth.speech.to_numpy(), onset=onset))
        details["speaker"] = details.speech.str.split("/").str[-1].str.split("_nohash_").str[0]
        for name in names + ["capture"]:
            times = events.loc[events.name == name, "sample"].to_numpy()
            if name == "capture":
                times = times + delay
                times = times[times <= slot*len(labels)]
            ix = np.searchsorted(times, onset+low)
            first = np.r_[times, np.inf][ix]
            details[name] = (first <= onset+high).astype(int)
            if name == "D_BALANCED":
                details["pre_onset_trigger"] = (first-delay < onset).astype(int)
        rows.append(details)
    outcomes = pd.concat(rows, ignore_index=True)
    outcomes.to_csv(metrics/"keyword_outcomes.csv.gz", index=False)
    # Resample speakers, preserving all their utterances and all five SNR views.
    grouped = outcomes.groupby("speaker")
    counts = grouped.size().to_numpy()
    rng = np.random.default_rng(cfg["seed"]+471)
    ix = rng.integers(len(counts), size=(2000,len(counts)))
    boot = []
    for left, right in [("D_BALANCED",None),("D_BALANCED","B"),("D_SHARED","C_BALANCED"),
                        ("D_ECO","B"),("D_PRECISION","B")]:
        values = grouped[left].sum().to_numpy()
        if right:
            values -= grouped[right].sum().to_numpy()
        estimates = values[ix].sum(1)/counts[ix].sum(1)
        boot.append([left,right or "absolute",values.sum()/counts.sum(),*np.quantile(estimates,[.025,.975])])
    pd.DataFrame(boot, columns=["policy","reference","estimate","low95","high95"]).to_csv(
        metrics/"bootstrap.csv", index=False)
    negative = pd.read_csv(metrics/"annotations_negative.csv.gz",keep_default_na=False)
    events = pd.read_csv(metrics/"events_negative.csv.gz")
    index = (events.loc[events.name == "D_BALANCED","sample"].to_numpy()-delay-1)//slot
    # Tag the slot containing the confirming frame. A window can cross slot boundaries.
    negative["wakes_by_trigger_slot"] = np.bincount(index, minlength=len(negative))
    negative["category"] = np.where(negative.label == 2, "background",
                                    np.where(negative.competitor != "", "competing", "unknown"))
    negative.groupby("category").agg(slots=("slot","size"),wakes=("wakes_by_trigger_slot","sum")).to_csv(
        metrics/"negative_sources.csv")
