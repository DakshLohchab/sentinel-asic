"""One-to-one chronological wake matching and validation-only policy selection."""
import numpy as np
import pandas as pd
from scipy.stats import chi2
from numba import njit

from .engine import Policy


def match(truth: np.ndarray, wakes: list[int], low: int, high: int) -> tuple[list, list]:
    """Greedily assign the oldest eligible onset. Duplicates are false positives."""
    i = 0
    latencies, false = [], []
    for wake in wakes:
        while i < len(truth) and truth[i]+high < wake:
            i += 1
        if i < len(truth) and wake >= truth[i]+low:
            latencies.append(int(wake-truth[i]))
            i += 1
        else:
            false.append(int(wake))
    return latencies, false


def interval(count: int, hours: float) -> tuple[float, float]:
    """Garwood 95% Poisson limits. Dependence between repeated stimuli is ignored."""
    return ((chi2.ppf(.025, 2*count)/(2*hours)) if count else 0.,
            chi2.ppf(.975, 2*count+2)/(2*hours))


def summarize(truth: np.ndarray, wakes: list[int], seconds: float, cfg: dict, detector=False) -> dict:
    rate = cfg["audio"]["rate"]
    window = [0, 1] if detector else cfg["evaluation"]["match_seconds"]
    delays, false = match(truth, wakes, *[round(s*rate) for s in window])
    n, tp, fp = len(truth), len(delays), len(false)
    hours = seconds/3600
    lo, hi = interval(fp, hours)
    return dict(keywords=n, tp=tp, fp=fp, fn=n-tp,
                precision=tp/len(wakes) if wakes else 0., recall=tp/n if n else None,
                f1=2*tp/(n+len(wakes)) if n else None, missed_rate=1-tp/n if n else None,
                false_per_hour=fp/hours, low95=lo, high95=hi,
                median_ms=np.median(delays)*1000/rate if delays else None,
                p95_ms=np.percentile(delays, 95)*1000/rate if delays else None)


@njit(cache=True)
def _replay(times, probs, gaps, truth, thresholds, margin, reject, cooldown, low, high):
    """Fast exact replay of all possible stage decisions from validation only."""
    result = np.zeros((len(thresholds), 3))
    for j, t in enumerate(thresholds):
        last = -cooldown
        idx = 0
        for i in range(len(times)):
            stage = 0
            while stage < probs.shape[1]-1:
                p, g = probs[i, stage], gaps[i, stage]
                if (p >= t and g >= margin) or (p < t and p <= reject and g <= -margin):
                    break
                stage += 1
            result[j, 2] += 16 if probs.shape[1] == 1 else 4*(2**stage)
            w = times[i]
            if probs[i, stage] < t or w-last < cooldown:
                continue
            last = w
            while idx < len(truth) and truth[idx]+high < w:
                idx += 1
            if idx < len(truth) and w >= truth[idx]+low:
                result[j, 0] += 1
                idx += 1
            else:
                result[j, 1] += 1
    return result


def calibrate(records: list, cfg: dict) -> tuple[dict, pd.DataFrame, float]:
    """Target B's validation F1-optimal recall. Pool counts, never cross stream boundaries."""
    a, ev = cfg["audio"], cfg["evaluation"]
    limits = [round(s*a["rate"]) for s in ev["match_seconds"]]
    cooldown = cfg["detector"]["cooldown"]*a["frame"]
    grid = np.unique(np.r_[0., np.arange(.01, 1., .01), .995, .999, .9999, 1.])
    total = sum(len(truth) for _, truth in records)
    if not total:
        raise ValueError("No validation keywords")
    rows = []
    for kind in "BACD":
        streams = []
        for outputs, truth in records:
            points = outputs[kind]["scores"]
            if not points:
                continue
            times = np.array([t for t, _ in points])
            values = np.array([p for _, p in points])
            streams.append((times, values[:, :, 0], values[:, :, 1], truth))
        modes = cfg["modes"] if kind in "CD" else {"": [1., 0.]}
        for mode, (m, r) in modes.items():
            name = kind+"_"+mode if mode else kind
            for factor in ((.9, 1.) if mode else (1.,)):
                margin, reject = m*factor, r/factor
                counts = np.zeros((len(grid), 3))
                for stream in streams:
                    counts += _replay(*stream, grid, margin, reject, cooldown, *limits)
                for t, (tp, fp, bins) in zip(grid, counts):
                    rows.append(dict(name=name, threshold=t, margin=margin, reject=reject,
                                     recall=tp/total, f1=2*tp/(total+tp+fp), fp=fp, bins=bins))
    df = pd.DataFrame(rows)
    target = float(df.loc[df[df.name == "B"].f1.idxmax(), "recall"])
    policies = {}
    for name, subset in df.groupby("name"):
        # Nearest attainable recall, then fewest false wakes, then lower spectral work.
        best = subset.assign(distance=(subset.recall-target).abs()).sort_values(
            ["distance", "fp", "bins", "threshold"], ascending=[True, True, True, False]).iloc[0]
        policies[name] = Policy(float(best.threshold), float(best.margin), float(best.reject))
    policies["D_SHARED"] = policies["C_BALANCED"]
    return policies, df, target
