"""Per-event cause, timing and work diagnostics for the primary CNN only."""

from bisect import bisect_left, bisect_right
from collections import Counter
from .stream import match, TICK
from .profile import timing


def causes(words, scores, wakes, hits, policy, suppressed):
    """Classify misses in order of the first unavailable prerequisite."""
    times = [t for t, z in scores]
    low = policy.get("medium")
    threshold = policy["high"] if low is None else low
    counts = Counter()
    outcomes = []
    for i, word in enumerate(words):
        end = word["end"]
        stop = end + 8192
        slots = scores[bisect_left(times, end) : bisect_right(times, stop)]
        visible = [(t, z) for t, z in slots if t - 16384 < end]
        eligible = [t for t, z in visible if z >= threshold]
        if i in hits:
            reason = "hit"
        elif max(16384, ((end + TICK - 1) // TICK) * TICK) > stop:
            reason = "startup"
        elif not slots:
            reason = "no_scheduled_view"
        elif not visible:
            reason = "outside_history"
        elif not eligible:
            reason = "score"
        elif bisect_left(wakes, end) < bisect_right(wakes, stop):
            reason = "assignment"
        elif any(t in suppressed for t in eligible):
            reason = "disarm"
        else:
            reason = "confirmation"
        counts[reason] += 1
        outcomes.append(
            dict(
                id=i,
                path=word["path"],
                end=end,
                category=reason,
                wake=wakes[hits[i]] if i in hits else None,
                first=slots[0][0] if slots else None,
                best_score=max((z for t, z in slots), default=None),
                overlap=word["overlap"],
                censored=word["censored"],
                snr_db=word["snr_db"],
            )
        )
    assert counts.total() == len(words) and counts["hit"] == len(hits)
    return dict(counts=dict(counts), events=outcomes)


def listener_cost(scores, starts, wakes, ends, work=None):
    """Charge cold starts including adjacent ticks separated by sleep.

    The serialized selective schedule is short enough never to overflow two
    entries even on the measured burst trace. If it does, invalidate delayed
    event counts since dropping evidence can change votes and future ticks.
    """
    starts = set(starts)
    lengths = []

    def jobs():
        for t, _ in scores:
            cold = t in starts
            if cold:
                lengths.append(0)
            lengths[-1] += 1
            yield t, len(lengths), cold

    rows = timing(jobs(), (526368, 97440), 489)
    n = len(scores)
    cold = len(starts)
    warm = n - cold
    assert sum(lengths) == n and len(lengths) == cold
    fft = 63 * cold + 8 * warm
    mac = 526368 * cold + 97440 * warm
    if work is not None and (mac != work.get("mac", 0) or fft != work.get("fft", 0)):
        raise ValueError("inconsistent primary operation counts")
    drops = sum("drop" in r for r in rows)
    event_set = set(wakes)
    delayed = [r["interrupt"] for r in rows if "interrupt" in r and r["t"] in event_set]
    return dict(
        cold=cold,
        warm=warm,
        episode_histogram=dict(Counter(lengths)),
        fft=fft,
        cold_fft=63 * cold,
        warm_fft=8 * warm,
        mel_dense=8224 * fft,
        mel_sparse=489 * fft,
        log2_ops=32 * fft,
        complex_butterflies=2304 * fft,
        mac=mac,
        valid_window_mac=1016352 * n,
        padded_window_mac=2467872 * n,
        r4_mac=112928 * n,
        full_frame_cache_mac=1016352 * cold + 313632 * warm,
        serialized=dict(
            drops=drops,
            late=sum(r.get("late", False) for r in rows),
            peak_fifo=max((r.get("depth", 0) for r in rows), default=0),
            max_backlog_cycles=max((r.get("backlog", 0) for r in rows), default=0),
            interrupts=delayed if not drops else None,
            hits=len(match(ends, delayed)) if not drops else None,
        ),
    )


def verdict(result, cfg, synthetic):
    """Require complete real exposure, including absolute silence independently."""
    report = {}
    for arm in ("continuous", "gated"):
        trial = result[arm]
        rates = [trial[p]["rate"] for p in cfg["profiles"]]
        conditions = cfg["conditions"]
        recalls = [
            trial[k]["hits"] / trial[k]["total"] if trial[k]["total"] else None
            for k in conditions
        ]
        ready = (
            not synthetic
            and None not in recalls
            and all(trial[p]["exposure_h"] >= cfg["hours"] for p in cfg["profiles"])
        )
        passed = (
            ready
            and min(recalls[:3]) >= cfg["min_recall"]
            and max(rates) <= cfg["max_fah"]
        )
        legacy = result.get(arm + "_legacy")
        original = "INCOMPLETE"
        if legacy and not synthetic and legacy["negative"]["hours"] >= cfg["hours"]:
            n = sum(legacy[k]["total"] for k in conditions)
            if n and all(legacy[k]["total"] for k in conditions):
                original = (
                    "PASS"
                    if (
                        sum(legacy[k]["hits"] for k in conditions) / n
                        >= cfg["min_recall"]
                        and legacy["negative"]["extras"] / legacy["negative"]["hours"]
                        <= cfg["max_fah"]
                    )
                    else "FAIL"
                )
        report[arm] = dict(
            original=original,
            proposed="INCOMPLETE" if not ready else ("PASS" if passed else "FAIL"),
            negative_upper_bound_met=all(
                trial[p]["upper95"] <= cfg["max_fah"] for p in cfg["profiles"]
            )
            if ready
            else None,
        )
    qualifying = all(
        report[arm]["proposed"] == "PASS" for arm in ("continuous", "gated")
    )
    report["quality_for_gate_savings"] = qualifying and all(
        100 * abs(result["continuous"][k]["hits"] - result["gated"][k]["hits"])
        <= cfg["gate_loss_pp"] * result["continuous"][k]["total"]
        for k in cfg["conditions"][:3]
    )
    return report
