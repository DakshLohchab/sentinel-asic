"""Render the complete training schedule on CPU without fitting or reading dev audio."""

import json
import sys
from pathlib import Path

import numpy as np

from sentinel.p17.loss import labels
from sentinel.p17.scenes import CFG, LAST_OTHER, Draw, N, partitions, verify_audio
from sentinel.p17.train import signature


def check(root):
    parts = partitions(root)
    manifests = verify_audio(parts)
    draw = Draw(parts["train"], CFG["seed"])
    steps = CFG["steps"] * CFG["epochs"]
    events = streams = remaining_events = 0
    tail = N
    worst = remaining_worst = 0.0
    for step in range(1, steps + 1):
        batch = draw.batch()
        count = len(labels(batch).rows)
        if len(batch) != sum(CFG["streams"]) or count != sum(
            len(s.ends) for s in batch
        ):
            raise ValueError(f"Batch size or event count at {step}")
        if any(s.ends for s in batch[CFG["streams"][0] :]):
            raise ValueError(f"Event in negative stream at {step}")
        for s in batch:
            if s.pcm.shape != (N,) or not np.isfinite(s.pcm).all():
                raise ValueError(f"Invalid audio at {step}")
            for start, end, _ in s.competitors:
                if not 0 <= start < end <= LAST_OTHER:
                    raise ValueError(f"Competitor placement at {step}")
                tail = min(tail, N - end)
            for db in s.measured:
                error = abs(db - float(s.snr))
                if not np.isfinite(error) or error > 0.25:
                    raise ValueError(f"SNR error at {step}")
                worst = max(worst, error)
                if step > 35 * CFG["steps"]:
                    remaining_worst = max(remaining_worst, error)
        events += count
        streams += len(batch)
        if step > 35 * CFG["steps"]:
            remaining_events += count
        if step % CFG["steps"] == 0 or step in (4577, 5988):
            print(step, streams, events, tail, worst, file=sys.stderr, flush=True)
    return {
        "signature": signature(),
        "train_manifest": manifests["train"],
        "seed": CFG["seed"],
        "steps": steps,
        "streams": streams,
        "events": events,
        "min_tail_samples": tail,
        "worst_snr_error_db": worst,
        "events_after_epoch_35": remaining_events,
        "worst_snr_error_after_epoch_35_db": remaining_worst,
    }


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])), indent=2))
