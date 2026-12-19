import numpy as np
from .data import CFG, WORK, OUT, save, scene, corpus, VOCAB, Counter
from .draw import Sampler


def check():
    parts = corpus(WORK)
    part = parts["dev"]
    report = {}
    for word in CFG["words"]:
        summaries = {}
        for c in CFG["conditions"] + CFG["profiles"]:
            records = []
            stats = Counter()
            for x, twin, rows, ledger in scene(
                part, word, "dev", c, 2 if c in CFG["profiles"] else None
            ):
                assert np.max(abs(x)) <= 0.981
                if c in CFG["profiles"]:
                    assert np.array_equal(x, twin)
                if c == "silence":
                    assert not x.any()
                records += rows
                stats.update(ledger)
            assert all(r["target"] == r["path"].startswith(word + "/") for r in records)
            valid = [r for r in records if r["post_error"] is not None]
            if c in CFG["conditions"][1:]:
                assert valid and all(abs(r["snr"] - int(c)) <= 0.25 for r in valid)
            summaries[c] = dict(
                count=len(records),
                valid=len(valid),
                post_outside=sum(abs(r["post_error"]) > 0.25 for r in valid),
                stats=stats,
            )
        report[word] = summaries
    train = parts["train"]
    s = Sampler(train, 7319)
    x, y = s.batch(train, 512)
    assert x.abs().max() <= 0.981 and len(s.seen) == 384 and len(VOCAB) == 35
    report["sampler"] = dict(stats=s.counts, levels=s.levels, words=s.by_word)
    save(OUT / "preflight.json", report)
    print(report["sampler"])
