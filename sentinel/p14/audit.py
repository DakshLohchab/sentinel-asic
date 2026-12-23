"""No fitting. Historical gate, source and endpoint checks."""

import csv, gzip, json, hashlib
import numpy as np
from .core import *
from sentinel.p13.gate import fixed, tapes, noise_chunks, features, summarize
from sentinel.download import SHA


def gates():
    data = parts()
    assert digest(Path("data/downloads/speech_commands_v0.02.tar.gz")) == SHA
    manifest = hashlib.sha256()
    for part in data.values():
        for path in sum(part.words, []):
            manifest.update((path + digest(part.root / path)).encode())
    assert (
        manifest.hexdigest() == json.loads((OLD / "audit.json").read_text())["manifest"]
    )
    vectors = {}
    for r in csv.DictReader((OLD / "golden.csv").open()):
        vectors.setdefault(r["case"], []).append((int(r["pcm16"]), int(r["state_q21"])))
    for rows in vectors.values():
        x, y = np.array(rows).T
        assert np.array_equal(fixed(x.astype("int16"))[0], y)
    bank = tapes(data)
    out = dict(
        archive=SHA,
        manifest=manifest.hexdigest(),
        golden=sum(map(len, vectors.values())),
        workloads={},
    )
    for k in ["W0", "pink", "white", "tap", "tone", "silence", "dishes"]:
        f = features(noise_chunks(data, bank, k, 600))
        row = summarize(f, "G4b_fixed")
        assert row == json.loads((OLD / "gate.json").read_text())[k]["G4b_fixed"]
        out["workloads"][k] = row
        print(k, row["duty"], flush=True)
        save(OUT / "gates.json", out)
        del f


def replay():
    folder = OLD / "corrected_marvin"
    stats = json.loads((folder / "events.json").read_text())
    res = {}
    for c in CFG["conditions"]:
        rows = json.loads(gzip.decompress((folder / (c + ".json.gz")).read_bytes()))[
            "placements"
        ]
        ends = [p["end"] for p in rows if p["target"]]
        wakes = stats[c]["continuous"]["wakes"]
        old = match14(ends, wakes, 0)
        new = match14(ends, wakes)
        assert sorted(old) == stats[c]["continuous"]["ids"]
        vis = {}
        for frames in [48, 56]:
            ids = []
            for i, p in enumerate(e for e in rows if e["target"]):
                end, start = p["end"], p["onset"]
                ticks = range(
                    max(16384, ((end - 2048 + 2047) // 2048) * 2048), end + 8193, 2048
                )
                if any(
                    min(t, end) - max(t - (frames + 1) * 256, start)
                    >= 0.9 * (end - start)
                    for t in ticks
                ):
                    ids.append(i)
            vis[frames] = len(ids)
        res[c] = dict(
            old=len(old),
            new=len(new),
            old_ids=sorted(old),
            new_ids=sorted(new),
            visibility=vis,
        )
        print(c, len(old), len(new), vis)
    assert [(r["old"], r["new"]) for r in list(res.values())[:3]] == [
        (61, 75),
        (58, 72),
        (60, 72),
    ]
    save(OUT / "baseline.json", res)


def split_causes(
    ends,
    word,
    completion,
    tw,
    tc,
    active=None,
    wakes=(),
    suppressed=(),
    late=(),
    voting=False,
):
    hits = match14(ends, wakes)
    out = []
    for i, e in enumerate(ends):
        ids = [
            j
            for j in range(
                max(0, (e - 2048 - 16384 + 2047) // 2048),
                (e + 8192 - 16384) // 2048 + 1,
            )
            if j < len(word) and (active is None or active[j])
        ]
        w = [j for j in ids if word[j] >= tw]
        h = [] if completion is None else [j for j in ids if completion[j] >= tc]
        both = set(w) if completion is None else set(w) & set(h)
        lag = min(
            (b - a for a in w for b in h), key=lambda v: (abs(v), v), default=None
        )
        if i in hits:
            cause = "hit"
        elif not ids:
            cause = "no_opportunity"
        elif not both:
            if not w and completion is None:
                cause = "word_miss"
            elif not w and not h:
                cause = "both_missed"
            elif not w:
                cause = "word_miss"
            elif not h:
                cause = "completion_veto"
            else:
                cause = "timing_desync"
        elif any(16384 + j * 2048 in late for j in both):
            cause = "deadline"
        elif any(16384 + j * 2048 in suppressed for j in both):
            cause = "suppressed"
        elif any(16384 + j * 2048 in wakes for j in both):
            cause = "unmatched"
        else:
            cause = "vote" if voting else "unmatched"
        out.append(
            dict(
                id=i,
                end=e,
                cause=cause,
                completion=completion is not None,
                lag_ticks=lag,
                lag_samples=None if lag is None else lag * 2048,
                lag_hops=None if lag is None else lag * 8,
            )
        )
    return out


def heads():
    import torch
    from collections import Counter
    from sentinel.p13.model import load
    from sentinel.p13.data import scene
    from sentinel.p13.evaluate import compact
    from sentinel.p13.gate import arm, levels
    from sentinel.p12.stream import Decoder

    data = parts()["dev"]
    model, front = load("corrected")
    folder = OLD / "corrected_marvin"
    p = json.loads((folder / "choice.json").read_text())["policy"]
    events = json.loads((folder / "events.json").read_text())
    report = {}
    for c in CFG["conditions"] + CFG["profiles"]:
        carry = np.empty(0, "f")
        word, comp, blocks, ends = [], [], [], []
        state = (0.0, 0.0, 0.0, 0, 0)
        for x, _, rows, _ in scene(
            data, "marvin", "dev", c, 60 if c in CFG["profiles"] else None
        ):
            f, state = levels(x.astype(float), state)
            blocks.append(f)
            ends.extend(r["end"] for r in rows if r["target"])
            raw = np.concatenate([carry, x])
            n = 1 + (len(raw) - 16384) // 2048
            with torch.inference_mode():
                for j in range(0, n, 256):
                    seq = raw[j * 2048 : 16384 + (min(j + 256, n) - 1) * 2048]
                    h = (
                        model.sequence(front(torch.from_numpy(seq))[None, None])[-1][
                            0, :, 62::8
                        ]
                        .mean(-1)
                        .T
                    )
                    y = model.head(h)
                    word.extend(
                        (
                            y[:, TARGET]
                            - torch.logsumexp(
                                torch.cat([y[:, :TARGET], y[:, TARGET + 1 :]], 1), 1
                            )
                        ).tolist()
                    )
                    comp.extend(model.completion(h).flatten().tolist())
            carry = raw[n * 2048 :]
        saved = json.loads(gzip.decompress((folder / (c + ".json.gz")).read_bytes()))[
            "scores"
        ]
        error = float(abs(np.minimum(word, comp) - saved).max())
        assert error <= 1e-4
        result = {"max_error": error}
        trace = dict(word=word, completion=comp)
        for gate in ["continuous", "G4b_fixed"]:
            live = (
                arm(np.concatenate(blocks, axis=1), "G4b_fixed")[0]
                if gate != "continuous"
                else np.ones(len(blocks) * 3750, bool)
            )
            d = Decoder(**p)
            active = [False] * len(word)
            for k, natural in enumerate(live, 1):
                t = k * 256
                if not natural and t > d.until:
                    d.sleep()
                elif k >= 64 and k % 8 == 0:
                    i = (k - 64) // 8
                    active[i] = True
                    d.step(t, min(word[i], comp[i]), natural)
            assert d.wakes == events[c][gate]["wakes"]
            causes = split_causes(
                ends,
                word,
                comp,
                p["medium"],
                p["medium"],
                active,
                d.wakes,
                d.suppressed,
                voting=True,
            )
            trace[gate] = dict(active=active, wakes=d.wakes, events=causes)
            result[gate] = dict(
                counts=Counter(x["cause"] for x in causes), wakes=len(d.wakes)
            )
        compact(OUT / ("heads_" + c + ".json.gz"), trace)
        report[c] = result
        print(c, result, flush=True)
        save(OUT / "heads.json", report)


def historical_fragments():
    from .fragments import cases
    from .stream import rollout
    from sentinel.p13.model import load
    from sentinel.p13.data import encode
    from sentinel.p13.evaluate import scores
    from sentinel.p13.score import decode
    from collections import Counter

    net, front = load("corrected")
    part = parts()["dev"]
    policy = json.loads((OLD / "corrected_marvin/choice.json").read_text())["policy"]
    out = {}
    for word in ["marvin", "go"]:
        ledger = Counter()
        groups = {}
        for p, c, k, x, g, meta in cases(part, word):
            audio = encode(x, ledger, c + "_" + k, g)
            groups.setdefault((c, k), []).append((p, audio, meta))
        report = {}
        for (context, kind), items in groups.items():
            z = scores((x for _, x, _ in items), net, front, TARGET)
            wakes = decode(z, policy).wakes
            if word == "marvin" and context == "legacy":
                assert (
                    wakes
                    == json.loads(
                        (OLD / "corrected_marvin/fragments.json").read_text()
                    )["wakes"]
                )
            ids = sorted({t // 48000 for t in wakes})
            report[context + "_" + kind] = dict(
                n=len(items), wakes=wakes, triggered=ids, paths=[p for p, x, m in items]
            )
            print(word, context, kind, len(wakes), len(ids), flush=True)
        out[word] = dict(trials=report, ledger=ledger)
    save(OUT / "legacy_cuts.json", out)
