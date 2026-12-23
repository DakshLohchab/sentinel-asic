"""Static metadata and isolated, paired foreground construction."""

from pathlib import Path
from collections import Counter
import json, gzip, hashlib
import numpy as np
import yaml
from sentinel.p11.bench import bounds, circular, tapered, corpus
from sentinel.p12.scenes import plan, rms, check_segments
from sentinel.download import SHA, digest

CFG = yaml.safe_load(Path("configs/phase1_3.yaml").read_text())
OUT = Path("results/phase1_3")
WORK = Path("data/p13")
BASE = Path("results/phase1_2/v2/7319")
VOCAB = sorted(
    p.name
    for p in Path("data/v2").iterdir()
    if p.is_dir() and not p.name.startswith(("_", "."))
)


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, indent=2, allow_nan=False, default=lambda x: x.item()) + "\n"
    )
    tmp.replace(path)


def audit():
    assert digest(Path("data/downloads/speech_commands_v0.02.tar.gz")) == SHA
    parts = corpus(WORK)
    split = WORK / "partitions.json"
    assert digest(split) == CFG["splits"]
    check_segments(json.loads(split.read_text()))
    manifest = hashlib.sha256()
    seen = {}
    labels = {}
    summary = {}
    for role, part in parts.items():
        counts = Counter()
        multi = []
        for path in sum(part.words, []):
            h = digest(part.root / path)
            w = path.split("/")[0]
            counts[w] += 1
            if seen.setdefault(h, role) != role:
                raise ValueError("shared bytes")
            if labels.setdefault(h, w) != w:
                multi.append(path)
            manifest.update((path + h).encode())
        summary[role] = dict(words=counts, conflicts=multi)
        for name in part.noise:
            assert (
                digest(part.root / "_background_noise_" / (name + ".wav"))
                == json.loads(split.read_text())[role]["noise"][name]["sha"]
            )
    assert manifest.hexdigest() == json.loads((BASE / "run.json").read_text())["source"]
    assert len(VOCAB) == 35
    d = json.loads(gzip.decompress((BASE / "confirmed.json.gz").read_bytes()))["gated"]
    hits = [len(d[c]["ids"]) for c in CFG["conditions"]]
    events = d["10"]["waterfall"]["events"]
    s = np.array([w["snr_db"] for w in events])
    hist = json.loads((BASE / "history.json").read_text())
    curve = json.loads((BASE / "curve.json").read_text())
    lock = json.loads((BASE / "lock.json").read_text())
    assert all(digest(BASE / k) == v for k, v in lock["sha256"].items())
    assert max(curve, key=lambda v: v["rank"]) == json.loads(
        (BASE / "choice.json").read_text()
    )
    from sentinel.p12.scenes import scenes

    pools = [
        [
            m["path"]
            for _, _, rows, _ in scenes(parts["train"], "train", "W3", 2)
            for m in rows
        ]
        for i in range(2)
    ]
    assert pools[0] == pools[1]
    out = dict(
        manifest=manifest.hexdigest(),
        archive=SHA,
        roles=summary,
        hits=hits,
        quantiles=np.quantile(s, [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1]).tolist(),
        below0=int((s < 0).sum()),
        ge10=int((s >= 10).sum()),
        ge10hits=sum(e["category"] == "hit" and e["snr_db"] >= 10 for e in events),
        training=hist[-1]["counts"],
        pool_sizes=[hist[i - 1]["pool"] for i in [5, 20]],
        pool_paths=pools[0],
        unique_pool_paths=len(set(pools[0])),
    )
    assert hits == [71, 36, 17, 1, 0] and out["below0"] == 60 and out["ge10hits"] == 16
    save(OUT / "audit.json", out)
    print({k: v for k, v in out.items() if k not in ("roles", "pool_paths")})


def pcm(x):
    return np.clip(np.rint(np.clip(x, -1, 1) * 32768), -32768, 32767).astype("<i2")


def encode(x, stats, prefix, gain=None):
    if gain is None:
        gain = min(1.0, 0.98 / max(1e-12, float(np.max(np.abs(x)))))
    stats[prefix + "_views"] += 1
    for stage, a in [("pre", x), ("post", x * gain)]:
        count = int(np.count_nonzero(abs(a) > 1))
        stats[prefix + "_" + stage + "_samples"] += count
        stats[prefix + "_" + stage + "_views"] += int(count > 0)
    return pcm(a).astype("f") / 32768


def sources(part, word):
    paths = sum(part.words, [])
    return [
        [p for p in paths if p.startswith(word + "/") == target]
        for target in (True, False)
    ]


def bed(part, offset, n):
    tapes = [circular(x) for x in part.noise.values()]
    return sum(
        np.take(x, np.arange(offset, offset + n), mode="wrap") / rms(x) for x in tapes
    ) * (0.012 / np.sqrt(len(tapes)))


def component(x, noise, snr, gain):
    a, b = bounds(x)
    speech = rms(x[a:b])
    bg = rms(noise[a:b])
    valid = min(speech, bg) > 1e-10 and snr != "clean"
    factor = 10 ** (float(snr) / 20) * bg / speech if valid else gain
    return x.astype(float) * factor, a, b, valid


def scene(part, word, role, condition, minutes=None, saturate=False, variable=False):
    target = minutes is None
    rng = np.random.default_rng(
        7319
        + 100 * ["train", "dev", "cal", "test"].index(role)
        + (0 if target else CFG["profiles"].index(condition) + 1)
    )
    yes, no = [rng.permutation(g).tolist() for g in sources(part, word)]
    i = j = k = 0
    n = 960000
    while i < len(yes) if target else k < minutes:
        noise = bed(part, k * n, n)
        if condition in ["silence", "clean"]:
            noise.fill(0)
        snr = condition if target else [20, 10, 0, -5][k % 4]
        fg = np.zeros(n)
        stem = np.zeros(n)
        transient = np.zeros(n)
        rows = []
        for sec, label, kind in plan(condition, rng):
            if label and i == len(yes):
                continue
            path = yes[i] if label else no[j % len(no)]
            i += int(label)
            j += int(not label)
            x = tapered(part.read(path, 16000))
            if kind == "fragment" and not label:
                x[4800:] = 0
            t = int(sec * 16000)
            if kind == "transient":
                transient[t - 3200 : t] += rng.normal(0, 0.06, 3200) * np.hanning(3200)
            gain = 10 ** rng.uniform(-0.3, 0.3)
            y, a, b, valid = component(
                x, noise[t : t + 16000], "clean" if variable else snr, gain
            )
            (stem if label else fg)[t : t + 16000] += y
            rows.append((t, a, b, y, label, path, kind, valid))
        if variable and rows and snr != "clean":
            active = np.zeros(n, bool)
            for t, a, b, *_ in rows:
                active[t + a : t + b] = True
            noise *= (
                rms((stem + fg)[active])
                * 10 ** (-int(snr) / 20)
                / max(1e-10, rms(noise[active]))
            )
        twin = noise + fg + transient
        audio = twin + stem
        assert np.allclose(audio - twin, stem, rtol=0, atol=1e-12)
        head = min(1, 0.98 / max(1e-12, abs(audio).max(), abs(twin).max()))
        stats = Counter()
        scale = 1 if saturate else head
        clean = encode(audio, stats, "mix", scale)
        removed = encode(twin, stats, "twin", scale)
        records = []
        for t, a, b, y, label, path, kind, valid in rows:
            region = slice(t + a, t + b)
            w = y[a:b]
            bg = noise[region]
            interference = (fg[region] + stem[region] + transient[region]) - w

            def db(u, v):
                return (
                    float(20 * np.log10(rms(u) / rms(v)))
                    if min(rms(u), rms(v)) > 1e-10
                    else None
                )

            measured = db(w, bg)
            if valid and abs(measured - float(snr)) > 0.25:
                raise ValueError("invalid local SNR")
            post = db(pcm(w * scale).astype(float), pcm(bg * scale).astype(float))
            records.append(
                dict(
                    path=path,
                    target=label,
                    scene=kind,
                    onset=k * n + t + a,
                    end=k * n + t + b,
                    censored=a == 0 or b >= 16000,
                    zero=rms(w) <= 1e-10 or rms(bg) <= 1e-10,
                    snr=measured,
                    post_db=post,
                    post_error=post - measured
                    if post is not None and measured is not None
                    else None,
                    sir=db(w, interference),
                    sinr=db(w, bg + interference),
                    level=float(rms(w) * scale),
                    gain=scale,
                )
            )
        yield clean, removed, records, stats
        k += 1
