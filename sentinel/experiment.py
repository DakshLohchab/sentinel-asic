"""Reproducible experiments and restartable artifacts."""
from dataclasses import asdict
import inspect
import json
import logging
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from .config import fingerprint
from .data import dataset
from .download import digest, prepare
from .dsp import Bank
from .engine import simulate, Policy
from .learn import build_features, fit, masked
from .metrics import calibrate, summarize, match
from .streams import Stream

LOG = logging.getLogger(__name__)


def save(path: Path, obj: object) -> None:
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def setup(cfg: dict, out: Path) -> tuple:
    parts, stats = dataset(prepare(Path("data")), cfg)
    LOG.info("Speaker-disjoint official splits verified: %s", {s:v["speakers"] for s,v in stats.items()})
    code = Path(__file__).parent
    config = {k:cfg[k] for k in ("seed", "audio", "train", "run", "detector", "noise")}
    key = fingerprint(config, stats, [digest(code/f"{n}.py") for n in ["learn", "dsp", "data"]])
    cache = Path("data/cache") / key
    cache.mkdir(parents=True, exist_ok=True)
    model_dir = Path("models") / cfg["mode"] / key
    LOG.info("Training key %s", key)
    model = fit(parts["train"], parts["validation"], cfg, cache, model_dir)
    metrics = out / "metrics"
    metrics.mkdir(exist_ok=True, parents=True)
    metadata = model_dir/"training.json"
    if not metadata.exists():
        counts = {}
        for split in ["train","validation"]:
            _, labels, _ = build_features(parts[split], cfg, split=="train", cache/f"{split}.npz")
            counts[split] = np.bincount(labels).tolist()
        save(metadata, dict(key=key, counts=counts))
    shutil.copyfile(metadata, metrics/"training.json")
    pd.read_csv(model_dir/"history.csv").to_csv(metrics/"history.csv", index=False)
    return parts, stats, model, model_dir, cache


def clip_test(split, model, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Full-bin classifier in isolation. Preserve the natural test word imbalance."""
    rng = np.random.default_rng(cfg["seed"]+99)
    a, run = cfg["audio"], cfg["run"]
    length = a["frame"]*a["frames"]
    bank = Bank(a)
    go = rng.permutation(split.words[0])[:run["max_go"]]
    unknown = rng.permutation(split.words[1])[:len(go)*run["ratio"]]
    records = [(0, name) for name in go] + [(1, name) for name in unknown] + [(2, "")]*len(go)
    z = np.empty((len(records), *model.mean.shape), np.float32)
    for i, (label, name) in enumerate(records):
        if label == 2:
            audio = split.sample_noise(rng, length)[2] * (0 if rng.random() < .15 else 10**rng.uniform(-1.5, .2))
        else:
            audio = split.read(name, length)
        z[i] = (bank.group(bank.powers(audio))-model.mean)/model.std
    y = np.array([label for label, _ in records])
    rows, matrices = [], []
    for stage in (4, 8, 16):
        mask = np.zeros(z.shape[:2], bool)
        mask[:, np.argsort(-model.importance, kind="stable")[:stage]] = True
        pred = model.probability(masked(z, mask)).argmax(1)
        cm = confusion_matrix(y, pred, labels=[0, 1, 2])
        tp, fp, fn = cm[0, 0], cm[1:, 0].sum(), cm[0, 1:].sum()
        rows.append(dict(bins=stage, accuracy=np.mean(y == pred), precision=tp/max(1, tp+fp),
                         recall=tp/len(go), f1=2*tp/(2*tp+fp+fn), FAR=fp/(len(y)-len(go)),
                         FRR=fn/len(go)))
        for i in range(3):
            matrices.append([stage, i, *cm[i]])
    return pd.DataFrame(rows), pd.DataFrame(matrices, columns=["bins", "actual", "GO", "UNKNOWN", "BACKGROUND"])


def track_step(cfg: dict, out: Path) -> None:
    """Known amplitude step measures tracking delay independently of speech."""
    from .activity import Detector
    d = Detector(cfg["detector"])
    levels = np.repeat([.002, .04], [64, 256])
    rows = []
    for i, level in enumerate(levels):
        edge, _, reset = d.step(level)
        rows.append([i, level, d.floor, d.threshold, edge, reset])
    pd.DataFrame(rows, columns=["frame", "level", "floor", "threshold", "trigger", "reset"]).to_csv(
        out / "detector_step.csv", index=False)


def assess(cfg: dict, condition: str, stream: Stream, model, policies: dict, dest: Path) -> dict:
    """Materialize auditable annotations, timestamps and counts for a single stream."""
    rate = cfg["audio"]["rate"]
    outputs, state = simulate(stream, cfg, model, policies,
                              trace_frames=1024 if condition == "10" else 0)
    truth = stream.truth
    duration = state["samples"]/rate
    if state["trace"]:
        pd.DataFrame(state.pop("trace"), columns=["frame","level","floor","threshold","edge",
                     *map(str, cfg["audio"]["bins"])]).to_csv(dest/"tracking.csv", index=False)
    annotations = pd.DataFrame(stream.annotations)
    annotations.to_csv(dest/f"annotations_{condition}.csv.gz", index=False)
    detector = summarize(truth, state["triggers"], duration, cfg, True)
    accepted = summarize(truth, state["accepted"], duration, cfg, True)
    info = dict(condition=condition, seconds=duration, runtime=state["runtime"],
                recoveries=state["recoveries"], speech=annotations.speech.replace("", np.nan).nunique(),
                competitors=int((annotations.competitor != "").sum()), slots=len(annotations),
                sources=annotations.loc[annotations.noise_gain > 0,"source"].value_counts().to_dict(),
                **{k:v for k,v in detector.items() if k != "seconds"},
                capture_recall=accepted["recall"])
    events = [(condition,"trigger",v) for v in state["triggers"]]
    events += [(condition,"capture",v) for v in state["accepted"]]
    rows, latencies, selection, examples = [], [], [], {}
    for name, output in outputs.items():
        wakes = output["wakes"]
        events.extend((condition,name,v) for v in wakes)
        rows.append(dict(condition=condition, name=name, **output["work"],
                         **summarize(truth, wakes, duration, cfg), suppressed=output["suppressed"],
                         **{f"exit_{stage}":output["exits"].get(stage,0) for stage in (4,8,16)}))
        delays, _ = match(truth, wakes, *[round(s*rate) for s in cfg["evaluation"]["match_seconds"]])
        latencies.extend((condition, name, delay*1000/rate) for delay in delays)
        for hz, chosen, top in zip(cfg["audio"]["bins"], output["chosen"], output["first4"]):
            selection.append([condition, name, hz, chosen, top])
        examples[name] = output["example"]
    pd.DataFrame(events, columns=["condition","name","sample"]).to_csv(
        dest/f"events_{condition}.csv.gz", index=False)
    return dict(rows=rows, info=info, latency=latencies, selection=selection, examples=examples)


def evaluate(cfg: dict, out: Path, parts: dict, stats: dict, model, model_dir: Path, cache: Path) -> None:
    metrics = out/"metrics"
    code = Path(__file__).parent
    key = fingerprint(cfg, digest(model_dir/"model.npz"), [digest(code/f"{n}.py") for n in
                      ["engine","activity","streams","metrics"]],
                      [inspect.getsource(fn) for fn in (clip_test, assess, evaluate)])
    runs = cache / key
    runs.mkdir(exist_ok=True)
    save(metrics/"config.json", cfg)
    conditions = list(map(str, cfg["evaluation"]["snrs"]))
    params = runs / "tuned.json"
    if not params.exists():
        records = []
        for condition in conditions:
            LOG.info("Validation stream at %s", condition)
            stream = Stream(parts["validation"], cfg, True, condition)
            outputs, _ = simulate(stream, cfg, model, {k:Policy(.5, 2., -1.) for k in "ABCD"}, collect=True)
            records.append((outputs, stream.truth))
        policies, grid, target = calibrate(records, cfg)
        grid.to_csv(runs/"validation_grid.csv", index=False)
        save(params, dict(target=target, policies={k:asdict(v) for k,v in policies.items()}))
    for path in [params, runs/"validation_grid.csv"]:
        shutil.copyfile(path, metrics/path.name)
    settings = json.loads(params.read_text())
    policies = {k:Policy(**p) for k,p in settings["policies"].items()}
    LOG.info("Frozen validation recall target %.4f", settings["target"])
    track_step(cfg, metrics)
    if not (runs/"clips.csv").exists():
        clips, matrix = clip_test(parts["test"], model, cfg)
        matrix.to_csv(runs/"confusion.csv", index=False)
        clips.to_csv(runs/"clips.csv", index=False)
    for f in ["clips.csv","confusion.csv"]:
        shutil.copyfile(runs/f, metrics/f)
    results = {}
    for condition in conditions + ["negative"]:
        path = runs / f"{condition}.json"
        LOG.info("Test condition %s | %s", condition, "cached" if path.exists() else "running")
        if not path.exists():
            stream = Stream(parts["test"], cfg, False, condition)
            result = assess(cfg, condition, stream, model, policies, runs)
            save(path, result)
        results[condition] = json.loads(path.read_text())
        for name in ("events", "annotations"):
            f = f"{name}_{condition}.csv.gz"
            shutil.copyfile(runs/f, metrics/f)
    if (runs/"tracking.csv").exists():
        shutil.copyfile(runs/"tracking.csv", metrics/"tracking.csv")
    pd.DataFrame([r for v in results.values() for r in v["rows"]]).to_csv(metrics/"streams.csv", index=False)
    pd.DataFrame([v["info"] for v in results.values()]).to_csv(metrics/"detector.csv", index=False)
    for name, columns in [("latency",["condition","name","ms"]),
                          ("selection",["condition","name","hz","chosen","first4"])]:
        pd.DataFrame([r for v in results.values() for r in v[name]], columns=columns).to_csv(
            metrics/f"{name}.csv", index=False)
    save(metrics/"examples.json", {k:v["examples"] for k,v in results.items()})
    LOG.info("Finished evaluation, key %s", key)
