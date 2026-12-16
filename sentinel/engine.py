"""Online inference and comparison harness. Only A sees continuous full powers."""
from collections.abc import Iterable
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .activity import Collector, Detector
from .dsp import Bank, Noise, ranking
from .learn import Model, masked


@dataclass
class Work:
    frames: int = 0
    candidate_bins: int = 0
    bin_frames: int = 0
    refreshes: int = 0
    classifications: int = 0
    candidates: int = 0
    rankings: int = 0
    ring_reads: int = 0
    ring_writes: int = 0
    candidate_writes: int = 0
    detector_updates: int = 0
    triggers: int = 0
    control_checks: int = 0
    window_reads: int = 0
    window_writes: int = 0

    def report(self, a: dict, model: Model) -> dict:
        rec = (self.bin_frames+self.refreshes)*a["frame"]
        macs = self.classifications * model.macs
        duration = self.frames*a["frame"]/a["rate"]
        # Sum counts of explicitly enumerated operations. This is not a cycle estimate.
        operations = (rec + macs + self.rankings*len(a["bins"]) + self.detector_updates
                      + self.control_checks + self.ring_reads + self.ring_writes
                      + self.candidate_writes + self.window_reads + self.window_writes
                      + self.refreshes)
        return dict(**vars(self), recurrences=rec, classifier_macs=macs,
                    mean_bins=self.candidate_bins/max(1, self.candidates),
                    recurrence_rate=rec/duration, tracked_ops=operations,
                    ops_per_second=operations/duration, seconds=duration)


@dataclass(frozen=True)
class Policy:
    threshold: float
    margin: float
    reject: float

    def decide(self, p: float, gap: float, stage: int) -> bool | None:
        if stage == 16:
            return p >= self.threshold
        if p >= self.threshold and gap >= self.margin:
            return True
        if p < self.threshold and p <= self.reject and gap <= -self.margin:
            return False
        return None


class Cache:
    """One candidate. A true bit means that bin's normalized features are final."""
    def __init__(self, bank: Bank, model: Model, audio: np.ndarray, work: Work):
        self.bank, self.model, self.audio, self.work = bank, model, audio, work
        self.z = np.zeros_like(model.mean)
        self.valid = np.zeros(len(self.z), dtype=bool)

    def compute(self, indices: np.ndarray) -> None:
        if len(np.unique(indices)) != len(indices):
            raise ValueError("Duplicate bin in request")
        new = indices[~self.valid[indices]]
        if len(new):
            values = self.bank.group(self.bank.powers(self.audio, new))
            self.z[new] = (values-self.model.mean[new])/self.model.std[new]
            self.valid[new] = True
            self.work.bin_frames += len(new) * self.bank.a["frames"]
            self.work.candidate_bins += len(new)
            self.work.window_reads += len(self.audio)


def score(prob: np.ndarray) -> tuple[float, float]:
    return float(prob[0]), float(prob[0] - max(prob[1:]))


class Engine:
    """B, C or D. Rank at the trigger, before consuming any post-trigger audio."""
    def __init__(self, kind: str, bank: Bank, model: Model, cfg: dict, policy: Policy):
        self.kind, self.bank, self.model, self.cfg = kind, bank, model, cfg
        self.policy, self.work = policy, Work()
        self.order = np.argsort(-model.importance, kind="stable")
        if kind == "B":
            self.order = np.arange(len(bank.coeff))
        self.trace = []
        self.chosen = np.zeros(len(bank.coeff), dtype=np.int64)
        self.top = self.chosen.copy()
        self.exits = {4: 0, 8: 0, 16: 0}

    def begin(self, noise: np.ndarray | None) -> None:
        if self.kind == "D":
            self.order = ranking(self.model.importance, noise, self.cfg["noise"])
            self.work.rankings += 1

    def infer(self, audio: np.ndarray) -> bool:
        self.work.candidates += 1
        cache = Cache(self.bank, self.model, audio, self.work)
        self.trace = []
        for stage in ((16,) if self.kind == "B" else (4, 8, 16)):
            cache.compute(self.order[:stage])
            p, margin = score(self.model.probability(masked(cache.z, cache.valid)))
            self.work.classifications += 1
            self.work.control_checks += 1
            self.trace.append((p, margin))
            decision = self.policy.decide(p, margin, stage)
            if decision is not None:
                self.exits[stage] += 1
                self.chosen += cache.valid
                self.top[self.order[:4]] += 1
                return decision
        raise RuntimeError("Unresolved decision")


class Interrupts:
    """Cooldown suppresses duplicate output interrupts only. Monitoring continues."""
    def __init__(self, cooldown: int):
        self.cooldown = cooldown
        self.wakes = []
        self.suppressed = 0

    def emit(self, sample: int) -> None:
        if self.wakes and sample-self.wakes[-1] < self.cooldown:
            self.suppressed += 1
        else:
            self.wakes.append(sample)


def simulate(blocks: Iterable[np.ndarray], cfg: dict, model: Model, policies: dict[str, Policy],
             collect: bool = False, trace_frames: int = 0) -> tuple[dict, dict]:
    """Consume contiguous whole frames in order. A, B, C and D never share powers.

    Identical detector/ring state and D noise tracking are simulated once; logical
    costs are charged in full to each architecture. Decisions use sample clocks.
    """
    a, d = cfg["audio"], cfg["detector"]
    size, steps = a["frame"], a["frames"]
    stride = cfg["evaluation"]["stride"]
    monitor, capture = Detector(d), Collector(a)
    bank = Bank(a)
    noise = Noise(bank, cfg["noise"])
    engines = {n: Engine(n[0], bank, model, cfg, p) for n, p in policies.items() if n != "A"}
    dynamic = any(n.startswith("D") for n in policies)
    alarms = {n: Interrupts(d["cooldown"]*size) for n in policies}
    predictions = {n: [] for n in policies}
    traces, triggers, accepted = [], [], []
    continuous = Work()
    history = np.zeros((steps, len(bank.coeff)))
    valid = np.ones(len(bank.coeff), dtype=bool)
    k = 0
    start = perf_counter()
    examples = {}
    for block in blocks:
        for frame in block.reshape(-1, size):
            k += 1
            end = k * size
            if "A" in policies:
                history[(k-1) % steps] = bank.powers(frame)[0]
                continuous.bin_frames += len(bank.coeff)
                continuous.window_writes += len(bank.coeff)
                if k >= steps and (k-steps) % stride == 0:
                    powers = np.roll(history, -(k % steps), axis=0)
                    z = (bank.group(powers)-model.mean)/model.std
                    p, gap = score(model.probability(masked(z, valid)))
                    continuous.classifications += 1
                    continuous.candidates += 1
                    continuous.control_checks += 1
                    continuous.candidate_bins += len(valid)
                    continuous.window_reads += history.size
                    if collect:
                        predictions["A"].append((end, [(p, gap)]))
                    if policies["A"].decide(p, gap, 16):
                        alarms["A"].emit(end)
            if not engines:
                continue
            edge, bg, reset = monitor.step(float(np.abs(frame).sum()/size))
            if edge:
                triggers.append(end)
                if capture.pos == 0:
                    accepted.append(end)
                    snapshot = noise.snapshot(k) if dynamic else None
                    for engine in engines.values():
                        engine.begin(snapshot)
            if dynamic and bg and not capture.pos and not edge:
                noise.refresh(frame, k, reset)
            if k <= trace_frames:
                traces.append([k, monitor.level, monitor.floor, monitor.threshold, int(edge),
                               *noise.snapshot(k).tolist()])
            candidate = capture.push(frame, edge)
            if candidate is not None:
                for name, engine in engines.items():
                    if engine.infer(candidate.audio):
                        alarms[name].emit(end)
                    if collect:
                        predictions[name].append((end, engine.trace))
                    if len(engine.trace) > len(examples.get(name, {}).get("trace", [])):
                        examples[name] = dict(end=end, order=engine.order.tolist(), trace=engine.trace)
    if not k:
        raise ValueError("No complete frames")
    elapsed = perf_counter() - start
    outputs = {}
    for name, alarm in alarms.items():
        work = continuous
        if name != "A":
            e = engines[name]
            work = e.work
            work.detector_updates = k
            work.triggers = len(triggers)
            work.ring_reads = capture.accepted * a["history"]
            work.ring_writes = capture.samples
            work.candidate_writes = work.candidates*capture.size + capture.pos
            work.refreshes = noise.refreshes if name.startswith("D") else 0
        work.frames = k
        outputs[name] = dict(work=work.report(a, model), wakes=alarm.wakes, suppressed=alarm.suppressed,
                             scores=predictions[name], example=examples.get(name),
                             exits={} if name == "A" else e.exits,
                             chosen=[] if name == "A" else e.chosen.tolist(),
                             first4=[] if name == "A" else e.top.tolist())
    return outputs, dict(triggers=triggers, accepted=accepted, trace=traces,
                         recoveries=monitor.recoveries, runtime=elapsed, samples=k*size)


def wav_frames(path, cfg: dict) -> Iterable[np.ndarray]:
    """Live-compatible WAV reader. Ignore the final incomplete frame at EOF."""
    import wave
    a = cfg["audio"]
    with wave.open(str(path), "rb") as f:
        if (f.getframerate(), f.getsampwidth(), f.getnchannels()) != (a["rate"], 2, 1):
            raise ValueError("Expected mono 16-bit PCM at configured rate")
        while True:
            block = f.readframes(a["frame"])
            if len(block) != 2*a["frame"]:
                break
            yield np.frombuffer(block, "<i2").astype(np.float32)/32768.
