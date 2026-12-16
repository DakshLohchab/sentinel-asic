"""Deterministic stimuli. Generation can see sources, inference only receives frames."""
from collections.abc import Iterator
import numpy as np

from .data import Split, mix, noise_gain, rms


class Stream:
    """Produce one slot at a time and record sample-indexed provenance."""
    def __init__(self, split: Split, cfg: dict, validation: bool, condition: str):
        self.data, self.cfg, self.condition = split, cfg, condition
        self.validation = validation
        self.annotations = []

    def __iter__(self) -> Iterator[np.ndarray]:
        self.annotations.clear()
        cfg = self.cfg
        a, ev = cfg["audio"], cfg["evaluation"]
        slot = ev["slot_frames"] * a["frame"]
        start = cfg["detector"]["startup"] * a["frame"]
        length = a["rate"]
        if start + length > slot:
            raise ValueError("Increase slot_frames to fit speech and pre-roll")
        negative = self.condition == "negative"
        rng = np.random.default_rng(cfg["seed"] + (70 if self.validation else 80) + int(negative))
        go, other = [rng.permutation(names) for names in self.data.words]
        if negative:
            n = int(np.ceil(cfg["run"]["negative_hours"]*3600 * a["rate"]/slot))
            labels = rng.choice([1, 2], n, p=[0.65, 0.35])
        else:
            count = min(len(go), cfg["run"]["validation_go" if self.validation else "eval_go"])
            labels = rng.permutation(np.repeat([0, 1, 2], count))
        gi = ui = 0
        for i, label in enumerate(labels):
            name = competitor = ""
            source, offset, noise = self.data.sample_noise(rng, slot)
            if label == 0:
                name = str(go[gi])
                gi += 1
            elif label == 1:
                name = str(other[ui % len(other)])
                ui += 1
            snr = (str(rng.choice(ev["snrs"])) if negative else self.condition)
            if name:
                speech = self.data.read(name, length)
                if negative and rng.random() < 0.25:
                    competitor = str(other[rng.integers(len(other))])
                    other_speech = self.data.read(competitor, length)
                    if rms(other_speech):
                        speech = mix(speech, other_speech, 6)
                gain = 0. if snr == "clean" else noise_gain(speech, noise[start:start+length], float(snr))
                block = noise * gain
                block[start:start+length] += speech
            else:
                gain = 0. if rng.random() < 0.20 else float(10**rng.uniform(-1.5, 0.2))
                block = noise * gain
            self.annotations.append(dict(slot=i, onset=i*slot+start, label=int(label), speech=name,
                                         competitor=competitor, source=source, offset=offset,
                                         noise_gain=gain, snr=snr))
            yield block

    @property
    def truth(self) -> np.ndarray:
        return np.array([r["onset"] for r in self.annotations if r["label"] == 0], dtype=np.int64)
