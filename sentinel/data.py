"""Official speaker partitions, source-disjoint noise and amplitude-preserving PCM."""
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import wave

import numpy as np
import pandas as pd

from .download import digest

LABELS = ("GO", "UNKNOWN", "BACKGROUND")
SPLITS = ("train", "validation", "test")
BACKGROUND = {
    "train": ["white_noise", "exercise_bike", "dude_miaowing"],
    "validation": ["running_tap"],
    "test": ["pink_noise", "doing_the_dishes"],
}


def verify(table: pd.DataFrame) -> None:
    if set(table.split) != set(SPLITS) or table.path.duplicated().any():
        raise ValueError("Missing split or duplicate recording")
    if (table.groupby("speaker").split.nunique() != 1).any():
        raise ValueError("Speaker leakage across official splits")


def partition(root: Path) -> pd.DataFrame:
    val, test = [set((root / f"{s}_list.txt").read_text().splitlines())
                 for s in ("validation", "testing")]
    if val & test:
        raise ValueError("Overlapping official lists")
    rows = []
    for p in sorted(root.glob("*/*.wav")):
        if p.parent.name == "_background_noise_":
            continue
        name = p.relative_to(root).as_posix()
        split = "validation" if name in val else "test" if name in test else "train"
        rows.append((name, p.stem.partition("_nohash_")[0], split, int(p.parent.name != "go")))
    table = pd.DataFrame(rows, columns=["path", "speaker", "split", "label"])
    verify(table)
    if not (val | test).issubset(set(table.path)):
        raise ValueError("Incomplete official split lists on disk")
    return table


def pcm(path: Path, rate: int) -> np.ndarray:
    """Decode using a fixed full-scale conversion. Never peak normalize."""
    with wave.open(str(path), "rb") as f:
        if (f.getnchannels(), f.getsampwidth(), f.getframerate()) != (1, 2, rate):
            raise ValueError(f"Expected mono 16-bit {rate} Hz PCM at {path}")
        raw = f.readframes(f.getnframes())
        if len(raw) != 2*f.getnframes() or not raw:
            raise ValueError(f"Empty or truncated WAV at {path}")
        return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.


@dataclass
class Split:
    root: Path
    rate: int
    words: list[list[str]]
    noise: dict[str, np.ndarray]

    def read(self, name: str, length: int) -> np.ndarray:
        x = pcm(self.root / name, self.rate)
        return np.pad(x[:length], (0, max(0, length-len(x))))

    def sample_noise(self, rng: np.random.Generator, length: int) -> tuple[str, int, np.ndarray]:
        name = list(self.noise)[rng.integers(len(self.noise))]
        x = self.noise[name]
        start = int(rng.integers(len(x)-length+1))
        return name, start, x[start:start+length]


def dataset(root: Path, cfg: dict) -> tuple[dict[str, Split], dict]:
    table = partition(root)
    if len(table) != 105829:
        raise ValueError(f"Expected 105829 Speech Commands V2 utterances, found {len(table)}")
    out = root.parent / "manifests"
    out.mkdir(exist_ok=True)
    table.to_csv(out / "speech.csv", index=False)
    parts, stats, seen = {}, {}, set()
    rate = cfg["audio"]["rate"]
    for s in SPLITS:
        df = table[table.split == s]
        words = [df.path[df.label == i].tolist() for i in (0, 1)]
        sources = [(root / "_background_noise_" / (name+".wav"), "Speech Commands V2")
                   for name in BACKGROUND[s]]
        for ext in cfg["external"]:
            if ext["split"] not in SPLITS or not ext["attribution"].strip():
                raise ValueError("External noise requires a valid split and attribution")
            if ext["split"] == s:
                sources.append((Path(ext["path"]), ext["attribution"]))
        noise, details = {}, {}
        for p, credit in sources:
            h = digest(p)
            if h in seen or p.name in noise:
                raise ValueError(f"Duplicate background recording: {p.name}")
            seen.add(h)
            noise[p.name] = pcm(p, rate)
            if len(noise[p.name]) < cfg["evaluation"]["slot_frames"]*cfg["audio"]["frame"]:
                raise ValueError(f"Short background recording: {p.name}")
            details[p.name] = dict(seconds=len(noise[p.name])/rate, sha256=h, attribution=credit)
        stats[s] = dict(speakers=df.speaker.nunique(), GO=len(words[0]), UNKNOWN=len(words[1]),
                        background_sources=details)
        parts[s] = Split(root, rate, words, noise)
    (out / "splits.json").write_text(json.dumps(stats, indent=2))
    return parts, stats


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x*x, dtype=np.float64)))


def noise_gain(x: np.ndarray, noise: np.ndarray, snr: float) -> float:
    """Scale the additive component only. Leave silent input unchanged."""
    if rms(noise) == 0:
        raise ValueError("SNR undefined for silent interference")
    return rms(x) / rms(noise) * 10.**(-snr / 20.)


def mix(x: np.ndarray, noise: np.ndarray, snr: float) -> np.ndarray:
    return x + noise * noise_gain(x, noise, snr)


def shift(x: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros_like(x)
    if abs(n) < len(x):
        out[max(0, n):len(x)+min(0, n)] = x[max(0, -n):len(x)-max(0, n)]
    return out


def augment(x: np.ndarray, data: Split, rng: np.random.Generator, cfg: dict
            ) -> tuple[np.ndarray, np.ndarray]:
    """Training-only transforms. Return the actual additive bed for mask sampling."""
    extent = int(data.rate * cfg["shift_ms"]/1000)
    x = shift(x, int(rng.integers(-extent, extent+1)))
    x *= 10**(rng.uniform(-cfg["gain_db"], cfg["gain_db"])/20)
    if rng.random() < cfg["silence_probability"]:
        n = int(rng.integers(1, data.rate//20))
        i = rng.integers(len(x)-n)
        x[i:i+n] = 0.
    interference = np.zeros_like(x)
    if rng.random() < cfg["competition_probability"]:
        other = data.words[1][rng.integers(len(data.words[1]))]
        speech = data.read(other, len(x))
        if rms(speech):
            interference += speech * noise_gain(x, speech, rng.uniform(5, 20))
    if rng.random() < cfg["noise_probability"]:
        _, _, bed = data.sample_noise(rng, len(x))
        if rms(bed):
            interference += bed * noise_gain(x, bed, rng.choice(cfg["snrs"]))
    return x + interference, interference
