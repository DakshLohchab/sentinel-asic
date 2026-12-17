"""Split reservation, continuous stimulus generation, and offline scoring."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
from ..data import BACKGROUND, Split, partition, pcm, rms
from ..download import prepare, digest

FS, FRAME, SIZE = 16000, 256, 16384


def bucket(speaker: str, count: int) -> int:
    return int(sha256(("phase11/"+speaker).encode()).hexdigest(),16) % count


def reserve(table: pd.DataFrame) -> pd.Series:
    """Assign whole speakers once. Never redraw from the resulting cohorts."""
    roles = table.split.copy()
    val = table.split == "validation"
    roles[val] = table.speaker[val].map(lambda s: ("dev","cal")[bucket(s,2)])
    roles[(table.split=="test") & (table.speaker.map(lambda s: bucket(s,5))==0)] = "unused"
    if (roles.groupby(table.speaker).nunique()>1).any():
        raise ValueError("Speaker overlap")
    return roles


def corpus(dest: Path) -> dict[str,Split]:
    root = prepare(Path("data"))
    table = partition(root)
    table["role"] = reserve(table)
    if len(table)!=105829:
        raise ValueError("Incomplete V2 archive")
    summary, parts = {}, {}
    for role, df in table.groupby("role"):
        words = [df.path[df.label==i].tolist() for i in (0,1)]
        summary[role] = dict(speakers=df.speaker.nunique(),go=len(words[0]),other=len(words[1]),
                             files_sha=sha256("\n".join(sorted(df.path)).encode()).hexdigest())
        if role=="unused":
            continue
        src = BACKGROUND["validation" if role in {"dev","cal"} else role]
        noise, provenance = {}, {}
        for name in src:
            path = root/"_background_noise_"/(name+".wav")
            x = pcm(path,FS)
            lo,hi = (0,len(x)//2) if role=="dev" else (len(x)//2,len(x)) if role=="cal" else (0,len(x))
            noise[name] = x[lo:hi]
            provenance[name] = dict(start=lo,end=hi,sha=digest(path))
        summary[role]["noise"] = provenance
        parts[role] = Split(root,FS,words,noise)
    path = dest/"partitions.json"
    content = json.dumps(summary,indent=2,sort_keys=True)
    if path.exists() and path.read_text()!=content:
        raise ValueError("Partition changed. Preserve prior results and use a new output directory.")
    path.write_text(content)
    return parts


def bounds(x: np.ndarray) -> tuple[int,int]:
    """Approximate utterance extent. Source annotation only, never used by a gate."""
    n = len(x)//160
    levels = np.abs(x[:n*160].reshape(n,160)).mean(1)
    active = np.flatnonzero(levels > max(.001, .12*levels.max()))
    if len(active)==0:
        return 0,len(x)
    return int(active[0]*160),int((active[-1]+1)*160)


def circular(x: np.ndarray, fade: int=1024) -> np.ndarray:
    """Join the end and beginning by an equal-power overlap, continuous at wrap."""
    if len(x)<3*fade:
        raise ValueError("Background source too short for crossfade")
    angle = np.linspace(0,np.pi/2,fade,dtype=np.float32)
    return np.r_[x[-fade:]*np.cos(angle)+x[:fade]*np.sin(angle), x[fade:-fade]]


def tapered(x: np.ndarray) -> np.ndarray:
    y = x.copy()
    ramp = np.linspace(0,1,80)
    y[:80] *= ramp
    y[-80:] *= ramp[::-1]
    return y


@dataclass(frozen=True)
class Word:
    start: int
    onset: int
    end: int
    path: str
    go: bool
    scene: str
    snr: str
    level: float


class Benchmark:
    """One contiguous timeline, yielded in blocks. Clocks are absolute sample offsets."""
    def __init__(self, data: Split, cfg: dict, role: str, condition: str,
                 removed: bool=False, seconds: float | None=None):
        self.data,self.cfg,self.role,self.condition = data,cfg,role,str(condition)
        self.removed,self.seconds = removed,seconds
        self.words: list[Word] = []
        self.samples = self.over = self.close = 0

    @property
    def targets(self) -> list[Word]:
        return [w for w in self.words if w.go]

    def __iter__(self) -> Iterator[np.ndarray]:
        self.words.clear()
        self.samples = self.over = self.close = 0
        bench = self.cfg["benchmark"]
        negative = self.condition=="negative"
        seed = self.cfg["seed"]+100*["train","dev","cal","test"].index(self.role)+int(negative)
        rng = np.random.default_rng(seed)
        go, other = [rng.permutation(v).tolist() for v in self.data.words]
        target_count = min(len(go), bench.get(self.role+"_words",len(go)))
        chunk = bench["chunk_seconds"]*FS
        assert chunk%FRAME==0
        limit = self.seconds or bench["final_hours" if self.role=="test" else "calibration_hours"]*3600
        tapes = [circular(n) for n in self.data.noise.values()]
        cursors = [int(rng.integers(len(t))) for t in tapes]
        # Keep a continuous multi-source bed. No target-dependent change in the paired run.
        tapes = [t/max(rms(t),1e-8) for t in tapes]
        go_i = other_i = episode = 0
        while (self.samples<limit*FS if negative else go_i<target_count):
            length = min(chunk,int(np.ceil((limit*FS-self.samples)/FRAME))*FRAME) if negative else chunk
            bed = np.zeros(length,np.float32)
            for j,tape in enumerate(tapes):
                pos = cursors[j]
                bed += np.resize(np.roll(tape,-pos),length)/np.sqrt(len(tapes))
                cursors[j] = (pos+length)%len(tape)
            audio = np.zeros_like(bed)
            start = int(rng.uniform(.65,1.35)*FS)
            base = 0. if self.condition=="clean" else .012
            gains = [(0,base)]
            while start+3*FS<length and (negative or go_i<target_count):
                kind = episode%6
                flags = [[True],[False],[True,True],[False,True],[True],[False,False]][kind]
                if negative:
                    flags = [False]*len(flags)
                scene = ["single","other","close","after_other","after_sound","mixture"][kind]
                gap = int(rng.uniform(.65,1.16)*FS)
                if kind==5:
                    gap = int(rng.uniform(.12,.46)*FS)
                snr = str(rng.choice(self.cfg["snrs"])) if negative else self.condition
                stop = start+FS+gap*(len(flags)-1)
                ref = np.zeros(stop-start,np.float32)
                for i, is_go in enumerate(flags):
                    is_go = is_go and go_i<target_count
                    if is_go:
                        path = go[go_i]
                        go_i += 1
                    else:
                        path = other[other_i%len(other)]
                        other_i += 1
                    x = tapered(self.data.read(path, FS))
                    lo, hi = bounds(x)
                    at = start+gap*i
                    ref[at-start:at-start+FS] += x
                    absolute = self.samples+at
                    self.words.append(Word(absolute,absolute+lo,absolute+hi,path,is_go,scene,snr,rms(x)))
                    if not (is_go and self.removed):
                        audio[at:at+FS] += x
                if kind==4:
                    # Independent tapered acoustic transient immediately before speech.
                    burst = rng.normal(0,.06,3200)*np.hanning(3200)
                    audio[start-4160:start-960] += burst
                level = 0 if snr=="clean" else rms(ref)*10**(-int(snr)/20)/max(rms(bed[start:stop]),1e-8)
                gains.extend([(start,level),(stop-1,level)])
                start = stop+int(rng.uniform(.38,1.57)*FS)
                episode += 1
            gains.append((length-1,base))
            xp,fp = zip(*gains)
            bed *= np.interp(np.arange(length),xp,fp)
            audio += bed
            self.over += int(np.count_nonzero(np.abs(audio)>1))
            self.samples += length
            yield audio

    def summary(self) -> dict:
        return dict(role=self.role, condition=self.condition, removed=self.removed, samples=self.samples,
                    hours=self.samples/FS/3600,over_fs=self.over, words=len(self.words),
                    unique_words=len({w.path for w in self.words}),go_removed_or_present=len(self.targets),
                    close_go=sum(w.go and w.scene=="close" for w in self.words))


def match(words: list[Word], wakes: list[int], limits: list[float]) -> tuple[dict[int,int],list[int]]:
    """Map word index to wake index. Oldest unmatched wins in an overlap."""
    low,high = [round(s*FS) for s in limits]
    i = 0
    matches,extras = {},[]
    for j,t in enumerate(wakes):
        while i<len(words) and t>words[i].start+high:
            i+=1
        if i<len(words) and t>=words[i].start+low:
            matches[i] = j
            i+=1
        else:
            extras.append(j)
    return matches,extras
