"""Causal amplitude detector and sample-accurate candidate acquisition."""
from dataclasses import dataclass
import numpy as np


class Ring:
    def __init__(self, capacity: int):
        self.data = np.zeros(capacity, np.float32)
        self.next = 0

    def reset(self) -> None:
        self.next = 0
        self.data.fill(0)

    def write(self, block: np.ndarray) -> None:
        if len(block) >= len(self.data):
            self.data[:] = block[-len(self.data):]
            self.next = 0
            return
        n = min(len(block), len(self.data) - self.next)
        self.data[self.next:self.next+n] = block[:n]
        self.data[:len(block)-n] = block[n:]
        self.next = (self.next + len(block)) % len(self.data)

    def read(self) -> np.ndarray:
        return np.concatenate((self.data[self.next:], self.data[:self.next]))


class Detector:
    """Freeze the floor on attacks and ordinary speech. Relearn after a long hold."""
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.k = self.above = self.below = self.held = self.recoveries = 0
        self.active = False
        self.floor = self.threshold = self.level = 0.
        self.recovery = 0

    def step(self, level: float) -> tuple[bool, bool, bool]:
        """Return (confirmed edge, eligible background, recovery edge)."""
        c = self.cfg
        self.k += 1
        self.level = level
        self.threshold = c["gain"] * self.floor + c["delta"]
        if self.k <= c["startup"]:
            self.floor += (level - self.floor) / self.k
            return False, True, False
        if self.recovery:
            self.floor += c["recovery_alpha"] * (level - self.floor)
            self.recovery -= 1
            return False, True, False
        if self.active:
            self.held += 1
            self.below = self.below + 1 if level < self.threshold*c["hysteresis"] else 0
            if self.below >= c["release"]:
                self.active = False
                self.below = self.held = 0
            elif self.held >= c["timeout"]:
                self.active = False
                self.below = self.held = 0
                self.recoveries += 1
                self.recovery = c["startup"]
                return False, True, True
            return False, False, False
        if level > self.threshold:
            self.above += 1
            if self.above >= c["attack"]:
                self.above = 0
                self.active = True
                return True, False, False
            return False, False, False
        self.above = 0
        self.floor += c["alpha"] * (level - self.floor)
        return False, True, False


@dataclass
class Candidate:
    trigger: int  # exclusive end of confirming frame, in samples
    end: int
    audio: np.ndarray


class Collector:
    """One in-flight event. History INCLUDES the confirming frame."""
    def __init__(self, audio: dict):
        self.ring = Ring(audio["history"])
        self.size = audio["frame"] * audio["frames"]
        self.audio = np.empty(self.size, np.float32)
        self.pos = self.samples = self.trigger = self.accepted = 0

    def push(self, frame: np.ndarray, trigger: bool) -> Candidate | None:
        self.ring.write(frame)
        self.samples += len(frame)
        if self.pos:
            self.audio[self.pos:self.pos+len(frame)] = frame
            self.pos += len(frame)
            if self.pos == self.size:
                self.pos = 0
                return Candidate(self.trigger, self.samples, self.audio.copy())
        elif trigger:
            self.trigger = self.samples
            self.pos = len(self.ring.data)
            self.audio[:self.pos] = self.ring.read()
            self.accepted += 1
        return None
