"""Floating-point selective analysis. Each column keeps its physical bin ID."""
import numpy as np
from numba import njit


@njit(cache=True)
def recurrence(frames: np.ndarray, coeff: np.ndarray, window: np.ndarray) -> np.ndarray:
    """One Goertzel recurrence per input sample and requested frequency."""
    out = np.empty((len(frames), len(coeff)), np.float64)
    s1 = np.zeros(len(coeff))
    s2 = np.zeros(len(coeff))
    for k in range(len(frames)):
        s1[:] = 0
        s2[:] = 0
        for j in range(len(window)):
            v = frames[k, j] * window[j]
            for i in range(len(coeff)):
                s0 = v + coeff[i] * s1[i] - s2[i]
                s2[i], s1[i] = s1[i], s0
        for i in range(len(coeff)):
            out[k, i] = max(0., s1[i]**2 + s2[i]**2 - coeff[i]*s1[i]*s2[i])
    return out


class Bank:
    """Symmetric Hann divided by its sum. Power is squared complex DFT amplitude."""
    def __init__(self, audio: dict):
        self.a = audio
        self.coeff = 2 * np.cos(2 * np.pi * np.array(audio["bins"]) / audio["rate"])
        win = np.hanning(audio["frame"])
        self.window = win / win.sum()

    def reference(self, frame: np.ndarray, index: int) -> float:
        c = self.coeff[index]
        s1 = s2 = 0.
        for sample, weight in zip(frame, self.window, strict=True):
            s0 = sample * weight + c*s1 - s2
            s2, s1 = s1, s0
        return max(0., s1*s1 + s2*s2 - c*s1*s2)

    def powers(self, audio: np.ndarray, ids: np.ndarray | None = None) -> np.ndarray:
        coeff = self.coeff if ids is None else self.coeff[ids]
        return recurrence(audio.reshape(-1, len(self.window)), coeff, self.window)

    def group(self, power: np.ndarray) -> np.ndarray:
        """Return frequency-major mean log powers, with shape (frequencies, groups)."""
        a = self.a
        return np.log(power + a["log_floor"]).reshape(a["groups"], -1, power.shape[1]).mean(1).T


def fisher(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """GO vs all negatives. Average per-group Fisher scores."""
    pos, neg = x[y == 0], x[y != 0]
    return (((pos.mean(0)-neg.mean(0))**2) / (pos.var(0)+neg.var(0)+1e-8)).mean(1)


def ranking(importance: np.ndarray, power: np.ndarray, cfg: dict) -> np.ndarray:
    """Stable descending order with ties resolved by original frequency index."""
    axis = -1
    measure = np.median if cfg["normalization"] == "median" else np.mean
    scale = np.maximum(1e-12, measure(power, axis=axis, keepdims=True))
    score = importance / (1.0 + cfg["strength"] * power / scale)
    return np.argsort(-score, axis=axis, kind="stable")


class Noise:
    """Refresh a single bin every period eligible frames. Age in wall-clock frames."""
    def __init__(self, bank: Bank, cfg: dict):
        self.bank, self.cfg = bank, cfg
        self.power = np.zeros_like(bank.coeff)
        self.age_limit = cfg["stale"]
        self.last = np.full(len(self.power), -self.age_limit-1, dtype=int)
        self.eligible = self.refreshes = 0

    def refresh(self, frame: np.ndarray, k: int, reset: bool = False) -> None:
        if reset:
            self.last.fill(-self.age_limit-1)
            self.eligible = 0
        due = self.eligible % self.cfg["period"] == 0
        self.eligible += 1
        if due:
            i = self.refreshes % len(self.power)
            p = self.bank.powers(frame, np.array([i]))[0, 0]
            beta = 1. if k - self.last[i] > self.age_limit else self.cfg["beta"]
            self.power[i] += beta * (p - self.power[i])
            self.last[i] = k
            self.refreshes += 1

    def snapshot(self, k: int) -> np.ndarray:
        fresh = k - self.last <= self.age_limit
        # A missing bin should receive a neutral noise penalty, not a quiet-bin bonus.
        default = np.median(self.power[fresh]) if fresh.any() else 0.
        return np.where(fresh, self.power, default)
