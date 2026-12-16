"""Offline feature cache, train-only statistics and a shared, masked CPU MLP."""
from dataclasses import dataclass
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from tqdm import tqdm

from .data import Split, augment, shift
from .dsp import Bank, fisher, ranking

LOG = logging.getLogger(__name__)


def build_features(split: Split, cfg: dict, training: bool, path: Path) -> tuple:
    if path.exists():
        with np.load(path) as cache:
            return tuple(cache[n] for n in ("x", "y", "noise"))
    a, run = cfg["audio"], cfg["run"]
    rng = np.random.default_rng(cfg["seed"] + int(training))
    bank = Bank(a)
    length = a["frame"] * a["frames"]
    repeat = run["repeats"] if training else 2
    go = rng.permutation(split.words[0])[:run["max_go"]]
    other = rng.permutation(split.words[1])[:len(go)*run["ratio"]]
    records = [(0, name, j) for j in range(repeat) for name in go]
    records += [(1, name, i % 4) for i, name in enumerate(other)]
    records += [(2, "", 0)] * (repeat * len(go))
    x = np.empty((len(records), len(bank.coeff), a["groups"]), np.float32)
    noise = np.zeros(x.shape[:2], np.float32)
    y = np.empty(len(x), np.int64)
    for i, (label, name, j) in enumerate(tqdm(records, desc=path.stem, mininterval=3)):
        if label == 2:
            _, _, bed = split.sample_noise(rng, length)
            audio = np.zeros_like(bed) if rng.random() < 0.15 else bed * 10**rng.uniform(-1.5, 0.3)
            bed = audio
        else:
            audio = split.read(name, length)
            bed = None
            if j:
                # Alternate clip-aligned with onset-aligned training views.
                if j % 2:
                    levels = np.abs(audio.reshape(-1, a["frame"])).mean(1)
                    above = np.flatnonzero(levels > max(0.002, 0.12 * levels.max()))
                    if above.size:
                        audio = shift(audio, a["history"] - (above[0]+cfg["detector"]["attack"])*a["frame"])
                audio, bed = augment(audio, split, rng, cfg["train"])
        if bed is not None:
            noise[i] = bank.powers(bed).mean(0)
        x[i], y[i] = bank.group(bank.powers(audio)), label
    tmp = path.with_suffix(".part.npz")
    np.savez(tmp, x=x, y=y, noise=noise)
    tmp.replace(path)
    return x, y, noise


def masked(z: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Neutralize missing normalized features and append one bit per bin."""
    v = np.where(valid[..., None], z, 0.).reshape(*valid.shape[:-1], -1)
    return np.concatenate([v, valid], axis=-1).astype(np.float32)


def masks(rng: np.random.Generator, static: np.ndarray, dynamic: np.ndarray) -> np.ndarray:
    """Random, static or noise-ranked prefixes, each of length 4, 8 or 16."""
    n, bins = dynamic.shape
    kind = rng.integers(3, size=(n, 1))
    order = np.where(kind == 0, np.argsort(rng.random((n, bins)), axis=1),
                     np.where(kind == 1, static, dynamic))
    return np.argsort(order, axis=1) < rng.choice([4, 8, 16], size=(n, 1))


@dataclass
class Model:
    mean: np.ndarray
    std: np.ndarray
    importance: np.ndarray
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray

    @classmethod
    def load(cls, path: Path) -> "Model":
        with np.load(path) as f:
            return cls(**dict(f))

    def logits(self, x: np.ndarray) -> np.ndarray:
        hidden = np.maximum(0., x @ self.w1.T + self.b1)
        return hidden @ self.w2.T + self.b2

    def probability(self, x: np.ndarray) -> np.ndarray:
        logits = self.logits(x)
        ex = np.exp(logits - logits.max(axis=-1, keepdims=True))
        return ex / ex.sum(axis=-1, keepdims=True)

    @property
    def macs(self) -> int:
        return self.w1.size + self.w2.size


def mlp(inputs: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, 3))


def fit(train: Split, validation: Split, cfg: dict, cache: Path, out: Path) -> Model:
    """Balanced-class draws, fixed validation masks, best validation loss checkpoint."""
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "model.npz"
    if checkpoint.exists():
        return Model.load(checkpoint)
    torch.set_num_threads(1)
    torch.manual_seed(cfg["seed"])
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(cfg["seed"])
    t = cfg["train"]
    x, y, p = build_features(train, cfg, True, cache / "train.npz")
    vx, vy, vp = build_features(validation, cfg, False, cache / "validation.npz")
    importance = fisher(x, y)
    mean, std = x.mean(0, dtype=np.float64).astype("f"), x.std(0, dtype=np.float64).astype("f").clip(1e-5)
    x, vx = (x - mean)/std, (vx - mean)/std
    static = np.argsort(-importance, kind="stable")
    dynamic = ranking(importance, p, cfg["noise"])
    val_masks = masks(rng, static, ranking(importance, vp, cfg["noise"]))
    val_x, val_y = torch.from_numpy(masked(vx, val_masks)), torch.from_numpy(vy)
    net = mlp(val_x.shape[1], t["hidden"])
    optimizer = torch.optim.Adam(net.parameters(), lr=t["lr"])
    pools = [np.flatnonzero(y == i) for i in range(3)]
    weights = torch.tensor(len(vy)/(3*np.bincount(vy)), dtype=torch.float32)
    val_loss = nn.CrossEntropyLoss(weight=weights)
    train_loss = nn.CrossEntropyLoss()
    best, stall, rows = np.inf, 0, []
    LOG.info("Training / validation counts %s / %s", np.bincount(y), np.bincount(vy))
    for epoch in range(1, cfg["run"]["epochs"]+1):
        net.train()
        ids = rng.permutation(np.concatenate([rng.choice(group, len(y)//3) for group in pools]))
        features = torch.from_numpy(masked(x[ids], masks(rng, static, dynamic[ids])))
        labels = torch.from_numpy(y[ids])
        correct = total_loss = 0.
        for i in range(0, len(ids), t["batch"]):
            sl = slice(i, i+t["batch"])
            optimizer.zero_grad(set_to_none=True)
            logits = net(features[sl])
            loss = train_loss(logits, labels[sl])
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels[sl])
            correct += float((logits.argmax(1) == labels[sl]).sum())
        net.eval()
        with torch.no_grad():
            logits = net(val_x)
            loss_v = float(val_loss(logits, val_y))
            hit = logits.argmax(1).numpy() == vy
            acc = np.mean([hit[vy == i].mean() for i in range(3)])
        rows.append(dict(epoch=epoch, loss=total_loss/len(ids), val_loss=loss_v,
                         accuracy=correct/len(ids), val_accuracy=acc))
        LOG.info("Epoch %d | loss %.4f | validation %.4f | balanced accuracy %.3f",
                 epoch, rows[-1]["loss"], loss_v, acc)
        if loss_v < best-1e-5:
            best, stall = loss_v, 0
            torch.save(net.state_dict(), out / "best.pt")
        else:
            stall += 1
            if stall >= t["patience"]:
                break
    pd.DataFrame(rows).to_csv(out / "history.csv", index=False)
    net.load_state_dict(torch.load(out / "best.pt", weights_only=True, map_location="cpu"))
    model = Model(mean, std, importance, *(p.detach().numpy() for p in net.parameters()))
    np.testing.assert_allclose(model.logits(val_x.numpy()), net(val_x).detach().numpy(),
                               rtol=1e-5, atol=2e-5)
    np.savez(out / "model.part.npz", **vars(model))
    (out / "model.part.npz").replace(checkpoint)
    return model
