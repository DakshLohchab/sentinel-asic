"""Checkpointable sampling and training. All data arguments here are train-only."""

from collections import Counter
from copy import deepcopy
import math
import numpy as np
import torch
from .network import CNN, Front
from .stream import score
from .scenes import bounds, scenes, rms


class Draw:
    def __init__(self, data, seed):
        self.rng = np.random.default_rng(seed)
        self.order = []
        self.draws = Counter()
        self.stats = Counter()
        self.hard = []

    def broad(self, data):
        if not self.order:
            self.order = self.rng.permutation(data.words[1]).tolist()
            self.stats["cycles"] += 1
        path = self.order.pop()
        self.draws[path] += 1
        return path

    def batch(self, data, count):
        rng = self.rng
        hard = 15 * count // 100 if self.hard else 0
        examples = []
        labels = []
        for pos in range(count):
            y = 0 if pos < count // 5 else 1 if pos < count * 4 // 5 else 2
            labels.append(y)
            self.stats[str(y)] += 1
            if count // 5 <= pos < count // 5 + hard:
                examples.append(self.hard[int(rng.integers(len(self.hard)))])
                self.stats["mined"] += 1
                continue
            bed = data.sample_noise(rng, 16384)[2].copy()
            if y == 2:
                examples.append(
                    bed * (0 if rng.random() < 0.1 else 10 ** rng.uniform(-1, 0.2))
                )
                continue
            path = (
                data.words[0][rng.integers(len(data.words[0]))]
                if not y
                else self.broad(data)
            )
            x = data.read(path, 16000)
            lo, hi = bounds(x)
            # Draw a phase in a longer train timeline. Extract only its past.
            delay = int(rng.integers(0, 4097) if not y else rng.integers(-4096, 8193))
            if not y:
                delay = min(delay, int(16384 - 0.9 * (hi - lo)))
            if not y and pos % 4 == 0:
                # Keep the native aligned clip when the endpoint is eligible.
                delay = min(4096, 16384 - hi)
            if y and delay <= lo - hi:
                # Reject a speech label on a crop with no visible speech.
                delay = 0
            start = 16384 - hi - delay
            audio = np.zeros(16384, "f")
            l = max(0, -start)
            r = min(len(x), 16384 - start)
            if r > l:
                audio[start + l : start + r] = x[l:r]
            self.stats["truncated"] += int(start + lo < 0 or start + hi > 16384)
            if rng.random() < 0.8:
                audio *= 10 ** rng.uniform(-0.3, 0.3)
                if rng.random() < 0.8:
                    support = slice(max(0, start + lo), max(0, min(16384, start + hi)))
                    if len(audio[support]):
                        audio += bed * (
                            rms(audio[support])
                            / max(1e-8, rms(bed[support]))
                            * 10 ** (-rng.choice([20, 10, 0, -5]) / 20)
                        )
            if pos % 4 == 1:
                # Roll an earlier independent train distractor through the same
                # endpoint. Mask overlap by retaining only separated examples.
                other = data.words[1][rng.integers(len(data.words[1]))]
                distractor = data.read(other, 16000)
                left, right = bounds(distractor)
                gap = int(rng.integers(0, 2049))
                end = start + lo - gap
                if end > 0 and end >= right - left:
                    audio[end - (right - left) : end] += distractor[
                        left:right
                    ] * 10 ** rng.uniform(-0.3, 0.3)
                    self.stats["paired_context"] += 1
            self.stats["over_fs"] += int((abs(audio) > 1).any())
            examples.append(audio)
        return torch.tensor(np.stack(examples), dtype=torch.float32), torch.tensor(
            labels
        )

    def mask(self, x):
        for row in x:
            if self.rng.random() < 0.5:
                for axis, max_size in ((0, 4), (1, 3)):
                    n = int(self.rng.integers(max_size + 1))
                    i = int(self.rng.integers(row.size(axis) - n + 1))
                    row.narrow(axis, i, n).zero_()
        return x


@torch.no_grad()
def mine(net, front, train):
    candidates = []
    for audio, _, meta, _ in scenes(train, "train", "W3", 2):
        x = torch.from_numpy(audio).unfold(0, 16384, 2048)
        z = torch.cat([score(net(front(batch)[:, None])) for batch in x.split(64)])
        offset = meta[0]["start"] // 960000 * 960000
        for i in z.argsort(descending=True).tolist():
            start = i * 2048 + offset
            words = [
                m["path"]
                for m in meta
                if m["onset"] < start + 16384 and m["end"] > start
            ]
            if len(words) == 1:
                candidates.append((float(z[i]), words[0], start, x[i].numpy()))
    pool = []
    speakers = Counter()
    clips = set()
    times = []
    for _, name, t, sample in sorted(candidates, key=lambda a: -a[0]):
        speaker = name.split("/")[1].split("_nohash_")[0]
        if (
            name in clips
            or speakers[speaker] >= 2
            or any(abs(t - u) < 16384 for u in times)
        ):
            continue
        speakers[speaker] += 1
        clips.add(name)
        times.append(t)
        pool.append(sample.copy())
    return pool


def atomic(payload, path):
    tmp = path.with_suffix(".partial")
    torch.save(payload, tmp)
    tmp.replace(path)


def fit(data, cfg, out, key, validate, stop=None, factory=None):
    path = out / "resume.pt"
    seed = cfg["seeds"][0]
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    net, front = factory() if factory else (CNN(), Front())
    opt = torch.optim.AdamW(net.parameters(), weight_decay=cfg["decay"])
    draw = Draw(data, seed)
    history = []
    best = None
    if path.exists():
        # Local checkpoints only. Refuse external or incompatible state.
        saved = torch.load(path, weights_only=False, map_location="cpu")
        if saved["key"] != key:
            raise ValueError("incompatible training state")
        net.load_state_dict(saved["net"])
        front.load_state_dict(saved["front"])
        opt.load_state_dict(saved["optimizer"])
        draw, history, best = saved["draw"], saved["history"], saved["best"]
        torch.set_rng_state(saved["torch"])
    else:
        front.fit(Draw(data, seed + 100).batch(data, 5 * cfg["batch"])[0])
    for epoch in range(len(history) + 1, (stop or cfg["epochs"]) + 1):
        warm = cfg["warmup"]
        lr = (
            cfg["lr"] * epoch / warm
            if epoch <= warm
            else cfg["floor"]
            + (cfg["lr"] - cfg["floor"])
            * 0.5
            * (
                1
                + math.cos(
                    math.pi
                    * (epoch - warm)
                    / (cfg.get("decay_epochs", cfg["epochs"]) - warm)
                )
            )
        )
        opt.param_groups[0]["lr"] = lr
        loss = 0.0
        net.train()
        for _ in range(cfg["updates"]):
            audio, y = draw.batch(data, cfg["batch"])
            opt.zero_grad(set_to_none=True)
            features = front(audio)
            if cfg.get("mask", True):
                draw.mask(features)
            else:
                draw.mask(features.clone())
            error = torch.nn.functional.cross_entropy(net(features[:, None]), y)
            error.backward()
            opt.step()
            loss += float(error.detach())
        net.eval()
        if epoch in cfg["mining"]:
            draw.hard = mine(net, front, data)
        row = dict(
            epoch=epoch,
            loss=loss / cfg["updates"],
            lr=lr,
            unique=len(draw.draws),
            broad=draw.draws.total(),
            counts=dict(draw.stats),
            pool=len(draw.hard),
        )
        if epoch % 4 == 0 or epoch == cfg["epochs"]:
            rank = validate(net, front)
            row["dev"] = rank
            if best is None or rank > best[0]:
                best = (rank, epoch, deepcopy(net.state_dict()))
        history.append(row)
        print(row, flush=True)
        atomic(
            dict(
                key=key,
                net=net.state_dict(),
                front=front.state_dict(),
                optimizer=opt.state_dict(),
                draw=draw,
                history=history,
                best=best,
                torch=torch.get_rng_state(),
            ),
            path,
        )
    if len(history) == cfg["epochs"]:
        if not cfg.get("screen") and len(draw.draws) != len(data.words[1]):
            raise ValueError("training coverage incomplete")
        net.load_state_dict(best[2])
        atomic(
            dict(
                key=key, net=net.state_dict(), front=front.state_dict(), epoch=best[1]
            ),
            out / "model.pt",
        )
    return net.eval(), front, history
