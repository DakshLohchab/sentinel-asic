import hashlib, json, math, time
from pathlib import Path
import torch
from torch import nn
from sentinel.p12.network import CNN, Stage, Front
from sentinel.p12.fit import atomic
from sentinel.download import digest
from .draw import Sampler
from .data import OUT, WORK, CFG, VOCAB, save, corpus


class Reference(CNN):
    def __init__(self, compact=False):
        nn.Module.__init__(self)
        channels = (
            [1, 24, 32, 48, 64, 80, 128] if compact else [1, 32, 48, 64, 96, 128, 192]
        )
        self.blocks = nn.ModuleList(
            Stage(a, b, k, d, s)
            for a, b, k, d, s in zip(
                channels,
                channels[1:],
                [3, 5, 5, 5, 5, 5],
                [1, 1, 2, 4, 4, 4],
                [2, 2, 2, 2, 1, 1],
            )
        )
        self.frames = 1 + sum(b.span for b in self.blocks)
        self.head = nn.Linear(channels[-1], 36)
        self.completion = None
        self.to(memory_format=torch.channels_last)


def key():
    files = [
        Path("configs/phase1_3.yaml"),
        Path("docs/phase1_3/PROTOCOL.md"),
        OUT / "audit.json",
        OUT / "preflight.json",
    ] + [
        Path("sentinel/p13") / f for f in ["model.py", "draw.py", "data.py", "score.py"]
    ]
    return hashlib.sha256("".join(digest(f) for f in files).encode()).hexdigest()


def load(name):
    state = torch.load(OUT / (name + ".pt"), weights_only=True)
    assert state["key"] == key()
    net = Reference()
    if name == "corrected":
        net.completion = nn.Linear(192, 1)
    front = Front()
    net.load_state_dict(state["net"])
    front.load_state_dict(state["front"])
    return net.eval(), front


def train(correct=False, stop=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(7319)
    start = time.monotonic()
    name = "corrected" if correct else "reference"
    signature = key()
    part = corpus(WORK)["train"]
    assert digest(WORK / "partitions.json") == CFG["splits"]
    n = CFG["batch"]
    count = 4 if correct else CFG["epochs"]
    path = WORK / (name + "_resume.pt")
    if correct:
        net, front = load("reference")
        net.completion = nn.Linear(192, 1)
        draw = torch.load(WORK / "reference_resume.pt", weights_only=False)["draw"]
    else:
        net, front = Reference(), Front()
        draw = Sampler(part, 7319)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.0001)
    history = []
    if path.exists():
        saved = torch.load(path, weights_only=False)
        if saved["key"] != signature:
            raise ValueError("stale training state")
        net.load_state_dict(saved["net"])
        front.load_state_dict(saved["front"])
        opt.load_state_dict(saved["optimizer"])
        draw, history = saved["draw"], saved["history"]
        torch.set_rng_state(saved["rng"])
    elif not correct:
        normal = Sampler(part, 7419)
        x, y = normal.batch(part, 512)
        front.fit(x)
        params = sum(p.numel() for p in net.parameters())
        assert 50000 <= params <= 80000 and net.frames == 63
        before = time.monotonic()
        with torch.no_grad():
            logits = net.eval()(front(x[:n])[:, None])
        assert logits.shape == (n, 36) and torch.isfinite(logits).all()
        save(
            OUT / "profile.json",
            dict(
                seconds=time.monotonic() - before,
                params=params,
                frames=net.frames,
                mac=net.costs(),
                batch=n,
                normal=normal.levels,
                words=VOCAB,
            ),
        )
    for epoch in range(len(history) + 1, (stop or count) + 1):
        t = time.monotonic()
        lr = (
            0.0003
            if correct
            else CFG["lr"] * epoch / 3
            if epoch <= 3
            else 0.00003
            + 0.00297 * 0.5 * (1 + math.cos(math.pi * (epoch - 3) / (count - 3)))
        )
        opt.param_groups[0]["lr"] = lr
        net.train()
        loss = right = total = 0
        for step in range(CFG["updates"]):
            x, y = draw.batch(part, n)
            opt.zero_grad(set_to_none=True)
            h = net.sequence(front(x)[:, None])[-1][:, :, -1].mean(-1)
            z = net.head(h)
            err = nn.functional.cross_entropy(z, y)
            if correct:
                valid = y != 35
                err = err + 0.25 * nn.functional.binary_cross_entropy_with_logits(
                    net.completion(h).flatten()[valid], (y[valid] >= 0).float()
                )
            err.backward()
            opt.step()
            loss += err.item()
            right += int((z.argmax(1) == y).sum())
            total += int((y >= 0).sum())
            if step == 4 and epoch == 1:
                print("5 batches seconds", time.monotonic() - t, flush=True)
        row = dict(
            epoch=epoch,
            lr=lr,
            loss=loss / CFG["updates"],
            train_accuracy=right / total,
            unique=len(draw.seen),
            seconds=time.monotonic() - t,
            counts=dict(draw.counts),
            levels=dict(draw.levels),
            by_word=dict(draw.by_word),
        )
        history.append(row)
        print(
            epoch,
            lr,
            row["loss"],
            row["train_accuracy"],
            row["unique"],
            row["seconds"],
            flush=True,
        )
        model = dict(key=signature, net=net.state_dict(), front=front.state_dict())
        atomic(
            dict(
                **model,
                optimizer=opt.state_dict(),
                draw=draw,
                history=history,
                rng=torch.get_rng_state(),
            ),
            path,
        )
        save(OUT / (name + "_history.json"), history)
    if len(history) == count:
        assert len(draw.seen) == len(draw.paths)
        atomic(
            dict(key=signature, net=net.state_dict(), front=front.state_dict()),
            OUT / (name + ".pt"),
        )
    print("elapsed", time.monotonic() - start)
