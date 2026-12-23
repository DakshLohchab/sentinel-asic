"""One bounded run, explicit CUDA opt-in. CPU verification uses Trainer directly."""

import json
import math
import random
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from sentinel.download import digest
from sentinel.p14.model import Front

from .budget import estimate
from .loss import labels, objective
from .model import Wake
from .scenes import CFG, Draw, partitions, verify_audio


def rate(epoch):
    warm = CFG["warmup"]
    if epoch <= warm:
        return CFG["peak_lr"] * epoch / warm
    fraction = (epoch - warm) / (CFG["epochs"] - warm)
    floor = CFG["floor_fraction"]
    return CFG["peak_lr"] * (
        floor + (1 - floor) * (1 + math.cos(math.pi * fraction)) / 2
    )


def samples(batch, device):
    return torch.from_numpy(np.stack([s.pcm[1792:] for s in batch])).to(device)


def signature():
    h = sha256()
    for p in sorted(Path("sentinel/p17").glob("*.py")) + [
        Path("configs/phase1_7.yaml")
    ]:
        h.update(p.read_bytes())
    return h.hexdigest()


class Trainer:
    def __init__(self, train, device, resume=None):
        seed = CFG["seed"]
        self.device = device
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        self.draw = Draw(train, seed)
        self.front = Front().to(device)
        self.net = Wake().to(device)
        self.opt = torch.optim.AdamW(
            self.net.parameters(), lr=rate(1), weight_decay=CFG["weight_decay"]
        )
        self.updates = 0
        self.history = []
        self.reviews = []
        if resume is not None:
            self.restore(resume)
        else:
            norm = Draw(train, seed + 100)
            self.front.fit(
                torch.cat(
                    [samples(norm.batch(), device) for _ in range(CFG["norm_batches"])]
                )
            )

    def step(self, update=True):
        if self.updates >= CFG["epochs"] * CFG["steps"]:
            raise ValueError("fit budget exhausted")
        self.net.train()
        epoch = 1 + self.updates // CFG["steps"]
        for group in self.opt.param_groups:
            group["lr"] = rate(epoch)
        batch = self.draw.batch()
        x = self.front(samples(batch, self.device))[:, None]
        self.opt.zero_grad(set_to_none=True)
        z, aux = self.net(x, auxiliary=True)
        loss, counts = objective(z, aux, labels(batch))
        if not torch.isfinite(loss):
            raise ValueError("nonfinite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.net.parameters(), CFG["clip"], error_if_nonfinite=True
        )
        if update:
            self.opt.step()
            self.updates += 1
            self.draw.count["skipped_negative"] += counts["skipped"]
            self.draw.count["aux_windows"] += counts["aux"]
        return loss.item()

    def save(self, path):
        if path.exists() or path.with_suffix(".sha256").exists():
            raise FileExistsError(path)
        rng = np.random.get_state()
        state = {
            "net": self.net.state_dict(),
            "front": self.front.state_dict(),
            "opt": self.opt.state_dict(),
            "updates": self.updates,
            "sampler": self.draw.state(),
            "history": self.history,
            "reviews": self.reviews,
            "python": random.getstate(),
            "numpy": (rng[0], rng[1].tolist(), *rng[2:]),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state() if self.device == "cuda" else None,
            "signature": signature(),
            "version": str(torch.__version__),
            "device": self.device,
        }
        tmp = path.with_suffix(".part")
        torch.save(state, tmp)
        tmp.replace(path)
        path.with_suffix(".sha256").write_text(digest(path))

    def restore(self, path):
        if digest(path) != path.with_suffix(".sha256").read_text().strip():
            raise ValueError("checkpoint digest")
        s = torch.load(path, map_location="cpu", weights_only=True)
        if (s["signature"], s["version"], s["device"]) != (
            signature(),
            str(torch.__version__),
            self.device,
        ):
            raise ValueError(
                "resume requires identical implementation, torch version and device"
            )
        self.net.load_state_dict(s["net"])
        self.front.load_state_dict(s["front"])
        self.opt.load_state_dict(s["opt"])
        self.draw.restore(s["sampler"])
        self.updates, self.history, self.reviews = (
            s["updates"],
            s["history"],
            s["reviews"],
        )
        random.setstate(s["python"])
        np.random.set_state(s["numpy"])
        torch.set_rng_state(s["torch"])
        if self.device == "cuda":
            torch.cuda.set_rng_state(s["cuda"])


def fit(root, out, *, authorized=False, hours=0, resume=None):
    if not authorized:
        raise PermissionError("GPU fit requires separate authorization")
    if not torch.cuda.is_available() or hours <= 0:
        raise RuntimeError("CUDA and positive remaining session hours required")
    from .evaluate import review, select
    from .verify import parity

    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=False)
    parts = partitions(root, dev=True)
    manifests = verify_audio(parts)
    t = Trainer(parts["train"], "cuda", resume)
    if t.updates % (CFG["steps"] * CFG["checkpoint_every"]):
        raise ValueError("resume at a complete checkpoint only")
    cost = estimate(t.net)
    if max(cost[k]["cycles"] for k in ("cold", "warm")) > CFG["cycles"]:
        raise ValueError("timing budget")
    probe = out / "preflight.pt"
    t.save(probe)
    pcm = t.draw.batch()[0].pcm
    print("Parity", parity(t.net.eval(), t.front, pcm))
    t.step(update=False)
    torch.cuda.synchronize()
    tick = time.monotonic()
    for _ in range(6):
        t.step(update=False)
    torch.cuda.synchronize()
    seconds = (time.monotonic() - tick) / 6
    t.restore(probe)
    preflight = {
        "seconds_per_dry_step": seconds,
        "manifests": manifests,
        "device": torch.cuda.get_device_name(),
        "signature": signature(),
        "torch": str(torch.__version__),
        "hours": hours,
    }
    (out / "preflight.json").write_text(json.dumps(preflight, indent=2))
    print(preflight, flush=True)

    def check_time():
        remaining = CFG["epochs"] * CFG["steps"] - t.updates
        reserve = 600 * (len(CFG["review"]) - len(t.reviews))
        need = remaining * seconds * 1.5 + reserve
        if need > hours * 3600 - (time.monotonic() - start):
            raise RuntimeError(
                f"Insufficient session budget ({need / 3600:.2f} h projected). Resume same fit only."
            )

    for epoch in range(t.updates // CFG["steps"] + 1, CFG["epochs"] + 1):
        check_time()
        then = time.monotonic()
        losses = [t.step() for _ in range(CFG["steps"])]
        elapsed = time.monotonic() - then
        seconds = elapsed / CFG["steps"]
        row = {
            "epoch": epoch,
            "updates": t.updates,
            "seconds": elapsed,
            "loss": sum(losses) / len(losses),
            "lr": rate(epoch),
            "coverage": dict(t.draw.count),
        }
        t.history.append(row)
        print(epoch, t.updates, row["loss"], elapsed, flush=True)
        (out / "history.json").write_text(json.dumps(t.history, indent=2))
        if epoch in CFG["review"]:
            t.reviews.append(
                review(t.net.eval(), t.front, parts["dev"], out, epoch, cost)
            )
        if epoch % CFG["checkpoint_every"] == 0:
            t.save(out / f"epoch_{epoch:02d}.pt")
    result = select(t.reviews)
    (out / "decision.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result
