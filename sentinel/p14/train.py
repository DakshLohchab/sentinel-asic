"""CUDA-only campaign with bounded epochs and atomic private checkpoint exports."""

import json, math, os, time, hashlib, random, shutil
from datetime import datetime, timezone
from pathlib import Path
import torch, numpy as np
from torch.nn import functional as F
from .core import CFG, parts, save, digest, WORDS, TARGET
from .draw import Bank, Draw
from .model import Residual, Front
from .stream import checkpoint_metric


def signature():
    files = [Path("configs/phase1_4.yaml"), Path("docs/phase1_4/PROTOCOL.md")]
    files += [
        Path("sentinel/p14") / (f + ".py")
        for f in ["train", "draw", "model", "core", "stream", "mount"]
    ]
    files += [
        Path(f)
        for f in [
            "sentinel/p12/network.py",
            "sentinel/p13/gate.py",
            "sentinel/p13/data.py",
            "results/phase1_3/profile.json",
            "results/phase1_3/partitions.json",
        ]
    ]
    return {str(p): digest(p) for p in files}


def atomic(state, p):
    tmp = p.with_suffix(".tmp")
    with tmp.open("wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(p)
    p.with_suffix(".sha256").write_text(digest(p))


def restore(p):
    if digest(p) != p.with_suffix(".sha256").read_text().strip():
        raise ValueError("damaged checkpoint")
    state = torch.load(p, map_location="cpu", weights_only=False)
    if state["source"] != signature():
        raise ValueError("training inputs changed")
    return state


def lr_factor(epoch):
    return (
        (epoch + 1) / 5
        if epoch < 5
        else 0.01
        + 0.99 * 0.5 * (1 + math.cos(math.pi * (epoch - 4) / (CFG["epochs"] - 5)))
    )


def wire(bank, front):
    net = Residual().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    idx = [int(np.flatnonzero(bank.labels == w)[0]) for w in range(8)]
    x = bank.raw[idx, -14592:].float() / 32768
    y = torch.arange(len(idx), device="cuda")
    mel = front(x)[:, None]
    for i in range(100):
        opt.zero_grad(set_to_none=True)
        z = net(mel)
        loss = F.cross_entropy(z, y)
        loss.backward()
        opt.step()
        if i % 5 == 4 and float(loss) < 0.015:
            with torch.no_grad():
                if (net.eval()(mel).argmax(1) == y).all():
                    break
                net.train()
    acc = int((net.eval()(mel).argmax(1) == y).sum())
    print("tiny wiring", i + 1, acc, len(idx), flush=True)
    if acc != len(idx):
        raise RuntimeError("clean wiring failure")
    return dict(steps=i + 1, correct=acc, n=len(idx))


def campaign(stage="fit", folder=Path("/kaggle/working")):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is mandatory, refusing CPU fit")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seed = CFG["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    data = parts()
    gpu = torch.cuda.get_device_name(0)
    print("CUDA", gpu, torch.version.cuda, flush=True)
    bank = Bank(data["train"], "cuda")
    print(
        "cache", bank.raw.shape, "peak", torch.cuda.max_memory_allocated(), flush=True
    )
    if stage == "precision":
        from .precision import train_qat

        return train_qat(bank, folder)
    front = Front().cuda()
    draw = Draw()
    net = Residual().cuda().to(memory_format=torch.channels_last)
    assert (
        sum(p.numel() for p in net.parameters()) == 34832
        and next(net.parameters()).is_cuda
    )
    opt = torch.optim.AdamW(net.parameters(), lr=CFG["peak_lr"], weight_decay=0.0001)
    scaler = torch.amp.GradScaler("cuda")
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    history = []
    best = None
    steps = 0
    if stage == "continue":
        p = next(Path("/kaggle/input").rglob("resume.pt"))
        s = restore(p)
        net.load_state_dict(s["net"])
        front.load_state_dict(s["front"])
        opt.load_state_dict(s["optimizer"])
        scheduler.load_state_dict(s["scheduler"])
        scaler.load_state_dict(s["scaler"])
        draw = s["sampler"]
        draw.quality = draw.quality.cuda()
        history, best, steps, wiring = s["history"], s["best"], s["steps"], s["wiring"]
        random.setstate(s["python"])
        np.random.set_state(s["numpy"])
        torch.set_rng_state(s["rng"])
        torch.cuda.set_rng_state(s["cuda"])
        for suffix in ["pt", "sha256"]:
            shutil.copy(p.parent / ("best." + suffix), folder)
    else:
        norms = Draw(seed + 100)
        front.fit(torch.cat([norms.batch(bank)[0] for _ in range(4)]))
        wiring = wire(bank, front)
    deadline = datetime.fromisoformat(CFG["deadline_utc"]).timestamp() - 86400
    start = time.monotonic()
    for epoch in range(len(history) + 1, CFG["epochs"] + 1):
        if time.time() >= deadline:
            break
        t = time.monotonic()
        net.train()
        error = 0.0
        rate = opt.param_groups[0]["lr"]
        for j in range(CFG["steps"]):
            x, y = draw.batch(bank)
            mel = front(x.float())[:, None].contiguous(
                memory_format=torch.channels_last
            )
            assert x.is_cuda and mel.is_cuda and y.is_cuda
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = net(mel)
            loss = F.cross_entropy(logits.float(), y)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite loss")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            steps += int(scaler.get_scale() >= scale)
            error += float(loss.detach())
            if j == 4 and epoch == 1:
                elapsed = time.monotonic() - t
                eta = elapsed / 5 * CFG["steps"] * CFG["epochs"]
                print(
                    "first 5 CUDA batches",
                    steps,
                    "steps",
                    elapsed,
                    "s, projected training seconds",
                    eta,
                    flush=True,
                )
                if eta > min(deadline - time.time(), 27000):
                    raise RuntimeError("insufficient measured budget")
        scheduler.step()
        seconds = time.monotonic() - t
        row = dict(
            epoch=epoch,
            seconds=seconds,
            loss=error / CFG["steps"],
            lr=rate,
            steps=steps,
            gpu=gpu,
            peak_bytes=torch.cuda.max_memory_allocated(),
            views_per_second=CFG["steps"] * 256 / seconds,
            eta_seconds=(CFG["epochs"] - epoch) * seconds,
            counts=dict(draw.count),
            level_counts=draw.quality.tolist(),
        )
        history.append(row)
        print(
            "epoch",
            epoch,
            "steps",
            steps,
            "loss",
            row["loss"],
            "seconds",
            seconds,
            "peak",
            row["peak_bytes"],
            flush=True,
        )
        if epoch % 5 and epoch != 1:
            continue
        metric = checkpoint_metric(net, front, data["dev"])
        row.update(metric)
        rank = metric["point"]["rank"]
        improved = best is None or rank > best["rank"]
        if improved:
            best = dict(epoch=epoch, rank=rank)
        print("dev", metric, "best", best, flush=True)
        state = dict(
            net=net.state_dict(),
            front=front.state_dict(),
            scheduler=scheduler.state_dict(),
            scaler=scaler.state_dict(),
            optimizer=opt.state_dict(),
            sampler=draw,
            history=history,
            best=best,
            source=signature(),
            steps=steps,
            wiring=wiring,
            rng=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state(),
            python=random.getstate(),
            numpy=np.random.get_state(),
        )
        atomic(state, folder / "resume.pt")
        if improved:
            atomic(
                {k: state[k] for k in ("net", "front", "source", "best")},
                folder / "best.pt",
            )
        save(folder / "history.json", history)
        if epoch == 1:
            test = restore(folder / "resume.pt")
            new = Residual().cuda().eval()
            new.load_state_dict(test["net"])
            with torch.no_grad():
                torch.testing.assert_close(
                    net.eval()(mel[:8]), new(mel[:8]), rtol=0, atol=1e-4
                )
            print("verified checkpoint", digest(folder / "resume.pt"), flush=True)
        if time.monotonic() - start > 27000:
            break
    print("finished", len(history), steps, best, flush=True)
