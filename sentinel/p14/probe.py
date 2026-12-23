"""Private Kaggle accelerator and durable-output preflight, no campaign training."""

import hashlib, json, shutil, time, torch, wave
import numpy as np
from pathlib import Path


def probe():
    assert torch.cuda.is_available(), "CUDA unavailable. Stop here."
    torch.manual_seed(7319)
    from .model import Front, Residual

    root = next(Path("/kaggle/input").rglob("validation_list.txt")).parent
    checks = json.loads(Path("probe_inputs.json").read_bytes())
    clips = []
    for name, sha in checks.items():
        path = root / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha, name
        if name.endswith(".wav"):
            with wave.open(str(path)) as w:
                x = (
                    np.frombuffer(w.readframes(w.getnframes()), "<i2").astype("f")
                    / 32768
                )
            clips.append(np.pad(x, (16000, 0))[-14592:])
    print(
        "CUDA",
        torch.cuda.get_device_name(0),
        "verified inputs",
        len(checks),
        flush=True,
    )
    net = Residual().cuda()
    front = Front().cuda()
    x = torch.from_numpy(np.stack(clips)).cuda()
    front.fit(x)
    mel = front(x)[:, None]
    assert next(net.parameters()).is_cuda and mel.is_cuda
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    scaler = torch.amp.GradScaler("cuda")
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 10)
    torch.cuda.synchronize()
    start = time.monotonic()
    y = net(mel)
    loss = torch.nn.functional.cross_entropy(y, torch.arange(len(x), device="cuda"))
    loss.backward()
    opt.step()
    sched.step()
    torch.cuda.synchronize()
    dt = time.monotonic() - start
    state = dict(
        net=net.state_dict(),
        front=front.state_dict(),
        optimizer=opt.state_dict(),
        scaler=scaler.state_dict(),
        scheduler=sched.state_dict(),
        rng=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state(),
        checks=checks,
        steps=1,
    )
    dest = Path("/kaggle/working/probe.pt")
    torch.save(state, dest)
    new = Residual().cuda().eval()
    restored = torch.load(dest, weights_only=True)
    new.load_state_dict(restored["net"])
    assert torch.equal(new(mel), net.eval()(mel))
    results = dict(
        gpu=torch.cuda.get_device_name(0),
        torch=str(torch.__version__),
        seconds=dt,
        peak=torch.cuda.max_memory_allocated(),
        free=shutil.disk_usage("/kaggle/working").free,
        checks=len(checks),
        steps=1,
        sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
    )
    print(results, flush=True)
    Path("/kaggle/working/probe.json").write_text(json.dumps(results))
