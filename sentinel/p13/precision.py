"""Development-only INT8 diagnostic on the archived compact GO control.

No integer DSP. Weight and activation learning use STE. The separate integer
oracle uses signed int32 dot products and floating requantization.
"""

import json
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import parametrize
from sentinel.p12.network import CNN, Front, Round
from sentinel.p12.profile import parity
from sentinel.p12.fit import atomic
from sentinel.p12.stream import score
from sentinel.download import digest
from .draw import Sampler
from .data import BASE, OUT, WORK, save, corpus, VOCAB, CFG
from .evaluate import trial, summary, compact
from .score import sweep


class Quant(nn.Module):
    def __init__(self, scale, lo, hi):
        super().__init__()
        self.register_buffer("scale", torch.as_tensor(scale))
        self.lo, self.hi = lo, hi
        self.total = self.clipped = 0

    def forward(self, x):
        u = x / self.scale
        if not self.training:
            self.clipped += int(((u < self.lo) | (u > self.hi)).sum())
            self.total += u.numel()
        u = u.clamp(self.lo, self.hi)
        return (u + (u.round() - u).detach()) * self.scale


def build(net, train, hi):
    q = net.folded()
    for name, m in list(q.named_modules()):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            w = m.weight.detach()
            s = w.flatten(1).abs().amax(1).clamp_min(1e-10) / 127
            parametrize.register_parametrization(
                m, "weight", Quant(s.view(-1, *([1] * (w.ndim - 1))), -127, 127)
            )
    for b in q.blocks:
        b.act.append(Round())
        if isinstance(b.project, nn.Sequential):
            b.project.append(Round())
    input_scale = max(x.abs().max().item() for x in train) / 127
    with torch.no_grad():
        for x in train:
            q(x)
    for b in q.blocks:
        for layer in [b.act, b.project]:
            if isinstance(layer, nn.Sequential):
                layer[-1] = Quant(layer[-1].limit / hi, 0, hi)
    return q, Quant(input_scale, -127, 127)


def intconv(x, m, s, act, stats):
    # x is an integer tensor. Unfold views and broadcast exact int32 products.
    wscale = m.parametrizations.weight[0].scale.flatten()
    w = (m.weight / wscale[:, None, None, None]).round().to(torch.int8).int()
    k, f = m.kernel_size
    d = m.dilation[0]
    pad = m.padding[1]
    h = (k - 1) * d
    a = (
        F.pad(x, (pad, pad, h, 0))
        .unfold(2, h + 1, 1)
        .unfold(3, f, m.stride[1])[:, :, :, :, ::d, :]
    )
    if m.groups > 1:
        y = (a * w[None, :, 0, None, None, :, :]).sum((-2, -1), dtype=torch.int32)
    else:
        flat = a.permute(0, 2, 3, 1, 4, 5).flatten(3)
        y = (flat @ w.flatten(1).T).permute(0, 3, 1, 2)
    unit = wscale * s
    bias = (m.bias / unit).round().long()
    bound = int(bias.abs().max()) + int(x.abs().max()) * 127 * w[0].numel()
    assert bound < 2**31
    y += bias.int()[None, :, None, None]
    stats.append([int(y.abs().max()), bound])
    return (y * (unit / act.scale)[None, :, None, None]).round().clamp(0, act.hi).to(
        torch.uint8
    ).int(), act.scale


@torch.no_grad()
def integer(x, q, inp):
    a = (x / inp.scale).round().clamp(-127, 127).to(torch.int8).int()
    s = inp.scale
    stats = []
    for b in q.blocks:
        a, s = intconv(a, b.conv, s, b.act[-1], stats)
        if isinstance(b.project, nn.Sequential):
            a, s = intconv(a, b.project[0], s, b.project[-1], stats)
    h = q.head
    scale = h.parametrizations.weight[0].scale.flatten()
    w = (h.weight / scale[:, None]).round().to(torch.int8).int()
    units = scale * s / a.size(-1)
    bias = (h.bias / units).round().long()
    bound = int(bias.abs().max()) + int(a.max()) * 127 * a.size(-1) * w.shape[1]
    assert bound < 2**31
    z = a[:, :, -1].sum(-1, dtype=torch.int32) @ w.T + bias.int()
    stats.append([int(z.abs().max()), bound])
    return z * units, stats


def run():
    torch.set_num_threads(1)
    torch.manual_seed(7319)
    torch.use_deterministic_algorithms(True)
    parts = corpus(WORK)
    state = torch.load(BASE / "model.pt", weights_only=True)
    net = CNN().eval()
    net.load_state_dict(state["net"])
    front = Front()
    front.load_state_dict(state["front"])
    draw = Sampler(parts["train"], 7319)
    train = [front(draw.batch(parts["train"], 64)[0])[:, None] for _ in range(12)]
    dev = Sampler(parts["dev"], 719)
    x = front(dev.batch(parts["dev"], 128)[0])[:, None]
    out = dict(train=draw.levels, development=dev.levels, arms={})
    with torch.no_grad():
        ref = net(x)
        out["fold_max"] = float((net.folded()(x) - ref).abs().max())
    for hi in [127, 255]:
        q, inp = build(net, train, hi)
        for arm in ["ptq128"] if hi == 127 else ["ptq256", "qat256"]:
            if arm == "qat256":
                q.train()
                opt = torch.optim.AdamW(q.parameters(), lr=0.00003, weight_decay=0.0001)
                original = q.blocks[0].conv.parametrizations.weight.original
                initial = original.detach().clone()
                losses = []
                path = WORK / "qat.pt"
                key = [
                    digest(BASE / "model.pt"),
                    digest(__file_path()),
                    digest(OUT / "audit.json"),
                ]
                if path.exists():
                    saved = torch.load(path, weights_only=False)
                    assert saved["key"] == key
                    q.load_state_dict(saved["net"])
                    opt.load_state_dict(saved["opt"])
                    draw, losses, grad = saved["draw"], saved["losses"], saved["grad"]
                for epoch in range(len(losses), 2):
                    loss = 0.0
                    for i in range(100):
                        a, y = draw.batch(parts["train"], 64)
                        target = torch.where(
                            y == VOCAB.index("go"), 0, torch.where(y == 35, 2, 1)
                        )
                        target[y < 0] = -100
                        opt.zero_grad(set_to_none=True)
                        e = F.cross_entropy(
                            q(inp(front(a)[:, None])),
                            target,
                            weight=torch.tensor([8.0, 1.0, 1.0]),
                        )
                        e.backward()
                        grad = original.grad.abs().max().item()
                        opt.step()
                        loss += e.item()
                    losses.append(loss / 100)
                    atomic(
                        dict(
                            key=key,
                            net=q.state_dict(),
                            opt=opt.state_dict(),
                            draw=draw,
                            losses=losses,
                            grad=grad,
                        ),
                        path,
                    )
                    print("QAT", epoch, losses, flush=True)
                delta = float((initial - original.detach()).abs().max())
                assert delta > 0 and grad > 0
                out["update"] = dict(
                    delta=delta, gradient=grad, loss=losses, levels=draw.levels
                )
                atomic(
                    dict(net=q.state_dict(), input_scale=inp.scale),
                    OUT / "control_qat.pt",
                )
            q.eval()
            inp.eval()
            layers = [m for m in q.modules() if isinstance(m, Quant)] + [inp]
            for m in layers:
                m.clipped = m.total = 0
            with torch.no_grad():
                z = q(inp(x))
                sat = [[m.clipped, m.total] for m in layers]
                zi, acc = integer(x[:16], q, inp)
                checks = parity(
                    q, inp(torch.cat([x[:1], x[1:2, :, :8]], 2)), "selective"
                )
                out["arms"][arm] = dict(
                    max_logit=float((z - ref).abs().max()),
                    max_score=float((score(z) - score(ref)).abs().max()),
                    mean_score=float((score(z) - score(ref)).abs().mean()),
                    saturation=sat,
                    scales=[m.scale.flatten().tolist() for m in layers],
                    integer_max_logit=float((zi - z[:16]).abs().max()),
                    accumulators=acc,
                    cache=checks,
                )
            print(arm, out["arms"][arm]["max_score"], flush=True)
            save(OUT / "precision.json", out)


def __file_path():
    from pathlib import Path

    return Path(__file__)
