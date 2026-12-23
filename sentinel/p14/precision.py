"""Post-add 256-level requantization with shared real scales at residual joins."""

from copy import deepcopy
from pathlib import Path
import torch
from torch import nn
from torch.nn.utils import parametrize, fuse_conv_bn_eval, fuse_linear_bn_eval
from torch.nn import functional as F
from .model import Residual, Front, word
from .draw import Draw
from .train import atomic, signature
from .core import save, digest


class Grid(nn.Module):
    def __init__(self, scale, signed=False):
        super().__init__()
        self.register_buffer("scale", torch.as_tensor(scale).clamp_min(1e-10))
        self.low, self.high = (-127, 127) if signed else (0, 255)
        self.register_buffer(
            "stats", torch.zeros(2, dtype=torch.long), persistent=False
        )
        self.count = False

    def forward(self, x):
        v = x / self.scale
        if self.count:
            self.stats[0] += ((v > self.high) | (v < self.low)).sum()
            self.stats[1] += v.numel()
        v = v.clamp(self.low, self.high)
        return (v + (v.round() - v).detach()) * self.scale


class Observer(nn.Module):
    def __init__(self, signed=False):
        super().__init__()
        self.signed = signed
        self.register_buffer("peak", torch.tensor(0.0))

    def forward(self, x):
        self.peak.copy_(torch.maximum(self.peak, x.detach().abs().amax()))
        return x


def fold(net):
    q = deepcopy(net).eval()
    for b in q.blocks:
        b.conv = fuse_conv_bn_eval(b.conv, b.bn)
        b.bn = nn.Identity()
        if not b.stem:
            b.pw = fuse_conv_bn_eval(b.pw, b.norm)
            b.norm = nn.Identity()
    for i in [0, 4]:
        q.mix[i] = fuse_linear_bn_eval(q.mix[i], q.mix[i + 1])
        q.mix[i + 1] = nn.Identity()
    return q


@torch.no_grad()
def build(net, batches):
    q = fold(net)
    device = next(net.parameters()).device
    slots = [
        (q, "input", True),
        (q, "pooled", False),
        (q, "embedding", False),
        (q.mix, "3", False),
    ]
    for b in q.blocks:
        if not b.stem:
            slots.append((b, "mid", False))
        slots.append((b, "out", False))
    for m, k, sgn in slots:
        setattr(m, k, Observer(sgn).to(device))
    for x in batches:
        q(x.float())
    for m, k, sgn in slots:
        scale = getattr(m, k).peak / (127 if sgn else 255)
        setattr(m, k, Grid(scale, sgn).to(device))
    for m in list(q.modules()):
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            w = m.weight
            scale = (
                w.detach().abs().flatten(1).amax(1).view(-1, *([1] * (w.ndim - 1)))
                / 127
            )
            parametrize.register_parametrization(
                m, "weight", Grid(scale, True).to(device)
            )
    return q


@torch.no_grad()
def integer(net, x):
    """CPU integer convolution and linear MACs. Floating scale conversion at adds."""
    assert x.device.type == "cpu"
    peaks = []

    def quant(x, m):
        return (x / m.scale).round().clamp(m.low, m.high).int()

    def op(m, a, s):
        wq = m.parametrizations.weight[0]
        w = quant(m.weight, wq)
        unit = s * wq.scale.flatten()
        bias = (m.bias / unit).round().long()
        bound = int(bias.abs().max()) + int(a.abs().max()) * 127 * w[0].numel()
        if bound >= 2**31:
            raise OverflowError("accumulator bound")
        if w.ndim == 4:
            k, f = m.kernel_size
            h = (k - 1) * m.dilation[0] + 1
            pad = m.padding[1]
            v = (
                F.pad(a, (pad, pad))
                .unfold(2, h, 1)
                .unfold(3, f, m.stride[1])[:, :, :, :, :: m.dilation[0], :]
            )
            if m.groups > 1:
                z = (v * w[None, :, 0, None, None]).sum((-1, -2), dtype=torch.int32)
            else:
                z = (v.permute(0, 2, 3, 1, 4, 5).flatten(3) @ w.flatten(1).T).permute(
                    0, 3, 1, 2
                )
            z += bias.int()[None, :, None, None]
            unit = unit[None, :, None, None]
        else:
            z = a @ w.T + bias.int()
        peaks.append([int(z.abs().max()), bound])
        return z * unit

    a = quant(x, net.input)
    s = net.input.scale
    for b in net.blocks:
        main = op(b.conv, a, s)
        if not b.stem:
            main = op(b.pw, quant(main, b.mid), b.mid.scale)
            skip = a[:, :, b.span :, :: b.stride] * s
            main += F.pad(skip, (0, 0, 0, 0, 0, main.size(1) - skip.size(1)))
        a = quant(main, b.out)
        s = b.out.scale
    sums = a[:, :, [0, 8]].sum(-1, dtype=torch.int32).transpose(1, 2)
    unit = s / a.size(-1)
    first = op(net.mix[0], sums, unit)
    main = op(net.mix[4], quant(first, net.mix[3]), net.mix[3].scale)
    emb = quant(main + sums * unit, net.embedding)
    pair = quant(emb.sum(1) * net.embedding.scale / 2, net.pooled)
    return op(net.head, pair, net.pooled.scale), peaks


def train_qat(bank, folder):
    p = next(Path("/kaggle/input").rglob("best.pt"))
    assert digest(p) == p.with_suffix(".sha256").read_text().strip()
    state = torch.load(p, weights_only=True, map_location="cpu")
    assert state["source"] == signature()
    net = Residual().cuda().eval()
    net.load_state_dict(state["net"])
    front = Front().cuda()
    front.load_state_dict(state["front"])
    draw = Draw(7329)
    q = build(net, (front(draw.batch(bank)[0])[:, None] for _ in range(12)))
    atomic(
        dict(net=q.state_dict(), source=signature(), parent=digest(p)),
        folder / "ptq.pt",
    )
    q.train()
    opt = torch.optim.AdamW(q.parameters(), lr=0.00003, weight_decay=0.0001)
    original = q.blocks[0].conv.parametrizations.weight.original
    before = original.detach().clone()
    history = []
    for epoch in range(3):
        total = 0.0
        for i in range(80):
            x, y = draw.batch(bank)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(q(front(x)[:, None]), y)
            loss.backward()
            grad = original.grad.abs().max().item()
            opt.step()
            total += loss.item()
        delta = float((original.detach() - before).abs().max())
        assert grad > 0 and delta > 0
        history.append(
            dict(loss=total / 80, gradient=grad, delta=delta, epoch=epoch + 1)
        )
        atomic(
            dict(
                net=q.state_dict(),
                source=signature(),
                parent=digest(p),
                history=history,
            ),
            folder / "qat.pt",
        )
        atomic(
            dict(
                net=q.state_dict(),
                opt=opt.state_dict(),
                draw=draw,
                source=signature(),
                history=history,
                rng=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(),
            ),
            folder / "qat_resume.pt",
        )
        save(folder / "qat_history.json", history)
        print(history[-1], flush=True)
