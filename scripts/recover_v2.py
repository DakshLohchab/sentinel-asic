"""One development-only, four-epoch fake-quantization recovery for seed 7319."""

from pathlib import Path
import sys
import tempfile
import json
import torch
from torch import nn
from torch.nn.utils import parametrize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sentinel.p11.bench import corpus
from sentinel.download import digest
from sentinel.p12.fit import Draw, atomic
from sentinel.p12.network import CNN, Front, simulate, Round
from sentinel.p12.profile import parity
from sentinel.p12.experiment import observe, sweep, summarize


class STE(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))

    def forward(self, x):
        y = (x / self.scale).clamp(-127, 127)
        return (y + (y.round() - y).detach()) * self.scale


def prepare(net, features):
    model = net.folded()
    reference, scales = simulate(net, features)
    for name, m in list(model.named_modules()):
        if name in scales:
            s = torch.tensor(scales[name]).view(-1, *([1] * (m.weight.ndim - 1)))
            parametrize.register_parametrization(m, "weight", STE(s))
    for block, ref in zip(model.blocks, reference.blocks):
        for layer, r in ((block.act, ref.act), (block.project, ref.project)):
            if isinstance(r, nn.Sequential) and isinstance(r[-1], Round):
                layer.append(STE(r[-1].limit / 127))
    with torch.no_grad():
        torch.testing.assert_close(
            model(features), reference(features), rtol=0, atol=1e-5
        )
    return model


def run(folder):
    dev = json.loads((folder / "dev.json").read_text())
    state = json.loads((folder / "run.json").read_text())
    cfg = state["config"]
    fp, ptq = [dev["arms"][k]["best"] for k in ("fp", "fake")]
    losses = [
        100 * (a - b) / n for a, b, n in zip(fp["hits"], ptq["hits"], fp["totals"])
    ]
    if cfg["seeds"][0] != 7319 or max(losses) <= 1:
        raise ValueError("no primary recovery trigger")
    with tempfile.TemporaryDirectory() as tmp:
        parts = corpus(Path(tmp))
        assert digest(Path(tmp) / "partitions.json") == cfg["splits"]
    train = parts["train"]
    checkpoint = torch.load(folder / "model.pt", weights_only=True)
    # The primary selected the last epoch. Continue its sampler and hard pool.
    last = torch.load(folder / "resume.pt", weights_only=False)
    assert checkpoint["key"] == last["key"] == state["key"] and checkpoint[
        "epoch"
    ] == len(last["history"])
    net, front = CNN().eval(), Front()
    net.load_state_dict(checkpoint["net"])
    front.load_state_dict(checkpoint["front"])
    features = front(Draw(train, 7319).batch(train, 100)[0])[:, None]
    model = prepare(net, features)
    draw = last["draw"]
    opt = torch.optim.AdamW(model.parameters(), lr=0.00003, weight_decay=0.0001)
    path = folder / "qat_resume.pt"
    history = []
    key = [
        digest(folder / "model.pt"),
        digest(folder / "resume.pt"),
        digest(Path(__file__)),
    ]
    if path.exists():
        saved = torch.load(path, weights_only=False)
        assert key == saved["key"]
        history, draw = saved["history"], saved["draw"]
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
    for epoch in range(len(history), 4):
        loss = 0.0
        for _ in range(cfg["updates"]):
            audio, labels = draw.batch(train, cfg["batch"])
            x = front(audio)
            draw.mask(x)
            opt.zero_grad(set_to_none=True)
            error = nn.functional.cross_entropy(model(x[:, None]), labels)
            error.backward()
            opt.step()
            loss += error.item()
        history.append(loss / cfg["updates"])
        print(epoch + 1, history[-1], file=sys.stderr, flush=True)
        atomic(
            dict(
                key=key,
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                draw=draw,
                history=history,
            ),
            path,
        )
    with torch.no_grad():
        for m in list(model.modules()):
            if parametrize.is_parametrized(m, "weight"):
                parametrize.remove_parametrizations(m, "weight")
        trial = dict(observe(parts["dev"], "dev", cfg, front, model, 4))
        cfg["refractory_ticks"] = [dev["policy"].get("refractory", 2)]
        best, _ = sweep(trial, cfg, "dev")
        check = parity(
            model, torch.cat([features[:1], features[1:2, :, :8]], 2), "selective"
        )
        return dict(
            key=key,
            trigger_pp=losses,
            loss=history,
            policy=dev["policy"],
            shared=summarize(trial, dev["policy"]),
            best=best,
            parity=check,
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(run(Path(sys.argv[1])), allow_nan=False))
