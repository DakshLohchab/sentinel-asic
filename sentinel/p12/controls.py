"""Development-only comparisons. Nothing here selects a confirmation arm."""

import json
import hashlib
import torch
from torch import nn
from sentinel.p11.models import frame_features, network
from .network import CNN, Front
from .fit import fit
from .experiment import observe, sweep

ARMS = {
    "r4_cell": ("r4", "native_cell"),
    "r4_band": ("r4", "native"),
    "cnn_native": ("cnn", "native"),
    "cnn_256": ("cnn", "short"),
    "cnn_128": ("cnn", "overlap"),
    "cnn_base": ("cnn", "primary"),
    "cnn_no_masks": ("cnn", "primary"),
    "cnn_mined": ("cnn", "primary"),
}


class Native(nn.Module):
    """Keep archived scipy FFT, log floor and bank. Fit only on training views."""

    n = hop = 256

    def __init__(self, cell):
        super().__init__()
        self.cell = cell
        shape = (64, 32) if cell else (32,)
        self.register_buffer("mean", torch.zeros(shape))
        self.register_buffer("std", torch.ones(shape))

    def forward(self, audio):
        features = frame_features(audio.numpy(), "mel")
        x = torch.from_numpy(features).reshape(*audio.shape[:-1], -1, 32)
        return (x - self.mean) / self.std

    def fit(self, audio):
        x = self(audio)
        if not self.cell:
            x = x.reshape(-1, 32)
        self.std.copy_(x.std(0, correction=0).clamp_min(1e-4))
        self.mean.copy_(x.mean(0))


class R4(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = network("R4")

    def forward(self, x):
        return self.net(x[:, 0].transpose(1, 2).contiguous())


def factory(arm):
    kind, frontend = ARMS[arm]
    if frontend.startswith("native"):
        front = Native(frontend == "native_cell")
    else:
        front = Front(
            *dict(short=(256, 256), overlap=(256, 128), primary=(512, 256))[frontend]
        )
    frames = 1 + (16384 - front.n) // front.hop
    return (R4() if kind == "r4" else CNN(frames)), front


def compare(parts, cfg, out, key, smoke, save):
    rows = {}
    for arm in ARMS:
        folder = out / arm
        folder.mkdir(exist_ok=True, parents=True)
        options = dict(
            cfg,
            epochs=12,
            decay_epochs=50,
            screen=True,
            mask=arm != "cnn_no_masks",
            mining=[5] if arm == "cnn_mined" else [],
        )
        token = hashlib.sha256(
            (key + arm + json.dumps(options, sort_keys=True)).encode()
        ).hexdigest()

        def validate(net, front):
            trials = dict(
                observe(parts["dev"], "dev", options, front, net, 1 if smoke else 4)
            )
            point, _ = sweep(trials, options, "dev")
            return (point["rank"][1], -sum(point["rates"]))

        net, front, history = fit(
            parts["train"],
            options,
            folder,
            token,
            validate,
            factory=lambda: factory(arm),
        )
        save(folder / "history.json", history)
        final = history[-1]
        rows[arm] = dict(
            seed=options["seeds"][0],
            steps=len(history) * options["updates"],
            params=sum(p.numel() for p in net.parameters()),
            broad_available=len(parts["train"].words[1]),
            epochs=history,
            coverage=final["unique"] / len(parts["train"].words[1]),
        )
        save(
            out / "controls.json",
            dict(source="synthetic only" if smoke else "V2 development", arms=rows),
        )
