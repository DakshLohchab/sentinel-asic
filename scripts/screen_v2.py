"""Two secondary development screens. Never reads confirmation outcomes."""

import json
from pathlib import Path
import sys
from collections import Counter
import hashlib
import math

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sentinel.download import digest
from sentinel.p11.bench import corpus
from sentinel.p12.experiment import observe, sweep
from sentinel.p12.fit import Draw, atomic
from sentinel.p12.network import CNN, Front


class Tagged:
    """Observe source IDs without drawing extra random numbers. No mined rows."""

    def __init__(self, data, draw):
        assert not draw.hard
        self.data, self.draw, self.words = data, draw, data.words
        self.names = []
        self.cuts = []

    def sample_noise(self, *args):
        self.cuts.append(self.draw.stats["truncated"])
        self.names.append([])
        return self.data.sample_noise(*args)

    def read(self, path, n):
        self.names[-1].append(path)
        return self.data.read(path, n)

    def labels(self, vocabulary):
        cuts = self.cuts + [self.draw.stats["truncated"]]
        return torch.tensor(
            [
                vocabulary[n[0].split("/")[0]]
                if len(n) == 1 and cuts[i] == cuts[i + 1]
                else -100
                for i, n in enumerate(self.names)
            ]
        )


def fit(parts, cfg, folder, arm, key):
    torch.manual_seed(7319)
    model, front = CNN(), Front()
    data = parts["train"]
    vocabulary = {
        w: i
        for i, w in enumerate(sorted({p.split("/")[0] for g in data.words for p in g}))
    }
    assert len(vocabulary) == 35
    head = nn.Linear(96, 35)
    opt = torch.optim.AdamW(
        [*model.parameters(), *head.parameters()],
        lr=cfg["lr"],
        weight_decay=cfg["decay"],
    )
    path = folder / (arm + ".pt")
    if path.exists():
        saved = torch.load(path, weights_only=False)
        if saved["key"] != key:
            raise ValueError("changed screen")
        for name, obj in [
            ("model", model),
            ("front", front),
            ("head", head),
            ("opt", opt),
        ]:
            obj.load_state_dict(saved[name])
        history, draw = saved["history"], saved["draw"]
        torch.set_rng_state(saved["rng"])
    else:
        history = []
        draw = Draw(data, 7319)
        front.fit(Draw(data, 7419).batch(data, 500)[0])
    for epoch in range(len(history) + 1, 13):
        model.train()
        lr = (
            cfg["lr"] * epoch / 4
            if epoch <= 4
            else cfg["floor"]
            + (cfg["lr"] - cfg["floor"])
            * 0.5
            * (1 + math.cos(math.pi * (epoch - 4) / 46))
        )
        opt.param_groups[0]["lr"] = lr
        stats = Counter()
        used = set()
        loss = 0.0
        for _ in range(cfg["updates"]):
            tag = Tagged(data, draw)
            audio, y = draw.batch(tag, cfg["batch"])
            x = front(audio)
            draw.mask(x)
            aux = tag.labels(vocabulary)
            assert len(aux) == len(y)
            ids = torch.arange(len(y))
            if arm == "inverse":
                ids = torch.multinomial(
                    1.0 / torch.bincount(y)[y], len(y), replacement=True
                )
            stats.update(y[ids].tolist())
            stats["repeat"] += len(y) - len(ids.unique())
            for j in ids.tolist():
                if y[j] == 1:
                    used.add(tag.names[j][0])
            opt.zero_grad(set_to_none=True)
            hidden = model.sequence(x[ids, None])[-1][:, :, -1].mean(-1)
            error = nn.functional.cross_entropy(model.head(hidden), y[ids])
            if arm == "auxiliary":
                error = error + 0.2 * nn.functional.cross_entropy(head(hidden), aux)
                stats["auxiliary"] += int((aux != -100).sum())
            error.backward()
            opt.step()
            loss += error.item()
        row = dict(
            epoch=epoch,
            lr=lr,
            loss=loss / cfg["updates"],
            counts=dict(stats),
            other_unique=len(used),
        )
        if epoch % 4 == 0:
            model.eval()
            best, _ = sweep(
                dict(observe(parts["dev"], "dev", cfg, front, model, 4)), cfg, "dev"
            )
            row["dev"] = best
        history.append(row)
        print(arm, row, flush=True, file=sys.stderr)
        atomic(
            dict(
                key=key,
                model=model.state_dict(),
                front=front.state_dict(),
                opt=opt.state_dict(),
                head=head.state_dict(),
                draw=draw,
                history=history,
                rng=torch.get_rng_state(),
            ),
            path,
        )
    return history


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = Path(sys.argv[1])
    state = json.loads((root / "run.json").read_text())
    folder = root / "secondary"
    folder.mkdir(exist_ok=True)
    parts = corpus(folder)
    assert digest(folder / "partitions.json") == state["config"]["splits"]
    key = hashlib.sha256((state["key"] + digest(Path(__file__))).encode()).hexdigest()
    print(
        json.dumps(
            {
                arm: fit(parts, state["config"], folder, arm, key)
                for arm in ["auxiliary", "inverse"]
            },
            allow_nan=False,
        )
    )
