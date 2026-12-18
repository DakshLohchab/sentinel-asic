"""Stage runner. Outputs never default to historical result trees."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
os.chdir(ROOT)
os.environ.update(OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
import yaml
import torch
from sentinel.download import digest
from sentinel.p12.audit import audit
from sentinel.p12.scenes import sources, preflight
from sentinel.p12.profile import profile, parity
from sentinel.p12.experiment import observe, sweep, summarize, legacy, paired
from sentinel.p12.network import CNN, Front, simulate, Round
from sentinel.p12.fit import fit, Draw


def save(path, value, exclusive=False):
    content = json.dumps(value, indent=2, allow_nan=False)
    if exclusive:
        with path.open("x") as f:
            f.write(content)
    else:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(content)
        tmp.replace(path)


def fingerprint(extra):
    files = [
        Path(__file__),
        Path("configs/phase1_2.yaml"),
        Path("docs/phase1_2/PROTOCOL.md"),
        Path("config.yaml"),
        Path("results/phase1_1/full/m2/R4_mined.pt"),
        Path("results/phase1_1/full/m5/frozen.json"),
        Path("results/phase1_1/full/partitions.json"),
        *sorted(Path("sentinel").rglob("*.py")),
    ]
    return sha256((extra + "".join(digest(p) for p in files)).encode()).hexdigest()


def lock_info(out, key, cfg):
    return dict(
        key=key,
        sha256={
            name: digest(out / name)
            for name in [
                "model.pt",
                "curve.json",
                "choice.json",
                "history.json",
                "dev.json",
            ]
        },
        settings=cfg,
        arms=["continuous", "gated", "pcm_continuous"],
        metrics=["new", "twins", "W0-W3", "legacy"],
        seed=cfg["seeds"][0],
    )


def run(stage, out, smoke=False, seed=None, rehearsal=False):
    cfg = yaml.safe_load(Path("configs/phase1_2.yaml").read_text())
    if seed is not None:
        if seed not in cfg["seeds"]:
            raise ValueError("unregistered seed")
        cfg["seeds"] = [seed] + [v for v in cfg["seeds"] if v != seed]
    out.mkdir(parents=True, exist_ok=True)
    if stage in ("audit", "replay"):
        return audit(out)
    if stage in ("plot", "report"):
        import matplotlib.pyplot as plt

        evidence = json.loads((out / "synthetic.json").read_text())
        x = list(range(1, 65))
        for kind in ("padded", "valid", "selective"):
            v = evidence[kind]
            plt.plot(
                x,
                [(v["cold"][1] + (n - 1) * v["warm"][1]) / 1e6 for n in x],
                label=kind,
            )
        plt.plot(x, [n * 112928 / 1e6 for n in x], label="R4 repeated")
        plt.xlabel("Scored ticks in one episode")
        plt.ylabel("Network MACs (millions)")
        plt.legend()
        plt.savefig(out / "episode.png")
        plt.close()
        rows = ["|Path|Cold|Warm|", "|---|---:|---:|"]
        for name in ("padded", "valid", "selective"):
            v = evidence[name]
            rows.append(f"|{name}|{v['cold'][1]}|{v['warm'][1]}|")
        (out / "work.md").write_text("\n".join(rows) + "\n")
        return
    if stage == "profile":
        return profile(out)
    if smoke:
        from sentinel.p11.synthetic import fixtures

        parts = fixtures(yaml.safe_load(Path("configs/phase1_1.yaml").read_text()))
        cfg.update(
            epochs=2,
            batch=50,
            updates=3,
            mining=[1],
            high=[1, 4],
            medium=[0],
            low=[-2],
            refractory_ticks=[2],
        )
        if rehearsal:
            cfg.update(epochs=12, decay_epochs=50, mining=[5])
        identity = "synthetic only"
    else:
        parts, identity = sources(out, cfg)
    key = fingerprint(identity + json.dumps(cfg, sort_keys=True))
    state = out / "run.json"
    if state.exists() and json.loads(state.read_text())["key"] != key:
        raise ValueError("use a fresh output directory")
    save(state, dict(key=key, source=identity, config=cfg))
    lock = out / "lock.json"
    if lock.exists() and stage not in ("confirm", "resume"):
        raise ValueError("locked")

    if stage == "controls":
        from sentinel.p12.controls import compare

        return compare(parts, cfg, out, key, smoke, save)
    if not lock.exists() and stage in ("train", "resume"):
        clocks = preflight(parts["dev"], "dev", cfg)
        save(out / "opportunity.json", clocks)
        if any(
            clocks[k]["ceilings"][0] < 0.98 * clocks[k]["total"]
            for k in cfg["conditions"][:3]
        ):
            raise ValueError("development clock infeasible, inspect opportunity.json")

    def validation(net, front):
        chosen, _ = sweep(
            dict(observe(parts["dev"], "dev", cfg, front, net, 1 if smoke else 4)),
            cfg,
            "dev",
        )
        return (chosen["rank"][1], -sum(chosen["rates"]), -net.frames)

    if (
        stage in ("train", "resume")
        and not lock.exists()
        and not (out / "history.json").exists()
    ):
        net, front, history = fit(parts["train"], cfg, out, key, validation)
        save(out / "history.json", history)
    if stage == "train":
        return
    model = torch.load(out / "model.pt", weights_only=True)
    if model["key"] != key:
        raise ValueError("model mismatch")
    net = CNN().eval()
    front = Front()
    net.load_state_dict(model["net"])
    front.load_state_dict(model["front"])
    minutes = 1 if smoke else cfg["hours"] * 60
    if stage in ("evaluate", "resume") and not (out / "dev.json").exists():
        from scipy.stats import spearmanr

        x = front(Draw(parts["train"], cfg["seeds"][0]).batch(parts["train"], 100)[0])[
            :, None
        ]
        q, scales = simulate(net, x)
        streams = dict(observe(parts["dev"], "dev", cfg, front, net, 1 if smoke else 4))
        choice, _ = sweep(streams, cfg, "dev")
        cfg["refractory_ticks"] = [choice["policy"].get("refractory", 2)]
        arms = {}
        for name, m in [("fp", net), ("folded", net.folded()), ("fake", q)]:
            trial = (
                streams
                if name == "fp"
                else dict(
                    observe(parts["dev"], "dev", cfg, front, m, 1 if smoke else 4)
                )
            )
            rank, _ = sweep(trial, cfg, "dev")
            original = [z for v in streams.values() for _, z in v["scores"]]
            values = [z for v in trial.values() for _, z in v["scores"]]
            with torch.no_grad():
                check = parity(m, torch.cat([x[:1], x[1:2, :, :8]], 2), "selective")
            arms[name] = dict(
                best=rank,
                shared=summarize(trial, choice["policy"]),
                rho=spearmanr(original, values).statistic,
                parity=check,
            )
        from sentinel.p11.models import Verifier

        archived = Verifier.load(Path("results/phase1_1/full/m2/R4_mined.pt"))
        control = dict(
            observe(parts["dev"], "dev", cfg, None, archived, 1 if smoke else 4)
        )
        frozen = json.loads(Path("results/phase1_1/full/m5/frozen.json").read_text())[
            "operating"
        ]["7319"]
        arms["archived_rolling_single"] = summarize(
            control, dict(high=frozen["threshold"])
        )
        save(
            out / "dev.json",
            dict(
                arms=arms,
                policy=choice["policy"],
                weight_scales=scales,
                activation_stats=[
                    dict(scale=m.limit / 127, clipped=m.clipped, total=m.total)
                    for m in q.modules()
                    if isinstance(m, Round)
                ],
            ),
        )
    if stage == "evaluate":
        return
    dev = json.loads((out / "dev.json").read_text())
    cfg["refractory_ticks"] = [dev["policy"].get("refractory", 2)]
    if stage in ("calibrate", "resume") and not (out / "choice.json").exists():
        trial = dict(observe(parts["cal"], "cal", cfg, front, net, minutes))
        choice, curve = sweep(trial, cfg, "cal")
        save(out / "curve.json", curve)
        save(out / "choice.json", choice)
    if stage == "calibrate":
        return
    if stage == "lock" or (stage == "resume" and not lock.exists()):
        save(lock, lock_info(out, key, cfg), True)
    if stage == "lock":
        return
    if json.loads(lock.read_text()) != lock_info(out, key, cfg):
        raise ValueError("invalid confirmation lock")
    if stage == "resume" and (out / "confirmed.json").exists():
        if json.loads((out / "confirmed.json").read_text())["lock"] != digest(lock):
            raise ValueError("stale confirmation")
        print("Reusing completed confirmation")
        return
    save(out / "attempt.json", dict(lock=digest(lock), started=time.time()), True)
    policy = json.loads((out / "choice.json").read_text())["policy"]
    result = dict(source=identity, lock=digest(lock))
    for name, gate, clip in [
        ("continuous", None, False),
        ("gated", cfg["gate"], False),
        ("pcm_continuous", None, True),
    ]:
        trial = dict(
            observe(
                parts["test"],
                "test",
                cfg,
                front,
                net,
                minutes,
                policy,
                gate,
                True,
                clip,
            )
        )
        result[name] = summarize(trial, policy, primary=True)
        if name == "continuous":
            source_words = {
                k: [w["path"] for w in trial[k]["words"] if w["go"]]
                for k in cfg["conditions"]
            }
        if name == "gated":
            result["paired"] = paired(
                result["continuous"], result["gated"], cfg["conditions"], source_words
            )
        if not smoke and not clip:
            result[name + "_legacy"] = dict(
                legacy(parts["test"], front, net, policy, gate)
            )
    from sentinel.p12.diagnostics import verdict

    result["verdict"] = verdict(result, cfg, smoke)
    save(out / "confirmed.json", result, True)


def campaign(out, synthetic=False):
    """Primary first, then both replications. Never promote a replication."""
    if not synthetic:
        from sentinel.download import prepare

        prepare(Path("data"))
    seeds = yaml.safe_load(Path("configs/phase1_2.yaml").read_text())["seeds"]
    summary = {"primary": seeds[0], "synthetic": synthetic, "seeds": {}}
    for seed in seeds:
        folder = out if seed == seeds[0] else out / f"seed_{seed}"
        run("resume", folder, synthetic, seed, synthetic)
        record = json.loads((folder / "confirmed.json").read_text())
        summary["seeds"][seed] = dict(
            lock=record["lock"],
            verdict=record["verdict"],
            digest=digest(folder / "confirmed.json"),
        )
        save(out / "campaign.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--stage",
        choices="audit smoke campaign campaign-smoke controls controls-smoke train evaluate calibrate lock confirm replay profile plot report resume".split(),
        default="audit",
    )
    p.add_argument("--output", type=Path, default=Path("data/p12"))
    args = p.parse_args()
    start = time.monotonic()
    if args.stage in ("campaign", "campaign-smoke"):
        synthetic = args.stage == "campaign-smoke"
        campaign(args.output / "rehearsal" if synthetic else args.output, synthetic)
    elif args.stage in ("controls", "controls-smoke"):
        run("controls", args.output / args.stage, args.stage == "controls-smoke")
    elif args.stage == "smoke":
        run("resume", args.output / "synthetic", True)
    else:
        run(args.stage, args.output)
    print(args.stage, "elapsed seconds", time.monotonic() - start)
