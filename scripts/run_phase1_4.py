"""Phase 1.4 offline evidence, GPU checkpoint import and screened evaluation."""

import argparse, csv, json, os, sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
os.chdir(root)
sys.path.insert(0, str(root))
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
from sentinel.p14.core import OUT, WORK, OLD, CFG, digest, save, parts


def import_run(folder, stage):
    import torch, shutil
    from sentinel.p14.train import signature

    files = ["best"] if stage == "fit" else ["ptq", "qat"]
    for name in files:
        p = folder / (name + ".pt")
        assert digest(p) == p.with_suffix(".sha256").read_text().strip()
        state = torch.load(p, map_location="cpu", weights_only=True)
        assert state["source"] == signature()
        if stage != "fit":
            assert state["parent"] == digest(OUT / "best.pt")
        if (OUT / p.name).exists() and digest(OUT / p.name) != digest(p):
            raise ValueError("model already archived")
    for name in files:
        for ext in ["pt", "sha256"]:
            p = folder / (name + "." + ext)
            shutil.copyfile(p, OUT / p.name)
    p = folder / ("history.json" if stage == "fit" else "qat_history.json")
    shutil.copyfile(p, OUT / p.name)


def wiring():
    from sentinel.p14.draw import Bank, Draw
    from sentinel.p14.model import Residual, Front
    from sentinel.p14.stream import parity, scene
    import torch

    torch.manual_seed(7319)
    data = parts()
    b = Bank(data["train"], limit=10)
    d = Draw()
    x, y = d.batch(b)
    front = Front()
    front.fit(x)
    net = Residual().eval()
    xx = next(scene(data["dev"], "marvin", "dev", "clean"))[0]
    r = parity(net, front, xx, dict(high=-2, medium=-3, low=-8))
    save(
        OUT / "wiring.json",
        dict(
            kind="untrained, limited source cache",
            parity=r,
            batch=list(x.shape),
            levels=d.quality.tolist(),
            labels=y.bincount(minlength=36).tolist(),
            target=int((y == 16).sum()),
        ),
    )
    print(r)


def tables():
    def load(p):
        return json.loads(p.read_text())

    def write(name, rows):
        with (OUT / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)

    rows = []
    base = load(OUT / "baseline.json")
    for c, d in load(OUT / "heads.json").items():
        for arm in ("continuous", "G4b_fixed"):
            v = d[arm]
            item = dict(
                condition=c,
                arm=arm,
                wakes=v["wakes"],
                old_matches=base[c]["old"]
                if c in base and arm == "continuous"
                else None,
            )
            for k in [
                "hit",
                "word_miss",
                "completion_veto",
                "both_missed",
                "timing_desync",
                "suppressed",
                "vote",
                "no_opportunity",
                "unmatched",
            ]:
                item[k] = v["counts"].get(k, 0)
            assert sum(v["counts"].values()) == (103 if c in base else 0)
            rows.append(item)
    write("historical.csv", rows)
    write(
        "activity.csv",
        [
            dict(
                workload=k,
                **{
                    key: v[key]
                    for key in ("frames", "active", "duty", "cold", "ticks", "fft")
                },
            )
            for k, v in load(OUT / "gates.json")["workloads"].items()
        ],
    )
    rows = []
    for name, u in load(OUT / "cycles.json").items():
        for mode in ["serial", "parallel"]:
            for i, stage in enumerate(["cold", "warm"]):
                rows.append(
                    dict(
                        head=name,
                        mode=mode,
                        job=stage,
                        mac=u["costs"][i]["mac"],
                        frames=u["costs"][i]["frames"],
                        cycles=u[mode]["cycles"][i],
                        ms=u[mode]["cycles"][i] / 10000,
                        **{
                            k: u[mode]["restart"][k]
                            for k in ["drops", "late", "max", "p95", "backlog"]
                        },
                    )
                )
    write("timing.csv", rows)
    rows = []
    for folder in sorted(OUT.glob("*_*")):
        if not (folder / "summary.json").exists():
            continue
        for c, r in load(folder / "events.json").items():
            for arm in ["continuous", "fixed"]:
                v = r[arm]
                rows.append(
                    dict(
                        screen=folder.name,
                        condition=c,
                        arm=arm,
                        old_hits=len(v["old_ids"]),
                        **{
                            k: v[k]
                            for k in [
                                "hits",
                                "total",
                                "hours",
                                "rate",
                                "upper95",
                                "ticks",
                                "cold",
                                "forced",
                                "fft",
                                "duty",
                            ]
                        },
                    )
                )
    if rows:
        write("streams.csv", rows)


def main(args):
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    if args.stage == "audit":
        from sentinel.p14.audit import replay, gates

        replay()
        gates()
    elif args.stage == "legacy":
        from sentinel.p14.audit import heads, historical_fragments

        heads()
        historical_fragments()
    elif args.stage == "pairs":
        from sentinel.p14.fragments import audit_pairs

        part = parts()["dev"]
        save(
            OUT / "paired_inputs.json",
            {word: audit_pairs(part, word) for word in ["go", "marvin"]},
        )
    elif args.stage == "timing":
        from sentinel.p14.timing import report

        report()
    elif args.stage == "wiring":
        wiring()
    elif args.stage == "tables":
        tables()
    elif args.stage == "import-run":
        if not args.folder:
            raise ValueError("specify trusted Kaggle output directory")
        import_run(args.folder, args.run)
    elif args.stage == "evaluate":
        from sentinel.p14.evaluate import evaluate

        evaluate(args.model, args.role)
    elif args.stage == "mixed":
        from sentinel.p14.mixed import run

        run(args.model)
    elif args.stage == "verify":
        for row in (OUT / "baseline.sha256").read_text().splitlines():
            h, f = row.split("  ", 1)
            if digest(Path(f)) != h:
                raise ValueError(f)
        print("Baseline unchanged")
        if not (OUT / "best.pt").exists():
            print("INCOMPLETE: no fitted model. Confirmation withheld.")
    elif args.stage == "precision":
        from sentinel.p14.diagnostics import precision

        precision()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage",
        choices="audit legacy pairs timing wiring tables import-run evaluate mixed verify precision".split(),
    )
    parser.add_argument("--role", choices=["dev", "cal"], default="dev")
    parser.add_argument(
        "--model",
        choices=["word", "folded", "ptq", "qat", "completion"],
        default="word",
    )
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--run", choices=["fit", "precision"], default="fit")
    main(parser.parse_args())
