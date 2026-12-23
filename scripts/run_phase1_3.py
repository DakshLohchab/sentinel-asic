"""SENTINEL 1.3. The development decision is mandatory before promotion."""

import argparse
from pathlib import Path
import os
import sys
import subprocess
import json
import time

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
os.environ.update(
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MPLCONFIGDIR=str(ROOT / ".cache/matplotlib"),
)
if __name__ == "__main__" and sys.argv[1:] == ["offline-audit"]:
    # Populate the corpus before importing the directory-derived vocabulary.
    from sentinel.download import prepare

    prepare(Path("data"))

from sentinel.p13.data import CFG, OUT, WORK, digest
from sentinel.p13.model import key


def passed(row):
    return min(row["hits"]) >= CFG["min_recall"] and max(row["rates"]) <= CFG["max_fah"]


def screen(name):
    from sentinel.p13.evaluate import evaluate, replay
    from sentinel.p13.diagnostics import clips, fragments

    if not (OUT / (name + "_clips.json")).exists():
        clips(name)
    for word in CFG["words"]:
        folder = OUT / (name + "_" + word)
        if not (folder / "sat.json").exists():
            evaluate(name, word)
        if not (folder / "replay.json").exists():
            replay(name, word)
        if not (folder / "fragments.json").exists():
            fragments(name, word)
        result = json.loads((folder / "choice.json").read_text())
        print(name, word, result, flush=True)
        if passed(result):
            return word
    return None


def decision():
    checks = {}
    for name in ["reference", "corrected"]:
        for word in CFG["words"]:
            folder = OUT / (name + "_" + word)
            row = json.loads((folder / "choice.json").read_text())
            events = json.loads((folder / "events.json").read_text())
            assert all(
                events[p]["continuous"]["hours"] >= CFG["dev_minutes"] / 60
                for p in CFG["profiles"]
            )
            checks[folder.name] = passed(row)
            if passed(row):
                return dict(eligible=word, screens=checks)
    return dict(eligible=None, screens=checks)


def closure():
    record = decision()
    if record["eligible"] is not None:
        raise RuntimeError("requires student qualification before integration")
    # Verify the frozen code and inherited evidence as well as the new records.
    baseline = OUT / "baseline.sha256"
    for line in baseline.read_text().splitlines():
        expected, path = line.split("  ", 1)
        if digest(Path(path)) != expected:
            raise ValueError(f"baseline mismatch: {path}")
    if digest(OUT / "partitions.json") != CFG["splits"]:
        raise ValueError("unexpected partitions")
    inputs = [
        baseline,
        OUT / "golden.csv",
        Path(__file__).relative_to(ROOT),
        Path("docs/phase1_3/PROTOCOL.md"),
        Path("configs/phase1_3.yaml"),
        *sorted(Path("sentinel/p13").glob("*.py")),
        *sorted(Path("tests/phase1_3").glob("*.py")),
    ]
    for p in sorted(OUT.rglob("*")):
        if (
            p.is_file()
            and p.name != "decision.json"
            and p.suffix in {".json", ".gz", ".pt"}
        ):
            inputs.append(p)
    return dict(
        **record,
        reason="No continuous development pass. No candidate confirmation. Legacy sources used for regression only.",
        key=key(),
        sha256={str(f): digest(f) for f in inputs},
    )


def main(stage):
    WORK.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    if stage == "offline-audit":
        from sentinel.p13.data import audit

        result = audit()
        (OUT / "partitions.json").write_bytes((WORK / "partitions.json").read_bytes())
        return result
    if stage == "smoke":
        from sentinel.p13.check import check

        subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "tests/phase1_3",
                "--ignore=tests/phase1_3/test_evidence.py",
            ],
            check=True,
        )
        return check()
    if stage == "gate-only":
        from sentinel.p13.gate import run, probes, vectors, reproduce

        vectors()
        probes()
        reproduce()
        return run()
    if stage == "timing":
        from sentinel.p13.timing import report

        return report()
    if stage == "coverage":
        from sentinel.p13.diagnostics import coverage

        return coverage()
    if stage == "regenerate":
        from sentinel.p13.tables import generate

        return generate()
    if stage == "control":
        from sentinel.p13.control import evaluate

        return evaluate()
    if stage == "sensitivity":
        from sentinel.p13.sensitivity import run

        decision()
        return run()
    if stage == "interrupts":
        from sentinel.p13.interrupts import run

        decision()
        return run()
    if stage == "mixed":
        from sentinel.p13.mixed import run

        decision()
        for name in ("reference", "corrected"):
            if not (OUT / (name + "_mixed.json")).exists():
                run(name)
        return
    if stage == "legacy":
        from sentinel.p13.legacy import regression

        decision()
        return regression()
    if stage == "precision":
        from sentinel.p13.precision import run
        from sentinel.p13.control import evaluate

        if decision()["eligible"]:
            raise ValueError("use selected student")
        run()
        return evaluate(True)
    if stage in ("lock", "confirmation"):
        path = OUT / "decision.json"
        info = closure()
        if stage == "lock" and not path.exists():
            with path.open("x") as f:
                json.dump(info, f, indent=2)
        if json.loads(path.read_text()) != info:
            raise ValueError("development decision changed")
        print(
            "No qualified model. Confirmation withheld. Verified development decision."
        )
        return
    if stage == "replay":
        from sentinel.p13.evaluate import replay

        for folder in sorted(OUT.glob("*_*")):
            if folder.is_dir() and (folder / "events.json").exists():
                replay(*folder.name.split("_"))
        return
    from sentinel.p13.model import train, load

    if not (OUT / "reference.pt").exists():
        if stage == "evaluate":
            raise ValueError("missing model")
        train()
    load("reference")
    if stage == "train":
        return
    if screen("reference"):
        return
    evidence = json.loads((OUT / "reference_clips.json").read_text())
    if not any(v["endpoints"]["-1024"]["top1"] for v in evidence.values()):
        raise ValueError("no evidence supporting completion correction")
    if not (OUT / "corrected.pt").exists():
        if stage == "evaluate":
            return
        train(True)
    screen("corrected")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage",
        choices="offline-audit smoke coverage gate-only train evaluate resume control precision legacy mixed sensitivity interrupts timing replay lock confirmation regenerate".split(),
    )
    args = parser.parse_args()
    start = time.monotonic()
    main(args.stage)
    print(args.stage, time.monotonic() - start, flush=True)
