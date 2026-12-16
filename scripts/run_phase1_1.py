"""Phase 1.1. A mode selects the corpus. A stage resumes its prerequisites."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0,str(ROOT))
os.environ["OMP_NUM_THREADS"]="1"
os.environ["OPENBLAS_NUM_THREADS"]="1"

import yaml
from sentinel.config import fingerprint
from sentinel.download import digest

STEPS = {
    "aligned":["models","aligned"],
    "mine":["mining"],
    "capture":["gate","scoring","capture"],
    "calibrate":["calibration"],
    "policies":["spectral","early","policies"],
    "confirm":["confirm"],
}


def execute(stage, parts, cfg, out):
    if stage=="aligned":
        from sentinel.p11.aligned import compare
        compare(parts,cfg,out/"m2")
    elif stage=="mine":
        from sentinel.p11.mining import mine
        mine(parts,cfg,out/"m2")
    else:
        from importlib import import_module
        module = "calibration" if stage=="calibrate" else stage
        import_module("sentinel.p11."+module).run(parts,cfg,out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=["smoke","full"],default="smoke")
    p.add_argument("--stage",choices=["audit","reserve",*STEPS,"plots","all"],default="all")
    p.add_argument("--config",type=Path,default=Path("configs/phase1_1.yaml"))
    p.add_argument("--output",type=Path,default=Path("results/phase1_1"))
    args=p.parse_args()
    cfg=yaml.safe_load(args.config.read_text())
    out=args.output/args.mode
    out.mkdir(parents=True,exist_ok=True)
    if args.stage=="audit":
        from sentinel.p11.audit import run
        run(args.output/"audit")
        return
    if args.stage=="plots":
        from sentinel.p11.plots import draw
        draw(out)
        return
    import torch
    torch.set_num_threads(1)
    from sentinel.p11.bench import corpus
    if args.mode=="full":
        parts=corpus(out)
    else:
        from sentinel.p11.synthetic import fixtures
        parts=fixtures(cfg)
        (out/"partitions.json").write_text('{"corpus":"synthetic only"}')
    if args.stage=="reserve":
        return
    from sentinel.p11.models import R0_PATH
    previous = fingerprint(cfg,args.mode,digest(out/"partitions.json"),digest(R0_PATH),
        digest(Path("config.yaml")),digest(Path("requirements.txt")),sys.version.split()[0],
        [digest(p) for p in sorted(Path("sentinel").glob("*.py"))],
        digest(Path("sentinel/p11/bench.py")),digest(Path("sentinel/p11/synthetic.py")))
    for stage,names in STEPS.items():
        key=fingerprint(previous,[digest(Path("sentinel/p11")/(n+".py")) for n in names])
        stamp=out/f"{stage}.done.json"
        if stamp.exists():
            record=json.loads(stamp.read_text())
            if record["key"] != key:
                raise RuntimeError(f"{stage} inputs changed. Preserve results and use --output with a fresh directory.")
            for path,sha in record["artifacts"].items():
                if digest(out/path)!=sha:
                    raise ValueError(f"Changed artifact {path}. Use a new output location.")
            print(f"{stage} restored {key}",flush=True)
        else:
            lock=out/f".{stage}.key"
            if lock.exists() and lock.read_text()!=key:
                raise ValueError(f"Stale interrupted {stage}. Use a fresh --output.")
            lock.write_text(key)
            print(f"Starting {stage} {key}",flush=True)
            before={p for p in out.rglob("*") if p.is_file()}
            now=time.perf_counter()
            execute(stage,parts,cfg,out)
            required={"aligned":"m2/selection.json","mine":"m2/finalists.json","capture":"m3/gate.json",
                      "calibrate":"m4/operating.json","policies":"m5/frozen.json","confirm":"m6/metrics.csv"}
            files={out/required[stage]} | {p for p in out.rglob("*") if p.is_file() and p not in before
                        and ".cache" not in p.parts and p.name!="epochs.csv" and not p.name.startswith(".")}
            record=dict(key=key,elapsed_s=time.perf_counter()-now,artifacts={
                p.relative_to(out).as_posix():digest(p) for p in sorted(files)})
            stamp.write_text(json.dumps(record,indent=2))
            lock.unlink()
            print(f"Completed {stage} in {record['elapsed_s']:.1f}s",flush=True)
        previous=key
        if args.stage==stage:
            return
    if args.mode=="full" and not (out/"summary/spectral_latency.csv.gz").exists():
        from replay_phase1_1 import replay
        replay(out)
    from sentinel.p11.plots import draw
    draw(out)


if __name__=="__main__":
    main()
