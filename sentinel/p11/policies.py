"""M5. Lock two independent experiments before opening the confirmation set."""
import json
from pathlib import Path
from time import perf_counter
from ..download import digest
from .early import fit_prefix,tune_prefix
from .spectral import calibrate_orders
from .mining import load_finalists
from .models import R0_PATH


def run(parts: dict,cfg: dict,out: Path):
    start=perf_counter()
    dest=out/"m5"
    dest.mkdir(exist_ok=True)
    if not (dest/"cuts.json").exists():
        cuts=calibrate_orders(parts,cfg,dest)
        (dest/"cuts.json").write_text(json.dumps(cuts,indent=2))
    else:
        cuts=json.loads((dest/"cuts.json").read_text())
    spec=json.loads((out/"m3/gate.json").read_text())
    operating=json.loads((out/"m4/operating.json").read_text())
    nets=load_finalists(out)
    seed=str(cfg["seed"])
    weights,counts=fit_prefix(parts,cfg,spec,nets[seed],dest)
    print(f"Early classifiers fit on {counts}, elapsed {perf_counter()-start:.2f}s",flush=True)
    cutoff=tune_prefix(parts,cfg,spec,nets[seed],weights,operating[seed],dest)
    frozen=dict(config=cfg,gate=spec,operating=operating,goertzel=cuts,early=cutoff,
                prefix_counts=counts,prefix_sha=digest(dest/"prefix.npz"),r0_sha=digest(R0_PATH),
                finalists=json.loads((out/"m2/finalists.json").read_text()),
                partitions_sha=digest(out/"partitions.json"))
    (dest/"frozen.json").write_text(json.dumps(frozen,indent=2))
    print(f"Frozen prefix threshold {cutoff:.6f}, elapsed {perf_counter()-start:.1f}s",flush=True)
