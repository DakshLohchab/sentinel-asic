# Reproduce Phase 1.3

Work from the repository root on `codex/sentinel-phase-1-3`. Python 3.11.18, Linux, PyTorch 2.8.0+cpu, NumPy 2.2.6, Numba 0.61.2 and SciPy 1.15.3 were used. The cloud instance had two CPU equivalents, 8 GiB RAM and no CUDA device. One numerical thread per experiment let gate and training jobs overlap. Allow storage for both the official 2,428,923,189-byte archive and its extraction, plus at least 1 GiB for local caches. Use only trusted local checkpoints and pickle caches.

## Inspect the delivered evidence offline

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR="$PWD/.cache/matplotlib"
sha256sum -c results/phase1_3/baseline.sha256 --quiet
python scripts/run_phase1_3.py confirmation
python scripts/run_phase1_3.py regenerate
python -m pytest -q -rs
```

`confirmation` checks the recorded decision against the current files and exits without accessing speech. No eligible model exists. The baseline manifest covers every tracked file at 3082556. The second manifest in decision.json covers the protocol, code, tests, configuration, vectors, phase evidence, archived models and split records. The report, progress log, rendered charts and derived CSV are outside that digest. The suite includes dataset-dependent checks that may skip without the official extraction.

## Repeat the experiment in a disposable copy

Preserve the published evidence. To exercise all code paths, start from a separate clean copy of the branch with an empty local data/p13 and relocate its saved 1.3 results as below. Re-running directly on the delivered tree will reuse completed models and screens. Do not confuse this with retraining. Never copy private resume files from a different run.

```bash
# In that separate copy, with the same environment as above
mv results/phase1_3 results/phase1_3_saved
mkdir results/phase1_3
cp results/phase1_3_saved/baseline.sha256 results/phase1_3/
python -m sentinel.download
run_phase13() { python -u scripts/run_phase1_3.py "$1"; }
run_phase13 offline-audit
run_phase13 smoke
run_phase13 coverage
run_phase13 gate-only &
gate_pid=$!
run_phase13 train
wait "$gate_pid"
run_phase13 resume
run_phase13 evaluate
run_phase13 replay
run_phase13 control
run_phase13 precision
run_phase13 timing
run_phase13 mixed
run_phase13 interrupts
run_phase13 sensitivity
run_phase13 legacy
run_phase13 regenerate
python -m pytest -q -rs
run_phase13 lock
run_phase13 confirmation
```

The inherited downloader checks the archive. The audit independently verifies the archive, split SHA, word digests, noise segments, historical lock and mining source list. Smoke checks the mixer and sampler and runs the small unit suite without requiring completed campaign files. The training key binds audit, preflight, protocol, configuration, draw, model, mixture and scoring sources. The actual restart exercise used the command below after smoke, before running `train`, then completed the remaining epochs from the saved state.

```bash
python -c 'from sentinel.p13.model import train; train(stop=1)'
```

Each epoch atomically saves optimizer, model, statistics, sampler permutation with NumPy generator, Torch RNG and history. The cosine schedule derives from completed epochs. Rerun `resume` after interruption. It performs the missing screens and the one allowed completion correction when the two initial screens fail and the early-word probe is positive. `evaluate` uses existing weights. Per-condition private caches are keyed by model, evaluator, audit, duration, role, word and condition. Completed directories are reused. When modifying dependencies always start with a separate output tree and empty cache. Timings and checkpoint serialization need not reproduce byte for byte across environments.

The raw-ring check runs automatically for each screen. `replay` repeats it for the first minute of five conditions. `interrupts` rebuilds full development schedules from audio and verifies emission, suppression, start and tick counts before estimating delayed interrupt times. `mixed` uses historical W0 and each saved policy. `sensitivity` checks all old cooldowns and paired scene outcomes without changing any choice. `control` and `precision` benchmark only the archived 1.2 GO network, including a separate short calibration diagnostic. `legacy` accesses previously viewed 1.2 regression data after development choices. No new holdout was opened.

`lock` records the negative development decision and refuses to overwrite a changed decision. It also refuses promotion without student qualification. There is no locked candidate and no supported shortcut to confirmation. Reproduction of this failed screen is the scope of this runner.

## Trace conventions

Within each model and word directory, decompress CONDITION.json.gz as JSON for placements, levels, local SNR, SIR, SINR and continuous scores. Endpoints and wakes are absolute 16 kHz sample indices. Score i arrives at 16384 + 2048i. A match ID indexes target placements after filtering to target=true. events.json stores wake lists, shifts, suppression, work, and lost/gained IDs. curve.json.gz stores the development search. The tables derive from these records and gate.json.

The detector-only software reference promotes signed PCM16 by six bits into signed 24-bit state with 21 fractional bits. Arithmetic right shift floors negative values. Intermediate arithmetic widens to signed 64 bits before clamping to [−8388608,8388607]. golden.csv contains integer input and output plus the two floating controls for impulses, DC, full-scale transitions and silence. No hardware has been built.
