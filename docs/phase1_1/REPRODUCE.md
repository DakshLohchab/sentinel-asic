# Phase 1.1 reproduction

The working directory is the repository root. Requires 64-bit Python 3.11, CPU PyTorch and the pinned packages in requirements.txt. The runner fixes the frame size at 256 samples and rate at 16 kHz. Keep these constants unchanged. Use a fresh output folder for experimental settings. Allow roughly 9 GB for the environment and V2 download plus extraction. Offline audit and smoke mode need the checkout and dependencies only.

## Windows PowerShell

These commands are written for native Windows. Only Linux was available for execution.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\run_phase1_1.py --stage audit
.\.venv\Scripts\python.exe scripts\run_phase1_1.py --mode smoke
.\.venv\Scripts\python.exe scripts\run_phase1_1.py --mode full --stage plots
.\.venv\Scripts\python.exe scripts\verify_phase1_1.py
.\.venv\Scripts\python.exe scripts\run_phase1_1.py --mode full --output data\reproduction
```

## Linux

The existing 3.11.18 project environment was reused. For a new environment, install with the following commands.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

```sh
.venv/bin/python -m pytest -q
.venv/bin/python scripts/run_phase1_1.py --stage audit
.venv/bin/python scripts/run_phase1_1.py --mode smoke
.venv/bin/python scripts/run_phase1_1.py --mode full --stage plots
.venv/bin/python scripts/verify_phase1_1.py
.venv/bin/python scripts/run_phase1_1.py --mode full --output data/reproduction
```

The reference results are in results/phase1_1/full. The final command starts a clean reproduction in an ignored directory and can be repeated to resume. The Phase 1 integration test that checks the local speech manifest skips on a clone until the Phase 1 manifest is present. The Phase 1.1 runner reads the original official lists directly. The verifier needs Git history through the reviewed Phase 1 commit.

### Optional timestamp replay

A fresh full run with the default all endpoint automatically replays the five speech conditions once to recover per-wake spectral latencies. This extra verification pass checks six counts at every threshold. It needs V2 and leaves the frozen measurements intact. For a run stopped at confirm, run the pair below to populate pooled spectral latencies. A plots-only run uses the saved timestamps if present and otherwise leaves those pooled fields empty. Per-condition latencies are always in m6/metrics.csv.

```powershell
.\.venv\Scripts\python.exe scripts\replay_phase1_1.py --output data\reproduction
.\.venv\Scripts\python.exe scripts\run_phase1_1.py --mode full --stage plots --output data\reproduction
```

```sh
.venv/bin/python scripts/replay_phase1_1.py --output data/reproduction
.venv/bin/python scripts/run_phase1_1.py --mode full --stage plots --output data/reproduction
```

## Stages

Append --stage followed by the desired endpoint to the last command. Each stage includes unfinished prerequisites. Keep the same --output across commands.

| Endpoint | Work |
|---|---|
| audit | Read Phase 1 tables only and reconstruct capture and wake times |
| reserve | Verify V2 splits and reserve whole speakers |
| aligned | Compare aligned models and report development average precision |
| mine | Mine training-only negatives and fit two additional seeds |
| capture | Compare listening schedules with one fixed verifier |
| calibrate | Sweep event cutoffs including two negative hours |
| policies | Calibrate B/C/D/E and train prefix scores, then lock settings |
| confirm | Run both experiments on held-out timelines with two CPU workers |
| plots | Regenerate summaries and PNG/SVG from saved measurements without fitting |
| all | Run the modeling pipeline and plots, the default |

A successful stage records an input fingerprint and output digests. Inputs include the YAML, speaker/filename partition digests, V2 background hashes and ranges, model and package identities, Python patch version, relevant source files and previous stage key. The original archive is verified at download. As in Phase 1, the ready marker assumes extracted WAVs remain intact. Re-extract from the checked archive and start with fresh output if files were edited. An interrupted fit restarts the unfinished model, retaining completed valid checkpoints. Per-timeline JSON caches are local only. Existing completed stage files are checked before reuse. If an input or artifact check fails, preserve the old experiment and use another --output. Do not mix checkpoints between outputs.

The first run called aligned.compare and mining.mine directly before the staged launcher was finalized. Their completion manifests use their recorded input fingerprints and output digests. M5 likewise ran the Goertzel sweep before the prefix stage. The epoch log and actual stream timings are in full/m2/epochs.csv and full/m6/metrics.csv. Warm caches do not remeasure runtime. The prose report describes the committed experiment and is not regenerated.
