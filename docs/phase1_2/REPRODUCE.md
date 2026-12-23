# Reproduce Phase 1.2

Run at repository root. Only the existing CPU requirements are needed. Use an isolated output folder under ignored data. Never point the runner at the archive or any tracked results. No web service or GPU required. No audio is bundled. No new research result can be inferred from smoke.

## Linux

Tested with the project .venv, Python 3.11.18, torch 2.8.0+cpu, NumPy 2.2.6, scipy 1.15.3. The offline environment had four CPUs, 32 GiB and 60 GiB free. The V2 continuation used two CPUs, 8 GiB and 7.5 GiB free initially. Torch used two threads and OpenBLAS one. The runner sets thread limits. If rebuilding the environment, use the existing README uv instructions and requirements.txt.

```bash
source .venv/bin/activate
export XDG_CACHE_HOME="$PWD/.cache" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -m pytest -q -rs
sha256sum -c results/phase1_2/base.sha256 --quiet
python scripts/run_phase1_2.py --stage audit --output data/offline
python scripts/run_phase1_2.py --stage replay --output data/offline
python scripts/run_phase1_2.py --stage profile --output data/offline
python scripts/run_phase1_2.py --stage report --output data/offline
python scripts/run_phase1_2.py --stage smoke --output data/p12
```

These stages ran on Linux. Replay repeats the historical audit. Report and plot both regenerate the episode plot and work table from profile. REPORT.md is the reviewed narrative. Smoke runs the reduced train through confirm workflow on generated tones in a separate synthetic subdirectory. Repeating it verifies the lock and reuses the completed result. The tracked smoke/model.pt is the synthetic checkpoint only. The recovery test loads weights and normalization with torch weights_only. Seeds and file digests are recorded in smoke/lock.json.

## Speech Commands workflow

The network-enabled continuation verified and extracted the official archive. Prefer the campaign command below to reproduce all seeds. For a separate primary-only run use the following commands. Budget at least 9 GB for V2 and tooling plus space for run products. Run the secondary controls separately.

```bash
python -m sentinel.download
python scripts/run_phase1_2.py --stage resume --output data/p12
```

Resume performs remaining stages through the single confirmation attempt. For individual stages replace resume in order with train, evaluate, calibrate, lock, confirm. To inspect calibration before confirmation run only the first three. A fresh training run verifies archive SHA-256, hashes paths and sources, compares split metadata to p11, checks noise segments and runs a development timing preflight. Every epoch atomically saves optimizer, torch and sampler RNG state, pool, cursor, best weights and history. The scheduler derives its position from the completed epoch count. An interrupted epoch starts again from the last boundary. Only load trusted, locally generated resume.pt files. A changed code or data fingerprint needs a separate directory and disclosure. The lock binds the settings, code and data key, training history, development selection, model and calibration curve. attempt.json is exclusive. A failed confirmation requires investigating and documenting invalidation, never deleting the marker to retry.

## Windows PowerShell

Untested. From the checkout with Python 3.11 installed, use the pinned CPU packages.

```powershell
py -3.11 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
$env:OMP_NUM_THREADS = "2"
$env:OPENBLAS_NUM_THREADS = "1"
& $python -m pytest -q -rs
& $python scripts\run_phase1_2.py --stage audit --output data\offline
& $python scripts\run_phase1_2.py --stage replay --output data\offline
& $python scripts\run_phase1_2.py --stage profile --output data\offline
& $python scripts\run_phase1_2.py --stage report --output data\offline
& $python scripts\run_phase1_2.py --stage smoke --output data\p12
& $python -m sentinel.download
if ($LASTEXITCODE -eq 0) { & $python scripts\run_phase1_2.py --stage resume --output data\p12 }
```

Historical SHA checks require byte-preserving checkout including line endings. The two network destinations needed here are storage.googleapis.com for the verified archive and smacd-conference.org for the optional schedule check. No music or external recordings were supplied.

## Continued work and automation

Use a fresh directory for revision 1.2. The original quick smoke evidence remains archived. Linux checks using the revised runner are below.

```bash
python scripts/run_phase1_2.py --stage controls-smoke --output data/run2
python scripts/run_phase1_2.py --stage campaign-smoke --output data/run2
```

The first runs eight synthetic development comparisons. The second runs separate fit, development, calibration, lock and evaluation for 7319 then 7320 and 7321. A second invocation reuses completed locks. The corresponding Windows commands are untested.

```powershell
& .\.venv\Scripts\python.exe scripts\run_phase1_2.py --stage controls-smoke --output data\run2
& .\.venv\Scripts\python.exe scripts\run_phase1_2.py --stage campaign-smoke --output data\run2
```

The single real-data entry point for Linux is below. It prepares the official archive, executes primary then both replications, and keeps the original primary in the output root. The secondary controls are a separate development-only command. No model selection depends on test results. Linux was tested with real data. PowerShell remains untested.

```bash
.venv/bin/python scripts/run_phase1_2.py --stage campaign --output data/p12-v12
.venv/bin/python scripts/run_phase1_2.py --stage controls --output data/p12-v12
```

```powershell
& .\.venv\Scripts\python.exe scripts\run_phase1_2.py --stage campaign --output data\p12-v12
& .\.venv\Scripts\python.exe scripts\run_phase1_2.py --stage controls --output data\p12-v12
```

Keep the folder and rerun the same stage to resume. Each seed has its own model.pt and resume.pt. Full campaign checkpoints stay in ignored data. Recreate generated checkpoints with campaign-smoke in a fresh output tree. The compressed evidence stores byte-preserved JSON and hashes for each seed. Hash the decompressed bytes when verifying.

### V2 source audit

After archive verification, run `.venv/bin/python scripts/audit_v2_sources.py > data/v2-audit.json` on Linux or `& .\.venv\Scripts\python.exe scripts/audit_v2_sources.py | Set-Content -Encoding utf8 data/v2-audit.json` in PowerShell. Compare parsed JSON to results/phase1_2/v2/sources.json. Unique seconds count each distinct WAV digest once per class and role. Durations exclude zero padding. The sample checks use five files per binary speech class in each used split. No changes to scoring. For the official integration test, generate an absent local manifest with `.venv/bin/python -c 'from sentinel.data import partition, Path; partition(Path("data/v2")).to_csv("data/manifests/speech.csv",index=False,mode="x")'` before pytest. On Windows use the venv Scripts executable and escape internal quotes as needed.

### V2 development diagnostics

From the repository root after primary dev.json, the extra scripts use the same checked data and no confirmation results. Keep the trusted primary resume.pt locally for the single conditional training continuation. Use a fresh folder when changing code. Linux commands follow.

```bash
.venv/bin/python scripts/diagnose_v2.py data/p12-v12 > data/diagnose.json
.venv/bin/python scripts/recover_v2.py data/p12-v12 > data/qat.json
.venv/bin/python scripts/screen_v2.py data/p12-v12 > data/screen.json
```

PowerShell equivalents are untested.

```powershell
& .\.venv\Scripts\python.exe scripts/diagnose_v2.py data/p12-v12 | Set-Content -Encoding utf8 data/diagnose.json
& .\.venv\Scripts\python.exe scripts/recover_v2.py data/p12-v12 | Set-Content -Encoding utf8 data/qat.json
& .\.venv\Scripts\python.exe scripts/screen_v2.py data/p12-v12 | Set-Content -Encoding utf8 data/screen.json
```

Development-only diagnostics leave the primary fingerprint, operating point and lock untouched. Recovery continues the selected last epoch on the same sampler with fresh AdamW at 0.00003, four epochs, same frozen fake-quantization ranges and folded biases. The straight-through gradient is zero outside the clipping range. The two extra screens use the same 1,200 updates and fresh views as cnn_base. Inverse sampling draws with replacement within each freshly generated batch, giving the three classes equal expected weight. It does not recreate the historical capped dataset. The 35-way head is training-only, using the final embedding, excluding clipped-span, background and distractor rows. No word labels reach inference.

### Verify the archived V2 evidence

Run `.venv/bin/python scripts/verify_v2.py data/v2-tables` from the repository root. This checks file digests and recorded locks, rechecks verdicts and event totals, then writes profiles.csv and performance.png without opening raw audio or repeating inference. It needs the pinned Python packages. Use `& .\.venv\Scripts\python.exe scripts/verify_v2.py data/v2-tables` on Windows. For the primary negative context after a local campaign run, use `.venv/bin/python scripts/trace_v2.py data/p12-v12 > data/trace.json` or `& .\.venv\Scripts\python.exe scripts/trace_v2.py data/p12-v12 | Set-Content -Encoding utf8 data/trace.json`. This re-creates placements around saved timestamps with no classifier calls. Compressed confirmed.json.gz files retain exact JSON bytes. Load trusted model.pt with torch.load(path, weights_only=True, map_location="cpu"), then restore CNN and Front state dictionaries from net and front respectively and set both to eval mode.

Run the PTQ-only calibration screen with `.venv/bin/python scripts/ptq_v2.py data/p12-v12 > data/ptq_cal.json` or `& .\.venv\Scripts\python.exe scripts/ptq_v2.py data/p12-v12 | Set-Content -Encoding utf8 data/ptq_cal.json`. It requires the primary FP32 lock, rechecks training scales, and uses only training and calibration waveforms for the screen. No new confirmation is issued.
