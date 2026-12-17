# SENTINEL ASIC · Phase 1

**Phase 1.1 research branch** · [Results and decision](results/phase1_1/REPORT.md) · [Plain-language summary](docs/phase1_1/OVERVIEW.md) · [Run or resume](docs/phase1_1/REPRODUCE.md) · [Lab log](docs/phase1_1/STATUS.md)

Use `python scripts/run_phase1_1.py --stage audit` for the offline check or `python scripts/run_phase1_1.py --mode smoke` for the synthetic pipeline. The original Phase 1 project follows.

A CPU reference for the spoken keyword **go**. Noise-Aware Selective Spectral Escalation (NSSE) uses an adaptive activity detector and a small masked classifier to decide when to evaluate more frequencies. This repository tests a floating-point algorithm. It contains no hardware implementation or power measurements.

**Start with the [Phase 1 report](results/PHASE_1_REPORT.md)**. To explore the measurements, open [results/index.html](results/index.html) locally after cloning. It works offline with its adjacent figures directory. The selectors change the stream and operating mode. Arrow buttons step through all 20 research figures.

![Recall by noise condition](results/figures/12_recall.png)

## Windows 11 quick start

Use 64-bit Python 3.11. The examples run in PowerShell from the repository root. Activation is optional. Allow roughly 9 GB free space for the environment, original archive, extracted files and feature caches. Smoke mode uses the same official dataset download as full mode, but a much smaller subset for computation. The recorded results and WAV demo do not need the dataset download.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\run_phase1.py --mode smoke
.\.venv\Scripts\python.exe scripts\run_phase1.py --mode full
.\.venv\Scripts\python.exe -m pytest -q
```

The official manifest integration test runs after dataset preparation. Before the first download that one test skips. Direct requirements are pinned, including the PyTorch CPU build. Numba accelerates the recurrence and validation replay on the CPU. First use incurs compilation time.

For single-file inference use a mono 16-bit PCM WAV at 16 kHz. To make the startup behavior representative, include a quiet lead-in and at least one second after the word. Interrupt times are in seconds from the start. Partial frames and unfinished candidates at EOF are discarded.

```powershell
.\.venv\Scripts\python.exe scripts\listen.py "C:\audio\sample.wav" --name D_BALANCED
.\.venv\Scripts\python.exe scripts\run_phase1.py --mode full --plots-only
Start-Process .\results\index.html
```

Architecture names include A, B, C_ECO, C_BALANCED, C_PRECISION, D_ECO, D_BALANCED, D_PRECISION and D_SHARED. The last uses C_BALANCED thresholds to isolate dynamic ordering. The default is D_BALANCED. Add --smoke to use the locally produced small model.

## Reproduction and resumption

The Cloud run used these equivalent commands with a project-local Python installation and isolated environment. No special hardware or online speech service is needed.

```sh
uv venv --python 3.11 .venv
uv pip install --index-strategy unsafe-best-match -r requirements.txt
.venv/bin/python -m sentinel.download
.venv/bin/python scripts/run_phase1.py --mode smoke
.venv/bin/python scripts/run_phase1.py --mode full --until evaluate
.venv/bin/python scripts/run_phase1.py --mode full --plots-only
.venv/bin/python -m pytest -q
```

- The default runner is smoke mode. Use --config path/to/settings.yaml for a variant. Paths resolve from the repository root.
- Repeat a command to resume. Downloads validate uncompleted ranges and the entire archive. Features, completed model fits, calibration and per-condition results are cached using code, data and configuration fingerprints. An interrupted stage restarts at the last complete artifact. Cache keys can change with code revisions.
- The committed full model allows evaluation without retraining. To reproduce training from scratch, move the matching directory under models/full aside before running. To regenerate only figures, diagnostics and the comparison viewer from recorded data, use --plots-only. The signed-off narrative report is maintained separately. Preserve results before experimenting with alternate configurations.
- To pause after training or measurement use --until train or --until evaluate. Full results live in results, smoke runs under results/smoke. Scripts log to the console and the run log. The random seed is 2027. Tiny numerical differences across CPU libraries are possible.
- [Dataset preparation and attribution](data/README.md) cover external noise inputs. No music validation is included.

## Code and evidence

| Location | Role |
|---|---|
| sentinel/download.py, data.py | Verified archive, official splits, PCM and augmentation |
| sentinel/activity.py, dsp.py | Detector, ring, candidate collector, Goertzel, noise state |
| sentinel/learn.py | Training masks, Fisher scores, MLP and NumPy inference |
| sentinel/engine.py, streams.py | Causal inference, baselines, timestamps and operation counters |
| sentinel/metrics.py, diagnostics.py | Calibration, matching, uncertainty and attribution |
| sentinel/experiment.py, figures.py, summary.py | Caches, experiment tables, figures and offline viewer |
| [Metrics](results/metrics) | Compressed annotations, events, thresholds, tables and figure data |
| [Tests](tests) | Numerical, split, data safety, causality and accounting checks |

The working title refers to the intended long-term application. Phase 1 stops at the research decision in the report.
