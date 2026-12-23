# SENTINEL 1.7 · Implementation and CPU verification

> **Historical report for commit `b051a1b`.** The later training run stopped during epoch 39. Use the [recovery guide and current notebook](RECOVERY.md) for the repaired sampler, updated signatures and restart instructions. The measurements below describe the original CPU delivery.

**Decision on 23 December 2026 — ready for an owner-authorized private CUDA preflight.** The implementation and offline notebook passed CPU verification. No GPU fit, checkpoint selection or recognition improvement is claimed for 1.7. Physical feasibility remains open. The full-FP32 memory example exceeds the area budget.

This work is on the local `codex/sentinel-phase-1-7` branch of [DakshLohchab/sentinel-asic](https://github.com/DakshLohchab/sentinel-asic), based on [7a71d2e](https://github.com/DakshLohchab/sentinel-asic/tree/7a71d2ef96dc4bbe289ae20b1eab8ede243395e8). The default branch stopped at 1.1. All inherited files remain unchanged. No publication or external training job was performed. The original handoff, unpacked separately, still passes every supplied checksum.

[Recovered history](HISTORY.md) · [Audit and bounds](AUDIT.md) · [Frozen protocol](PROTOCOL.md) · [Cost worksheet](COST.md) · [Progress](PROGRESS.md) · [CPU data](../../results/phase1_7/cpu.json) · [Regression log](../../results/phase1_7/regression.log) · [Standalone notebook](../../notebooks/SENTINEL_1_7.ipynb)

## Why change supervision

The reviewed epoch-35 screen recovered 76 / 78 / 78 of 103 targets per condition. It also triggered on 18 aborted and 30 continued cut sources and woke four times in the W3 hour. At the strict joint point this fell to 34 / 36 / 41 hits, with one triggering source in each fragment group and zero negative-stream wakes. The completion veto released a disarmed decoder without rejecting a single high primary candidate. The independently reproduced optimistic fragment ceilings are 40 / 41 / 50. The hourly ceilings alone are 65 / 65 / 64. The required count is 98 in every primary condition.

The 1.7 hypothesis is that a network trained on complete events, competing speech and tails can distinguish their timing better than one trained on a single end-aligned score. That hypothesis remains untested at training scale.

## Architecture

![Direction A inference, cache and training-only auxiliary branch](architecture.svg)

The existing 16 kHz frontend uses a symmetric 512-sample Hann, 256-sample hop, 32 log₂ Mel bands and per-band statistics from four independent training batches. One stream supplies 184 frames after the 1,792-sample offset. Each tick uses 56 overlapping frames over 14,592 samples (912 ms). The first decision follows 16,384 real samples. Sixteen more follow at 2,048-sample intervals through 49,152.

The residual depthwise-separable network retains five p14 blocks and the two-layer mixer. The old average discarded time order. Two 96-value embeddings, earlier then current, now drive one biased linear logit. Equal halves of its weights reproduce a linear readout over the old mean. The auxiliary classifier uses the mean, exclusively for clear-window CE and the isolated diagnostic. BN statistics update only on training batches. The 1.7 decoder never calls the old multiclass word-margin function.

G4b uses the existing fixed-point 63/64 filter and activity schedule. The offline driver computes that causal mask before replay. A sleeping hop invalidates the cache and supplies no score. A cold job rebuilds two embeddings from the last 57 PCM hops. A warm job reads nine hops, makes eight new spectra and reuses the preceding embedding. The cache keys are absolute Mel frame indices. Training has no gate mask. The dense evaluation path can share raw scores across cutoffs, while the separate ring path verifies that sleep incurs no FFT or CNN calls.

A real score below cutoff or a 20-tick timeout rearms the decoder. Equality can fire only when armed and at least two ticks (256 ms) past the last wake. A missing observation cannot act as a low score. Maximum-cardinality one-to-one matching reports both [−128,+512] and [0,+512] ms around each estimated end. All unmatched times are retained, with duplicates in eligible windows and a separate early diagnostic for unmatched wakes from −512 to before −128 ms. Interrupt times include modeled job service.

## Training data and checks

The original cached partial download failed its digest and was left untouched. A separate [official Speech Commands V2](https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz) archive matched SHA-256 `af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58`. The reader verifies the official 105,829-file split, whole-speaker reservation, pinned path membership and nonoverlapping noise intervals. The notebook checks hashes of every train and development WAV using per-role manifests derived from that archive. Noise is checked separately. Only the training and development roles enter the pipeline. No calibration, previous test or confirmation evaluation was run.

| Role | Files | Speakers | Noise |
|---|---:|---:|---|
| Training | 84,843 | 2,112 | White noise, exercise bike, dude miaowing |
| Development | 5,398 | 131 | First half of running tap |

The sampler cycles shuffled speakers before choosing a recording. Eligibility filters can change realized speaker frequency. Full/cut twins share source, scale, bed, phase, interfering audio and continuation. The prefix is shifted to the common endpoint as in the historical probe. Both ends are truncated in a paired negative. Intact audio may retain its natural tail. Required splices use an 80-sample ramp. The intact local SNR calculation accounts for that envelope before the same gain is applied to the prefix. A shared headroom factor protects full, cut and target-removed PCM. SNR refers to the injected bed, excluding other voices. Cut SNR may differ because the gain is held fixed.

The 120-batch dry run generated **7,680 streams**, with 1,920 full, 1,920 cut, 2,880 other speech, 720 ambient and 240 silent. There were 2,195 complete events, 2,109 distinct training voices, 1,337 distinct target phases modulo 2,048 samples and 119,582 supervised negative ticks. The shortest competitor tail was 12,288 samples (768 ms). No post-gain overflow occurred. The maximum measured non-clean target SNR error was 0.01543 dB. Speech continuations, silence and noise each appeared in 640 matched pairs.

| Requested speech condition | Clean | +20 | +15 | +10 | +5 | 0 dB |
|---|---:|---:|---:|---:|---:|---:|
| Probability | 30% | 20% | 10% | 25% | 10% | 5% |
| Observed streams | 2,039 | 1,364 | 673 | 1,685 | 641 | 318 |

Seven time-marked examples appear in the CPU JSON. A two-word example has endpoints at samples 17,657 and 30,612 with 3,842 and 2,175 samples removed in its negative twin. A +5 dB interruption example ends at sample 28,470 and its immediate continuation ends at 31,670. The full event loss takes one maximum per end in [0,+256] ms, assigning shared ticks to the nearest eligible end. Shoulders are ignored for the background term. Every eligible negative contributes, with an equal mixture of its stream mean and one worst tick. The total adds the mean event loss, mean stream loss and 0.25 auxiliary CE.

### Training-cut review

Manually compared six original/truncated training spectrogram pairs with onset, splice and estimated end markers. Times below are source-relative milliseconds before placement. This is a visual energy review. Perceived completeness has not been established through listening.

| Onset / splice / end | Observation and disposition |
|---|---|
| 50 / 450.19 / 650 | Substantial support on both sides, retain as a candidate training proxy |
| 410 / 720 / 820 | Low relative removed energy, exclude |
| 20 / 446.50 / 570 | Clipped source and weak removal, exclude |
| 0 / 763.75 / 930 | Left-censored recording, exclude |
| 440 / 512.75 / 760 | Less than 100 ms remaining, exclude |
| 570 / 488.75 / 730 | Cut precedes estimated onset, exclude |

Train-only safeguards reject censored or clipped sources, empty or short support and weak remaining or removed energy. The dry run logged 764 weak, 577 censored, 179 clipped, 42 short and 8 empty flags. Flags can overlap. Ambiguous examples are redrawn before the loss. The p14 evaluation probe was left unchanged, including its one empty cut and separate 102-source safeguard.

## CPU findings and readiness

- **148 tests passed, zero skipped** with the private score and audio options enabled. Both pre-existing precision test modules were intentionally excluded. Ruff and notebook schema checks passed.
- The isolated notebook installed all 32 embedded source/configuration files byte-for-byte. All code cells ran in CPU mode without Git access. Two disposable optimizer updates checked gradients, loss finiteness and restore. The replayed second update produced identical model state. These short checks do not establish convergence.
- The largest absolute FP32 difference between dense and cached scores was 1.863 × 10⁻⁸ versus a 10⁻⁴ limit. Chunk boundaries preserved decisions at the three parity cutoffs. Changing future audio preserved earlier evaluation scores. A training-only W3 minute had 401 active decisions, 23 cold jobs and 4,312 transforms. The silence example incurred zero jobs.
- A CPU integration check used random weights and a reject-all control. Clean and matched target-removed streams returned 4,211 scores each, with 103 and zero target labels respectively. A full W3 hour returned 28,118 scores. All 721 probes returned 16 finite scores each. The auxiliary path accepted 103 isolated clips. No new development cutoff was selected.
- **31,533 deployed parameters, 35,025 including auxiliary.** Cold/warm MACs are 349,792 / 83,712. Estimated service at 10 MHz is 125.0504 / 23.5014 ms. Three 28,118-job patterns each had zero modeled drops and late arrivals. Logical storage is 254,912 bytes including weights and scratch. The 13-bank FP32 illustration would consume about 12.22 mm² for memories alone. [Assumptions and sensitivity](COST.md) include single-port conflicts, padding, stalls, input writes and scales.

**Remaining risks** include imperfect energy labels, repeated development speakers and noise, low severe-noise gate opportunity, an unmeasured CUDA environment, streaming I/O throughput, near-threshold divergence after a full fit, cold timing sensitivity and memory area. The test fixtures validate behavior and bookkeeping. No full 1.7 development selection, accuracy, false-alarm rate, power, die fit or physical timing has been established.

## Reproduction and stop point

Use the repository root and Python 3.11 with the pinned CPU requirements. The handoff and V2 paths below are local to this workspace. Set them to equivalent private inputs elsewhere. The notebook build uses only the standard library.

```bash
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=2
export SENTINEL_V2=/workspace/scratch/v2
export SENTINEL_SCORES=/workspace/handoff/SENTINEL_results.zip
.venv/bin/python -m pytest -q -rs --ignore=tests/phase1_3/test_precision.py --ignore=tests/phase1_4/test_precision14.py
.venv/bin/python -m sentinel.p17.verify "$SENTINEL_V2"
.venv/bin/python -m sentinel.p17.budget
.venv/bin/python scripts/build_phase1_7.py
```

The legacy official-manifest integration test additionally expects the name-only CSV from `sentinel.data.partition` at `data/manifests/speech.csv` and the V2 official lists under `data/v2`. These local inputs remain ignored. The private replay and V2 tests skip when their respective environment variables are absent.

**Pinned future launch, only after explicit authorization.** Notebook SHA-256 `b547b0f4e407603847b5b7b816cc3a611a9cc04de4ea52b12278aaaebd1b9036`. Code/config signature `f77c99528c203845162ef77fa67720c36cfa47320472ab3cb2fabbd809cf3756`. In a fresh private Kaggle kernel attach one verified extracted V2 root. Leave Internet off. The shipped default is inspect. CPU mode runs the verification above. For the single future fit, the settings are `MODE="fit"`, `AUTHORIZED=True`, real remaining session hours and an empty RESUME for a new run. The notebook executes the following call after its guards.

```python
fit(dataset, WORK / "sentinel17_fit", authorized=AUTHORIZED,
    hours=HOURS_REMAINING, resume=Path(RESUME) if RESUME else None)
```

The fixed budget is seed 7319, 60 × 120 updates, 64 streams, FP32 AdamW. CUDA checks include dry backward throughput and restored preflight state. The time estimate uses a 1.5 multiplier and ten minutes per pending review. Actual review time can exceed this allowance. Save each five-epoch checkpoint, its digest and logs privately. Resume the same fit only. Review 20/40/60 under the [frozen gates](PROTOCOL.md), then stop on failure or lock a development candidate. Independent calibration and confirmation require a later decision. No GPU training or subsequent implementation stage has been started.
