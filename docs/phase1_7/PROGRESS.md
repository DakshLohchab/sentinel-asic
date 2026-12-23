# Phase 1.7 development record

## 2026-12-22 · M0 · Recover the baseline

The clean checkout and origin/main ended at Phase 1.1 (4ae1659). Verified the separate remote 1.4 tip 7a71d2ef96dc4bbe289ae20b1eab8ede243395e8, checked for a later branch and created local codex/sentinel-phase-1-7 there. No reset, merge or publication. Verified all 18 handoff hashes outside Git. Read both historical notebooks, all 13 reviewed cells, audit, plan, readmes and underlying p11–14 implementations. No notebook executed. See HISTORY.md for the missing lineage. The old .part file fails the official digest, so left it alone and requested a fresh verified public archive outside Git. Next check the saved scores without loading weights. Original session and unbundled 1.5d weights remain unavailable.

## 2026-12-22 · M1 · Freeze and independently replay

Ran the supplied report against the intact ZIP with assertions, Python 3.12.14 and NumPy 2.3.5. Eight regenerated files matched byte-for-byte. Kept input/output SHA-256 manifest and trace outside Git. Added optional private and synthetic regressions, 4 passed, comparing p14 rollout, raw rearm, all five rules and an independent sorted frontier calculation. The high-or-two-vote family cannot clear 98/103. The ten-minute screen hides W3 and continuous W2 failures. Locked PROTOCOL.md and phase1_7.yaml before training code. No weights deserialized. Next verify training partitions and supervision. The bounds do not apply to a new representation.

## 2026-12-22 · M2 · Continuous supervised examples

Added a role-restricted V2 reader, speaker cycles, 49,152-sample streams, source-paired controls and target-removed PCM. p13 local SNR, common headroom and the unchanged p14 evaluation probe prevent mixing evidence across experiments. Three synthetic tests passed for boundaries, all contexts, double cuts, tail coverage, PCM and sampler restoration. Rejected empty, short, weak, clipped or censored target cuts before applying penalties. These filters cannot determine perceived completeness. Real WAV validation and doubtful-example review still required.

## 2026-12-22 · M3 · Event graph and decoder

Three loss tests passed for disjoint assignment, shoulders, empty sets, hard-tick gradient and auxiliary masking. Five more passed for ordered embeddings, tied readout, changing future inputs, stale cache, sleep, release and one-to-one matching. The p14 encoder is unchanged. A new adapter caches absolute rows and reuses only the immediately preceding embedding. Counted 35,025 training and 31,533 deployed parameters. The offline driver consumes causal G4b masks, not future acoustic context. Next check real V2 parity and bound memory/service. No trained accuracy is available.

## 2026-12-22 · M4 · V2 recovery and physical constraints

The fresh 2,428,923,189-byte V2 download passed the official SHA-256. Verified all partition names, 84,843 training and 5,398 development waveforms and allowed noise, without fitting or reading held-out speech into the pipeline. Four scene tests passed including the unchanged historical probe (103 sources, one empty, zero zero-energy removals). Reviewed six private training spectrogram pairs by hand. Five doubtful cases rejected. Retain the semantic-label caveat. Initial 120 dry batches had zero post-gain overflow. See REPORT.md for the final run.

Forward hooks agreed with 349,792/83,712 cold/warm MACs and 7,104,096 per dense training stream. Two budget tests passed including 28,118 consecutive restarts and an intentionally overloaded queue. Serial budget has little cold slack and the all-FP32 SRAM example exceeds the area target. Next package the guarded training loop and validate real-audio restart, timing and standalone execution.

## 2026-12-22 · M5 · Restartable FP32 training

Added training-only normalization, AdamW schedule, event and auxiliary gradients, state digests, atomic checkpoints, RNG and speaker-order recovery, an opt-in CUDA guard and a projected session budget. A synthetic restart initially failed because a long pair left under 400 ms for an immediate competitor. Bounded the second word and gap while preserving its separate label and 768 ms tail. All three training tests then passed, including an identical CPU next update, rejection of damaged state and a blocked implicit fit. Added train/dev per-role waveform digests computed from the verified archive for offline mounts. Next exercise full-length CPU data checks and notebook packaging. CUDA throughput is unknown.

## 2026-12-22 · M6 · Reconstruct audio and verify the integrated path

Regenerated G4b from official development PCM. All ten masks, target endpoints and 721 independent probe masks and metadata matched the archive. Added this as an optional regression. Ran a full dry epoch of 120 batches and two disposable CPU optimizer updates with restart. Fixed a report serialization failure caused by the inherited NumPy no-energy counter, then reran successfully. Measured 7,680 streams, 2,195 events, 119,582 negative ticks and a minimum 12,288-sample competitor tail. One training-only dense-speech minute gave 401 gated ticks, 23 cold starts, 4,312 transforms. All check outputs are for functionality only. Added future development review code, exercised its grid on synthetic inputs. The full 1.7 development screen remains closed until a fit is authorized.

## 2026-12-22 to 23 · M7 · Independent sweep, notebook and final corrections

Cross-checked all 1,830 historical policies, both listening modes, all negative profiles and both fragment denominators using an independent implementation with explicit release deadlines. All agreed. Added the regression to tests/p17. An edge-case test showed a short, late target could place an interferer end at sample 38,880. Capped it at 36,864 and asserted the minimum tail. A direct waveform subtraction check found 9.9639 dB on a synthetic 10 dB spliced target. Applied the same gain correction to both versions, including the splice envelope in the intact energy calculation. The rendered fixture now passes within 0.002 dB.

Built the self-contained, output-free notebook. After the workspace resumed, recovered the first CPU result and generated the missing legacy split manifest from file names. Validated the final notebook again and executed all its code cells with CPU mode in a separate working directory without repository imports. Source digest, manifests, two-step optimizer restart, cache comparison and timing passed. Worst measured non-clean target SNR error was 0.01543 dB. The default mode performs graph inspection with training disabled. No Kaggle session or GPU was started. Next review the evidence and preserve the local branch.

## 2026-12-23 · M8 · Delivery verification and stop

148 CPU tests passed with zero skips in the allowed suite. Excluded the two legacy precision modules. Ruff, nbformat v4 validation, 32-file snapshot equality and all 18 original handoff checksums passed. Checked the untrained score collector using clean speech and its removed twin (4,211 decisions each), one full W3 hour (28,118), 721 × 16 control scores, reject-all reporting and the isolated diagnostic path. No performance point selected. Reviewed the flowchart, costs, source allowlist and aggregate JSON. Only new Phase 1.7 files belong in this local commit.

The code is ready for review before a separately approved CUDA preflight. The 29,496-cycle cold margin and infeasible 13-bank full-FP32 illustration are material risks. Accuracy, semantic validity of all fragment labels, device throughput, fresh confirmation and eventual hardware feasibility remain unresolved. Stop here. No GPU fit, precision conversion, RTL, FPGA, synthesis or physical design.

## 2026-12-23 · M9 · Reproduce the owner's interrupted GPU fit

After the original CPU delivery, the owner ran the private MARVIN notebook on Kaggle. The supplied log records 4,576 optimizer updates before the next batch failed in epoch 39. The saved notebook source matched all 32 original project files in `b051a1b`. Its API output list was empty. I could verify the source and failure from the log and public training data, but could not inspect the owner's epoch 35 tensors. An interactive session may still contain them. The original notebook, historical source commit and external files remain intact.

Reconstructed the seed-7319 training sequence from public V2. Batch 4,577 reproducibly selected a short first word and a second end 126 samples past the legal boundary. Applied the same upper bound used by the other competitor placements. The second word moved earlier without truncation. The regression uses the maximum positive jitter and minimum first-word duration. The sampler draws and event timing are unchanged.

## 2026-12-23 · M10 · Follow the remaining training inputs

Replaying beyond the first stop uncovered a second deterministic exception in epoch 50, batch 108. A noise peak was masked by cancellation in the mixture, then clipped in the isolated PCM reference. The original +10 dB measurement was +10.268971 dB. A shared gain retry for clipping components brought it to +9.999911 dB. The 0.25 dB tolerance and rejection of other invalid pairs are unchanged. Added a synthetic cancellation regression.

Replayed the 3,000 training batches after the last scheduled checkpoint in sequence. The 192,000 streams contained 54,857 events, a minimum competitor tail of 12,288 samples and a maximum SNR discrepancy of 0.034501 dB rounded up. The final draw state agreed with separate speaker-order, index and random generator checks. Dry backward passes on both problematic batches gave finite gradients in all 37 parameter tensors. Sparse and dense inference on the affected examples agreed within 1.5e-8. These checks used freshly initialized CPU models and retained no optimizer updates. No recognition measurement follows from them.

## 2026-12-23 · M11 · Package recovery and development replay

Added an isolated notebook launcher, checks for the two exact source signatures, and a temporary checkpoint migration through epoch 35. It retains the original training state, including epoch 20 scores and the associated checkpoint. A live-session cell backs up the original fit before resuming. The repair does not modify the trainer's normal signature requirement. An explicit fresh start is required if no prior state exists. No automatic fallback to a new fit is permitted.

Synthetic CPU state reproduced the next update after migration, including the optimizer tensors. A simulated continuation with 3,000 hook calls verified the progress counter from 4,201 to 7,200. Mock score arrays exercised the three development reviews, 678 threshold rows, 78 condition/mode rows, the earlier-epoch tie break, rejection of a damaged checksum and reload of a passing FP32 export. The failure case produced no candidate. A run with missing files and a CPU-only launch both stopped before a fit.

Saved a separate private Kaggle notebook without running it. Read the notebook back and compared all six cells, the original Docker image, T4 selection, disabled Internet and V2 input. Among the 32 shared project files only `sentinel/p17/scenes.py` changed. The new code/config signature is `98c327318738651e54841fe5610f240533f3087aee7d323aa9606d6e90e02f9e`. The owner still needs a real GPU session to check the original checkpoint and finish development. See [recovery instructions and verification scope](RECOVERY.md).

## 2026-12-23 · M12 · Verify the complete input schedule and publish

Ran `python -m scripts.kaggle17.check_schedule` on the verified V2 root from the first training draw to the last without loading a trained model, applying updates or decoding any held-out speech. All 7,200 batches completed. The [aggregate result](../../results/phase1_7/recovery_schedule.json) records 460,800 streams, 131,657 event labels, a minimum 12,288-sample tail and worst SNR error of 0.129441 dB rounded up. The independent continuation check agreed exactly on 54,857 events and the maximum SNR discrepancy after epoch 35.

The first wider regression run detected that the root README belongs to the frozen historical manifest. Restored that file byte for byte and placed the new guide under `docs/phase1_7`. The historical manifest and all 18 handoff checksums passed. The rerun passed 156 CPU tests with no skips, including 42 Phase 1.7 tests. Excluded the two legacy precision modules. Ruff, notebook validation, source comparison and the live-cell archive round trip passed.

Pushed repair commit `9fe7c94` on the dedicated GitHub branch, preserving `b051a1b` and leaving main unchanged. Fetched the branch and verified the notebook SHA-256. Only source, output-free notebooks, documentation, tests and aggregate CPU evidence were included. No GPU training was launched by the assistant. The next evidence required is the owner's saved fit status and development report. Model quality, restoration of the actual checkpoint and eventual hardware feasibility remain open.
