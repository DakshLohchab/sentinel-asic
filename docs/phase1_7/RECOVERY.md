# SENTINEL 1.7 · Recover interrupted MARVIN training

**Use the [recovery notebook](../../notebooks/SENTINEL_1_7_Recovery.ipynb) for the run interrupted at update 4,576.** It restores a complete checkpoint, checks the GPU and data, continues the existing schedule, and evaluates the saved predictions. No training starts with the default settings. The private Kaggle copy was saved without execution.

The owner's log places the crash at epoch 39, batch 17. The most recent scheduled save was **epoch 35 at update 4,200**. If that checkpoint is intact, the next update is 4,201 and the first 376 updates are repeated. The training log cannot reconstruct unsaved model or optimizer state. The Kaggle API listed no persisted files for this run at the time of the repair. An interactive session can still have local files.

## Choose the path that matches your files

### The interrupted Kaggle session is still open

1. Keep that session open. Do **not** restart it, select Run All, or launch a new version to recover files that exist only on the live machine.
2. Paste the entire supplied `SENTINEL_1_7_Recovery_Cell.txt` in **one new code cell** below the old output. Run that cell alone with `AVAILABLE_HOURS = None`. If the expected `run_001/sentinel17_fit/epoch_35.pt` is present, the cell backs up the training directory in `/kaggle/working/SENTINEL_1_7_PRIVATE_original.zip`. Download this private file immediately. The backup step does not train.
3. With the T4 and Speech Commands V2 still attached, set `AVAILABLE_HOURS` in the new cell to a positive number within both the remaining session time and GPU quota. Leave `FRESH_START = False`. Execute just that cell again. It runs the repaired code in a separate Python process, so previous imports do not interfere.

To generate the same pasteable cell from a checkout, run this at the repository root.

```bash
python -c 'from scripts.kaggle17.build import live_cell; print(live_cell(), end="")' > SENTINEL_1_7_Recovery_Cell.txt
```

### The previous fit is saved elsewhere

1. Use the private recovery notebook. Leave Internet disabled, select T4 and keep the original Kaggle software image. The Speech Commands V2 input is `sylkaladin/speech-commands-v2`.
2. Use **Add Input** for the previous private output, or extract the private backup and attach its contents as a private dataset. Keep the **whole** `sentinel17_fit` directory. For epoch 35 this includes `epoch_35.pt`, `epoch_35.sha256`, `epoch_20.pt`, `epoch_20.sha256`, `history.json`, `preflight.json` and the original `dev_20` directory with `scores.npz`, `meta.json`, `curve.json` and `report.json`. Use only your trusted files. A ZIP mounted as a single unextracted file is insufficient.
3. Change only `AVAILABLE_HOURS` as above. Keep `FRESH_START = False`. Choose **Save Version → Save & Run All** once with those inputs attached. Review the training log and both downloads.

### No usable checkpoint survives

The small results ZIP contains summaries and cannot restart AdamW. The recovery default stops when it cannot find a complete checkpoint. If the original state is lost and you decide to rerun, use a clean session with only Speech Commands V2, set `FRESH_START = True` and specify the actual available hours. This requests a new 7,200-update fit from epoch 1. A visible prior fit prevents a fresh start. The notebook never starts a second fit automatically.

## What to check

- Look for **VERIFIED · epoch 35 · 4200 saved updates** followed by **TRAINING · epoch 36/60 · batch 001/120 · optimizer updates 4201** after preflight. The preflight uses disposable model state. A completed Kaggle job alone says nothing about progress.
- The fit checks time before each epoch. The owner's epochs 35–38 averaged about 23.3 seconds each. At that pace the remaining 25 epochs would take about 9.7 minutes of optimizer work alone. Add data checks, GPU diagnostics, two full development passes and final replay. The trainer reserves 600 seconds per remaining review and multiplies projected training time by 1.5. Actual wall time depends on the environment.
- Development reviews occur at epochs 20, 40 and 60. Recovery carries forward the original epoch 20 review, including its checkpoint. The final replay recomputes 226 threshold rows per review and compares decoder traces, interrupt timing and the final selection. Passing requires the unchanged [development criteria](PROTOCOL.md).
- Save both ZIP files from the newest `/kaggle/working/SENTINEL17/run_*/` directory. `SENTINEL_1_7_PRIVATE_restart.zip` holds available training state, scores and any verified development candidate. Keep it private. If a stop occurs before a new checkpoint exists, retain the original backup. `SENTINEL_1_7_results.zip` holds status and summaries. Keep the live session open until the downloads are safe.

| Final status | Meaning |
| --- | --- |
| `development_passed` | 7,200 updates, agreement on the development decision, and a reloaded FP32 candidate with matching logits. Save the candidate weights, checksum and metadata. Independent validation is still required. |
| `development_failed` | The schedule completed and no checkpoint passed. Preserve the reports. There is no automatic retry or export of a failing candidate. |
| `blocked` | Inspect the error in `SENTINEL_1_7_status.json` and `run.log`. Keep all original files. |

## Why the run stopped

The fixes apply only to the training audio renderer. The MARVIN network, frontend, G4b gate, sparse cache, loss, optimizer, seed, hyperparameters, event times, review schedule and selection criteria are unchanged from `b051a1b`.

| Failing training draw | Evidence from training-only PCM | Repair |
| --- | --- | --- |
| 4,577 · epoch 39, batch 17 | Reproduced the original exception. The second non-target word ended at sample 36,990, which left 12,162 samples in a 49,152-sample stream. | Move that word 126 samples earlier to end at the allowed sample 36,864. Keep its length, preserve the random draws and retain the full 12,288-sample (768 ms) tail. |
| 5,988 · epoch 50, batch 108 | A mixed waveform masked a larger isolated noise peak. The isolated reference clipped during PCM conversion. A requested +10 dB measured +10.268971 dB. | When a failed measurement has a clipping component, lower the common gain for the pair and measure again. The same example now measures +9.999911 dB. A discrepancy over 0.25 dB still stops the fit. |

The recovery code checks the checkpoint digest, Python training signature, PyTorch version, device type, sampler index, optimizer, history, data manifests and earlier reviews. For the original signature it accepts scheduled checkpoints only through epoch 35. A temporary copy updates only the code signature. The normal trainer's strict restore checks remain in effect. Original files stay unchanged. A checksum checks consistency, so use only trusted previous output.

| Identifier | SHA-256 |
| --- | --- |
| Original code and config | `f77c99528c203845162ef77fa67720c36cfa47320472ab3cb2fabbd809cf3756` |
| Repaired code and config | `98c327318738651e54841fe5610f240533f3087aee7d323aa9606d6e90e02f9e` |
| Local recovery notebook | `409f808ed93fc9939f043bdcf2669bcd594d6c3464f9a16b5d228df4694f6650` |

## Verification scope

- The [full seed-7319 CPU schedule check](../../results/phase1_7/recovery_schedule.json) ran from a newly initialized sampler through all 7,200 batches in one pass. Its 460,800 streams had 131,657 event labels. Minimum competitor tail was 12,288 samples. The largest SNR discrepancy was 0.129441 dB rounded up, below 0.25 dB. It verifies scene generation and labeling only.
- All 156 CPU checks in the allowed suite passed, including 42 Phase 1.7 tests. The two legacy precision test modules were excluded. Run the full suite with the [original reproduction command](REPORT.md#reproduction-and-stop-point).
- Replayed all 3,000 batches after the epoch 35 boundary in sequence on CPU using the reconstructed seed-7319 training sampler. Checked 192,000 streams and 54,857 event labels. Minimum competitor tail was 12,288 samples and maximum post-PCM SNR error was 0.034501 dB rounded up. The final random generator, speaker order and sampler index matched the expected sequence.
- Ran forward and backward checks at both repaired batches on fresh CPU models. All 37 gradient tensors were finite in each case. Zero optimizer updates were made in those checks. The maximum absolute difference between sparse and dense logits on the affected streams was below 1.5e-8.
- With synthetic checkpoint metadata and disposable CPU tensors, verified exact restoration of the next optimizer step, unchanged source files, missing-input and duplicate-run safeguards, and rejection of corrupted state. Synthetic development scores exercised all 678 rows, earlier-epoch selection and reload of a private candidate. Synthetic scores provide no recognition evidence.
- The actual interrupted checkpoint was unavailable through the Kaggle output API. Real checkpoint restoration, GPU execution and model quality remain unverified. Keep the independent confirmation set closed. No hardware phase is cleared.

Rebuild the notebooks and run the CPU schedule check from the repository root. `SENTINEL_V2` must point to the extracted Speech Commands v0.02 directory. The schedule command verifies the training manifest and renders audio and labels without a model fit. For the optional historical replay tests, set `SENTINEL_SCORES` privately to the original score archive.

```bash
python scripts/build_phase1_7.py
python -m scripts.kaggle17.build
python -m pytest -q tests/p17
python -m scripts.kaggle17.check_schedule "$SENTINEL_V2"
```

See [the original implementation report](REPORT.md) for the architecture, budget and historical CPU audit, and [the progress record](PROGRESS.md) for the recovery milestones.
