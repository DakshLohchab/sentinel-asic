# SENTINEL ASIC · Phase 1 research report

**Decision — FAIL.** Noise-aware ordering did not improve the fixed-order control. On the five held-out speech streams, BALANCED NSSE recognized 1,236 of 2,010 GO occurrences. It used 3.11% more spectral work than fixed ordering at identical exit thresholds. The 10-hour negative benchmark also exposed frequent false activations. The implementation is complete for this phase. The evidence does not support advancing the current design.

| Research goal | Observed | Assessment |
|---|---|---|
| At least 95% GO recall | 61.49% pooled, 89.80% clean in BALANCED | Missed even on clean speech |
| At most one false wake per negative hour | 348.88/h BALANCED, 347.28/h PRECISION | Missed in every mode |
| At least 30% less spectral work at comparable recognition | 2.95% lower BALANCED, 18.90% lower ECO versus triggered full spectrum | Neither meets the target. ECO also worsened false wakes. |

The measurements cover **13.431 monitored test hours** across six distinct synthetic timelines. The architectures consumed the same samples. Test time is counted once, irrespective of the number of policies. Synthetic repetition limits inference about real deployments.

![Recall versus SNR](figures/12_recall.png)

## What the measurements show

### Streaming comparison

The following table pools the five speech conditions by event counts. The last column is measured on the separate negative timeline. The test set is untouched by threshold selection. Calibration attempted to match validation recall. Test recall differs, particularly for A, so A is a continuous workload reference and does not demonstrate a quality-matched advantage.

| Path and mode | Hits | Misses | False wakes, speech streams | Precision | Recall | F1 | Mean bins | Steps/s | Negative wakes/h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A sliding | 1,004 | 1,006 | 748 | 57.31% | 49.95% | .534 | 16.00 | 256,000 | 408.48 |
| B triggered full | 1,242 | 768 | 584 | 68.02% | 61.79% | .648 | 16.00 | 88,114 | 346.58 |
| C fixed ECO | 1,230 | 780 | 617 | 66.59% | 61.19% | .638 | 12.56 | 69,190 | 362.58 |
| C fixed BALANCED | 1,240 | 770 | 591 | 67.72% | 61.69% | .646 | 15.06 | 82,935 | 347.88 |
| C fixed PRECISION | 1,242 | 768 | 582 | 68.09% | 61.79% | .648 | 15.72 | 86,549 | 346.48 |
| D NSSE ECO | 1,243 | 767 | 661 | 65.28% | 61.84% | .635 | 12.55 | 71,457 | 390.48 |
| D NSSE BALANCED | 1,236 | 774 | 593 | 67.58% | 61.49% | .644 | 15.11 | 85,515 | 348.88 |
| D NSSE PRECISION | 1,241 | 769 | 584 | 68.00% | 61.74% | .647 | 15.75 | 89,059 | 347.28 |

Each step is one Goertzel recurrence for one sample and frequency, including background refreshes. The measured reduction relative to continuous A is 66.60% in D BALANCED. B already saves 65.58% through acoustic gating alone. The incremental comparison against B and C is therefore central to the research question.

### Noise robustness, activity detection and latency

Each row includes 402 annotated GO windows. Trigger rates are matched within the source clip. The remaining recognition and latency columns refer to D BALANCED. Latency starts at **clip insertion**, which includes source leading silence. The software timestamps omit processor execution time.

| SNR | Trigger recall | Hits | Precision | Recall | Miss rate | F1 | Median / p95 latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clean | 99.25% | 361 | 69.83% | 89.80% | 10.20% | .786 | 1,216 / 1,584 ms |
| 20 dB | 80.35% | 346 | 71.05% | 86.07% | 13.93% | .778 | 1,264 / 1,600 ms |
| 10 dB | 69.40% | 301 | 69.84% | 74.88% | 25.12% | .723 | 1,248 / 1,600 ms |
| 0 dB | 31.34% | 149 | 62.61% | 37.06% | 62.94% | .466 | 624 / 1,629 ms |
| −5 dB | 6.72% | 79 | 50.64% | 19.65% | 80.35% | .283 | 608 / 1,189 ms |

Pooled D BALANCED latency was 1,192 ms median and 1,600 ms p95. B and C BALANCED both had medians of 1,184 ms. A had a median of 896 ms and a p95 of 1,408 ms. All triggered paths wait 960 ms after confirmation before inference, even when they stop at four bins.

**Why can recall exceed trigger recall?** A loud noise bed can start a window before the word. Of 1,236 matched BALANCED interrupts, 313 came from pre-onset confirmations. This occurred in 69 of 79 matches at −5 dB. The lower latency there reflects selection and pre-triggering. Some time matches may be coincidental. Only 1,652 of 2,010 GO windows contained any possible completed candidate decision time. Thus 358 misses were unavoidable for a triggered classifier with this schedule, even before cooldown and classification. The other 416 misses had a candidate opportunity. See [per-keyword diagnostics](metrics/keyword_outcomes.csv.gz).

Raw detector false triggers ranged from 769.6 to 1,144.2 per hour across speech conditions. The negative timeline recorded 13,650 triggers including those blocked during capture. In a [controlled step](metrics/detector_step.csv) from 0.002 to 0.040 full scale, the estimate first reached 90% of the new level on frame 176 after the change at frame 64, about 1.81 s including the crossing frame. Long holds freeze the estimator for most of that interval. The [tracking trace](figures/04_threshold.png) illustrates the cost of this choice.

### False wakes and classification errors

The negative timeline contained 17,579 slots totaling 36,001.792 s. It used 10,603 distinct non-GO primary recording files, some repeated, with 2,804 two-speech slots and 6,221 background slots. Speech conditions were drawn from clean and the four SNRs. Competitors were UNKNOWN at 6 dB relative to primary speech. Only 155.18 s of distinct test background audio were available to crop and reuse.

D BALANCED emitted **3,489 false wakes** after suppressing 95 within cooldown. Its nominal exact Poisson 95% interval is 337.40–360.66 per hour. B emitted 3,466 (335.14–358.32/h interval). Interval assumptions ignore repeated recordings and temporal clustering. These are descriptive bounds for this synthetic benchmark. They do not quantify performance in homes or offices.

By the slot containing the confirming frame, 2,445 false wakes came from single UNKNOWN speech slots, 820 from competing speech and 224 from background slots. Windows can span adjacent slots. These [counts](metrics/negative_sources.csv) associate errors with context without proving acoustic causation.

The isolated full-bin three-class argmax test uses all 11,005 held-out utterances and 402 background views. It gives 80.52% accuracy, 13.76% GO precision, 82.34% recall, .236 GO F1, 18.86% false acceptance rate and 17.66% false rejection rate. The natural frequency of UNKNOWN strongly affects precision. This experiment has different priors and decision rules from the streaming benchmark.

| Actual / predicted | GO | UNKNOWN | BACKGROUND |
|---|---:|---:|---:|
| GO | 331 | 71 | 0 |
| UNKNOWN | 2,075 | 8,511 | 17 |
| BACKGROUND | 0 | 59 | 343 |

The predominance of UNKNOWN → GO errors points to poor speech discrimination. [Static 4-, 8- and 16-bin confusion matrices](figures/11_confusion.png) show that fewer features further weaken rejection. Future Phase 1 work would need to address hard negative speech, candidate timing and changing background levels before reassessing dynamic ordering.

### Dynamic-ranking ablation and uncertainty

D_SHARED applies C BALANCED thresholds exactly. Independent BALANCED calibration selected the same values. The dynamic path changed which bins entered first. Static Fisher order began with 500, 375, 125 and 250 Hz. The dynamic first four most frequently included 375, 500, 1,000 and 250 Hz, with 2,663, 1,977, 1,902 and 1,890 selections respectively. Yet its 1,236 hits and 593 false wakes compare unfavorably with 1,240 and 591 under C. Its extra background work and slightly higher mean bin count increased total recurrences.

A paired percentile bootstrap resampled the 150 test speakers with GO utterances 2,000 times, retaining every recording and its five SNR views together. The D BALANCED recall interval is 58.20–64.67%. The difference against B is −0.30 percentage points (95% interval −0.60 to −0.05). Against fixed C it is −0.20 points (−0.45 to 0.00). ECO versus B is +0.05 points (−0.81 to +0.93). These intervals are conditional on one fit, the same backgrounds and the observed timelines. [Bootstrap data](metrics/bootstrap.csv) and [ablation figure](figures/20_ablation.png) are available.

### Workload and storage

| Path | Goertzel steps | MLP calls | Classifier MACs | Tracked operations/s |
|---|---:|---:|---:|---:|
| A | 3,161,456,640 | 48,225 | 113,425,200 | 270,187 |
| B | 1,088,159,744 | 4,151 | 9,763,152 | 116,326 |
| C BALANCED | 1,024,196,608 | 11,846 | 27,861,792 | 122,822 |
| D ECO | 882,451,968 | 10,240 | 24,084,480 | 108,922 |
| D BALANCED | 1,056,056,832 | 11,894 | 27,974,688 | 125,489 |
| D PRECISION | 1,099,834,880 | 12,295 | 28,917,840 | 129,642 |

Each mode was run separately on all 4,151 completed speech-stream candidates. Modes are user settings. The measured utilization below is the fraction of decisions at each stage within each mode.

| Mode | Exit at 4 | Exit at 8 | Exit at 16 |
|---|---:|---:|---:|
| ECO | 20.48% | 12.36% | 67.16% |
| BALANCED | 4.60% | 4.26% | 91.13% |
| PRECISION | 1.37% | 1.06% | 97.57% |

BALANCED saved little because 3,783 windows used all bins. Each dynamic path required 111,910 refreshes, or 28,648,960 recurrence steps. D BALANCED also made 4,151 rankings and 11,894 decision checks. The triggered paths wrote 197,591,040 ring samples, read 4,250,624 history samples and wrote 68,009,984 candidate samples. Processing successive prefixes read 194,871,296 candidate sample values in D BALANCED versus 68,009,984 in B. A maintains a sliding spectral buffer instead. [Raw operation counts](metrics/streams.csv) separate these effects.

Tracked operations count one per recurrence, dense MAC, detector frame update, exit check, ranked bin, refresh control update and logical sample or spectral-buffer access. This is an illustrative sum of unlike activities. It omits detailed sort comparisons, transcendental costs, copies in Python, bias additions and instruction overhead. Assigning memory accesses weights 0, 0.1, 1 and 10 changes B's counts/s to 88,968, 91,703, 116,326 and 362,552 versus 87,858, 91,621, 125,489 and 464,169 for D BALANCED. The ranking reverses as assumptions change. [Sensitivity table](metrics/sensitivity.csv). There is no measured energy or silicon power result.

The [logical storage budget](metrics/memory.json) for D totals 93,416 bytes (91.23 KiB), including a 65,536-byte float32 candidate, 4,096-byte history, 9,484-byte model and 8,192-byte double-precision power scratch. This is a staged algorithmic estimate. Python object overhead, extra runtime temporaries and offline caches are outside it. The single-threaded Python test-stream harness took **183.65 s** of wall time for 48,351.232 s of monitored input across all concurrently compared paths. Timing includes input construction and shared monitoring, excluding training, calibration and plotting. It is machine-specific.
## Experimental design

The question is whether a stored estimate of background power can guide the selection of a few useful frequencies for recognizing **go**. The useful control is the same progressively masked model with a fixed order. The triggered full-bin baseline separates the effect of progressive inference from that of acoustic gating. The reference runs on CPU in floating point. All timings below use the sample clock except the explicitly labeled Python runtime.

### Recordings and partitions

The [official V2 archive](https://www.tensorflow.org/datasets/catalog/speech_commands) passed its [published SHA-256](https://github.com/tensorflow/datasets/blob/master/tensorflow_datasets/datasets/speech_commands/checksums.tsv). Of 105,829 speech files, all validation and testing filenames came directly from the official lists. The remainder formed training. Grouping filenames by their prefix before `_nohash_` gave 2,618 distinct speaker IDs. Pairwise speaker intersections were empty. Every other spoken word was UNKNOWN.

| Split | Speakers | GO | UNKNOWN | Background recordings | Unique background time |
|---|---:|---:|---:|---|---:|
| Train | 2,112 | 3,106 | 81,737 | White noise, exercise bike, dude miaowing | 183.06 s |
| Validation | 256 | 372 | 9,609 | Running tap | 61.16 s |
| Test | 250 | 402 | 10,603 | Pink noise, doing the dishes | 155.18 s |

The six background recordings have distinct file hashes. Silence is generated. Crops can overlap **within** a split. Two test sources severely limit generalization. No music or additional environmental corpus was evaluated. See [split provenance](../data/manifests/splits.json) and [attribution](../data/README.md).

### Online signal path

1. Convert mono signed 16-bit PCM at 16 kHz by dividing by 32,768. Preserve absolute gain. No overlap or lookahead is used. Every 256 samples (16 ms), measure mean absolute amplitude A. Calibrate over 24 frames using a running mean. Compare with 2.4 times the previous floor plus 0.002 full scale. On eligible background frames update the floor by one sixteenth of the error. Freeze it through tentative attacks and ordinary speech.
2. Require two high frames. Rearm after six consecutive frames below 65% of threshold. A 100-frame active timeout forces a 24-frame recovery with gain 0.20 and invalidates stale spectral state. Prolonged speech can also cause a timeout. Monitoring continues during candidate capture. Further edges during a capture cannot start another window.
3. The trigger timestamp is the exclusive end of the confirming frame. The 1,024-sample ring already contains that frame. Copy chronological history, zero-padded on the left if necessary. Append the next 15,360 samples once. The 16,384-sample window spans exactly 64 frames. Never complete a truncated final window with future data.
4. The [configured frequencies](../config.yaml) range from 125 to 4,000 Hz. Precompute c = 2 cos(2πf/fs). Multiply by a symmetric Hann divided by its sum, then use s₀ = x + c s₁ − s₂. Reset both states at each frame boundary. Power is max(0, s₁² + s₂² − c s₁s₂). Recurrence states use double precision. With this scaling a unit sinusoid on an interior DFT bin has power near 0.25. Average ln(power + 10⁻¹²) over each consecutive group of eight frames. The FFT appears only in verification.
5. Every fourth eligible background frame, update one bin round-robin with EMA gain 1/8. Initialize or restart a stale bin from its next observation. Treat bins older than 320 frames as unknown and substitute the fresh median, or zero when none are fresh. The estimator pauses during capture. At the trigger, rank bins by Iᵢ / (1 + 0.8 Pᵢ / max(median(P), 10⁻¹²)). Stable ties keep original bin order. This decision uses only stored background state and training statistics.
6. Compute new columns only, retaining their original identities. Standardize the 128 features with training-only means and standard deviations. Missing columns are zero after standardization. Append 16 validity indicators. Compute softmax with the maximum logit subtracted. At 4 and 8 bins accept when P(GO) ≥ t and the gap over the strongest other class ≥ m. Reject when P(GO) < t, P(GO) ≤ r and gap ≤ −m. Otherwise continue to the next stage. At 16 bins compare P(GO) with t alone. A positive emits an interrupt unless the previous interrupt was less than 80 frames (1.28 s) ago. Cooldown suppresses output only.

### Training and validation

The shared 144 → 16 ReLU → 3 MLP has **2,371 parameters**, including biases, and requires 2,352 dense MACs per invocation. Its outputs are GO, UNKNOWN and BACKGROUND. The Fisher score averages squared GO versus non-GO mean differences divided by summed within-class variances plus 10⁻⁸ across the eight temporal groups. Fitting and standardization use training examples only.

Training used 24,848 GO views, 81,737 UNKNOWN examples and 24,848 background views. Validation used 744, 9,609 and 744 respectively. GO gets eight training views. The augmentation mix includes clean and approximately onset-aligned clips, shifts up to ±90 ms, gain up to ±6 dB, brief silence, noise at the four test SNR values and occasional competing UNKNOWN speech at 5–20 dB. Offline cached powers of additive components support training mask sampling. They are unavailable to the runtime engine.

Each epoch draws balanced class samples with replacement. Each example receives a random 4, 8 or 16-bin mask using random, Fisher or noise-aware ordering. The fixed validation masks and inverse-frequency validation loss monitor early stopping. Adam used learning rate 0.003, batch 256, seed 2027, one CPU thread, a 65-epoch cap and patience nine. Epoch 41 had the best loss (0.40894, 80.00% balanced validation accuracy). Training stopped at epoch 50. NumPy logits were checked on the validation matrix against the restored PyTorch checkpoint with absolute tolerance 0.00002 and relative tolerance 0.00001.

### Frozen comparisons

A computes 16 bins on every frame and reuses a sliding history, classifying every 16 frames (256 ms) after the first window. B always uses all bins on a completed triggered candidate. C escalates in static Fisher order. D uses the dynamic order. All use identical weights and input streams. The harness shares identical detector state for efficiency. It charges each architecture separately and never lends A's powers to another path.

Only validation streams were used to enumerate thresholds. Forced complete validation traces allow replay of the actual early exits and cooldown. B's maximum event F1 of 0.6854 set a common validation recall target of **66.99%**. At each mode's two candidate margin settings, selection minimized distance to that recall, then false wakes, then spectral bins. This target is an attainable operating point for comparison, well below the research goal. No test-time matching or retuning was done. The [grid](metrics/validation_grid.csv) and [selected settings](metrics/tuned.json) are retained.

| Path | Final GO threshold t | Early margin m | Reject ceiling r |
|---|---:|---:|---:|
| A | 0.68 | — | — |
| B | 0.41 | — | — |
| C ECO / D ECO | 0.42 / 0.40 | 0.405 | 0.1667 |
| C / D BALANCED | 0.41 | 0.75 | 0.05 |
| C / D PRECISION | 0.41 | 0.92 | 0.01 |

### Test timeline and scoring

Each speech condition uses the same shuffled 1,206 slots of 2.048 s, with 402 GO, 402 distinct UNKNOWN and 402 background slots. Each word starts at slot offset 384 ms, including any silence in its source WAV. SNR is set using the RMS of the one-second zero-padded utterance and the aligned noise excerpt. Only the additive track is scaled. Clean speech slots contain no added noise. Background slots can still contain noise or silence. Slot boundaries can introduce level steps. There are no detector resets between slots. Validation uses an analogous 372 GO clips per condition.

An interrupt is assigned to the oldest unmatched GO onset between 0.20 and 1.95 s earlier, inclusive. These windows do not overlap. Each subsequent duplicate, early or late unmatched interrupt is a false positive. Unmatched keywords are misses. Detector recall separately matches raw trigger times in the first 1.00 s after clip insertion. Clip-level FAR and FRR use negative and positive clip counts, respectively. Continuous false activations are reported per monitored hour, since a continuous stream has no uniquely defined number of true negatives.

## Verification and reproduction

**31 tests passed with no skips** in the prepared Cloud workspace. The [pytest record](logs/pytest.txt) covers official speaker separation, PCM scale, safe extraction, achieved SNR, masking, EMA behavior, buffering, timing, cooldown, causal streaming, counter consistency, exact validation replay, threshold provenance and saved model agreement. For zeros, sinusoids, mixed tones and random inputs, both recurrence implementations agreed with windowed NumPy FFT power to the test tolerance. Archived annotations and interrupts also reproduced every policy's event counts.

Use the [Windows or Cloud setup](../README.md) with Python 3.11 and the [pinned dependencies](../requirements.txt). Run the following from the project root in the isolated environment.

```text
python scripts/run_phase1.py --mode smoke
python scripts/run_phase1.py --mode full
python -m pytest -q
```

Use `--mode full --plots-only` to regenerate the figures and offline viewer from the retained data. For a fresh training run, move the checkpoint directory out of models/full first. See [recorded configuration](metrics/config.json), [epoch history](metrics/history.csv), [run log](logs/run.log), [pooled metrics](metrics/pooled.csv), [figure index](metrics/figures.json) and [model files](../models/full).

| Figures | Numerical sources under metrics/ |
|---|---|
| 01–03 | waveform_source.json, waveforms.csv.gz |
| 04–07 | tracking.csv, detector_step.csv, importance.csv, ranks.csv |
| 08 | examples.json |
| 09–11 | history.csv, confusion.csv, clips.csv |
| 12–16 | streams.csv, pooled.csv |
| 17–20 | latency.csv, pooled.csv, selection.csv |

## Scope and conclusion

**Completed.** Original V2 preparation, speaker and noise checks, causal floating-point implementation, smoke and full training, CPU inference, four architectures, validation-only calibration, five SNR conditions, a 10-hour negative benchmark, repeatable tests, 20 PNG/SVG pairs, numerical evidence and the offline comparison viewer.

**Remaining evidence gaps.** The recognition, false-activation and incremental workload goals were missed. The study has one seed, one validation noise source and two test noise sources. It does not establish music rejection, field performance, portability measurements on a physical Windows machine, or any power or area figure. The supplied Windows commands target Python 3.11. No fixed-point or hardware work was started.

**FAIL.** The current proposed architecture does not provide sufficient evidence of improvement. Fixed ordering did at least as well at the matched BALANCED thresholds. False wakes and weak low-SNR capture outweigh the modest reduction in recurrence work against triggered full spectrum. Phase 1 ends here.
